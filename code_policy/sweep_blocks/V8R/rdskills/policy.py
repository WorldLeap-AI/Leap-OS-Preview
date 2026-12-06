"""The generic policy: the same inference procedure for every task.

One `Agent` per env runs a *script*: a Python generator that calls skills (`yield from skills.pick(ctx, ...)`) and yields once per
control step. The script is chosen from the instruction text (rdskills.ground), never from the task name. The `Policy` implements
RoboDojo's policy interface (update_obs_batch / get_action_batch / reset), steps every agent once per call and runs perception and
planning jobs in worker threads; an agent that waits for a job holds still, and the call waits up to WAIT seconds for pending jobs so
that few control steps are spent waiting.

Inputs used: RGB of the head and wrist cameras, joint positions, the instruction. Nothing else.
"""

from __future__ import annotations

import queue
import threading
import time
import traceback

import numpy as np
import torch

from . import calib, holding
from . import s1_supermimic as _s1
from . import s1_native as _nat
from .cameras import WristRig, head_cam
from .kin import Arms, pack_q

torch.set_num_threads(4)


class Job:
    def __init__(self, fn, args, kw):
        self.fn, self.args, self.kw = fn, args, kw
        self.done = threading.Event()
        self.result, self.error = None, None
        self.t_submit, self.t_run = time.time(), None

    def run(self):
        t0 = time.time()
        try:
            self.result = self.fn(*self.args, **self.kw)
        except BaseException as e:  # reported to the script that asked
            traceback.print_exc()
            self.error = e
        self.t_run = time.time() - t0
        self.done.set()


class Pool:
    def __init__(self, n, name):
        self.q = queue.Queue()
        self.threads = [threading.Thread(target=self._loop, name=f"{name}{k}", daemon=True) for k in range(n)]
        for t in self.threads:
            t.start()

    def _loop(self):
        while True:
            self.q.get().run()

    def submit(self, fn, *args, **kw):
        j = Job(fn, args, kw)
        self.q.put(j)
        return j


class _Wait:
    """Yielded by a script (through Agent.call) while it waits for a job: the shell lets the call wait for the job instead of spending
    a control step."""

    __slots__ = ("job",)

    def __init__(self, job):
        self.job = job


class Agent:
    """One env's state and the primitives a script uses. q (2, 6) and grip (2,) are the latest joint readings; tq / tg the targets sent."""

    def __init__(self, shell, i):
        self.shell, self.i = shell, i
        self.arms, self.rig, self.head = shell.arms, shell.rig, shell.head
        self.q = self.grip = None
        self.tq, self.tg = None, torch.ones(2)
        self.q_start = None
        self.vision, self.vision_t = None, -1
        self.instruction = ""
        self.t = 0
        self.log = []
        self.gen, self.waiting, self.finished = None, None, False
        self.mem = {}  # what the script remembers (scene, estimates)
        from .motion import Workspace

        self.ws = Workspace()  # station locks for the two arms: ws.claim(arm, "name") checks and takes in one call; ws.release(arm)
        self.obstacles = None  # (N, 3) points the arms keep clear of (other objects' coarse shapes)
        self.result = {}

    # ------------------------------------------------------------------ observations
    def observe(self, obs, state14):
        self.q, self.grip = pack_q(state14)
        if self.tq is None:
            self.tq, self.q_start = self.q.clone(), self.q.clone()
            self.tg = torch.ones(2)
        if obs.get("vision"):
            self.vision, self.vision_t = obs["vision"], self.t
        ins = obs.get("instruction", "")
        if isinstance(ins, (list, tuple)):
            ins = ins[0] if ins else ""
        if ins:
            self.instruction = str(ins)

    def rgb(self, cam):
        """The latest image of a camera (H, W, 3) uint8."""
        return np.asarray(self.vision[cam]["color"])

    def wrist_cam(self, arm):
        return self.rig.cam(arm, self.q[arm])

    def note(self, *what):
        self.log.append((self.t,) + what)

    # ------------------------------------------------------------------ primitives (generators: `yield from ctx.x(...)`)
    def steps(self, n=1):
        """Hold the current targets for n control steps."""
        for _ in range(n):
            yield

    def run(self, motions, name=None, until=None):
        """Run one motion per arm ({arm: motion}) until all are done; an arm without a motion keeps its target.
        until(): checked after every step; a true value stops the motions and is returned (None when they ran to the end)."""
        ms = {a: m for a, m in dict(motions).items() if m is not None}
        if name:
            self.note("start", name, [round(float(g), 3) for g in self.grip])
        why = None
        while ms:
            for a in list(ms):
                if _nat.ENABLED:
                    _nat.attach(self, a, ms[a], until is not None)
                target, cmd, done = ms[a].step(self.q[a], float(self.grip[a]))
                self.tq[a] = torch.as_tensor(target, dtype=torch.float32).clone()
                self.tg[a] = float(cmd)
                if _s1.ENABLED:
                    _s1.note_motion(self, a, ms[a], done, guarded=until is not None)
                if done:
                    if _nat.ENABLED:
                        _nat.ended(self, a, ms[a])
                    del ms[a]
            yield
            if until is not None:
                why = until()
                if why:
                    if _nat.ENABLED:
                        for a in ms:
                            _nat.ended(self, a, ms[a], stopped=True)
                    break
        if name:
            self.note("done" if not why else f"stopped:{why}", name, [round(float(g), 3) for g in self.grip])
        return why

    def call(self, fn, *args, pool="gpu", **kw):
        """Run fn in a worker thread (perception on the GPU pool, planning on the CPU pool); the arms hold still meanwhile."""
        job = (self.shell.gpu if pool == "gpu" else self.shell.cpu).submit(fn, *args, **kw)
        while not job.done.is_set():
            yield _Wait(job)
        if job.error is not None:
            raise job.error
        return job.result

    def parallel(self, *subs):
        """Run several sub-scripts (generators) side by side, typically one per arm: `a, b = yield from ctx.parallel(left(ctx), right(ctx))`.
        Every control step each sub-script advances once; one that waits for a job holds its arm still while the others go on.
        Each sub-script must command only its own arm (skills take an arm argument; do not call two-arm skills such as observe_pose
        or go_home() without arms=(a,) inside one). Shared places are taken with ctx.ws.claim(arm, name) / skills.claim.
        -> the list of their return values."""
        st = [{"gen": g, "wait": None, "done": False, "ret": None, "t": -1} for g in subs]
        while True:
            pending = None
            for x in st:
                if x["done"]:
                    continue
                if x["wait"] is not None:
                    if not x["wait"].done.is_set():
                        pending = pending or x["wait"]
                        continue
                    x["wait"] = None  # its job is done: it has not acted in this control step yet
                elif x["t"] == self.t:
                    continue  # already acted in this control step (the agent is being ticked again for another sub-script's job)
                try:
                    v = next(x["gen"])
                except StopIteration as e:
                    x["done"], x["ret"] = True, e.value
                    continue
                if isinstance(v, _Wait):
                    x["wait"] = v.job
                    pending = pending or v.job
                else:
                    x["t"] = self.t
            if all(x["done"] for x in st):
                return [x["ret"] for x in st]
            yield (_Wait(pending) if pending is not None else None)

    # ------------------------------------------------------------------ stepping
    def tick(self):
        if self.gen is None or self.finished:
            return
        try:
            v = next(self.gen)
            self.waiting = v.job if isinstance(v, _Wait) else None
        except StopIteration:
            self.finished, self.waiting = True, None
            self.note("script finished")
        except Exception as e:
            traceback.print_exc()
            self.finished, self.waiting = True, None
            self.note("script error", repr(e))


class Policy:
    WAIT = 40.0  # seconds a call waits for perception/planning jobs before returning hold actions

    def __init__(self, cfg: dict):
        from XPolicyLab.utils.process_data import get_robot_action_dim_info

        # every library module and every script is imported now, at start-up: a process then runs one consistent copy of the code
        # even if the shared working copy is edited while it runs
        from . import (assign, axisfit, belt_move, belt_see, board, colours, containers, conveyor_move, conveyor_see, conveyor_track, depth, disc_plan, disc_steps, disc_vision, flat, flat_grips, fronts,  # noqa: F401
                       glyphs, glyphs_cards, glyphs_filled, glyphs_flat, grasp, ground, grouping, handover, handover_small, hull, insertion, jobs, kinds,
                       lanes, leanreach, maskcolour, objects, ordered, planar, placing, pour_among, pour_upright, pouring, pressing, racks, push, roundbody, roundbody_moves, seg, shapes, skills,
                       slots, stacking, sticks, striking, survey, tall, tiles, tiles_moves, tipping, tooluse, twist, twoarm, vessels, watch, zones)

        scripts = ground.load()
        print(f"[rdskills] scripts loaded: {scripts.LOADED}; failed: {scripts.FAILED}", flush=True)
        self.cfg = cfg
        self.info = get_robot_action_dim_info(cfg.get("env_cfg_type", "arx_x5"))
        self.arms = Arms()
        self.rig = WristRig(self.arms)
        self.head = head_cam()
        self.gpu, self.cpu = Pool(1, "gpu"), Pool(int(cfg.get("cpu_workers", 4)), "cpu")
        self.planner = cfg.get("planner")  # instruction -> script (a generator function taking the agent)
        if self.planner is None:
            from .ground import plan

            self.planner = plan
        self.step_cb = cfg.get("step_cb")
        self.hook = cfg.get("hook")  # development: hook(event, agent, payload) records frames/estimates; never changes behaviour
        self.agents, self._running, self.finished = {}, [], []
        self.q_wide = self._wide_joints()

    def _wide_joints(self):
        """The observation pose: both hands up and back (TCP (+-0.30, -0.30, 1.12), home rotation), out of the head camera's view of the
        table, the wrist cameras looking over the far half of the table."""
        out = []
        for a in (0, 1):
            _, R = self.arms.fk(a, torch.zeros(6))
            x, y, z = calib.WIDE_TCP
            q, ok = self.arms.solve(a, (-x if a == 0 else x, y, z), R, torch.zeros(6), seeds=48, iters=80)
            out.append(q if ok else self.arms.q_clear.clone())
        return torch.stack(out)

    # ------------------------------------------------------------------ RoboDojo policy interface
    def update_obs(self, obs):
        self.update_obs_batch([obs])

    def update_obs_batch(self, obs_list):
        from XPolicyLab.utils.process_data import pack_robot_state

        for obs in obs_list:
            i = obs["env_idx"]
            ag = self.agents.get(i)
            if ag is None:
                ag = self.agents[i] = Agent(self, i)
            ag.observe(obs, pack_robot_state(obs, "joint", self.info, source_type="obs").astype(np.float64))
            if ag.gen is None and not ag.finished:
                try:
                    ag.gen = self.planner(ag)
                    ag.note("instruction", ag.instruction, "script", getattr(ag.gen, "__name__", "?"))
                except Exception as e:
                    traceback.print_exc()
                    ag.finished = True
                    ag.note("planner error", repr(e))
        self._running = [obs["env_idx"] for obs in obs_list]

    def _send(self, q, g):
        from XPolicyLab.utils.process_data import unpack_robot_state

        out = np.concatenate((q[0].numpy(), [float(g[0])], q[1].numpy(), [float(g[1])])).astype(np.float64)
        return unpack_robot_state(out[None], "joint", self.info, source_type="obs")

    def get_action(self):
        return self.get_action_batch([self._running[0]])[0]

    def get_action_batch(self, env_idx_list=None):
        ids = env_idx_list or self._running
        agents = [self.agents[i] for i in ids]
        for ag in agents:
            ag.t += 1
            ag.tick()
        deadline = time.time() + self.WAIT
        while time.time() < deadline:
            waiting = [ag for ag in agents if ag.waiting is not None]
            if not waiting:
                break
            ready = [ag for ag in waiting if ag.waiting.done.is_set()]
            if not ready:
                time.sleep(0.004)
                continue
            for ag in ready:
                ag.tick()
        if _s1.ENABLED:  # S1 SuperMimic: tracked targets (RDSK_S1=1); otherwise the scripts' own targets, as upstream
            _s1.apply(agents)
        if self.step_cb is not None:
            self.step_cb(self, ids)
        return [self._send(ag.u_sent if _s1.ENABLED else ag.tq, holding.command(ag)) for ag in agents]  # the script's own commands unless RDSK_HOLD is set

    def logs(self):
        return {i: {"steps": ag.t, "instruction": ag.instruction, "result": ag.result, "log": ag.log} for i, ag in sorted(self.agents.items())}

    def reset(self):
        if self.agents:
            self.finished.append(self.logs())
        for ag in self.agents.values():
            if ag.gen is not None:
                ag.gen.close()
        self.agents, self._running = {}, []
