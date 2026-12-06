"""Collect a multi-view perception dataset on held-out layouts (development only): at reset the arms move through a fixed list of
viewpoints; at each settled viewpoint the head and both wrist images are saved with the joints, the FK camera poses, ground-truth depth,
ground-truth camera extrinsics and every object's true pose and box. One npz per (task, seed, layout) in outputs/views/<task>/.

  bash tools/run_inproc.sh <task> <gpu> tools/collect_views.py --task_name <task> --seed 100 --first 0 --num_envs 10 [--batches 2]
"""

import argparse
import json
import math
import os
import sys
import time

from isaaclab.app import AppLauncher

sys.path.insert(0, os.getcwd())
SK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, SK)

parser = argparse.ArgumentParser()
parser.add_argument("--task_name", required=True)
parser.add_argument("--num_envs", type=int, default=10)
parser.add_argument("--seed", type=int, default=100)
parser.add_argument("--first", type=int, default=0)
parser.add_argument("--batches", type=int, default=1)
parser.add_argument("--out", default=os.path.join(SK, "outputs", "views"))
parser.add_argument("--no_depth", action="store_true")
parser.add_argument("--policy_name", default=None, help="an XPolicyLab policy in the overlay (RoboDojo imports XPolicyLab.policy.<name>.deploy)")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if args.policy_name is None:  # our own forwarder (adapter/Leap_OS_Preview, copied into the overlay): the plain episode loop
    args.policy_name = "Leap_OS_Preview"

from env.camera_manager.capture.render_sync import add_zero_delay_kit_args  # noqa: E402

add_zero_delay_kit_args(args)
app = AppLauncher(args).app

import numpy as np  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(4)

from XPolicyLab.utils.process_data import get_robot_action_dim_info, pack_robot_state, unpack_robot_state  # noqa: E402

from rdskills import calib  # noqa: E402
from rdskills.cameras import WristRig, look_rotation  # noqa: E402
from rdskills.dev import truth as T  # noqa: E402
from rdskills.dev.sim_env import InProcess, make_env  # noqa: E402
from rdskills.kin import Arms, pack_q  # noqa: E402
from rdskills.motion import JointMove, safe_joint_move  # noqa: E402,F401

SETTLE = 3
TZ = calib.TABLE_Z


def mirror(p, arm):
    return np.array([-p[0] if arm == 0 else p[0], p[1], p[2]])


class AllViewsDone(Exception):
    """Raised from the policy call once every view is recorded: ends the episode early (some tasks run 800 steps)."""


class Collector:
    """Moves both arms through the viewpoints and records at each; one action per call, like the task policies."""

    def __init__(self, env, out_dir, seeds_ref):
        self.env, self.out_dir, self.seeds = env, out_dir, seeds_ref
        self.info = get_robot_action_dim_info("arx_x5")
        self.arms = Arms()
        self.rig = WristRig(self.arms)
        self.views = self.plan_views()
        print(f"[collect] viewpoints: {[v[0] for v in self.views]}", flush=True)
        self.reset()

    def plan_views(self):
        """[(name, q (2, 6) or None per arm)] solved once (the robot is the same in every env)."""
        A, rig = self.arms, self.rig
        q0 = torch.zeros(6)
        views = [("clear", [A.q_clear.clone(), A.q_clear.clone()])]
        # wide oblique overview (general_pickup's look pose): TCP (+-0.30, -0.30, 1.12) with the home rotation
        qs = []
        for a in (0, 1):
            _, R = A.fk(a, q0)
            q, ok = A.solve(a, mirror((0.30, -0.30, 1.12), a), R, q0, seeds=48, iters=80)
            qs.append(q if ok else None)
        views.append(("wide", qs))
        self.q_wide = qs
        self.late_views = []
        specs = {
            "top": [((0.20, -0.12, 1.08), (0.20, -0.12 + 1e-4, TZ))],
            "low": [((0.50, -0.40, 0.90), (0.15, -0.10, TZ + 0.02))],
        }
        for name, sp in specs.items():
            qs = []
            for a in (0, 1):
                pos, tgt = sp[0]
                got = rig.solve_view(a, mirror(pos, a), mirror(tgt, a), q0)
                qs.append(None if got is None else got[0])
            self.late_views.append((name, qs))
        return views

    def reset(self):
        self.state, self.latest, self.first = {}, {}, {}
        self.steps = {}
        self.vi, self.settled, self.moves, self.goals = 0, 0, {}, {}
        self.records = {}
        self.obj_views = {}
        self.obstacles = {}
        self.phase = "start"

    # ---------------------------------------------------------------- RoboDojo policy interface
    def update_obs_batch(self, obs_list):
        for obs in obs_list:
            i = obs["env_idx"]
            self.state[i] = pack_robot_state(obs, "joint", self.info, source_type="obs").astype(np.float64)
            self.latest[i] = obs
            if i not in self.first:
                self.first[i] = obs
        self.running = [o["env_idx"] for o in obs_list]

    def update_obs(self, obs):
        self.update_obs_batch([obs])

    def _send(self, q, g):
        out = np.concatenate((q[0].numpy(), [float(g[0])], q[1].numpy(), [float(g[1])])).astype(np.float64)
        return unpack_robot_state(out[None], "joint", self.info, source_type="obs")

    def get_action(self):
        return self.get_action_batch([self.running[0]])[0]

    def record(self, i, name):
        obs = self.latest[i]
        q, g = pack_q(self.state[i])
        rec = self.records.setdefault(i, {"views": []})
        v = {"name": name, "q": q.numpy().copy(), "grip": g.numpy().copy(), "step": self.steps.get(i, 0)}
        for cam in calib.CAM_NAMES:
            d = obs["vision"].get(cam, {})
            v[f"rgb/{cam}"] = np.asarray(d["color"])
            if "depth" in d:
                v[f"depth/{cam}"] = np.asarray(d["depth"], dtype=np.float32)
            if "extrinsic_matrix" in d:
                v[f"E_true/{cam}"] = np.asarray(d["extrinsic_matrix"], dtype=np.float64)
        for a in (0, 1):
            v[f"E_fk/{calib.WRIST_NAMES[a]}"] = self.rig.E(a, q[a])
        if "truth" in rec:  # object poses now (an arm may have touched something on the way)
            v["truth_pose"] = T.poses(self.env, i, [o["inst"] for o in rec["truth"]])
        rec["views"].append(v)

    def get_action_batch(self, env_idx_list=None):
        ids = env_idx_list or self.running
        for i in ids:
            self.steps[i] = self.steps.get(i, 0) + 1
        if self.phase == "start":
            for i in ids:
                self.records.setdefault(i, {"views": []})["truth"] = T.objects(self.env, i)
                self.record(i, "home")
                self.records[i]["env_origin"] = T.env_origin(self.env, i).tolist()
                self.records[i]["instruction"] = str(self.latest[i].get("instruction"))
            self.phase = "move"
            self.vi = 0
            self.obj_views = self.plan_object_views(ids)
        out, all_done = [], True
        if self.vi >= len(self.views):
            raise AllViewsDone()
        name, targets = self.views[self.vi]
        for i in ids:
            q, g = pack_q(self.state[i])
            tg = self.obj_views.get(i, {}).get(name, targets) if name.startswith("obj") else targets
            if i not in self.moves:
                self.moves[i] = [None if tg[a] is None else safe_joint_move(self.arms, a, q[a], tg[a], 1.0, via=self.q_wide[a], v=0.13, tol=0.015, cap=40,
                                                                         what=name, obstacles=self.obstacles.get(i)) for a in (0, 1)]
                self.goals[i] = [None if tg[a] is None else np.asarray(tg[a], dtype=np.float32) for a in (0, 1)]
            tq = q.clone()
            for a, m in enumerate(self.moves[i]):
                if m is None:
                    continue
                tgt, _, d = m.step(q[a], float(g[a]))
                tq[a] = tgt
                all_done &= d
            out.append(self._send(tq, torch.ones(2)))
        self.settled = self.settled + 1 if all_done else 0
        if self.settled >= SETTLE:
            for i in ids:
                self.record(i, name)
                v = self.records[i]["views"][-1]  # how far each arm ended from its goal (rad; NaN = no goal for that arm)
                v["goal_err"] = np.array([np.nan if self.goals[i][a] is None else float(np.abs(self.goals[i][a] - v["q"][a]).max()) for a in (0, 1)])
            print(f"[collect] view {name} recorded at step {max(self.steps.values())}", flush=True)
            self.vi += 1
            self.settled, self.moves, self.goals = 0, {}, {}
        return out

    def plan_object_views(self, ids):
        """Per env: three looks at the object nearest each arm's side (chosen from truth; dev only, the look planner is generic):
        obj = low oblique from the robot's side, objtop = top-down, obj2 = higher and from another azimuth (a baseline for triangulation).
        The planner keeps the arm clear of every object's box (truth here; the policy uses the head camera's coarse shapes)."""
        out = {}
        names = ("obj", "objtop", "obj2")
        t0 = time.time()
        for i in ids:
            every = [o for o in self.records[i]["truth"] if "pos" in o and o.get("label") != "camera_stand"]
            objs = [o for o in every if o.get("type") in ("Rigid", "Dynamic", "Articulation")
                    and abs(o["pos"][0]) < 0.62 and -0.42 < o["pos"][1] < 0.32 and o["pos"][2] < TZ + 0.2]
            if not objs:
                continue
            obst = [T.box_samples(o) for o in every]
            obst = np.concatenate(obst) if obst else np.zeros((0, 3))
            obst = obst[obst[:, 2] > TZ + 0.004]
            per = {n: [None, None] for n in names}
            insts, plans = [None, None], {n: [None, None] for n in names}
            for a in (0, 1):
                side = [o for o in objs if (o["pos"][0] > 0) == (a == 1)] or objs
                o = min(side, key=lambda o: abs(abs(o["pos"][0]) - 0.2) + abs(o["pos"][1] + 0.1))
                insts[a] = o["inst"]
                tgt = np.array([o["pos"][0], o["pos"][1], TZ + 0.03])
                qw = self.q_wide[a] if self.q_wide[a] is not None else torch.zeros(6)
                p1 = self.rig.plan_look(a, tgt, qw, obstacles=obst)
                qn = p1["q"] if p1 is not None else qw
                p3 = self.rig.plan_top_look(a, tgt, qn, obstacles=obst)
                p2 = self.rig.plan_look(a, tgt, qn, dists=(0.24, 0.3, 0.2), elevs_deg=(50.0, 60.0, 40.0), obstacles=obst,
                                        azims_deg=(60.0, 45.0, 90.0, -45.0, -60.0) if p1 is None or abs(p1["azim"]) < 20 else (0.0, -30.0, -60.0))
                for n, pl in zip(names, (p1, p3, p2)):
                    if pl is not None:
                        per[n][a] = pl["q"]
                        plans[n][a] = {k: pl[k] for k in ("dist", "elev", "azim")}
            out[i] = dict(per)
            self.obstacles[i] = obst
            self.records[i]["obj_look"] = {"inst": insts, "plan": plans}
        self.views = [v for v in self.views if not v[0].startswith("obj") and v[0] not in [l[0] for l in self.late_views]]
        self.views += [(n, [None, None]) for n in names] + self.late_views
        print(f"[collect] object looks planned in {time.time() - t0:.1f}s: { {i: self.records[i].get('obj_look') for i in ids} }", flush=True)
        return out

    def save(self, seeds):
        os.makedirs(self.out_dir, exist_ok=True)
        n = 0
        for i, rec in self.records.items():
            arrays = {}
            for v in rec["views"]:
                nm = v["name"]
                for k, val in v.items():
                    if k == "name":
                        continue
                    arrays[f"{nm}/{k}"] = val
            meta = {"task": args.task_name, "seed": args.seed, "layout": seeds[i], "instruction": rec.get("instruction"), "truth": rec.get("truth"),
                    "env_origin": rec.get("env_origin"), "obj_look": rec.get("obj_look"), "views": [v["name"] for v in rec["views"]],
                    "table_z": TZ, "unstable": i in list(getattr(self.env, "unstable_envs", []))}
            path = os.path.join(self.out_dir, f"{args.task_name}_s{args.seed}_{seeds[i]:03d}.npz")
            np.savez_compressed(path, meta=json.dumps(meta, default=str), **arrays)
            n += 1
        print(f"[collect] saved {n} files to {self.out_dir}", flush=True)


def main():
    out_dir = os.path.join(args.out, args.task_name)
    env, n = make_env(app, args.task_name, args.num_envs, args.seed, name=args.policy_name, depth=not args.no_depth, extrinsics=True)
    seeds = [args.first + i for i in range(n)]
    col = Collector(env, out_dir, seeds)
    env.model_client = InProcess(col)
    for b in range(args.batches):
        seeds[:] = [args.first + b * n + i for i in range(n)]
        col.reset()
        t0 = time.time()
        try:
            env.reset(seed=seeds)
        except Exception:
            import traceback

            traceback.print_exc()
            continue
        print(f"[collect] batch {b} layouts {seeds[0]}-{seeds[-1]} reset {time.time() - t0:.0f}s running {env.get_running_env_idx_list()}", flush=True)
        t0 = time.time()
        try:
            env.run_eval()
        except AllViewsDone:
            print("[collect] all views recorded", flush=True)
        except Exception:
            import traceback

            traceback.print_exc()
        print(f"[collect] episode {time.time() - t0:.0f}s", flush=True)
        col.save(list(seeds))
        if b + 1 < args.batches:
            try:
                env.close()
            except Exception:
                pass
            env, n = make_env(app, args.task_name, args.num_envs, args.seed, name=args.policy_name, depth=not args.no_depth, extrinsics=True)
            col.env = env
            env.model_client = InProcess(col)
    sys.stdout.flush()
    os._exit(0)  # Isaac hangs in shutdown otherwise and keeps the GPU memory


try:
    main()
except BaseException:
    import traceback

    traceback.print_exc()
    sys.stdout.flush()
    os._exit(1)
