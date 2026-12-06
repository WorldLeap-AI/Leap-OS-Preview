"""'Remember the first object on the conveyor, then pick the matching object when it appears again.'

1. Both hands go to the observation pose (the head camera sees the whole belt in front of the robot).
2. Remember: the thing already on the belt at the start (the most downstream one if there are several) is tracked while it rides out
   of view; its appearance (colour histogram, pooled SAM 3 features) is kept. Its track also gives the belt's speed and direction.
3. Things coming from upstream are tracked in the belt frame (x - v t) and compared with the memory.
4. When the leading candidate reaches the point where the hand has to set off, it is taken if it is the best match seen so far and
   matches well enough; otherwise it is let go by. Late in the episode with nothing taken, the best remaining match is taken.
5. Its shape comes from its head masks at several steps (a moving thing seen by a fixed camera = several viewpoints in the belt
   frame); a top grasp from the shape; the hand meets it on the belt and moves with it while it comes down, closes and lifts.
6. An empty grasp: open, rise, and try again further down the belt if there is still time.

Everything from the head and wrist images, the joints, the instruction and the calibration; no assets, no layout facts, no belt
speed from the simulator.
"""

from __future__ import annotations

import math
import os

import numpy as np
import torch

from .. import calib, skills as S
from ..cameras import robot_mask
from ..hull import View
from ..ground import script
from ..motion import Grip, JointMove, Line
from . import _match_and_pick_from_conveyor_move as MV
from . import _match_and_pick_from_conveyor_see as SEE


def _f(name, default):
    return float(os.environ.get(name, default))


LOOK_EVERY = int(_f("RDSK_MPC_LOOK", 4))  # head detections every this many steps
T_ABS = _f("RDSK_MPC_TABS", 0.80)  # a match score at least this is 'the same thing' (held-out s110: the thing 0.86-0.98, others <= 0.82)
MARGIN = _f("RDSK_MPC_MARGIN", 0.03)  # and better than every other candidate seen by this much
T_LOW = _f("RDSK_MPC_TLOW", 0.55)  # the best remaining match is taken late only above this
QUIET = int(_f("RDSK_MPC_QUIET", 60))  # nothing new entered the view for this many steps: the last candidates are in view
MEM_UNTIL = int(_f("RDSK_MPC_MEMT", 110))  # the memory is built from the first thing's detections up to this step
T_FIRST = int(_f("RDSK_MPC_TFIRST", 30))  # the first thing is one seen within this many steps of the start
EMPTY_READ = 0.006
MEET_GO = _f("RDSK_MPC_MEETGO", 0.30)
MAX_TRIES = 2
LIFT_MORE = 0.10  # held something after the lift but the episode went on: rise this much more before letting go
BLOCKED = 0.025  # m: the hand this far above its path on the way down = it sits on the thing
REFINE = bool(int(os.environ.get("RDSK_MPC_REFINE", 0)))  # re-aim at the hover pose with a look from above: off (held-out s113: at the hover pose
# the thing fills and overflows the wrist image, the outline is unreliable and re-aimed grasps were worse, 4/10 vs 7/10)


@script(r"remember the first (?:object|item|thing) on the (?P<surface>[a-z ]+?), then pick the matching (?:object|item|thing) when it appears again")
def match_and_pick(ctx, surface):
    prompts = SEE.surface_prompts(surface)
    belt = SEE.Belt()
    ctx.mem["belt"] = belt
    st = {"mem_id": None, "chosen": None, "catch": None, "attempts": 0, "skipped": set(), "scores": {}, "last_new": 0,
          "phase": "watch", "fail_t": None}
    qw = ctx.shell.q_wide
    motion = {a: JointMove(qw[a], 1.0, v=0.13, tol=0.02, cap=60, what="observe") for a in (0, 1)}
    ctx.note("prompts", prompts)
    last_look = -100
    while True:
        t = ctx.t
        # ---------------------------------------------------------------- look
        if t - last_look >= LOOK_EVERY and st["phase"] != "catch" and st["phase"] != "done":
            last_look = t
            rm = robot_mask(ctx.head, ctx.arms, ctx.q)
            try:
                dets = yield from ctx.call(SEE.detect_job, ctx.head, ctx.rgb("cam_head").copy(), rm, prompts, ctx.vision_t)
            except Exception as ex:  # a failed look (e.g. the GPU momentarily full) is skipped; the next one comes LOOK_EVERY steps later
                ctx.note("look failed", repr(ex)[:120])
                dets = None
            if dets is not None:
                belt.update(ctx.vision_t, dets)
            _memory(ctx, belt, st)
            if st["mem_id"] is not None:
                _score(ctx, belt, st)
        # ---------------------------------------------------------------- decide and plan
        if st["phase"] == "watch" and st["mem_id"] is not None and belt.v is not None and t > 20:
            cand = None
            if st.get("retry_id") is not None:  # the last try closed on nothing: the same thing again, further down the belt
                cand = next((tr for tr in belt.tracks if tr.id == st["retry_id"] and not tr.passed), None)
                st["retry_id"] = None
            if cand is None:
                cand = yield from _decide(ctx, belt, st)
            if cand is not None:
                ok = yield from _plan(ctx, belt, st, cand, since=st.get("fail_t"))
                if ok:
                    motion[st["catch"].arm] = _go(ctx, st["catch"])
                    st["phase"], st["checked"], st["track_err"], st["high"], st["refined"], st["lifted_more"] = "catch", False, [], 0, False, False
        # ---------------------------------------------------------------- follow the catch and check the grip
        if st["phase"] == "catch":
            c = st["catch"]
            if REFINE and not st.get("refined") and c.t_hover + 1 <= t <= c.t_hover + c.n_hover:
                # the hand is at the hover pose over the thing: its wrist camera sees it from above; re-aim before going down
                st["refined"] = True
                c2 = yield from _refine(ctx, st, c, prompts)
                if c2 is not None:
                    st["catch"] = c = c2
                    motion[c.arm] = MV.Follow(ctx, c2)
            if not st.get("checked") and c.t_hover + c.n_hover + 4 <= t <= c.t_g:
                pa, _ = ctx.arms.fk(c.arm, ctx.q[c.arm])
                dz = float(pa[2]) - float(c.pose_at(t - MV.LEAD)[2])
                st["high"] = st.get("high", 0) + 1 if dz > BLOCKED else 0
                if st["high"] >= 2:  # the hand stays well above where it should be: the fingers are on the thing (its shape was off)
                    ctx.note("catch: blocked on the way down", round(dz, 3))
                    st["checked"], st["phase"], st["fail_t"], st["why"] = True, "failed", t, "blocked"
            if not st.get("checked") and t >= c.t_close + 1:
                st["checked"] = True
                ctx.note("catch: closed", round(float(ctx.grip[c.arm]), 4), _track_stats(st, c))
                if float(ctx.grip[c.arm]) < EMPTY_READ:
                    st["phase"], st["fail_t"], st["why"] = "failed", t, "empty"
            if st["phase"] == "catch" and t >= c.t_end + 1:
                ctx.note("catch: lifted, still running", round(float(ctx.grip[c.arm]), 4))
                st["phase"], st["fail_t"] = ("held" if float(ctx.grip[c.arm]) >= EMPTY_READ else "failed"), t
            if st["phase"] != "catch":
                motion[c.arm] = None
        if st["phase"] == "held":
            if t - st["fail_t"] > 6 and motion.get(st["catch"].arm) is None:
                # holding something and lifted, but the episode goes on: it may hang low in the fingers (a camera held by its lens
                # swings down; held-out s112: 2 of 3 failures of V2R's first version) - lift it higher once; then it is the wrong thing
                c = st["catch"]
                p, R = ctx.arms.fk(c.arm, ctx.q[c.arm])
                p = p.numpy().astype(np.float64)
                m = None
                if not st.get("lifted_more"):
                    st["lifted_more"] = True
                    for up in (LIFT_MORE, 0.6 * LIFT_MORE):
                        m = Line(ctx.arms, c.arm, ctx.q[c.arm], p, p + np.array([0.0, 0.0, up]), R, 0.0, v=0.012, cap=16, what="lift_more")
                        if m.ok:
                            break
                        m = None
                if m is not None:
                    ctx.note("held but not done: lift higher", round(float(ctx.grip[c.arm]), 3))
                    motion[c.arm] = m
                    st["fail_t"] = t
                else:
                    ctx.note("held but not done: put it back down")
                    motion[c.arm] = _chain_release(ctx, c, p, R)
                    st["phase"], st["fail_t"] = "release", t
        if st["phase"] == "failed":
            c = st["catch"]
            st["attempts"] += 1
            st.setdefault("tried", []).append((c.g.pos[:2].tolist(), c.g.ang))
            c2 = None
            if st["attempts"] < MAX_TRIES and st.get("est") is not None:
                # the thing is still the best match and the hand is right there: a quick second try further down the belt
                try:
                    c2 = yield from ctx.call(MV.plan_job, ctx.arms, st["est"], belt.v.copy(), st["est"].info["t_ref"], ctx.t, ctx.q.clone(), (c.arm,), None, None,
                                             True, tuple(st["tried"]), pool="cpu")
                except Exception as ex:
                    ctx.note("catch again: plan failed", repr(ex)[:120])
            if c2 is not None and c2.ok:
                ctx.note("catch: again", st.get("why"), c2.info)
                st["catch"] = c2
                motion[c.arm] = _go(ctx, c2, lift_first=0.05)
                st["phase"], st["checked"], st["track_err"], st["high"], st["refined"], st["lifted_more"] = "catch", False, [], 0, True, False
            else:
                p, R = ctx.arms.fk(c.arm, ctx.q[c.arm])
                p = p.numpy().astype(np.float64)
                motion[c.arm] = _Seq([Grip(None, 1.0, min_t=2, cap=6, ramp=0.25, what="open"),
                                      Line(ctx.arms, c.arm, ctx.q[c.arm], p, p + np.array([0.0, 0.0, 0.08]), R, 1.0, v=0.012, cap=10, what="up")])
                st["phase"] = "retreat"
                st["fail_t"] = t
        if st["phase"] in ("retreat", "release") and motion.get(st["catch"].arm) is None:
            if st["phase"] == "release":
                st["attempts"] += 1
                st["skipped"].add(st["chosen"])  # lifted something and the episode went on: not the thing
            else:
                st["retry_id"] = st["chosen"]  # no quick second try was possible: still the best match, look again
            st["phase"] = "watch" if st["attempts"] < MAX_TRIES + 1 else "done"
            st["catch"] = None
            ctx.note("try again" if st["phase"] == "watch" else "out of tries", "attempts", st["attempts"])
        # ---------------------------------------------------------------- step the arms
        for a in (0, 1):
            m = motion.get(a)
            if m is None:
                continue
            target, cmd, done = m.step(ctx.q[a], float(ctx.grip[a]))
            ctx.tq[a] = torch.as_tensor(target, dtype=torch.float32).clone()
            ctx.tg[a] = float(cmd)
            if done:
                motion[a] = None
        if st["phase"] == "catch" and ctx.t % 2 == 0:
            c = st["catch"]
            pa, _ = ctx.arms.fk(c.arm, ctx.q[c.arm])
            want = c.pose_at(ctx.t)
            st.setdefault("track_err", []).append((ctx.t, np.round(pa.numpy() - want, 4).tolist()))
        yield


def _track_stats(st, c):
    """How far the hand was from where the catch wanted it, while it came down and closed (mm: median and max, along x, y, z)."""
    E = np.array([e for tt, e in st.get("track_err", []) if c.t_hover <= tt <= c.t_close])
    if len(E) == 0:
        return {}
    return {"med_mm": np.round(1000 * np.median(E, 0), 1).tolist(), "max_mm": np.round(1000 * np.abs(E).max(0), 1).tolist()}


class _Seq:
    """Motions one after the other (each built when it starts, from the joints then)."""

    def __init__(self, ms, what="seq"):
        self.ms, self.what, self.k = list(ms), what, 0

    def step(self, q, grip):
        target, cmd, done = self.ms[self.k].step(q, grip)
        if done and self.k + 1 < len(self.ms):
            self.k += 1
            done = False
        return target, cmd, done


def _chain_release(ctx, c, p, R):
    """Lower what the hand holds back onto the belt (just above it) and let go, then rise."""
    down = np.array([p[0], p[1], max(p[2] - (c.lift - 0.02), c.tcp_ref[2] + 0.02)])
    return _Seq([Line(ctx.arms, c.arm, ctx.q[c.arm], p, down, R, 0.0, v=0.012, cap=20, what="put_down"),
                 Grip(None, 1.0, min_t=2, cap=6, ramp=0.25, what="let_go"),
                 Line(ctx.arms, c.arm, ctx.q[c.arm], down, down + np.array([0.0, 0.0, 0.10]), R, 1.0, v=0.012, cap=12, what="up")])


def _go(ctx, c, lift_first=0.0):
    """Joint move to the catch's start pose (after opening and rising lift_first m when the hand is down at a failed try), then the
    time-indexed path."""
    ms = []
    if lift_first > 0:
        p, R = ctx.arms.fk(c.arm, ctx.q[c.arm])
        p = p.numpy().astype(np.float64)
        ms.append(Line(ctx.arms, c.arm, ctx.q[c.arm], p, p + np.array([0.0, 0.0, lift_first]), R, c.open_cmd, v=0.015, cap=6, what="up_open"))
    ms += [JointMove(c.q_start, c.open_cmd, v=MV.V_MOVE, tol=0.02, cap=max(10, c.t_start - ctx.t - 1), what="to_start"),
           _HoldUntil(ctx, c.q_start, c.open_cmd, c.t_start - MV.LEAD),
           MV.Follow(ctx, c)]
    return _Seq(ms)


class _HoldUntil:
    def __init__(self, ctx, q, cmd, t_until, what="wait_belt"):
        self.ctx, self.q, self.cmd, self.t_until, self.what = ctx, q, cmd, t_until, what

    def step(self, q, grip):
        return self.q, self.cmd, self.ctx.t >= self.t_until


# ---------------------------------------------------------------------- memory, scores, decision


def _memory(ctx, belt, st):
    """Which track is the first thing (SEE.memory_track); fixed once the memory has been read (MEM_UNTIL)."""
    if st["mem_id"] is not None and ctx.t > MEM_UNTIL:
        return
    tr = SEE.memory_track(belt, T_FIRST)
    if tr is not None and tr.id != st["mem_id"]:
        ctx.note("memory track", tr.id, np.round(tr.dets[0].base, 3).tolist(), "first seen", tr.dets[0].t)
        st["mem_id"] = tr.id


def _mem_app(belt, st):
    tr = next(tr for tr in belt.tracks if tr.id == st["mem_id"])
    ds = [d for d in tr.dets if d.t <= MEM_UNTIL]
    keep = tr.dets
    tr.dets = ds or tr.dets
    try:
        return tr.appearance(n=40)
    finally:
        tr.dets = keep


def _candidates(belt, st):
    mem = next((tr for tr in belt.tracks if tr.id == st["mem_id"]), None)
    return SEE.candidate_tracks(belt, mem)


def _score(ctx, belt, st):
    mem = _mem_app(belt, st)
    seen = st.setdefault("seen", set())
    for tr in _candidates(belt, st):
        if tr.id not in seen:  # a new thing riding the belt came into view
            seen.add(tr.id)
            st["last_new"] = ctx.t
        s, parts = SEE.match_score(mem, tr.appearance())
        st["scores"][tr.id] = (s, parts, len(tr.good()))


def _decide(ctx, belt, st):
    """The candidate to go for now, or None. The leading candidate (the one furthest down the belt that is still in play) is judged
    when it reaches the point where the hand would have to set off for a meeting at MEET_GO:
    - taken if it matches the memory well (>= T_ABS) and better than every other candidate seen (by MARGIN);
    - if it is the best so far but not clearly the same thing, judged again at every step while the hand can still reach it
      (more views, more candidates behind it); when nothing new has come into view for QUIET steps the best remaining one is taken;
    - let go by when another candidate looks more like the memory, or once it is out of reach."""
    v = belt.v
    speed = float(np.linalg.norm(v))
    d = belt.direction()
    t = ctx.t
    if speed < 1e-4 or d is None:
        return None
    lead_steps = MV.N_PRE + MV.N_HOVER + MV.N_DESC + MV.SLACK + 40
    x_go = MEET_GO - lead_steps * speed * d[0]
    x_late = max(MV.MEET[1]) - (MV.N_PRE + MV.N_HOVER + MV.N_DESC + MV.SLACK + 25) * speed * d[0]
    cands = [tr for tr in _candidates(belt, st) if tr.id in st["scores"]]
    if not cands:
        return None
    for tr in cands:
        tr.info["x_now"] = float(tr.pos_at(t, v)[0])
    live = [tr for tr in cands if tr.id not in st["skipped"]]
    if not live:
        return None
    lead = max(live, key=lambda tr: tr.info["x_now"])
    if lead.info["x_now"] < x_go:
        return None
    s, parts, _ = st["scores"][lead.id]
    others = [st["scores"][tr.id][0] for tr in cands if tr.id != lead.id]
    best_other = max(others) if others else -1.0
    quiet = t - st["last_new"] >= QUIET
    if s >= T_ABS and s >= best_other + MARGIN:
        ctx.note("decide: take", lead.id, round(s, 3), "best other", round(best_other, 3), parts)
        return lead
    if s >= best_other + MARGIN and s >= T_LOW and quiet:
        ctx.note("decide: take (best match, nothing new in view)", lead.id, round(s, 3), "best other", round(best_other, 3), parts)
        return lead
    if s < best_other + MARGIN or lead.info["x_now"] > x_late:
        st["skipped"].add(lead.id)
        ctx.note("decide: let go by", lead.id, round(s, 3), "best other", round(best_other, 3), parts, "x", round(lead.info["x_now"], 3))
    return None
    yield


def _plan(ctx, belt, st, tr, since=None):
    """Shape of the chosen track (belt-frame hull of its head masks) and a catch for it. since: only detections from this step on
    (after a failed try the thing may have been pushed on the belt)."""
    v = belt.v.copy()
    pool = [d for d in tr.dets if since is None or d.t >= since]
    if len([d for d in pool if not d.border]) < 2:
        pool = tr.dets
    dets = SEE.pick_views(pool, n=6)
    if len(dets) < 2:
        dets = pool[-2:]
    t_ref = ctx.t
    try:
        est = yield from ctx.call(SEE.belt_estimate_job, ctx.head, dets, v, t_ref, None, pool="cpu")
    except Exception as ex:
        ctx.note("plan: shape failed", repr(ex)[:120])
        est = None
    if est is None or not est.ok:
        ctx.note("plan: no shape", tr.id)
        st["skipped"].add(tr.id)
        return False
    ctx.note("shape", tr.id, {"centre": np.round(est.centre, 4).tolist(), "size": np.round(est.size, 4).tolist(), "yaw": round(math.degrees(est.yaw), 1),
                              "height": round(est.height, 4), "seen": est.height_seen, "views": [d.t for d in dets]})
    if ctx.shell.hook:  # development record: the true pose of the nearest thing now, beside the estimate (never read back)
        ctx.shell.hook("pose", ctx, {"c": np.asarray(est.centre)})
    try:
        c = yield from ctx.call(MV.plan_job, ctx.arms, est, v, t_ref, ctx.t, ctx.q.clone(), (1, 0), None, None, pool="cpu")
    except Exception as ex:
        ctx.note("plan: catch failed", repr(ex)[:120])
        c = None
    if c is None or not c.ok:
        ctx.note("plan: no catch", tr.id, None if c is None else c.info)
        st["skipped"].add(tr.id)
        return False
    ctx.note("catch", tr.id, c.info)
    st["chosen"], st["catch"], st["est"], st["est_dets"] = tr.id, c, est, dets
    return True


def _refine(ctx, st, c, prompts):
    """A look from above with the catching hand's wrist camera at the hover pose: the thing's mask there (found by projecting the
    current estimate, skills._wrist_job), moved into the belt frame and added to the head views as a view that cannot be outvoted;
    the catch is re-aimed at the new estimate (same arm, meeting time and lean). The head cameras all look from the robot's side, so
    the far side of a thing and the top of a tall one are loose (V1R held-out / official: fingers landing on the thing or closing in
    front of it were the largest share of the failures). -> the new Catch or None (keep going with the old one)."""
    est = st.get("est")
    if est is None or c.g.side or c.g.kind == "lowlean":  # (a low pinch from the side: no look from above at its hover pose)
        return None
    a = c.arm
    t_img = ctx.vision_t
    t_ref = est.info["t_ref"]
    v = np.asarray(c.v, dtype=np.float64)
    region = est.points + np.array([v[0], v[1], 0.0]) * (t_img - t_ref)
    cam = ctx.wrist_cam(a)
    rgb = ctx.rgb(calib.WRIST_NAMES[a]).copy()
    try:
        view, info = yield from ctx.call(S._wrist_job, cam, rgb, list(prompts), region, S.wrist_self_mask(ctx, a), "top")
    except Exception as ex:
        ctx.note("refine: look failed", repr(ex)[:120])
        return None
    if view is None:
        ctx.note("refine: not found in the wrist image", info)
        return None
    vb = View(SEE.moved_cam(cam, -v * (t_img - t_ref)), view.mask, view.unknown, dilate=2, name="wrist_top", unknown_near=0.07,
              truncated=view.truncated, top_cut=view.top_cut)
    try:
        est2 = yield from ctx.call(SEE.belt_estimate_job, ctx.head, st["est_dets"], v, t_ref, None, extra_views=[vb], pool="cpu")
    except Exception as ex:
        ctx.note("refine: shape failed", repr(ex)[:120])
        return None
    if est2 is None or not est2.ok:
        ctx.note("refine: no shape")
        return None
    moved = float(np.hypot(est2.centre[0] - est.centre[0], est2.centre[1] - est.centre[1]))
    shape = {"centre": np.round(est2.centre, 4).tolist(), "size": np.round(est2.size, 4).tolist(), "height": round(est2.height, 4),
             "moved_mm": round(1000 * moved, 1), "sam": info.get("sam"), "area": info.get("area"), "border": info.get("border")}
    if moved > 0.05 or est2.height > est.height + 0.08:
        ctx.note("refine: new shape too far from the first one, ignored", shape)
        return None
    try:
        c2 = yield from ctx.call(MV.refine_catch, ctx.arms, c, est2, ctx.t, ctx.q[a].clone(), pool="cpu")
    except Exception as ex:
        ctx.note("refine: plan failed", repr(ex)[:120])
        return None
    ctx.note("refine", shape, None if c2 is None else c2.info.get("refined"))
    if c2 is not None:
        st["est"] = est2
    return c2
