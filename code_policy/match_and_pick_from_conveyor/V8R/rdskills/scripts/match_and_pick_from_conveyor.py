"""'Remember the first object on the conveyor, then pick the matching object when it appears again.'

1. Both hands go to the observation pose (the head camera sees the whole belt in front of the robot).
2. Remember: the thing already on the belt at the start (the most downstream one if there are several) is tracked while it rides out
   of view; its appearance (colour histogram, pooled SAM 3 features) is kept. Its track also gives the belt's speed and direction.
3. Things coming from upstream are tracked in the belt frame (x - v t) and compared with the memory.
4. When the leading candidate reaches the point where the hand has to set off, it is taken if it is the best match seen so far and
   matches well enough; otherwise it is let go by. When nothing new has come into view for a while, the best remaining match is
   taken.
5. Its shape comes from its head masks at several steps (a moving thing seen by a fixed camera = several viewpoints in the belt
   frame); a top grasp from the shape; the hand meets it on the belt and moves with it while it comes down, closes and lifts.
6. An empty grasp: open, rise, and try again further down the belt.
7. The end (skills.work_until_done): with something lifted in the hand, the script's own check looks at it with the head camera:
   does it look like the remembered thing (the same colour histogram and pooled-feature score that chose it), and has its lowest
   point risen with the hand (a thing held off its middle hangs low)? If both, it is done: the thing stays up in the hand (the task is
   to pick it), the other hand goes back to where it started, and the script keeps checking. If it does not look like the remembered
   thing, it is put back down on the belt and the script watches for the next candidate; if it hangs low, the hand rises once more,
   and if it still hangs low it is put back and caught again further down the belt.

Everything from the head and wrist images, the joints, the instruction and the calibration; no assets, no layout facts, no belt
speed from the simulator.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from .. import calib, skills as S
from ..cameras import robot_mask
from ..hull import View
from ..ground import script
from ..motion import Grip, JointMove, Line
from . import _match_and_pick_from_conveyor_move as MV
from . import _match_and_pick_from_conveyor_see as SEE


LOOK_EVERY = int(4)  # head detections every this many steps
T_ABS = 0.80  # a match score at least this is 'the same thing' (held-out s110: the thing 0.86-0.98, others <= 0.82)
MARGIN = 0.03  # and better than every other candidate seen by this much
T_LOW = 0.55  # the best remaining match is taken late only above this
QUIET = int(60)  # nothing new entered the view for this many steps: the last candidates are in view
MEM_UNTIL = int(110)  # the memory is built from the first thing's detections up to this step
T_FIRST = int(30)  # the first thing is one seen within this many steps of the start
EMPTY_READ = 0.006
MEET_GO = 0.30
MAX_TRIES = 2
LIFT_MORE = 0.10  # [src:hand-set] a lifted thing that hangs low in the fingers: the hand rises this much more (once)
HELD_SETTLE = 6  # [src:hand-set] control steps the hand stays still after the lift before the check looks (a swinging thing settles)
T_HELD = T_LOW  # [src:hand-set] the thing in the hand is the remembered one when it matches the memory at least this well (the bar for
#   taking a late candidate, T_LOW)
RISE_SHARE = 0.5  # [src:hand-set] it has come up with the hand when its lowest point rose at least this share of the hand's lift
NEAR_PX = 40  # [src:hand-set] the head-image detection of the held thing lies within this many pixels of the point under the fingers
BLOCKED = 0.025  # m: the hand this far above its path on the way down = it sits on the thing
REFINE_MOVE = 0.08  # [src:rl] how far a re-aimed grasp may move (V3R 0.05; p_match c4 dev runs seed 303 used 0.08: re-aims of 10-41 mm)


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
    L = {"last_look": -100}

    def step_arms():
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

    def watch(ctx):
        """The belt loop: look, decide, catch (a quick second try after an empty grasp), until something is lifted in the hand and the
        hand has stopped (-> True; the check judges it), or the tries are used up (-> False)."""
        while True:
            t = ctx.t
            # ---------------------------------------------------------------- look
            if t - L["last_look"] >= LOOK_EVERY and st["phase"] != "catch" and st["phase"] != "done":
                L["last_look"] = t
                # Keep a few oblique views before either hand descends near the target.
                frames = st.setdefault("wrist_frames", [])
                if st["phase"] == "watch" and (not frames or ctx.vision_t - frames[-1][0] >= 12):  # [src:hand-set] separate viewing positions
                    for arm in (0, 1):
                        frames.append((ctx.vision_t, arm, ctx.wrist_cam(arm), ctx.rgb(calib.WRIST_NAMES[arm]).copy(),
                                       S.wrist_self_mask(ctx, arm)))
                    del frames[:-16]  # [src:hand-set] eight recent timestamps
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
                if c.info.get("shape_kind") == "wide" and not st.get("refined") and c.t_hover + 1 <= t <= c.t_hover + c.n_hover:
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
                    ctx.note("catch: lifted", round(float(ctx.grip[c.arm]), 4))
                    st["phase"], st["fail_t"] = ("held" if float(ctx.grip[c.arm]) >= EMPTY_READ else "failed"), t
                if st["phase"] != "catch":
                    motion[c.arm] = None
            if st["phase"] == "held" and motion.get(st["catch"].arm) is None:
                return True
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
            if st["phase"] in ("retreat", "release", "release_again") and motion.get(st["catch"].arm) is None:
                if st["phase"] == "release":
                    st["attempts"] += 1
                    st["skipped"].add(st["chosen"])  # the check saw that it does not look like the remembered thing
                else:
                    st["retry_id"] = st["chosen"]  # still the best match: catch it again further down the belt
                st["phase"] = "watch" if st["attempts"] < MAX_TRIES + 1 else "done"
                st["catch"] = None
                ctx.note("try again" if st["phase"] == "watch" else "out of tries", "attempts", st["attempts"])
            if st["phase"] == "done":
                return False
            step_arms()
            yield

    def run_motion(ctx, arm, m):
        """Step one arm's motion to its end (the other arm keeps its target)."""
        motion[arm] = m
        while motion.get(arm) is not None:
            step_arms()
            yield

    def check(ctx):
        """Done when the hand holds something that looks like the remembered thing and has come up with the hand."""
        if st["phase"] != "held" or st.get("catch") is None:
            return False, {"stage": "watch"}
        c = st["catch"]
        if float(ctx.grip[c.arm]) < EMPTY_READ:
            return False, {"stage": "dropped"}
        yield from ctx.steps(HELD_SETTLE)
        look = yield from _held_look(ctx, belt, st, prompts)
        ctx.note("held check", look)
        if look is None:
            return False, {"stage": "low", "seen": False}
        if look["score"] < T_HELD:
            return False, {"stage": "wrong", **look}
        tip, _ = ctx.arms.fk(c.arm, ctx.q[c.arm])
        estimate = st["est"]
        span = max(max(estimate.size), estimate.height)
        clearance = float(tip[2]) - estimate.table_z - span
        if clearance < MV.CLEAR:
            ctx.note("held: lower end may still touch", round(clearance, 3))
            return False, {"stage": "low", "clearance": clearance, **look}
        if look["rise"] < RISE_SHARE * c.lift:
            return False, {"stage": "low", **look}
        return True, look

    def repair(ctx, what):
        stage = what["stage"]
        c = st.get("catch")
        if stage == "watch":
            if st["phase"] == "done":  # the tries of the last round are used up: keep watching for the thing with a new count
                st["attempts"], st["phase"] = 0, "watch"
                ctx.note("watch again")
            return (yield from watch(ctx))
        if stage == "dropped":
            st["phase"], st["fail_t"], st["why"] = "failed", ctx.t, "dropped"
            return (yield from watch(ctx))
        if stage == "unseen":
            return False
        p, R = ctx.arms.fk(c.arm, ctx.q[c.arm])
        p = p.numpy().astype(np.float64)
        if stage == "low" and not st.get("lifted_more"):
            st["lifted_more"] = True
            # Moving partly towards the shoulder gives the arm more vertical reach near the edge.
            base = np.asarray(calib.ARM_BASE_POS[c.arm][:2])
            inward = base - p[:2]
            inward /= max(1e-8, np.linalg.norm(inward))
            shortfall = max(0.0, MV.CLEAR - what.get("clearance", MV.CLEAR))
            up = max(LIFT_MORE, min(1.5 * LIFT_MORE, shortfall + MV.CLEAR))  # [src:hand-set] limit individual clearance corrections
            for rise, pull in ((up, 0.5 * up), (up, 0.0), (0.6 * up, 0.5 * up)):
                dest = p + np.r_[pull * inward, rise]
                m = Line(ctx.arms, c.arm, ctx.q[c.arm], p, dest, R, 0.0, v=0.010, cap=20, what="lift_clear")  # [src:hand-set] loaded carry speed
                if m.ok:
                    ctx.note("held: raise clear", round(rise, 3), round(pull, 3))
                    yield from run_motion(ctx, c.arm, m)
                    return True
        # not the remembered thing (put it back and leave it), or still low after lifting more (put it back and catch it again)
        ctx.note("held: put it back down", stage)
        motion[c.arm] = _chain_release(ctx, c, p, R)
        st["phase"], st["fail_t"] = ("release" if stage == "wrong" else "release_again"), ctx.t
        return (yield from watch(ctx))

    def home(ctx):
        """The reset of a picking task: the thing stays up in the hand; the other hand goes back to where it started."""
        c = st.get("catch")
        others = (0, 1) if c is None else (1 - c.arm,)
        yield from S.go_home(ctx, arms=others)

    yield from S.work_until_done(ctx, check, repair, home=home)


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
    - taken if it matches the memory well (>= T_ABS) and better than every other candidate still in play (by MARGIN);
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
    # p_match c2: compared only with candidates still in play (not yet let go). A candidate already let go is never taken again, so
    # comparing with it only let two near-equal matches both go by (V3Rc1 held-out: all 5 lost bottles, scores 0.75-0.79 within MARGIN)
    others = [st["scores"][tr.id][0] for tr in live if tr.id != lead.id]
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
    pool = SEE.whole_views(pool)  # p_match c1 (conveyor_rl V3Rc1): looks that found only a part of the thing (a figure's base) are left out
    dets = SEE.pick_views(pool, n=6)
    if len(dets) < 2:
        dets = pool[-2:]
    t_ref = ctx.t
    stamps = {d.t for d in dets}
    neighbours = {}
    for track in belt.tracks:
        if track.id != tr.id:
            for view in track.dets:
                if view.t in stamps:
                    neighbours.setdefault(view.t, []).append(view.full())
    try:
        est = yield from ctx.call(SEE.belt_estimate_job, ctx.head, dets, v, t_ref, neighbours, pool="cpu")
    except Exception as ex:
        ctx.note("plan: shape failed", repr(ex)[:120])
        est = None
    if est is None or not est.ok:
        ctx.note("plan: no shape", tr.id)
        st["skipped"].add(tr.id)
        return False
    if MV.shape_kind(est) == "wide":
        est = yield from _oblique_shape(ctx, st, est, dets, neighbours, v, t_ref)
    ctx.note("shape", tr.id, {"centre": np.round(est.centre, 4).tolist(), "size": np.round(est.size, 4).tolist(), "yaw": round(math.degrees(est.yaw), 1),
                              "height": round(est.height, 4), "seen": est.height_seen, "views": [d.t for d in dets]})
    try:
        # Project the open fingers onto recent head views in the same moving frame.
        est.info["neighbours"] = [(SEE.moved_cam(ctx.head, v * (t_ref - stamp)),
                                   np.logical_or.reduce(neighbours[stamp]))
                                  for stamp in sorted(neighbours)[-2:]]  # [src:hand-set] latest two available views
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


def _oblique_shape(ctx, st, est, dets, neighbours, v, t_ref):
    """Select a prior wrist image where the projected shape was visible between the fingers."""
    options = []
    points = est.points[::max(1, len(est.points) // 256)]  # [src:hand-set] subsample to rank visibility
    for stamp, arm, cam, rgb, hand in st.get("wrist_frames", []):
        shift = np.r_[v * (stamp - t_ref), 0.0]
        u, y, depth = cam.project(points + shift)
        inside = (u >= 4) & (u < cam.W - 4) & (y >= 4) & (y < cam.H - 4) & (depth > 0)  # [src:hand-set] image margin
        if not inside.any():
            continue
        clear = np.count_nonzero(~hand[y[inside].astype(int), u[inside].astype(int)]) / len(points)
        if clear >= 0.80:  # [src:hand-set] most of the projected shape must be visible
            options.append((clear, stamp, arm, cam, rgb, hand, shift))
    options.sort(key=lambda x: (x[0], x[1]), reverse=True)
    proposals = []
    for _, stamp, arm, cam, rgb, hand, shift in options[:5]:  # [src:hand-set] consider the clearest observations in the recent history
        try:
            view, info = yield from ctx.call(S._wrist_job, cam, rgb, ["object"], est.points + shift, hand, "oblique")
            if view is None or view.truncated or info["area"] < 0.30 * info["region_px"]:  # [src:hand-set] reject small fragments
                continue
            vb = View(SEE.moved_cam(cam, -shift[:2]), view.mask, view.unknown, dilate=2, name="oblique", unknown_near=0.07)
            merged = yield from ctx.call(SEE.belt_estimate_job, ctx.head, dets, v, t_ref, neighbours, extra_views=[vb], pool="cpu")
            if merged is None or not merged.ok or np.linalg.norm(np.asarray(merged.centre) - est.centre) > max(est.size):
                continue
            if not 0.5 * est.height <= merged.height <= 2.0 * est.height:  # [src:hand-set] reject part-only silhouettes
                continue
            for last_t, last_est, last_view in proposals:
                if last_t == stamp:
                    continue
                xy_error = np.linalg.norm(np.asarray(last_est.centre) - merged.centre)
                side_error = np.max(np.abs(np.asarray(last_est.size) - merged.size))
                if xy_error > calib.PAD_H or abs(last_est.height - merged.height) > calib.PAD_H or side_error > 0.5 * calib.OPEN_GAP:
                    continue
                both = yield from ctx.call(SEE.belt_estimate_job, ctx.head, dets, v, t_ref, neighbours,
                                           extra_views=[last_view, vb], pool="cpu")
                if both is not None and both.ok and abs(both.height - merged.height) <= calib.PAD_H:
                    ctx.note("agreed wrist outlines", last_t, stamp, round(xy_error, 3), np.round(both.size, 3).tolist())
                    return both
            proposals.append((stamp, merged, vb))
        except Exception as ex:
            ctx.note("oblique view failed", repr(ex)[:120])
    return est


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
    est2.info["neighbours"] = est.info.get("neighbours", [])
    moved = float(np.hypot(est2.centre[0] - est.centre[0], est2.centre[1] - est.centre[1]))
    shape = {"centre": np.round(est2.centre, 4).tolist(), "size": np.round(est2.size, 4).tolist(), "height": round(est2.height, 4),
             "moved_mm": round(1000 * moved, 1), "sam": info.get("sam"), "area": info.get("area"), "border": info.get("border")}
    if moved > REFINE_MOVE or est2.height > est.height + 0.08:
        ctx.note("refine: new shape too far from the first one, ignored", shape)
        return None
    try:
        c2 = yield from ctx.call(MV.refine_catch, ctx.arms, c, est2, ctx.t, ctx.q[a].clone(), math.radians(35), REFINE_MOVE, pool="cpu")
    except Exception as ex:
        ctx.note("refine: plan failed", repr(ex)[:120])
        return None
    ctx.note("refine", shape, None if c2 is None else c2.info.get("refined"))
    if c2 is not None:
        st["est"] = est2
    return c2


def _held_job(rgb, rmask, prompts, uv):
    """SAM 3 (the same prompts as on the belt) on the head image, the robot's own body masked out; the mask nearest the point uv
    under the fingers (within NEAR_PX) with its colour histogram and pooled feature. The belt filters (size, lying on the surface,
    little robot in the mask) do not apply to a thing held up in the hand. -> (pixel distance, mask, lab histogram, feature) or None."""
    res, grid = SEE.sam_with_tokens(rgb, prompts)
    best = None
    for text in prompts:
        sc, ms = res[text]
        for sv, m in zip(sc, ms):
            if float(sv) < SEE.MIN_SCORE:
                continue
            if rmask is not None:
                m = m & ~rmask
            if int(m.sum()) < SEE.MIN_AREA:
                continue
            vs, us = np.nonzero(m)
            dist = float(np.min(np.hypot(us + 0.5 - uv[0], vs + 0.5 - uv[1])))
            if dist <= NEAR_PX and (best is None or (dist, -float(sv)) < (best[0], -best[1])):
                best = (dist, float(sv), m)
    if best is None:
        return None
    dist, _, m = best
    return dist, m, SEE.lab_hist(rgb, m), SEE.pooled(grid, m)


def _held_height(camera, u, v, contact, radius):
    """Lowest plausible visible point where the optical ray meets the held object's measured envelope."""
    ray = camera.rays(u, v)
    centre = contact - camera.pos
    along = float(centre @ ray)
    dist = np.linalg.norm(centre - along * ray)
    if dist > radius or along <= 0:
        return None
    delta = math.sqrt(max(0.0, radius ** 2 - dist ** 2))
    near, far = max(0.0, along - delta), along + delta
    return float(camera.pos[2] + min(near * ray[2], far * ray[2]))


def _held_look(ctx, belt, st, prompts):
    """The thing in the hand from the head camera: the detection just under the fingers; how much it looks like the remembered thing
    (SEE.match_score on its colour histogram and pooled feature) and a lower height bound from its bottom pixel, the calibrated fingertip and its measured span.
    -> dict or None (nothing found there)."""
    c = st["catch"]
    rm = robot_mask(ctx.head, ctx.arms, ctx.q)
    rgb = ctx.rgb("cam_head").copy()
    pa, _ = ctx.arms.fk(c.arm, ctx.q[c.arm])
    tcp = pa.numpy().astype(np.float64)
    u0, v0, _ = ctx.head.project(tcp[None] - np.array([[0.0, 0.0, 0.03]]))  # [src:hand-set] a little under the fingertips' centre
    try:
        got = yield from ctx.call(_held_job, rgb, rm, prompts, (float(u0[0]), float(v0[0])))
    except Exception as ex:
        ctx.note("held look failed", repr(ex)[:120])
        return None
    if got is None:
        return None
    dist, m, lab, feat = got
    score, parts = SEE.match_score(_mem_app(belt, st), (lab, feat))
    vs, us = np.nonzero(m)
    vb = int(vs.max())
    ub = float(np.median(us[vs >= vb - 3])) + 0.5
    est = st["est"]
    _, rotation = ctx.arms.fk(c.arm, ctx.q[c.arm])
    contact = tcp + rotation.numpy()[:, 0] * calib.TIP
    radius = float(np.linalg.norm(np.r_[est.size, est.height])) + calib.PAD_H
    z_bottom = _held_height(ctx.head, ub, vb + 0.5, contact, radius)
    z_before = float(np.min(est.points[:, 2])) if est is not None and len(est.points) else calib.TABLE_Z
    rise = (z_bottom - z_before) if z_bottom is not None else 0.0
    return {"score": round(float(score), 3), "parts": parts, "px": round(dist, 1), "rise": round(rise, 3),
            "z_bottom": None if z_bottom is None else round(z_bottom, 3)}
