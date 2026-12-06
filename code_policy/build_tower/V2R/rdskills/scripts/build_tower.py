"""'Build a tower using the wooden blocks and wooden boards.' (the build_tower task; one script, real-robot inputs only).

1. Survey (rdskills.scripts._build_tower_see): at the observation pose the head image and both wrist images give a visual hull of every
   piece (footprint, yaw, height); roles from geometry and colour: two boards (the longer carries the first level), the flat plate,
   four alike pillars, the roof (the odd block).
2. Build, in the order of the tower the scoring code describes (rdskills.scripts._build_tower_plan): each arm sets a pillar of its side
   on the table under where the long board will lie (7 cm beyond where the long board was seen); both hands lift the long board by
   its ends, carry it in lockstep and set it on them; each arm puts its other pillar on the board; both hands carry the short board on
   top; the arm on the plate's side sets the plate on it, the arm on the roof's side the roof on the plate (hands tilted about the
   closing axis up there). Every height used for a placement is a measured one (pillar height, board thicknesses, plate height).
3. Each arm whose work is done waits at the observation pose. The end (skills.work_until_done): a survey from there; a plate or roof
   seen lying on the table is put back on top; when none is, both arms go back to where they started.
Gripper readings after closing and during carries catch misses and drops (retry, then a new look).
"""

import math
import os

import numpy as np

from .. import calib
from .. import skills as S
from ..ground import script
from ..motion import Grip, JointMove, safe_joint_move
from ._build_tower_move import Seq, Servo, Traj
from ._build_tower_plan import TZ, Tower
from ._build_tower_see import assign, board_ends, grab, look_plans, obstacle_points, prompts_for, side_groups, survey

RELOOKS = 2  # [src:hand-set] more looks when a flat piece's thickness was not measured
FINAL_CHECK = bool(int(os.environ.get("RDSK_BT_FINAL", 1)))
LOOKS = tuple(k for k in os.environ.get("RDSK_BT_LOOKS", "side,top").split(",") if k)  # extra wrist looks after the first survey


def _flush(ctx, T):
    while T.notes:
        ctx.note("plan", *T.notes.pop(0))


def _r(v, n=3):
    return [round(float(x), n) for x in v]


def _call(ctx, fn, *args):
    out = yield from ctx.call(fn, *args, pool="cpu")
    return out


# ---------------------------------------------------------------------- one arm


def _abort(ctx, T, arm):
    """Open, back straight up (at least 12 cm above the table)."""
    yield from ctx.run({arm: Grip(None, 1.0, min_t=2, cap=8, ramp=0.25, what="reopen")}, "reopen")
    p, R = ctx.arms.fk(arm, ctx.q[arm])
    p = p.numpy().astype(np.float64)
    up = p.copy()
    up[2] = max(p[2] + 0.04, TZ + 0.12)
    m = T.up_motion(arm, ctx.q[arm], dz=float(up[2] - p[2]))
    if m is not None:
        yield from ctx.run({arm: m}, "abort_rise")


def relook(ctx, T, arm, name, prompts):
    """The arm (both arms for a board) to the observation pose, a new survey (head + those wrists); the piece most like `name` (colour,
    size) near where it was believed to be becomes the new belief. -> whether it was found."""
    arms = (0, 1) if name in ("long", "short") else (arm,)
    yield from ctx.run({a: JointMove(ctx.shell.q_wide[a], 1.0, v=0.13, tol=0.03, cap=60, what="to_look") for a in arms}, "to_look")
    yield from ctx.steps(2)
    pieces = yield from survey(ctx, prompts, wrist_arms=arms)
    me, lab = T.b[name], T.lab.get(name)
    lo, sh, h = T.dim[name]
    best = None
    for p in pieces:
        if T.flags.get("level", 0) > 0 and name not in ("long", "short") and T.inside_tower(p.xy[0], p.xy[1], pad=0.0):
            continue  # a piece of the tower, not the one that fell
        dc = 0.0 if lab is None or p.lab is None else float(np.sqrt(((p.lab[0] - lab[0]) / 3.0) ** 2 + (p.lab[1] - lab[1]) ** 2 + (p.lab[2] - lab[2]) ** 2))
        ds = abs(p.long - lo) + abs(p.short - sh) + abs(p.h - h)
        dd = math.hypot(p.xy[0] - me[0], p.xy[1] - me[1])
        if dd > 0.25 or dc > 25.0 or ds > 0.05:
            continue
        val = dd + 0.004 * dc + 1.0 * ds
        if best is None or val < best[0]:
            best = (val, p)
    if best is None:
        ctx.note("relook", name, "not found")
        return False
    p = best[1]
    ctx.note("relook", name, "old", _r(me[:2]), "new", _r(p.xy), round(math.degrees(p.yaw), 1))
    T.b[name] = [float(p.xy[0]), float(p.xy[1]), float((p.yaw + math.pi / 2) % math.pi - math.pi / 2)]
    return True


def pick_place(ctx, T, arm, name, target, role, prompts, tilts=(0.0,), stage=False, lean=False, tries=3):
    """One arm takes piece `name` to target (x, y, support z, closing angle). -> True placed, False gave up, None no plan."""
    k = 0
    while k < tries:
        m = yield from ctx.call(T.plan_pick_place, arm, name, target, ctx.q[arm].clone(), tuple(tilts), stage, lean, pool="cpu")
        _flush(ctx, T)
        if m is None:
            ctx.note("noplan", arm, name, role)
            return None
        ctx.note("job", arm, name, role, _r(target[:3]), "tilt", round(math.degrees(m["th"])), "try", k, "expect", round(m["expect"], 3))
        for mo in m["app"]:
            yield from ctx.run({arm: mo}, mo.what)
        yield from ctx.run({arm: Traj(m["down"], m["g_open"], what="descend")}, "descend")
        yield from ctx.run({arm: Grip(None, 0.0, min_t=6, cap=20, ramp=0.12, what="close")}, "close")
        yield from ctx.steps(1)
        r = float(ctx.grip[arm])
        lost = 0.3 * m["expect"]
        if r < lost:
            ctx.note("missed", arm, name, round(r, 3))
            yield from _abort(ctx, T, arm)
            k += 1
            if k >= 2:
                yield from relook(ctx, T, arm, name, prompts)
            continue
        ctx.note("held", arm, name, round(r, 3))

        def dropped(arm=arm, lost=lost):
            return "dropped" if float(ctx.grip[arm]) < lost else None

        why = yield from ctx.run({arm: Traj(m["carry"], 0.0, what="carry")}, "carry", until=dropped)
        if not why and stage:
            T.flags[f"staged{arm}"] = True
            yield from S.wait_until(ctx, lambda: T.top_clear(arm, ctx.q), max_steps=500)
            why = yield from ctx.run({arm: Traj(m["extra"], 0.0, what="to_tower")}, "to_tower", until=dropped)
        if not why:
            why = yield from ctx.run({arm: Traj(m["lower"], 0.0, what="lower")}, "lower", until=dropped)
        if not why:
            yield from ctx.run({arm: Servo(m["lower"][-1], 0.0, what="settle")}, "settle")
            why = dropped()
        if why:
            ctx.note("dropped", arm, name, round(float(ctx.grip[arm]), 3))
            yield from _abort(ctx, T, arm)
            k += 1
            yield from relook(ctx, T, arm, name, prompts)
            continue
        yield from ctx.run({arm: Grip(None, m["g_rel"], min_t=3, cap=10, ramp=0.25, what="release")}, "release")
        T.placed(name, target, m["ap"])
        if role in ("base", "mid", "plate", "roof"):
            T.flags.setdefault("in_tower", set()).add(name)
        if role == "plate":
            T.flags["plate_placed"] = True
        ctx.note("placed", arm, name, role, _r(T.b[name][:2]))
        yield from ctx.run({arm: Traj(m["rise"], m["g_rel"], what="rise")}, "rise")
        return True
    ctx.note("gave_up", arm, name, role)
    return False


def run_jobs(ctx, T, arm, jobs, prompts):
    out = []
    for job in jobs:
        if job[0] == "park":
            spot = T.park_spot(arm, job[1])
            if spot is None:
                ctx.note("nopark", arm, job[1])
                out.append(False)
                continue
            ok = yield from pick_place(ctx, T, arm, job[1], spot, "park", prompts)
        else:
            _, name, target, role = job
            ok = yield from pick_place(ctx, T, arm, name, target, role, prompts)
        out.append(bool(ok))
    return out


def home_arm(ctx, T, arm):
    for m in T.home_motions(arm, ctx.q[arm]):
        yield from ctx.run({arm: m}, m.what)


def park_arm(ctx, T, arm):
    """An arm whose work is done waits at the observation pose (up off the tower first, as on its way home): the reset comes after the
    script's own check."""
    for m in T.home_motions(arm, ctx.q[arm])[:-1]:
        yield from ctx.run({arm: m}, m.what)
    yield from ctx.run({arm: JointMove(ctx.shell.q_wide[arm], 1.0, v=T.V_MOVE, tol=0.03, cap=60, what="park")}, "park")


# ---------------------------------------------------------------------- both hands on one board


def _close_both(ctx, e):
    """Both hands close in the same steps (one hand closing first pushes the board towards the other). Both readings must agree and
    match the measured width, else open and close again (twice at most). -> 'held' or 'missed'."""
    for k in range(3):
        yield from ctx.run({a: Grip(None, 0.0, min_t=6, cap=20, ramp=0.12, what="board_close") for a in (0, 1)}, "board_close")
        yield from ctx.steps(2)
        r = [float(ctx.grip[0]), float(ctx.grip[1])]
        if min(r) < 0.6 * e:  # nothing, or pinched across the board's thickness
            ctx.note("board_missed", _r(r))
            return "missed"
        if abs(r[0] - r[1]) <= 0.03 and max(r) <= e + 0.06:
            ctx.note("board_held", _r(r), "expect", round(e, 3))
            return "held"
        ctx.note("board_regrip", _r(r), "expect", round(e, 3))
        if k < 2:
            yield from ctx.run({a: Grip(None, 1.0, min_t=3, cap=8, ramp=0.25, what="board_reopen") for a in (0, 1)}, "board_reopen")
    return "held"


def _both_up(ctx, T):
    ms = {}
    for a in (0, 1):
        m = T.up_motion(a, ctx.q[a], dz=0.05)
        if m is not None:
            ms[a] = Seq([Grip(None, 1.0, min_t=2, cap=8, ramp=0.25, what="reopen"), m])
    yield from ctx.run(ms, "board_abort")


def board_move(ctx, T, name, target_xy, support_z, prompts):
    """Both hands take board `name` by its ends and set it with its centre over target_xy on a support whose top is support_z."""
    for k in range(3):
        plan = T.board_plan(name, target_xy, support_z)
        got = yield from ctx.parallel(_call(ctx, T.board_approach, 0, ctx.q[0].clone(), plan), _call(ctx, T.board_approach, 1, ctx.q[1].clone(), plan))
        _flush(ctx, T)
        if any(g is None for g in got):
            ctx.note("board_noplan", name)
            return False
        for a in (0, 1):
            plan[a]["R"], plan[a]["at"] = got[a][1], got[a][2]
        ctx.note("board_job", name, "to", _r(target_xy), round(support_z - TZ, 4), "g", round(plan["g"], 3), "try", k, "expect", round(plan["expect"], 3))
        # both hands to their grasps; each ends with a precise settle so that the two close on the board at the same place
        yield from ctx.run({a: Seq(list(got[a][0]) + [Servo(got[a][3], 1.0, tol=0.002, cap=12, what="board_pre_settle")]) for a in (0, 1)}, "board_approach")
        e = plan["expect"]
        if (yield from _close_both(ctx, e)) == "missed":
            yield from _both_up(ctx, T)
            yield from relook(ctx, T, 1, name, prompts)
            continue
        t0, t1, u0, u1, ok = yield from ctx.call(T.board_carry, (ctx.q[0].clone(), ctx.q[1].clone()), plan, pool="cpu")
        if not ok:
            ctx.note("board_carry_ik", name)

        def slipped():
            return "slipped" if min(float(ctx.grip[0]), float(ctx.grip[1])) < 0.6 * e else None

        why = yield from ctx.run({0: Traj(t0, 0.0, what="board_carry"), 1: Traj(t1, 0.0, what="board_carry")}, "board_carry", until=slipped)
        if why:
            ctx.note("board_dropped", name, _r([float(ctx.grip[0]), float(ctx.grip[1])]))
            yield from _both_up(ctx, T)
            yield from relook(ctx, T, 1, name, prompts)
            continue
        yield from ctx.run({0: Servo(t0[-1], 0.0, what="board_settle"), 1: Servo(t1[-1], 0.0, what="board_settle")}, "board_settle")
        yield from ctx.run({a: Grip(None, 1.0, min_t=3, cap=10, ramp=0.2, what="board_release") for a in (0, 1)}, "board_release")
        T.board_placed(plan)
        T.flags.setdefault("in_tower", set()).add(name)
        ctx.note("board_placed", name, _r(T.b[name][:2]))
        yield from ctx.run({0: Traj(u0, 1.0, what="board_rise"), 1: Traj(u1, 1.0, what="board_rise")}, "board_rise")
        return True
    return False


# ---------------------------------------------------------------------- the top


def _far(T, arm, name):
    bx, by, _ = calib.ARM_BASE_POS[arm]
    return math.hypot(T.b[name][0] - bx, T.b[name][1] - by) > T.FAR


def top_piece(ctx, T, arm, name, stage, prompts):
    """Plate or roof onto the tower; a piece in a far table corner (no tilted grasp reaches it) goes straight down to a relay spot nearer
    the tower first."""
    relayed = False
    while True:
        tilts = T.TILTS[:1] if (_far(T, arm, name) and not relayed) else T.TILTS
        ok = yield from pick_place(ctx, T, arm, name, T.top_target(name), name, prompts, tilts=tilts, stage=stage, lean=True)
        if ok is not None or relayed:
            return bool(ok)
        spot = T.relay_spot(arm, name)
        if spot is None:
            return False
        ctx.note("relay", arm, name, _r(spot[:2]))
        got = yield from pick_place(ctx, T, arm, name, spot, "relay", prompts, tilts=(0.0,))
        relayed = True
        if not got:
            return False


def top_arm(ctx, T, arm, names, prompts, stage=False):
    for name in names:
        ok = yield from top_piece(ctx, T, arm, name, stage and name == "roof", prompts)
        if name == "plate" and not ok:
            T.flags["plate_placed"] = True  # let the roof go anyway (do not hang)
    T.flags[f"left_top{arm}"] = True
    m = T.up_motion(arm, ctx.q[arm], dz=0.05, grip=float(ctx.tg[arm]))
    if m is not None:
        yield from ctx.run({arm: m}, "up")
    yield from park_arm(ctx, T, arm)


def idle_home(ctx, T, arm):
    T.flags[f"left_top{arm}"] = True
    yield from park_arm(ctx, T, arm)


def top_phase(ctx, T, prompts, which=("plate", "roof")):
    which = [w for w in which if w in T.b]
    T.flags["plate_placed"] = "plate" not in which
    if not which:
        yield from ctx.parallel(idle_home(ctx, T, 0), idle_home(ctx, T, 1))
        return
    sides = {w: T.side[w] for w in which}
    if len(set(sides.values())) == 1:  # one arm does both in turn; the other waits at the observation pose
        a = sides[which[0]]
        T.flags[f"left_top{1 - a}"] = True
        yield from ctx.parallel(*[top_arm(ctx, T, a, which, prompts) if s == a else idle_home(ctx, T, s) for s in (0, 1)])
    else:
        T.flags["left_top0"] = T.flags["left_top1"] = False
        subs = [top_arm(ctx, T, s, [w for w in which if sides[w] == s], prompts, stage=True) for s in (0, 1)]
        yield from ctx.parallel(*subs)


# ---------------------------------------------------------------------- the end


def top_check(ctx, T, prompts):
    """The script's own check: a survey from the observation pose; a plate or roof seen lying on the table (low, outside the tower) and
    not also seen up on the tower is to be put back. -> (done, [(name, piece)])."""
    yield from S.observe_pose(ctx)
    pieces = yield from survey(ctx, prompts)
    redo = []
    for name in ("plate", "roof"):
        if name not in T.b or T.lab.get(name) is None:
            continue
        lab = T.lab[name]
        lo, sh, h = T.dim[name]
        cands = []
        for p in pieces:
            if p.lab is None:
                continue
            dc = float(np.sqrt(((p.lab[0] - lab[0]) / 3.0) ** 2 + (p.lab[1] - lab[1]) ** 2 + (p.lab[2] - lab[2]) ** 2))
            if dc < 25.0 and abs(p.long - lo) < 0.03:
                cands.append((dc, p))
        if not cands:
            continue
        on_table = [c for c in cands if c[1].h < h + 0.025 and not T.inside_tower(c[1].xy[0], c[1].xy[1], pad=0.02)]
        high = [c for c in cands if c[1].h > T.level_z(4) - TZ - 0.02]
        ctx.note("final_look", name, "on_table", [(_r(c[1].xy), round(c[1].h, 3)) for c in on_table], "high", len(high))
        if on_table and not high:
            p = min(on_table, key=lambda c: c[0])[1]
            redo.append((name, p))
    if ctx.shell.hook:  # development: where everything really is when the check decides
        ctx.shell.hook("all", ctx, {"tag": "check " + ("done" if not redo else "not done")})
    return (not redo), redo


def top_redo(ctx, T, prompts, redo):
    """Put the fallen plate / roof back on top."""
    for name, p in redo:
        T.b[name] = [float(p.xy[0]), float(p.xy[1]), float((p.yaw + math.pi / 2) % math.pi - math.pi / 2)]
        T.side[name] = 0 if p.xy[0] < 0 else 1
        T.flags.get("in_tower", set()).discard(name)
    ctx.note("final: redo", [n for n, _ in redo])
    yield from top_phase(ctx, T, prompts, which=[n for n, _ in redo])


def look_around(ctx, prompts):
    """The first look: the observation pose (head + both wrists) and a survey; then both arms at once take a low side view of the boards'
    ends (thicknesses, pillar heights) and a top-down view of the pieces on their side (outlines, yaw); one survey over all the images.
    -> [Piece]."""
    yield from S.observe_pose(ctx)
    shots = grab(ctx, (0, 1), "obs")
    pieces = yield from survey(ctx, prompts, shots=shots)
    if not LOOKS:
        return pieces
    roles, _ = assign(pieces)
    ends, groups, obst = board_ends(pieces), side_groups(roles), obstacle_points(pieces)
    plans = yield from ctx.call(look_plans, ctx.rig, ctx.q.clone(), ends, groups, obst, pool="cpu")
    ctx.note("looks", {k: sorted(v) for k, v in plans.items()}, "ends", {a: _r(v) for a, v in ends.items()}, "groups", {a: len(v) for a, v in groups.items()})
    for kind in LOOKS:
        qs = plans.get(kind, {})
        if not qs:
            continue
        ms = {a: safe_joint_move(ctx.arms, a, ctx.q[a], q, 1.0, via=ctx.shell.q_wide[a], v=0.13, tol=0.015, cap=45, what=f"{kind}_look", obstacles=obst)
              for a, q in qs.items()}
        yield from ctx.run(ms, f"{kind}_look")
        yield from ctx.steps(2)
        shots["wrists"] += grab(ctx, tuple(sorted(qs)), kind, head=False)["wrists"]
    if len(shots["wrists"]) > 2:
        pieces = yield from survey(ctx, prompts, shots=shots)
    return pieces


@script(r"build a tower (?:using|with|from|out of) (?P<what>.+?)\.?$")
def tower(ctx, what):
    prompts = prompts_for(what)
    st = {"T": None}

    def attempt(ctx):
        """Survey, plan and build. -> True when the build ran to the top phase."""
        for k in range(RELOOKS + 1):
            pieces = yield from look_around(ctx, prompts)
            roles, notes = assign(pieces)
            ctx.note("survey", notes, [p.brief() for p in pieces])
            T = Tower(ctx.arms, roles, ctx.shell.q_wide, ctx.q_start)
            _flush(ctx, T)
            if not T.unmeasured:
                break
            ctx.note("thickness not measured: look again", T.unmeasured, k + 1)
        T.obst = obstacle_points(pieces)
        st["T"] = ctx.mem["tower"] = T
        ctx.result.update(pieces=len(pieces), roles={k: (len(v) if isinstance(v, list) else v is not None) for k, v in roles.items()})
        if not T.ok or len(T.pillars(0)) < 1 or len(T.pillars(1)) < 1:
            ctx.note("cannot build: missing pieces", notes)
            ctx.result["fail"] = "pieces"
            return False
        ctx.note("site", _r([T.tx, T.ty]), round(math.degrees(T.tyaw), 1), "heights", round(T.hp, 4), round(T.h("long"), 4), round(T.h("short"), 4),
                 {n: round(T.h(n), 4) for n in ("plate", "roof") if n in T.b})
        # 1 base: one pillar per arm on the table under the long board's new place (a pillar in the way is parked first)
        jobs = {s: T.base_jobs(s) for s in (0, 1)}
        res = yield from ctx.parallel(run_jobs(ctx, T, 0, jobs[0], prompts), run_jobs(ctx, T, 1, jobs[1], prompts))
        T.flags["level"] = 1
        ctx.result["stage"] = "base" if all(any(r) for r in res) else "base_incomplete"
        # 2 the long board onto them
        ok = yield from board_move(ctx, T, "long", (T.tx, T.ty), T.level_z(1), prompts)
        if not ok:  # nothing can stand on the rest: stop without knocking anything over
            ctx.result["fail"] = "long board"
            yield from ctx.parallel(park_arm(ctx, T, 0), park_arm(ctx, T, 1))
            return False
        T.flags["level"] = 2
        # 3 the other pillars on the long board (turned 90 deg: the two hands never meet)
        mids = {s: ([("pillar", T.flags.get(f"mid{s}"), T.mid_target(s), "mid")] if T.flags.get(f"mid{s}") else []) for s in (0, 1)}
        yield from ctx.parallel(run_jobs(ctx, T, 0, mids[0], prompts), run_jobs(ctx, T, 1, mids[1], prompts))
        T.flags["level"] = 3
        # 4 the short board on them, centred over the long board
        bx, by, _ = T.b["long"]
        ok = yield from board_move(ctx, T, "short", (bx, by), T.level_z(3), prompts)
        if not ok:
            ctx.result["fail"] = "short board"
            yield from ctx.parallel(park_arm(ctx, T, 0), park_arm(ctx, T, 1))
            return False
        T.flags["level"] = 4
        # 5 plate and roof (each by the arm on its side); each arm then waits at the observation pose
        yield from top_phase(ctx, T, prompts)
        T.flags["level"] = 6
        ctx.result["built_at"] = ctx.t
        return True

    def check(ctx):
        T = st["T"]
        if T is None or T.flags.get("level", 0) < 6:
            return False, None
        done, redo = yield from top_check(ctx, T, prompts)
        return done, redo

    def repair(ctx, redo):
        T = st["T"]
        if T is None or T.flags.get("level", 0) == 0:  # nothing built yet: survey and plan again
            ok = yield from attempt(ctx)
            return ok
        if not redo:  # a board did not go on: nothing here can stand on the rest
            return False
        yield from top_redo(ctx, T, prompts, redo)
        return True

    def home(ctx):
        T = st["T"]
        if T is None:
            yield from S.go_home(ctx)
            return
        yield from ctx.parallel(home_arm(ctx, T, 0), home_arm(ctx, T, 1))

    yield from attempt(ctx)
    yield from S.work_until_done(ctx, check, repair, home=home)
