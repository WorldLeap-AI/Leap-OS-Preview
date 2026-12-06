"""S1 v3: the SuperMimic-native execution layer (RDSK_NATIVE). Perception and task logic are untouched; only HOW the motions a
script asks for are executed changes. The same layer runs with S1 off (RDSK_S1=0: straight to the servo, "NativeMotion_NoS1") and
on (RDSK_S1=1: tracked by S1, "SuperMimic_Native"). RDSK_NATIVE=0 (the default unless rdskills/data/NATIVE_ON exists) leaves every
code path exactly as upstream.

 1. Reference continuity. A motion that starts after one that ended normally (not stalled, not stopped by a guard) starts from the
    previous REFERENCE (where the arm was told to be), not from the lagging measurement: JointMove, Hold / Grip / Wait / Do(None),
    free Cartesian tracks. No stop-start re-anchoring on a lagging (or, on hardware, sagging) reading.
 2. Cruise time-scaling. Free-space joint moves, the fast stretches of joint paths, fast lines (>= FAST_LINE m/step) and free
    Cartesian tracks run K_FREE x faster with an empty or open hand and K_LOAD x with something held (gripper command and reading at
    the motion's start, the S0 v2 rule), every joint's step capped at Q_STEP_MAX (the servo saturates at ~0.19 rad/step, M1). Slow
    lines (contact approaches) and contact tracks keep their speed.
    Joint paths (v5.1, p_infra 12-02): judged like lines, by the TCP's own speed along the path (forward kinematics of consecutive
    waypoints): only the steps where the TCP moves at least PATH_FAST (FAST_LINE + 5 %) m/step are sped up; slower stretches covering at least SLOW_RUN
    (a hand pushed, pressed or reaching slowly at an object, as task scripts build them with Path) keep their speed. A path that is fast
    throughout (shorter slow dips allowed) is resampled exactly as before. A script can mark a path: `p.free = True` (sped up as before) / `False` (never).
    Per thing (p_infra 12-02, MAIN_RULINGS 30): a motion's `k_load` attribute (Line / Path / JointMove / a script's Track; a Chain
    passes its own to its parts) replaces K_LOAD while something is held, e.g. 1.5 for things that do not slip (pack w4a: shoes slip
    26.5 % of carries, other things 1.8 %; K_LOAD 1.5 for everything doubled pack's slips). Unset (None) = K_LOAD, exactly as before. RDSK_NATIVE_PATH=all brings
    back v5.0's rule (every joint path with an empty or open hand sped up) for comparison; RDSK_NATIVE_LOG=1 prints each decision.
 3. Dynamic settle. JointMove / Path / Line also end as soon as the reference has arrived and the TCP is within SETTLE_MM of the
    goal (upstream's joint tolerance stays as the other way to end). A pure post-move settle Hold (n <= HOLD_N_MAX, no gripper
    change and no Grip since the motion before it) ends once the arm moves < HOLD_DQ rad/step and sits within HOLD_MM of the held
    pose; with something held not before half its steps (a hanging payload's swing is invisible to proprioception). Grip ramps and
    the holds after a Grip run as upstream.
 4. Chain corner blending. Consecutive joint moves with the same gripper command pass the waypoint at v_corner = min(v0, v1) *
    max(0, cos(angle between the two segments)) instead of stopping (the waypoint itself is still on the reference path); peek()
    looks across the boundary.
 5. Cartesian tracks (a task script's own servo class, e.g. make_toast's Track, via nativize()). Free-space / approach / retreat
    tracks (FREE_TRACK labels) are pre-planned: straight line + slerp from the start reference, trapezoidal timing (RAMP steps),
    IK-followed, joint steps capped, exposing peek(H); the timeline pauses while the arm is held up (bounded push). Contact tracks
    (all other labels) keep upstream's re-anchored law exactly (lead = v from the measured pose: bounded push) and expose a
    first-order joint-space lookahead. Both keep upstream's tol / stall / cap and .reached .stalled .left .ang, plus a fast stall
    exit: held up (S1: observer residual > max(contact_mm, 0.5 v); no S1: lag over its start baseline > 0.6 v) and still
    (|dq| < STALL_DQ) for STALL_N consecutive steps.
 6. S1 modes (s1_supermimic v3): 'track' (kp 1) for free motions; 'progressive' (kp = clip(1 - (|r| - SOFT_LO) / (SOFT_HI - SOFT_LO),
    0, 1) on the observer residual r: tracks in free air, yields smoothly to the upstream target on contact) for contact tracks,
    guarded runs, slow lines and holds; motions without a lookahead stay 'compliant' (sent as the script set them).
"""

from __future__ import annotations

import math
import os

import numpy as np
import torch

_DIR = os.path.dirname(os.path.abspath(__file__))
ENABLED = os.environ.get("RDSK_NATIVE", "1" if os.path.exists(os.path.join(_DIR, "data", "NATIVE_ON")) else "0") == "1"

K_FREE = 1.5  # [src:brief v3] cruise factor, empty / open hand
K_LOAD = 1.0  # [src:dev v3, EXPERIMENT_LOG 6.6] something held: no speed-up (v3.0's 1.2 raised pack slips 8 -> 14 on dev with S1 off)
Q_STEP_MAX = 0.185  # [src:M1 servo saturation ~0.19 rad/step] largest joint step per control step
FAST_LINE = 0.008  # [src:hand-set] lines at least this fast (m/step) are free-space moves; slower ones are approaches: not sped up
PATH_RULE = os.environ.get("RDSK_NATIVE_PATH", "speed")  # speed (v5.1): only fast stretches of a joint path; all: v5.0 (every Path)
PATH_FAST = FAST_LINE * 1.05  # [src:hand-set] a joint-path step is fast from this TCP displacement (m/step) on: paths that scripts build at
#                               exactly FAST_LINE (store_laptop's descents onto the lid, ds=0.008) stay on the not-sped-up side despite FK rounding
SLOW_RUN = 0.010  # [src:hand-set] a run of consecutive slow path steps counts as slow (kept at its speed) only if the TCP covers at least
#                   this much (m) in it; shorter dips (a line's last remainder step, a joint-limit split) belong to the fast move around
PATH_LOG = os.environ.get("RDSK_NATIVE_LOG", "0") == "1"
SETTLE_MM = 1.2  # [src:brief v3] dynamic settle: reference arrived and TCP within this of the goal
HOLD_DQ = 0.0015  # [src:brief v3] a settle Hold ends once the arm moves less than this (rad/step) ...
HOLD_MM = 1.0  # [src:brief v3] ... and sits within this of the held pose (TCP, mm)
HOLD_N_MAX = 30  # only short holds are settle holds (longer ones are waits)
STALL_DQ = 0.0015  # [src:brief v3] fast stall exit: still = every joint moved less than this (rad/step) ...
STALL_N = 3  # [src:brief v3] ... while held up, for this many consecutive steps
SOFT_LO_MM, SOFT_HI_MM = 1.0, 4.0  # progressive compliance band on the observer residual (free-motion band .. S1 block_mm)
CONT_MM = 30.0  # reference continuity only if the previous reference is within this of the measured TCP
RAMP = 3  # free tracks: steps to reach cruise speed (and to stop)
PAUSE_MM = 6.0  # free tracks without S1: timeline pauses when the lag exceeds its start baseline by max(2 v, this)

# The motion taxonomy of Cartesian tracks, by label. Free: moves in air to a pose (pre-grasp, retreat, carry, handover positioning).
# Everything else (descend onto / lift out of / lower into / press / push) is a contact track. Unknown labels are contact tracks.
FREE_TRACK = frozenset({
    "pre", "back", "touch_up", "carry_up", "over_slot", "up_again", "up_blocked", "back_off", "back_up", "back_over", "back_away",
    "off_lever_out", "off_lever_up", "give_up", "give_carry", "give", "take", "take_back", "give_back",
})

_ARMS = None


def arms():
    global _ARMS
    if _ARMS is None:
        from .kin import Arms

        _ARMS = Arms()
    return _ARMS


def tcp(arm, q):
    return arms().fk(arm, torch.as_tensor(q, dtype=torch.float32))[0]


def tcp_mm(arm, qa, qb):
    return float((tcp(arm, qa) - tcp(arm, qb)).norm()) * 1000.0


def unloaded(cmd, reading):
    """Nothing in the hand: fingers at their commanded opening, or commanded closed and reading closed-on-nothing (S0 v2 rule)."""
    if cmd is None:
        return False
    cmd, reading = float(cmd), float(reading)
    if cmd >= 0.3:
        return reading >= cmd - 0.08
    return cmd <= 0.05 and reading <= 0.008


def k_load_of(m):
    """A motion's own cruise factor for when something is held (attribute `k_load`, set by a script per thing: e.g. 1.5 for things
    that do not slip); None = the library's K_LOAD."""
    kl = getattr(m, "k_load", None) if m is not None else None
    return None if kl is None else float(kl)


def factor(cmd, reading, m=None):
    """Cruise factor: K_FREE with an empty / open hand; with something held the motion's k_load (None: K_LOAD)."""
    if unloaded(cmd, reading):
        return K_FREE
    kl = k_load_of(m)
    return K_LOAD if kl is None else kl


# ------------------------------------------------------------------ bookkeeping (Agent.run hooks)
def attach(ag, a, m, guarded):
    """Agent.run, before a motion's step: which agent / arm runs it and whether under an `until` guard."""
    if m.__dict__.get("_nx") is None:
        m._nx = (ag, a, bool(guarded))


def ctx_of(m):
    return m.__dict__.get("_nx") if hasattr(m, "__dict__") else None


def ended(ag, a, m, stopped=False):
    """Agent.run: a motion finished (stopped: by the guard). Remembers how, for the next motion's start (continuity, hold trimming)."""
    if getattr(ag, "s1n_end", None) is None:
        ag.s1n_end = [None, None]
    inner = m.motions[m.k] if type(m).__name__ == "Chain" and getattr(m, "motions", None) else m
    kind = type(inner).__name__
    prev = ag.s1n_end[a]
    after_grip = kind == "Grip" or (kind == "Hold" and prev is not None and prev.get("after_grip", False))
    normal = (not stopped) and not getattr(inner, "stalled", False)
    ag.s1n_end[a] = {"kind": kind, "grip": float(ag.tg[a]), "normal": normal, "after_grip": after_grip, "t": ag.t}
    if not normal and getattr(ag, "q", None) is not None and ag.tq is not None:
        # v4: a stalled or guard-stopped motion leaves no target inside the obstacle: the arm's target is re-anchored on the measured
        # joints, so whatever runs next (a Hold / Grip / Wait, ctx.steps, a departure track) starts from where the arm really is
        ag.tq[a] = torch.as_tensor(ag.q[a], dtype=torch.float32).clone()


def last_end(m):
    c = ctx_of(m)
    if c is None:
        return None
    ag, a, _ = c
    return (getattr(ag, "s1n_end", None) or [None, None])[a]


def start_q(m, q):
    """Where a motion starts: the previous reference after a normal end (reference continuity), else the measured joints."""
    q = torch.as_tensor(q, dtype=torch.float32).clone()
    c = ctx_of(m)
    if c is None:
        return q
    ag, a, _ = c
    end = last_end(m)
    if end is None or not end["normal"] or ag.tq is None:
        return q
    r = torch.as_tensor(ag.tq[a], dtype=torch.float32).clone()
    if not bool(torch.isfinite(r).all()) or tcp_mm(a, r, q) > CONT_MM:
        return q
    return r


def settled(m, q, goal, mm=SETTLE_MM):
    c = ctx_of(m)
    if c is None or goal is None:
        return False
    return tcp_mm(c[1], q, goal) <= mm


def s1_residual_mm(m):
    """The S1 observer's TCP residual norm (mm) for the newest reading, or None (S1 off / cold)."""
    c = ctx_of(m)
    if c is None:
        return None
    from . import s1_supermimic as S1

    if not S1.ENABLED:
        return None
    r = S1.residual_mm(c[0], c[1], frozen=True)
    return None if r is None else float(np.linalg.norm(r))


def s1_contact_mm():
    from . import s1_supermimic as S1

    return float(S1.contact_mm() or SOFT_LO_MM) if S1.ENABLED else None


# ------------------------------------------------------------------ joint moves
def jm_sim(ref, speed, goal, v, acc, v_end, n):
    """The next n references of a trapezoidal joint move (JointMove's own law, with an end speed). -> (refs, speed, steps to arrive)."""
    out, arrive = [], None
    for k in range(n):
        err = goal - ref
        d = float(err.abs().max())
        speed = min(v, speed + acc, math.sqrt(v_end * v_end + 2 * acc * d))
        if d > 1e-6:
            ref = ref + err * min(1.0, speed / d)
        elif arrive is None:
            arrive = k
        out.append(ref)
    return out, speed, arrive


def jm_init(m, ref0, reading, speed0=0.0, k=None):
    m.ref = ref0.clone()
    m.total = float((m.goal - m.ref).abs().max()) + 1e-6
    m._k = factor(m.grip, reading, m) if k is None else k
    if m.grip_late is not None and float(m.grip_late) < float(m.grip) - 1e-6:
        m._k = 1.0  # it closes during the move (a grasp): as it is
    m.v = min(Q_STEP_MAX, m.v * m._k) if m._k != 1.0 else m.v
    m.acc = m.acc * m._k
    m.speed = speed0
    m._v_end = 0.0
    nxt = m.__dict__.get("_blend_next")
    if nxt is not None:  # corner speed into the next segment of a chain
        d0 = (m.goal - m.ref).double()
        d1 = (nxt.goal - m.goal).double()
        n0, n1 = float(d0.norm()), float(d1.norm())
        cos = float(d0 @ d1) / (n0 * n1) if n0 > 1e-6 and n1 > 1e-6 else 0.0
        m._next_v = min(Q_STEP_MAX, nxt.v * m._k) if m._k != 1.0 else nxt.v
        m._next_acc = nxt.acc * m._k
        m._v_end = min(m.v, m._next_v) * max(0.0, cos)


def jm_step(m, q, grip):
    """JointMove.step, native (continuity, cruise scaling, dynamic settle, chain blending)."""
    if m.ref is None:
        jm_init(m, start_q(m, q), grip)
    m.t += 1
    err = m.goal - m.ref
    d = float(err.abs().max())
    m.speed = min(m.v, m.speed + m.acc, math.sqrt(m._v_end * m._v_end + 2 * m.acc * d))
    if d > 1e-6:
        m.ref = m.ref + err * min(1.0, m.speed / d)
    cmd = m.grip
    if m.grip_late is not None and d < m.late_at * m.total:
        cmd = m.grip_late
    done = float((m.goal - q).abs().max()) < m.tol or m.t >= m.cap
    arrived = float((m.goal - m.ref).abs().max()) < 1e-6
    if m.__dict__.get("_blend_next") is not None:
        done = arrived or m.t >= m.cap  # the next segment takes over at the waypoint (its reference, not the lagging arm)
    elif not done and arrived and settled(m, q, m.goal):
        done = True
    if not done and m.stall and d < 1e-6:
        m.still = m.still + 1 if m.last_q is not None and float((q - m.last_q).abs().max()) < 0.002 else 0
        if m.still >= m.stall:
            done, m.stalled = True, True
    m.last_q = q.clone()
    return m.ref, cmd, done


def jm_peek(m, H):
    if m.ref is None:
        return []
    out, speed, arrive = jm_sim(m.ref.clone(), m.speed, m.goal, m.v, m.acc, m.__dict__.get("_v_end", 0.0), H)
    nxt = m.__dict__.get("_blend_next")
    if nxt is not None and arrive is not None and arrive < H:
        more, _, _ = jm_sim(m.goal.clone(), m._v_end, nxt.goal, m._next_v, m._next_acc, 0.0, H - arrive)
        out = out[:arrive] + more
    return out


# ------------------------------------------------------------------ chains
def chain_prepare(ch):
    """First step of a Chain: mark joint-move pairs with the same gripper command for corner blending."""
    ch._n_ready = True
    ms = ch.motions
    if k_load_of(ch) is not None:  # the chain's k_load goes to its parts that have none of their own
        for m in ms:
            if k_load_of(m) is None:
                m.k_load = ch.k_load
    for m0, m1 in zip(ms[:-1], ms[1:]):
        if (type(m0).__name__ in ("JointMove", "SoftJointMove") and type(m1).__name__ in ("JointMove", "SoftJointMove")
                and m0.grip == m1.grip and m0.grip_late is None):
            m0._blend_next = m1


def chain_sub(ch, m):
    """Before a Chain steps its current segment: the segment inherits the chain's agent / arm."""
    if ctx_of(m) is None and ctx_of(ch) is not None:
        m._nx = ctx_of(ch)


def chain_switch(ch, prev, nxt, reading):
    """The chain moves on from prev to nxt: a blended joint move continues from prev's reference at the corner speed."""
    if prev.__dict__.get("_blend_next") is nxt and getattr(prev, "ref", None) is not None:
        jm_init(nxt, prev.ref, reading, speed0=prev.speed, k=prev._k)
    chain_sub(ch, nxt)


def chain_peek(ch, H):
    m = ch.motions[ch.k]
    out = m.peek(H) if hasattr(m, "peek") else []
    if len(out) < H and ch.k + 1 < len(ch.motions):
        nxt = ch.motions[ch.k + 1]
        if hasattr(nxt, "traj") and isinstance(getattr(nxt, "traj", None), list) and nxt.traj:
            out = out + [nxt.traj[min(k, len(nxt.traj) - 1)] for k in range(H - len(out))]
    return out


# ------------------------------------------------------------------ joint paths / lines
def resample(traj, q0, k):
    """Joint waypoints (one per step) replayed k x faster: linear interpolation at every k-th fractional index from q0."""
    pts = [torch.as_tensor(q0, dtype=torch.float32)] + [torch.as_tensor(x, dtype=torch.float32) for x in traj]
    N = len(pts) - 1
    if N <= 1 or k <= 1.0:
        return list(traj)
    steps = [float((pts[i + 1] - pts[i]).abs().max()) for i in range(N)]
    k = max(1.0, min(k, Q_STEP_MAX / max(max(steps), 1e-9)))
    out, j = [], 1
    while True:
        s = min(float(N), j * k)
        i0 = int(math.floor(s))
        f = s - i0
        out.append(pts[i0] if f < 1e-9 or i0 >= N else pts[i0] + (pts[i0 + 1] - pts[i0]) * f)
        if s >= N:
            break
        j += 1
    return out


def resample_var(traj, q0, ks):
    """resample() with a factor per segment (ks[i] for pts[i] -> pts[i + 1], pts = [q0] + traj): each control step covers one step of
    time at the local rate, crossing segment ends exactly (a fast stretch never carries into a slow one)."""
    pts = [torch.as_tensor(q0, dtype=torch.float32)] + [torch.as_tensor(x, dtype=torch.float32) for x in traj]
    N = len(pts) - 1
    out, s = [], 0.0
    while s < N - 1e-9:
        left = 1.0
        while left > 1e-12 and s < N - 1e-9:
            i = min(int(math.floor(s + 1e-12)), N - 1)
            rate = float(ks[i])
            to_end = (i + 1 - s) / rate
            if to_end > left:
                s += rate * left
                left = 0.0
            else:
                s = float(i + 1)
                left -= to_end
        s = min(s, float(N))
        i0 = int(math.floor(s + 1e-9))
        f = s - i0
        out.append(pts[min(i0, N)] if f < 1e-9 or i0 >= N else pts[i0] + (pts[i0 + 1] - pts[i0]) * f)
    return out


def path_speeds(m, q0):
    """The TCP's displacement per step (m) along a joint path from q0, one value per segment; None if the arm is not known."""
    c = ctx_of(m)
    if c is None:
        return None
    Q = torch.stack([torch.as_tensor(q0, dtype=torch.float32)] + [torch.as_tensor(x, dtype=torch.float32) for x in m.traj])
    P = arms().fk_batch(c[1], Q)[0]
    return (P[1:] - P[:-1]).norm(dim=-1)


def _path_note(m, how, k, d=None, n0=None, n50=None):
    """RDSK_NATIVE_LOG=1: one line per sped-up-or-not joint path: its label, arm, steps as built (n0), under v5.0's rule (n50) and now."""
    if not PATH_LOG:
        return
    c = ctx_of(m)
    txt = "" if d is None else (f" tcp mm/step min {1000 * float(d.min()):.1f} median {1000 * float(d.median()):.1f} max {1000 * float(d.max()):.1f}"
                                f" fast {int((d >= PATH_FAST).sum())}/{len(d)}")
    steps = "" if n0 is None else f" steps built {n0} v5.0 {n50} now {len(m.traj)}"
    print(f"[s1_native] path {getattr(m, 'what', '?')} arm {None if c is None else c[1]} k {k:.2f}: {how}{steps}{txt}", flush=True)


def traj_prepare(m, q, grip, line=False):
    """First step of a Path / Line: cruise scaling (fast lines, and the fast stretches of joint paths)."""
    m._n_ready = True
    if line:
        v = getattr(m, "s1_v", None)
        if v is None or v < FAST_LINE or len(m.traj) < 2:
            return
        k = factor(m.grip, grip, m)
        if k > 1.0:
            m.traj = resample(m.traj, start_q(m, q), k)
        return
    k = factor(m.grip, grip, m)
    if not (k > 1.0 and len(m.traj) >= 2):
        return
    free = m.__dict__.get("free")
    q0 = start_q(m, q)
    n0 = len(m.traj)
    n50 = len(resample(m.traj, q0, k)) if PATH_LOG else None  # what v5.0 would have run (diagnostics only)
    if free is False:
        _path_note(m, "marked free=False: as it is", k, None, n0, n50)
        return
    if free is True or PATH_RULE == "all":
        m.traj = resample(m.traj, q0, k)
        _path_note(m, "marked free=True" if free is True else "RDSK_NATIVE_PATH=all", k, None, n0, n50)
        return
    d = path_speeds(m, q0)
    if d is None:  # arm unknown: treated as a contact path
        _path_note(m, "arm unknown: as it is", k, None, n0, n50)
        return
    fast = d >= PATH_FAST
    i, n = 0, len(fast)
    while i < n:  # slow runs shorter than SLOW_RUN count as fast
        if bool(fast[i]):
            i += 1
            continue
        j = i
        while j < n and not bool(fast[j]):
            j += 1
        if float(d[i:j].sum()) < SLOW_RUN:
            fast[i:j] = True
        i = j
    if bool(fast.all()):
        m.traj = resample(m.traj, q0, k)  # fast throughout: exactly v5.0
        _path_note(m, "fast throughout: sped up", k, d, n0, n50)
    elif bool(fast.any()):
        pts = [q0] + list(m.traj)
        steps = [float((torch.as_tensor(pts[i + 1]) - torch.as_tensor(pts[i])).abs().max()) for i in range(len(pts) - 1)]
        kf = max(1.0, min(k, Q_STEP_MAX / max(max(steps), 1e-9)))  # the same joint-step cap as resample()
        m.traj = resample_var(m.traj, q0, [kf if bool(f) else 1.0 for f in fast])
        _path_note(m, "fast stretches sped up, slow ones as they are", k, d, n0, n50)
    else:
        _path_note(m, "slow throughout: as it is", k, d, n0, n50)


def traj_done(m, q, done):
    if done or m.i < len(m.traj):
        return done
    return settled(m, q, m.traj[-1])


# ------------------------------------------------------------------ holds
def hold_prepare(m, q, grip, n):
    """First step of a Hold: where it holds (continuity) and whether it is a trimmable settle hold."""
    m._n_ready = True
    end = last_end(m)
    m._trim = (n is not None and n <= HOLD_N_MAX and end is not None and end["normal"] and not end.get("after_grip", False)
               and abs(float(end["grip"]) - float(m.grip)) < 1e-6)
    m._min_t = 1 if unloaded(m.grip, grip) else int(math.ceil(0.5 * n)) if n else 1
    m._last = None
    return start_q(m, q)


def hold_trim(m, q):
    """A settle hold may end now: the arm is still and where it is held."""
    ok = False
    if m._trim and m.t >= m._min_t and m._last is not None and m.q is not None:
        c = ctx_of(m)
        ok = c is not None and float((q - m._last).abs().max()) < HOLD_DQ and tcp_mm(c[1], q, m.q) < HOLD_MM
    m._last = q.clone()
    return ok


# ------------------------------------------------------------------ Cartesian tracks
def _ang(Ra, Rb):
    D = np.asarray(Ra, dtype=np.float64).T @ np.asarray(Rb, dtype=np.float64)
    return math.acos(max(-1.0, min(1.0, (np.trace(D) - 1) / 2)))


def nativize(Track):
    """-> a drop-in subclass of a script's Cartesian servo class (constructor and result attributes unchanged); Track itself when
    RDSK_NATIVE is off."""
    if not ENABLED:
        return Track

    class NativeTrack(Track):
        __doc__ = "SuperMimic-native " + (Track.__doc__ or "")
        s1_native = True

        def _init_native(self):
            self._n_free = self.what in FREE_TRACK
            self._plan = None
            self._legacy = not self._n_free
            self._i = -1
            self._r_prev, self._q_prev = None, None
            self._e0, self._e_n = 0.0, 0
            self._blocked = 0
            self._v_step = self.v

        # ---- S1
        @property
        def s1_mode_v3(self):
            return "progressive" if self._legacy else "track"

        def peek(self, H):
            if not hasattr(self, "_legacy"):
                return []
            if not self._legacy and self._plan:
                n = len(self._plan)
                return [self._plan[min(self._i + 1 + k, n - 1)] for k in range(H)]
            # contact law: the same joint step again until the goal (first-order continuation of the re-anchored servo)
            if self._r_prev is None or self._q_prev is None:
                return []
            step = self._r_prev - self._q_prev
            left = max(self.left / max(self.v, 1e-6), self.ang / max(self.v_rot, 1e-6)) if math.isfinite(self.left) else 0.0
            n_more = max(0, int(math.ceil(left)) - 1)
            return [self._r_prev + step * min(k + 1, n_more) for k in range(H)]

        # ---- helpers
        def _lag_mm(self, q):
            if self._r_prev is None:
                return 0.0
            return tcp_mm(self.arm, self._r_prev, q)

        def _held_up(self, q):
            """Held up and still at this reading (fast stall exit)."""
            if self._q_prev is None or float((q - self._q_prev).abs().max()) >= STALL_DQ:
                return False
            res = s1_residual_mm(self)
            if res is not None:
                return res > max(s1_contact_mm() or SOFT_LO_MM, 500.0 * self._v_step)
            return self._lag_mm(q) - self._e0 > 600.0 * self._v_step

        def _baseline(self, q):
            if self._e_n < 2 and self._r_prev is not None:  # the lag of the first steps: on hardware a sag, not a contact
                self._e0 = max(self._e0, self._lag_mm(q))
                self._e_n += 1

        def _plan_free(self, q, grip):
            from .motion import densify, slerp_R

            k = factor(self.grip, grip, self)
            v_c, w_c = self.v * k, self.v_rot * k
            self._v_step = v_c
            lim = min(Q_STEP_MAX, self.v_joint * k)
            q0 = start_q(self, q)
            p0, R0 = self.arms.fk(self.arm, q0)
            p0, R0 = p0.cpu().numpy().astype(np.float64), R0.cpu().numpy().astype(np.float64)
            L = float(np.linalg.norm(self.p_goal - p0))
            A = _ang(R0, self.R_goal)
            S = max(L / max(v_c, 1e-9), A / max(w_c, 1e-9))
            fr, s, sp, a = [], 0.0, 0.0, 1.0 / RAMP
            while S > 1e-6 and s < S - 1e-9 and len(fr) < 2000:
                rem = S - s
                sp = min(1.0, sp + a, math.sqrt(2 * a * rem))
                s = min(S, s + max(sp, 1e-3))
                fr.append(s / S)
            qs, qp = [], q0
            for j, f in enumerate(fr):
                p = p0 + (self.p_goal - p0) * f
                R = slerp_R(R0, self.R_goal, f)
                qn, ok = self.arms.follow(self.arm, torch.tensor(p, dtype=torch.float32), torch.tensor(R, dtype=torch.float32), qp,
                                          iters=60 if j == len(fr) - 1 else 25)
                if not ok or not bool(torch.isfinite(qn).all()):
                    break
                qs.append(qn)
                qp = qn
            if not qs and fr:  # cannot even start along the line: upstream's servo
                self._legacy = True
                return
            try:
                self._plan = densify(q0, qs, lim) if qs else [q0]
            except ValueError:
                self._legacy = True
                return
            pe, Re = self.arms.fk(self.arm, self._plan[-1])
            off = float(np.linalg.norm(pe.cpu().numpy().astype(np.float64) - self.p_goal))
            self._tail = len(qs) < len(fr) or off > 0.5 * self.tol or _ang(Re.cpu().numpy(), self.R_goal) > 0.5 * self.rot_tol
            self._r_prev = q0

        def step(self, q, grip):
            if not hasattr(self, "_legacy"):
                self._init_native()
                if self._n_free:
                    self._plan_free(q, grip)
            if self._legacy:
                return self._step_contact(q, grip)
            return self._step_free(q, grip)

        def _step_contact(self, q, grip):
            """Upstream's re-anchored law exactly, plus the fast stall exit."""
            self._baseline(q)
            target, cmd, done = Track.step(self, q, grip)
            if not done:
                self._blocked = self._blocked + 1 if self._held_up(q) else 0
                if self._blocked >= STALL_N:
                    self.stalled = True
                    target, done = q, True
            self._r_prev, self._q_prev = torch.as_tensor(target, dtype=torch.float32).clone(), q.clone()
            return target, cmd, done

        def _step_free(self, q, grip):
            if self._i >= len(self._plan) - 1 and self._tail:  # the plan ends short of the goal (IK): upstream's servo for the rest
                self._legacy = True
                return self._step_contact(q, grip)
            self.t += 1
            p, R = self.arms.fk(self.arm, q)
            p, R = p.cpu().numpy().astype(np.float64), R.cpu().numpy().astype(np.float64)
            dist = float(np.linalg.norm(self.p_goal - p))
            ang = _ang(R, self.R_goal)
            self.left, self.ang = dist, ang
            cur = self._plan[max(0, min(self._i, len(self._plan) - 1))]
            if dist < self.tol and ang < self.rot_tol:
                self.reached = True
                return cur, self.grip, True
            score = dist + 0.05 * ang
            if score < self.best - 0.0005:
                self.best, self.best_t = score, self.t
            elif self.t - self.best_t >= self.stall:
                self.stalled = True
                return q, self.grip, True
            if self.t >= self.cap:
                return cur, self.grip, True
            self._baseline(q)
            self._blocked = self._blocked + 1 if self._held_up(q) else 0
            if self._blocked >= STALL_N:
                self.stalled = True
                return q, self.grip, True
            res = s1_residual_mm(self)
            paused = (res > SOFT_HI_MM) if res is not None else (self._lag_mm(q) - self._e0 > max(2000.0 * self._v_step, PAUSE_MM))
            if not paused or self._i < 0:
                self._i = min(self._i + 1, len(self._plan) - 1)
            ref = self._plan[self._i]
            self._r_prev, self._q_prev = ref.clone(), q.clone()
            return ref, self.grip, False

    NativeTrack.__name__ = NativeTrack.__qualname__ = "Native" + Track.__name__
    return NativeTrack
