"""Holding a striker by its handle and striking a row of targets with its head (play_Xylophone).

Adapted from an earlier mesh-based expert's general pieces (tool hold, grasp choice scored by downstream reach, dip-and-lift planner);
everything about the scene comes from perception (_play_Xylophone_see): the ball's centre, the handle's direction, the balance point,
the keys' top faces.

Grasp (ToolHold): the fingers close across the handle at a point g from the ball's centre; the hand points down, possibly leaning by
beta about its closing axis (this brings the wrist back towards the arm's base: more reach).
In the hand (InHand): a two-finger pinch across a round handle is a hinge about the closing axis; a tool held off its balance point
can swing about it, and so can a head pressed onto something. So the tool's pose in the hand is kept as the ball's centre and the pinch
point in the hand's frame, checked by what the hand's own wrist camera sees after the lift (measure_job; in held-out truth the mallet
did not swing measurably, so only a clear turn changes it). Every strike chooses the hand's lean so that the handle is level or rises
towards the hand (as a person holds a mallet).
A strike: the head comes down onto the key's top face (pressed `press` into it: the head really touches the key) and rises again
well clear of it before it moves over the next key.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import math

import numpy as np
import torch

from .. import calib
from ..kin import hand_rot
from ..motion import densify, ease, slerp_R

TZ = calib.TABLE_Z
BASES = tuple((p[0], p[1]) for p in calib.ARM_BASE_POS)


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def line_traj(arms, arm, q0, p0, p1, R0, R1=None, v=0.012, v_end=None, end_len=0.015, lim=0.08, eased=False, iters=12):
    """Joint waypoints of a straight Cartesian line (rotation slerped to R1 if given), warm-started IK with few iterations, for a
    worker thread. -> (traj [q], ok). (A copy of insertion.line_traj, whose relative import of motion fails in the shared module.)"""
    p0, p1 = np.asarray(p0, dtype=np.float64), np.asarray(p1, dtype=np.float64)
    R0 = np.asarray(R0.cpu().numpy() if hasattr(R0, "cpu") else R0, dtype=np.float64)
    R1 = None if R1 is None else np.asarray(R1.cpu().numpy() if hasattr(R1, "cpu") else R1, dtype=np.float64)
    length = float(np.linalg.norm(p1 - p0))
    rot_len = 0.0
    if R1 is not None:
        D = R0.T @ R1
        rot_len = math.acos(max(-1.0, min(1.0, (np.trace(D) - 1) / 2))) * 0.08
    total = max(length, rot_len)
    v_end = v_end or v
    s, stops = 0.0, []
    while s < total:
        s += v_end if total - s <= end_len else v
        stops.append(min(s, total))
    if eased and len(stops) > 2:
        stops = list(total * ease(len(stops)))
    q, ok, traj = torch.as_tensor(q0, dtype=torch.float32), True, []
    for st in stops or [0.0]:
        f = st / max(total, 1e-9)
        p = p0 + (p1 - p0) * f
        R = R0 if R1 is None else slerp_R(R0, R1, f)
        q, good = arms.follow(arm, p, torch.tensor(R, dtype=torch.float32), q, iters=iters)
        if not good:
            q, good = arms.follow(arm, p, torch.tensor(R, dtype=torch.float32), q, iters=40)
        ok &= good
        traj.append(q)
    if lim:
        traj = densify(q0, traj, lim)
    return traj, bool(ok)


# ------------------------------------------------------------------------------------------------------------- the grasp


@dataclass
class ToolHold:
    arm: int
    g: float  # grip point: distance from the head's centre along the handle
    s: int  # which way round the closing axis lies (+1 / -1)
    tilt: float  # rise of the handle's end over the head (rad) when taken
    tipz: float  # TCP back from the handle axis along the approach
    beta: float = 0.0  # lean of the hand about its closing axis

    def a(self, psi):
        return wrap(psi + self.s * math.pi / 2)

    def rot(self, psi):
        return hand_rot(self.a(psi), self.beta)

    def approach(self, psi):
        return self.rot(psi)[:, 0].numpy().astype(np.float64)

    def tcp(self, tip, psi):
        ct, st = math.cos(self.tilt), math.sin(self.tilt)
        grip = np.array([tip[0] + self.g * ct * math.cos(psi), tip[1] + self.g * ct * math.sin(psi), tip[2] + self.g * st])
        return grip - self.tipz * self.approach(psi)


def _rot_y(phi):
    c, s = math.cos(phi), math.sin(phi)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


@dataclass
class InHand:
    """The tool in the hand, in the hand's frame (columns of the hand rotation: approach, closing axis, approach x closing)."""

    arm: int
    b: np.ndarray  # ball centre minus TCP
    grip: np.ndarray  # pinch point (on the handle's axis) minus TCP
    dpsi: float  # heading of the closing axis minus heading of the handle (ball -> end); fixed by the grasp
    r: float  # ball radius
    turned: float = 0.0  # how far it has turned in the fingers since the grasp (rad, about the closing axis)
    info: dict = field(default_factory=dict)

    @staticmethod
    def from_grasp(hold: ToolHold, st, psi):
        R = hold.rot(psi).numpy().astype(np.float64)
        at = hold.tcp(st.head, psi)
        gp = st.point(hold.g)
        return InHand(hold.arm, R.T @ (st.head - at), R.T @ (gp - at), wrap(hold.a(psi) - psi), st.r_head)

    def hdir(self):
        d = self.grip - self.b
        return d / max(np.linalg.norm(d), 1e-9)

    def rot(self, psi, beta):
        return hand_rot(wrap(psi + self.dpsi), beta).numpy().astype(np.float64)

    def elev(self, psi, beta):
        d = self.rot(psi, beta) @ self.hdir()
        return math.asin(max(-1.0, min(1.0, float(d[2]))))

    def tcp(self, ball, R):
        return np.asarray(ball, dtype=np.float64) - np.asarray(R, dtype=np.float64) @ self.b

    def turn(self, phi):
        """The same hold after the tool turned by phi about the closing axis through the pinch point."""
        b = self.grip + _rot_y(phi) @ (self.b - self.grip)
        return replace(self, b=b, turned=self.turned + phi)

    def head_up(self, dz, R):
        """The hold after the ball was pushed up by dz (world) with the hand at rotation R: the turn about the pinch that does that."""
        Rn = np.asarray(R, dtype=np.float64)
        z0 = float((Rn @ self.b)[2])
        best = (9.0, 0.0)
        for phi in np.radians(np.arange(-30.0, 30.01, 0.25)):
            z = float((Rn @ (self.grip + _rot_y(phi) @ (self.b - self.grip)))[2])
            e = abs(z - z0 - dz)
            if e < best[0]:
                best = (e, float(phi))
        return self.turn(best[1])

    def leans(self, psi, want_deg=(0.0, 10.0, 20.0, -5.0, 30.0, -10.0, 40.0), tol_deg=3.0):
        """Hand leans (about the closing axis) that give the handle the wanted rises (deg; + = its end higher than the ball), in that
        order of preference."""
        betas = np.radians(np.arange(-60.0, 60.01, 2.5))
        el = np.degrees([self.elev(psi, b) for b in betas])
        out = []
        for w in want_deg:
            k = int(np.argmin(np.abs(el - w)))
            if abs(el[k] - w) <= tol_deg and not any(abs(betas[k] - o) < 1e-6 for o in out):
                out.append(float(betas[k]))
        return out


def ball_visible(arms, ih):
    """Whether the hand's own wrist camera sees the ball with this hold: its centre in the upper part of the image, away from the
    fingers (they fill the lower middle of the image), and at most a third of it cut off by the image border. Static per hold: the
    camera is fixed to the hand. -> (bool, (u, v, r_px))."""
    C = arms.cam_in_tcp[ih.arm]  # camera pose in the TCP frame (hand-eye)
    p = np.linalg.inv(C) @ np.r_[ih.b, 1.0]  # the ball in the camera frame (OpenGL axes: looking down -z)
    if p[2] > -0.02:
        return False, None
    fx, fy, cx, cy = calib.WRIST_K
    u = cx + fx * p[0] / -p[2]
    v = cy - fy * p[1] / -p[2]
    r = fx * ih.r / -p[2]
    H, W = calib.IMAGE_SHAPE
    ok = (v < 0.45 * H) and (-0.35 * r < v) and (r < u < W - r)
    return bool(ok), (round(float(u), 1), round(float(v), 1), round(float(r), 1))


def psi_options(arm, x, y, prev=None):
    """Handle directions for a strike at (x, y): pointing from the head back towards this arm's base first (the reach grows), then
    +-20/40/60 deg; with a previous direction, the ones nearest to it first (less wrist turn between strikes)."""
    bx, by = BASES[arm]
    nat = math.atan2(by - y, bx - x)
    opts = [wrap(nat + math.radians(d)) for d in (0, 20, -20, 40, -40, 60, -60, 80, -80)]
    if prev is not None:
        opts.sort(key=lambda p: abs(wrap(p - prev)) + 0.3 * abs(wrap(p - nat)))
    return opts


def _spots(target):
    """A target is (spots, z_strike, z_hover): head positions (x, y) to try in order (the key's middle first, then points of its face
    nearer the robot)."""
    spots, zs, zh = target
    return [(float(x), float(y)) for x, y in spots], zs, zh


def _poses(ih, arm, x, y, psi_prev, beta_prev):
    """(psi, beta) for a strike at (x, y): handle headings by psi_options, leans by ih.leans. Order: the handle level or rising towards
    the hand first (an end lower than the ball is penalised most), then the least wrist motion from the previous strike."""
    out = []
    for psi in psi_options(arm, x, y, psi_prev):
        for beta in ih.leans(psi):
            el = ih.elev(psi, beta)
            cost = 1.5 * max(0.0, -el) + 0.4 * max(0.0, el - math.radians(5.0))
            if psi_prev is not None and beta_prev is not None:
                cost += 0.5 * abs(wrap(psi - psi_prev)) + 0.25 * abs(beta - beta_prev)
            out.append((cost, psi, beta))
    out.sort(key=lambda c: c[0])
    return [(p, b) for _, p, b in out]


def reach_count(arms, arm, q_start, ih, targets, k0=0, max_poses=10):
    """How many targets from k0 on, in order, this arm reaches with this hold (IK at the hover and the strike only)."""
    q, prev, n = q_start, (None, None), 0
    for j in range(k0, len(targets)):
        spots, zs, zh = _spots(targets[j])
        got = None
        for x, y in spots:
            for psi, beta in _poses(ih, arm, x, y, *prev)[:max_poses]:
                R = ih.rot(psi, beta)
                Rt = torch.tensor(R, dtype=torch.float32)
                q1, ok1 = arms.follow(arm, torch.tensor(ih.tcp((x, y, zh), R), dtype=torch.float32), Rt, q, iters=40 if n == 0 else 25)
                if not ok1:
                    continue
                q2, ok2 = arms.follow(arm, torch.tensor(ih.tcp((x, y, zs), R), dtype=torch.float32), Rt, q1, iters=20)
                if ok2:
                    got = (q2, (psi, beta))
                    break
            if got is not None:
                break
        if got is None:
            break
        q, prev = got
        n += 1
    return n


def _fingertips_low(arms, arm, traj):
    """Lowest fingertip height over a trajectory (the hand's model: fingertips TIP along the approach from the TCP)."""
    lo = 9.0
    for q in traj[:: max(1, len(traj) // 6)] + traj[-1:]:
        p, R = arms.fk(arm, q)
        tip = p.numpy() + calib.TIP * R[:, 0].numpy()
        lo = min(lo, float(tip[2]))
    return lo


def grip_points(st, finger=0.006, margin=0.006):
    """Where along the handle the fingers may close: the balance point first, then +-8 mm, -16 mm; never on the ball, never over
    what the handle lies on (st.stand), never past its end."""
    lo, hi = st.r_head + finger + margin, st.length - finger - 0.01
    out = []
    for off in (0.0, -0.008, 0.008, -0.016, 0.016):
        g = st.g + off
        if st.stand is not None and g + finger + margin > st.stand[0] and g - finger - margin < st.stand[1]:
            continue
        if lo <= g <= hi:
            out.append(g)
    if not out and st.stand is not None and st.stand[0] - finger - margin >= lo:
        out = [st.stand[0] - finger - margin]
    return out


def plan_grasp(arms, arm, q_now, st, targets, open_half=0.0225, pre_d=0.05, lift=0.05, lean_deg=(0, 20, 35, 50), obstacles=None, budget=60):
    """Grasps across the handle at the balance point (and nearby), straight down or leaning about the closing axis, both ways round.
    Feasible = pre-grasp, the descent and the lift all solvable, fingertips above the table, the fingers clear of other things.
    Among the feasible ones of the first group that has any: the one from which this arm then strikes the most targets
    (ties: the smaller lean, then the smaller joint move). -> dict (with "ih": the InHand at the grasp) or None."""
    psi = math.atan2(float(st.u[1]), float(st.u[0]))
    tilt = math.asin(max(-1.0, min(1.0, float(st.u[2]))))
    out, tried = [], 0
    for g in grip_points(st)[:3]:
        grip_pt = st.point(g)
        # fingertips just below the handle's axis, but clear of the table
        depth = max(0.0, min(st.r_handle + 0.0005, float(grip_pt[2]) - TZ - 0.003))
        tipz = calib.TIP - depth
        cands = []
        for b in lean_deg:
            for sign in ((1,) if b == 0 else (1, -1)):
                for s in (1, -1):
                    tried += 1
                    if tried > budget:
                        break
                    hold = ToolHold(arm, g, s, tilt, tipz, sign * math.radians(b))
                    R = hold.rot(psi)
                    at = hold.tcp(st.head, psi)
                    apr = hold.approach(psi)
                    pre = at - pre_d * apr
                    q_pre, ok = arms.solve(arm, tuple(pre), R, q_now, seeds=24, iters=50)
                    if not ok:
                        continue
                    down, okd = line_traj(arms, arm, q_pre, pre, at, R, None, v=0.012, v_end=0.005, end_len=0.02, lim=0.07)
                    if not okd:
                        continue
                    up, oku = line_traj(arms, arm, down[-1], at, at + np.array([0.0, 0.0, lift]), R, None, v=0.01, lim=0.05)
                    if not oku:
                        continue
                    if _fingertips_low(arms, arm, down) < TZ + 0.002:
                        continue
                    clear = True
                    if obstacles is not None and len(obstacles):
                        clear = bool(arms.clear(arm, torch.stack(down[-4:]), table_margin=-0.02, obstacles=obstacles, obstacle_margin=0.003, static=False,
                                                half=open_half).all())
                    cands.append({"hold": hold, "ih": InHand.from_grasp(hold, st, psi), "q_pre": q_pre, "pre": pre, "at": at, "R": R, "down": down, "up": up,
                                  "clear": clear, "cost": float((q_pre - torch.as_tensor(q_now, dtype=torch.float32)).abs().max())})
        if any(c["clear"] for c in cands):
            out = [c for c in cands if c["clear"]]
            break
        if cands and not out:
            out = cands  # nothing clear of the coarse obstacle shapes (they are fat): take the best anyway, marked
    best = None
    # the most keys reached; then a hold whose ball the hand's own camera sees (to measure how the tool sits after the lift);
    # then the least lean and the least motion
    key = lambda c: (-c["n"], not c["vis"], abs(c["hold"].beta), c["cost"])  # noqa: E731
    for c in out:
        c["vis"], c["ball_px"] = ball_visible(arms, c["ih"])
        c["n"] = reach_count(arms, arm, c["up"][-1], c["ih"], targets)
        if best is None or key(c) < key(best):
            best = c
        if c["n"] >= len(targets) and c["vis"] and c["hold"].beta == 0.0:
            break
    if best is not None:
        h = best["hold"]
        best["info"] = {"arm": arm, "g_cm": round(100 * h.g, 2), "s": h.s, "beta_deg": round(math.degrees(h.beta)), "tipz_mm": round(1000 * h.tipz, 1),
                        "n_reach": best["n"], "of": len(targets), "clear": best["clear"], "cands": len(out), "tried": tried,
                        "ball_seen": best["vis"], "ball_px": best["ball_px"]}
    return best


# ------------------------------------------------------------------------------------------------------------- strikes


def plan_go(arms, arm, q_now, ih, target, prev=(None, None), v=0.016, lim=0.07, first=False, max_poses=30):
    """From where the hand is to above the target (the ball's centre at the target's hover height over the spot), turning the hand on
    the way; the straight descent onto the key from there must be solvable too. -> dict(go, psi, beta, xy, R, zs, zh) or None."""
    p, R0 = arms.fk(arm, q_now)
    p = p.numpy().astype(np.float64)
    spots, zs, zh = _spots(target)
    for si, (x, y) in enumerate(spots):
        for psi, beta in _poses(ih, arm, x, y, *prev)[:max_poses]:
            R = ih.rot(psi, beta)
            hover = ih.tcp((x, y, zh), R)
            go, ok = line_traj(arms, arm, q_now, p, hover, R0, R, v=v, lim=lim, eased=first)
            if not ok:
                continue
            _, ok2 = arms.follow(arm, torch.tensor(ih.tcp((x, y, zs), R), dtype=torch.float32), torch.tensor(R, dtype=torch.float32), go[-1], iters=25)
            if not ok2:
                continue
            return {"go": go, "psi": psi, "beta": beta, "spot": si, "xy": (x, y), "R": R, "zs": zs, "zh": zh, "how": "line"}
    # no straight line from here: rise straight up first, then a joint-space move to a solution above the key (the arm may have to
    # change its configuration a lot for the far keys); the rise keeps the head clear of the keys during the joint move
    up = p + np.array([0.0, 0.0, 0.05])
    rise, okr = line_traj(arms, arm, q_now, p, up, R0, None, v=v, lim=lim)
    if not okr:
        rise = [torch.as_tensor(q_now, dtype=torch.float32)]
    for si, (x, y) in enumerate(spots):
        for psi, beta in _poses(ih, arm, x, y, *prev)[:max_poses]:
            R = ih.rot(psi, beta)
            Rt = torch.tensor(R, dtype=torch.float32)
            qh, okh = arms.solve(arm, tuple(ih.tcp((x, y, zh + 0.02), R)), Rt, rise[-1], seeds=32, iters=60)
            if not okh:
                continue
            q2, ok2 = arms.follow(arm, torch.tensor(ih.tcp((x, y, zh), R), dtype=torch.float32), Rt, qh, iters=30)
            if not ok2:
                continue
            _, ok3 = arms.follow(arm, torch.tensor(ih.tcp((x, y, zs), R), dtype=torch.float32), Rt, q2, iters=25)
            if not ok3:
                continue
            joint = densify(rise[-1], [qh, q2], 0.5 * lim)
            Q = torch.stack(joint)
            if not bool(arms.clear(arm, Q, table_margin=0.0, static=True).all()):
                continue
            return {"go": list(rise) + joint, "psi": psi, "beta": beta, "spot": si, "xy": (x, y), "R": R, "zs": zs, "zh": zh, "how": "joint"}
    return None


def plan_down(arms, arm, q_now, ih, xy, zs, R, v=0.016, v_end=0.006, lim=0.07):
    """From the hover straight down until the ball's centre is at zs (the hand keeps its rotation). -> (traj, ok)."""
    p, _ = arms.fk(arm, q_now)
    p = p.numpy().astype(np.float64)
    strike = ih.tcp((xy[0], xy[1], zs), R)
    return line_traj(arms, arm, q_now, p, strike, R, None, v=v, v_end=v_end, end_len=0.012, lim=lim)


# ------------------------------------------------------------------------------------------------------------- the ball in the hand


def _circle_fit(pts):
    """Least-squares circle through 2-D points -> (cx, cy, r)."""
    x, y = pts[:, 0], pts[:, 1]
    A = np.stack((x, y, np.ones_like(x)), 1)
    b = x * x + y * y
    c, *_ = np.linalg.lstsq(A, b, rcond=None)
    cx, cy = 0.5 * c[0], 0.5 * c[1]
    return float(cx), float(cy), float(math.sqrt(max(c[2] + cx * cx + cy * cy, 0.0)))


def ball_in_image(cam, rgb, lab_ref, centre_w, self_mask=None, win=0.05, max_dist=26.0):
    """The ball in an image (a disc of its own colour): pixels near `lab_ref` (median CIELAB of the ball seen before; lightness counts
    a third) within `win` m of where it should be; the largest such blob with its holes filled (highlights and print on the ball);
    a circle fitted to its outline, leaving out the image border and the hand's own pixels (the ball may be cut off there).
    -> (u, v, r_px, area, outline points used) or None."""
    import cv2

    u0, v0, d0 = cam.project(np.asarray(centre_w, dtype=np.float64)[None])
    if not d0[0] > 0.02:
        return None
    H, W = rgb.shape[:2]
    rad = int(win * cam.K[0] / float(d0[0]))
    winm = np.zeros((H, W), np.uint8)
    cv2.circle(winm, (int(round(float(u0[0]))), int(round(float(v0[0])))), max(rad, 8), 1, -1)
    lab = cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2LAB).astype(np.float32)
    d = lab - np.asarray(lab_ref, dtype=np.float32)
    dist = np.sqrt((d[..., 0] / 3.0) ** 2 + d[..., 1] ** 2 + d[..., 2] ** 2)
    m = (dist < max_dist) & (winm > 0)
    if self_mask is not None:
        m &= ~self_mask
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    nl, labi, st, _ = cv2.connectedComponentsWithStats(m, 8)
    if nl <= 1:
        return None
    k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    blob = (labi == k).astype(np.uint8)
    pad = np.pad(blob, 1)
    ff = pad.copy()
    cv2.floodFill(ff, np.zeros((H + 4, W + 4), np.uint8), (0, 0), 1)
    blob = (blob | (ff[1:-1, 1:-1] == 0)).astype(np.uint8)
    area = int(blob.sum())
    if area < 60:
        return None
    cs, _ = cv2.findContours(blob, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    P = np.concatenate([c[:, 0, :] for c in cs]).astype(np.float64)
    keep = (P[:, 0] > 2) & (P[:, 0] < W - 3) & (P[:, 1] > 2) & (P[:, 1] < H - 3)
    if self_mask is not None:
        near_self = cv2.dilate(self_mask.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        keep &= ~near_self[P[:, 1].astype(int), P[:, 0].astype(int)]
    P = P[keep]
    if len(P) < 20:
        return None
    cx, cy, r = _circle_fit(P)
    # the outline must be a circle: most of its points near the fitted one
    res = np.abs(np.hypot(P[:, 0] - cx, P[:, 1] - cy) - r)
    if float(np.median(res)) > max(2.0, 0.06 * r):
        return None
    return cx + 0.5, cy + 0.5, r, area, int(len(P))


def fit_turn(ih, R, tcp, cam, uv, span_deg=12.0, tol_px=4.0):
    """The turn about the closing axis (through the pinch) that puts the ball's centre where the image shows it. Seen from the hand's
    own camera the ball moves little and partly along the line of sight when it turns, so a turn far away can fit as well as the
    right one (held-out: -24.5 deg fitted where the truth shows no turn): only +-span_deg is searched, and of the turns that fit
    within tol_px of the best, the one nearest no turn is taken. -> (phi, px error)."""
    Rn = np.asarray(R, dtype=np.float64)
    phis = np.radians(np.arange(-span_deg, span_deg + 0.01, 0.25))
    errs = np.full(len(phis), 1e9)
    for i, phi in enumerate(phis):
        b = ih.grip + _rot_y(phi) @ (ih.b - ih.grip)
        u, v, d = cam.project((np.asarray(tcp, dtype=np.float64) + Rn @ b)[None])
        if d[0] > 0.02:
            errs[i] = math.hypot(float(u[0]) - uv[0], float(v[0]) - uv[1])
    ok = errs <= errs.min() + tol_px
    k = int(np.argmin(np.where(ok, np.abs(phis), 9.0)))
    return float(phis[k]), float(errs[k])


def measure_job(ih, R, tcp, cam, rgb, lab_ref, self_mask):
    """How the tool sits in the hand now, from the hand's own wrist image. -> (InHand (corrected, or unchanged if unsure), info)."""
    centre = np.asarray(tcp, dtype=np.float64) + np.asarray(R, dtype=np.float64) @ ih.b
    got = ball_in_image(cam, rgb, lab_ref, centre, self_mask)
    info = {"seen": got is not None}
    if got is None:
        return ih, info
    u, v, rpx, area, n_out = got
    phi, err = fit_turn(ih, R, tcp, cam, (u, v))
    u0, v0, d0 = cam.project(centre[None])
    r_pred = ih.r * cam.K[0] / max(float(d0[0]), 1e-3)
    info.update(uv=[round(u, 1), round(v, 1)], pred_uv=[round(float(u0[0]), 1), round(float(v0[0]), 1)], r_px=round(rpx, 1), r_pred_px=round(r_pred, 1),
                area=area, turn_deg=round(math.degrees(phi), 2), err_px=round(err, 1))
    # a sound fit: the blob is about the ball's size and a turn about the pinch explains where it is
    if err > 6.0 or not (0.75 < rpx / max(r_pred, 1e-3) < 1.3):
        info["used"] = False
        return ih, info
    if abs(phi) < math.radians(2.5):  # within what the grasp-time estimate is good for: keep the rigid hold
        info["used"] = False
        return ih, info
    info["used"] = True
    return ih.turn(phi), info
