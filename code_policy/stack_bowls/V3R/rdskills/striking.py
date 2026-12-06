"""A tool held by its handle in a two-finger pinch: where its head is in the hand, and striking a row of targets with it.

In the hand (InHand): a pinch across a round handle is a hinge about the closing axis. The tool's pose in the hand is kept as the
head's centre (a ball here) and the pinch point in the hand's frame; turn(phi) is the same hold after the tool turned about the closing
axis through the pinch, head_up(dz, R) the turn that lifts the head by dz, leans(psi) the hand leans that keep the handle level or
rising towards the hand (as a person holds a mallet). ToolHold is the grasp it starts from (InHand.from_grasp(hold, st, psi), where
st is the caller's own measurement of the tool: st.head (head centre), st.point(g) (the point g along the handle), st.r_head).

Checking the hold with the hand's own wrist camera:
    got = striking.ball_in_image(cam, rgb, lab_ref, centre_w, self_mask)   # the head as a disc of its own colour -> (u, v, r_px, area, n) or None
    ih2, info = striking.measure_job(ih, R, tcp, cam, rgb, lab_ref, self_mask)   # worker-thread job; InHand corrected, or unchanged if unsure
Seen from the hand's own camera the head moves little and partly along the line of sight when the tool turns (about 2 px per degree),
and a far turn can fit as well as the right one: fit_turn searches only +-12 degrees, takes the fit nearest no turn, and measure_job
leaves the rigid hold alone below 2.5 degrees. In held-out truth the mallet did not swing measurably in the fingers, so this is a
safeguard, not a correction applied every time. (Updating the hinge model after every strike was tried and made things worse.)

Striking (planners only; they return joint waypoints for motion.Path):
    step = striking.plan_go(ctx.arms, arm, q_now, ih, target, prev=(psi, beta))   # target = (spots [(x, y), ...], z_strike, z_hover)
    # -> dict(go, psi, beta, spot, xy, R, zs, zh, how) or None: to above the spot with the hand turned on the way, such that the straight
    #    way down is solvable too; no straight line -> rise 5 cm, then a checked joint-space move (how == "joint")
    down, ok = striking.plan_down(ctx.arms, arm, q_now, ih, step["xy"], step["zs"], step["R"])   # straight down until the head is at zs
The head comes down onto the target's top face (z_strike a little into it, so that it really touches) and must rise well clear again
before it moves over the next one.

Merged 2026-11-11 from acct2-play_Xylophone (rdskills/scripts/_play_Xylophone_strike.py: BASES, wrap, ToolHold, _rot_y, InHand,
psi_options, _spots, _poses, plan_go, plan_down, _circle_fit, ball_in_image, fit_turn, measure_job), bodies unchanged; its line_traj
was a copy of insertion.line_traj and is imported from there.
Held-out simulation with the task's second version: s102 10-19 9/10, every strike on its key, the ball's bottom 0-3 mm into the key;
the version before it s102 0-9 8/10; the joint-space fallback of plan_go was used 0 times there (CPU unit test: 8/8 keys).
Not merged: the grasp choice (plan_grasp, grip_points, reach_count, ball_visible, _fingertips_low), which reads the task's own tool
measurement.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import math

import numpy as np
import torch

from . import calib
from .insertion import line_traj
from .kin import hand_rot
from .motion import densify

BASES = tuple((p[0], p[1]) for p in calib.ARM_BASE_POS)


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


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
