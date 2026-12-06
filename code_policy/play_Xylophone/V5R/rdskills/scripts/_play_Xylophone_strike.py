"""Holding a striker by its handle and striking a row of targets with its head (play_Xylophone).

Adapted from an earlier mesh-based expert's general pieces (tool hold, grasp choice scored by downstream reach, dip-and-lift planner);
everything about the scene comes from perception (_play_Xylophone_see): the ball's centre, the handle's direction, the balance point,
the keys' top faces.

Grasp (ToolHold): the fingers close across the handle at a point g from the ball's centre; the hand points down, possibly leaning by
beta about its closing axis (this brings the wrist back towards the arm's base: more reach).
In the hand (InHand): a two-finger pinch across a round handle is a hinge about the closing axis; a tool held off its balance point
can swing about it, and so can a head pressed onto something. So the tool's pose in the hand is kept as the ball's centre and the pinch
point in the hand frame, updated from RGB before the next stroke. The wrist reverses the downstroke immediately and
lifts the ball clear before moving to the next key.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import math

import numpy as np
import torch

from .. import calib
from ..cameras import triangulate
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
        frames = self.info.get("strike_frames")
        if frames is None:
            return hand_rot(wrap(psi+self.dpsi), beta).numpy().astype(np.float64)
        c, s = math.cos(psi), math.sin(psi)
        yaw = np.array([[c,-s,0],[s,c,0],[0,0,1]])
        return yaw @ frames[beta]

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
        if "strike_frames" in self.info:
            return list(self.info["strike_frames"])
        betas = np.radians(np.arange(-60.0, 60.01, 2.5))
        el = np.degrees([self.elev(psi, b) for b in betas])
        out = []
        for w in want_deg:
            k = int(np.argmin(np.abs(el - w)))
            if abs(el[k] - w) <= tol_deg and not any(abs(betas[k] - o) < 1e-6 for o in out):
                out.append(float(betas[k]))
        return out


def brace_for_stroke(ih, arms, opening):
    """Choose wrist twists whose palm and crossbeam clear the measured ball at impact."""
    shaft = ih.hdir()
    jaw = np.array([0.,1.,0.]) - shaft*shaft[1]
    jaw /= np.linalg.norm(jaw)
    local = np.column_stack((shaft,jaw,np.cross(shaft,jaw)))
    body = arms.hand_pts.numpy().copy()
    body[:4,1] = np.sign(body[:4,1])*(calib.gap_of_reading(opening)+calib.FINGER_THICK)/2
    radii = arms.hand_rad.numpy()
    frames = {}
    for degrees in (55,45,65,35,25):  # [src:hand-set] Steeper handle inclinations reduce the lateral moment from a strike.
        tilt = math.radians(degrees)
        axis = np.array([math.cos(tilt),0,math.sin(tilt)])
        normal = np.array([-math.sin(tilt),0,math.cos(tilt)])
        best = None
        for twist in (0,30,-30,50,-50,130,-130,150,-150,180):  # [src:hand-set] Try both pad orientations at several wrist twists.
            a = math.radians(twist)
            side = normal*math.cos(a) + np.cross(axis,normal)*math.sin(a)
            rot = np.column_stack((axis,side,np.cross(axis,side))) @ local.T
            clearance = np.min((body-ih.b) @ rot[2]-radii)+ih.r
            # [src:common-sense] Prioritize clearing the surface, then let the closing direction support the impact.
            score = (clearance >= ih.r/2, abs(side[2]), clearance)
            if best is None or score > best[0]:
                best = score, rot
        frames[tilt] = best[1]
    return replace(ih, info={**ih.info,"strike_frames":frames,"hand_samples":body})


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
            handle_rise = math.radians(55.0 if "strike_frames" in ih.info else 30.0)  # [src:rl] Steeper supported handle inclination chosen in whole-row trials.
            cost = abs(el - handle_rise) + 1.5 * max(0.0, -el)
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
    if not out:
        # [src:common-sense] When the inferred balance point is inside the head,
        # use the nearest exposed shaft that gives both fingers room to close.
        spans = [(lo,hi)] if st.stand is None else [
            (lo,min(hi,st.stand[0]-finger-margin)),
            (max(lo,st.stand[1]+finger+margin),hi)]
        out = sorted((float(np.clip(st.g,left,right)) for left,right in spans if left<=right),
                     key=lambda value: abs(value-st.g))
    return out


def pickup_lean_error(candidate):
    """Deviation from the supported leaning pickup, mirrored about the handle."""
    hold = candidate["hold"]
    # [src:rl] This pickup lean retained the tool in the whole-row trials.
    return abs(hold.s * hold.beta - math.radians(35))


def pickup_rank(candidate):
    """Compare feasible pickups consistently within one arm and across both."""
    return -candidate["n"], not candidate["vis"], pickup_lean_error(candidate), candidate["cost"]


def preferred_pickup(candidate, count):
    return candidate["n"] == count and candidate["vis"] and pickup_lean_error(candidate) == 0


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
    for c in sorted(out, key=lambda trial: (pickup_lean_error(trial), trial["cost"])):
        c["vis"], c["ball_px"] = ball_visible(arms, c["ih"])
        braced = brace_for_stroke(c["ih"], arms, calib.reading_for(2*st.r_handle))
        c["n"] = reach_count(arms, arm, c["up"][-1], braced, targets)
        if best is None or pickup_rank(c) < pickup_rank(best):
            best = c
        if c["n"] >= len(targets) and c["vis"]:
            break
    if best is not None:
        h = best["hold"]
        best["info"] = {"arm": arm, "g_cm": round(100 * h.g, 2), "s": h.s, "beta_deg": round(math.degrees(h.beta)), "tipz_mm": round(1000 * h.tipz, 1),
                        "n_reach": best["n"], "of": len(targets), "clear": best["clear"], "cands": len(out), "tried": tried,
                        "ball_seen": best["vis"], "ball_px": best["ball_px"]}
    return best


# ------------------------------------------------------------------------------------------------------------- strikes


def visible_instrument_surface(points, keys):
    """Index the observed solid below the coloured faces to protect the hand near the wooden frame."""
    from scipy.spatial import cKDTree
    if not keys:
        return None
    cloud = np.asarray(points)
    width = np.median([key.width for key in keys])
    crest = max(key.top for key in keys)
    # [src:hand-set] Keep the support up to the playing surface, allowing a fraction of a measured bar width.
    good = np.isfinite(cloud).all(axis=1) & (cloud[:,2]>=TZ) & (cloud[:,2]<crest+.25*width)
    return cKDTree(cloud[good]) if np.any(good) else None


def key_clear_poses(arms, arm, ih, spots, zs, prev, max_poses, keys, surface=None):
    """Try a roll about the held shaft when a calibrated hand part would enter a visible face."""
    if keys and len(spots)>1:
        # [src:common-sense] The same bar can also be played on the opposite side of its centre.
        spots = [*spots, tuple(2*np.asarray(spots[0])-spots[-1])]
    choices = []
    for i, xy in enumerate(spots):
        for rank, (psi,beta) in enumerate(_poses(ih,arm,*xy,*prev)[:max_poses]):
            choices.append((rank,i,xy,psi,beta,ih.rot(psi,beta)))
    if not keys:
        return [(i,xy,psi,beta,rot) for rank,i,xy,psi,beta,rot in choices]
    key_centres = np.array([k.centre for k in keys])
    along = np.array([k.along for k in keys])
    across = np.column_stack([along[:,1],-along[:,0]])
    half_w = np.array([k.width for k in keys])/2
    half_l = np.array([k.length for k in keys])/2
    tops = np.array([k.info.get("hull_top") or k.top for k in keys])
    body = ih.info["hand_samples"] - ih.b
    # [src:hand-set] Inner spheres of the calibrated near-field model allow for housing and pad rounding.
    core = arms.hand_rad.numpy()[:,None]/2
    # [src:hand-set] Search small symmetric wrist twists before considering a larger one.
    angles = np.radians([0,12,-12,24,-24,40,-40])
    x,y,z = ih.hdir()
    skew = np.array([[0.,-z,y],[z,0.,-x],[-y,x,0.]])
    rolls = np.eye(3) + np.sin(angles)[:,None,None]*skew + (1-np.cos(angles))[:,None,None]*(skew@skew)
    rotations = np.array([c[-1] for c in choices])[:,None] @ rolls
    origins = np.array([[*c[2],zs] for c in choices])
    points = (body @ rotations.swapaxes(-1,-2)) + origins[:,None,None,:]
    offset = points[:,:,:,None,:2]-key_centres
    dx = np.abs((offset*across).sum(axis=-1))-half_w
    dy = np.abs((offset*along).sum(axis=-1))-half_l
    height = points[:,:,:,None,2]
    dz = np.maximum(height-tops, TZ-height)
    # [src:model] Euclidean distance outside a rectangular solid and signed depth inside.
    outside = np.sqrt(np.maximum(dx,0)**2 + np.maximum(dy,0)**2 + np.maximum(dz,0)**2)
    gaps = (outside + np.minimum(0,np.maximum(np.maximum(dx,dy),dz)) - core).min(axis=(-1,-2))
    if surface is not None:
        # [src:model] Fingers and housing must also clear the instrument's visible supporting frame.
        distance,_ = surface.query(points.reshape(-1,3),workers=1)
        hull_gap = (distance.reshape(points.shape[:-1])-core[:,0]).min(axis=-1)
        gaps = np.minimum(gaps,hull_gap)
    ranked = []
    for j,(rank,i,xy,psi,beta,rot) in enumerate(choices):
        safe = np.flatnonzero(gaps[j]>=0)
        roll = int(safe[0]) if len(safe) else int(np.argmax(gaps[j]))
        # Preserve a good nominal swing. If blocked, prefer a close heading and another spot on the same face.
        priority = (not len(safe), max(0.,-gaps[j,roll]), rank, abs(angles[roll]), i)
        ranked.append((priority, (i,xy,psi,beta,rotations[j,roll])))
    return [pose for _,pose in sorted(ranked,key=lambda v:v[0])]


def plan_go(arms, arm, q_now, ih, target, prev=(None, None), v=0.016, lim=0.07, first=False, max_poses=30, keys=(), surface=None):
    """From where the hand is to above the target (the ball's centre at the target's hover height over the spot), turning the hand on
    the way; the straight descent onto the key from there must be solvable too. -> dict(go, psi, beta, xy, R, zs, zh) or None."""
    p, R0 = arms.fk(arm, q_now)
    p = p.numpy().astype(np.float64)
    spots, zs, zh = _spots(target)
    choices = key_clear_poses(arms, arm, ih, spots, zs, prev, max_poses, keys, surface)
    for si, (x, y), psi, beta, R in choices:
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
    for si, (x, y), psi, beta, R in choices:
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


def plan_stroke(arms, arm, q_now, ih, xy, zs, R):
    """Follow a vertical downstroke and retrace it to the starting hover."""
    travel = 0.032  # [src:rl] Three descending commands over the usual observed travel did better than four in whole-row trials.
    joint_limit = 0.24  # [src:hand-set] Allow a brisk wrist motion during the short stroke.
    p, _ = arms.fk(arm, q_now)
    p = p.numpy().astype(np.float64)
    bottom = ih.tcp((xy[0], xy[1], zs), R)
    # Divide the whole stroke evenly so the final command has the same travel as its neighbours.
    length = float(np.linalg.norm(bottom - p))
    if not np.isfinite(length):
        return [], False
    spacing = length / max(1, math.ceil(length / travel)) if length else travel
    down, ok = line_traj(arms, arm, q_now, p, bottom, R, v=spacing * (1 + 1e-9), lim=joint_limit)
    return down + down[-2::-1] + [q_now], ok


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
    right one. Only +-span_deg is searched, and of the turns that fit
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
    if abs(phi) < math.radians(2.5):  # [src:hand-set] Ignore small apparent rotations in the pickup wrist image.
        info["used"] = False
        return ih, info
    info["used"] = True
    return ih.turn(phi), info

def calibrate_disc(ih, rot, tcp, cam, reading):
    """Use the first in-hand wrist view as the metric reference for subsequent views."""
    if not reading.get("seen"):
        return ih
    _, _, depth = cam.project(tcp + rot @ ih.b)
    if not np.isfinite(depth) or depth <= 0 or not np.isfinite(reading["r_px"]) or reading["r_px"] <= 0:
        return ih
    ref = reading["r_px"] * depth / cam.K[0]
    u, v = reading["uv"]
    bias = ih.b - rot.T @ (cam.backproject(depth, u, v) - tcp)
    return replace(ih, info={**ih.info, "disc_radius":ref, "disc_bias":bias})


def locate_by_radius(ih, rot, tcp, views, lab):
    """Measure the sphere independently in the holding wrist frame; the camera is fixed to the hand."""
    predicted = tcp + rot @ ih.b
    cam,rgb,mask = views[0]
    got = ball_in_image(cam,rgb,lab,predicted,mask)
    if got is None:
        return ih, "no disc"
    u,v,radius,area,_ = got
    ref = ih.info.get("disc_radius",ih.r)
    depth = cam.K[0]*ref/radius
    local = rot.T@(cam.backproject(depth,u,v)-tcp) + ih.info.get("disc_bias",0.0)
    span = np.linalg.norm(ih.grip-ih.b)
    measured_span = np.linalg.norm(local-ih.grip)
    if abs(measured_span-span) > 2*ih.r:  # [src:hand-set] Reject a coloured face which would put the ball far off its shaft.
        return ih, "inconsistent shaft"
    if area > 1.4*math.pi*radius**2:  # [src:common-sense] A disc joined to the key below covers much more than its fitted circle.
        return ih, "joined silhouette"
    return replace(ih,b=local), "wrist radius"


def locate_multiview(ih, rot, tcp, views, lab):
    """Relocate the observed sphere while the holding wrist is above a key."""
    predicted = tcp + rot @ ih.b
    found = []
    for cam, rgb, mask in views:
        disc = ball_in_image(cam, rgb, lab, predicted, mask)
        if disc is None:
            continue
        u, v, radius, _, _ = disc
        _, _, depth = cam.project(predicted)
        if depth <= 0:
            continue
        expected = ih.r * cam.K[0] / depth
        if not 0.75 < radius/expected < 1.3:  # [src:measured] Reuse the grasp-time silhouette size gate.
            continue
        found.append((cam, (u, v), cam.rays(u, v)))
    best = None
    for index, (left, lp, lr) in enumerate(found):
        for right, rp, rr in found[index+1:]:
            angle = np.linalg.norm(np.cross(lr,rr))
            if angle < 0.25:  # [src:common-sense] Reject almost parallel sight lines.
                continue
            point, error = triangulate([left,right], [lp,rp])
            if error > ih.r / 3 or np.linalg.norm(point-predicted) > 3*ih.r:  # [src:hand-set] Require agreement within the visible ball and a nearby continuation.
                continue
            if best is None or error/angle < best[0]:
                best = error/angle, point
    if best is not None:
        return replace(ih, b=rot.T@(best[1]-tcp)), 'stereo'
    # When only one camera sees it, the grasp constrains the sphere to rotate around the pinch.
    for cam, pixel, ray in found:
        pinch = tcp + rot @ ih.grip
        to_pinch = pinch-cam.pos
        along = float(ray@to_pinch)
        disc = np.linalg.norm(ih.b-ih.grip)**2 - np.linalg.norm(to_pinch-along*ray)**2
        if disc < 0:
            continue
        candidates = [cam.pos+t*ray for t in (along+math.sqrt(disc),along-math.sqrt(disc)) if t>0]
        if candidates:
            point = min(candidates,key=lambda x:np.linalg.norm(x-predicted))
            if np.linalg.norm(point-predicted) <= ih.r:  # [src:hand-set] Use a smaller continuity gate for one view.
                return replace(ih, b=rot.T@(point-tcp)), 'one view'
    return ih, 'no consistent view'


def locate_held_head(ih, rot, tcp, views, lab):
    estimate, source = locate_multiview(ih, rot, tcp, views, lab)
    if source == 'stereo':
        return estimate, source
    if 'disc_radius' in ih.info:
        radial, method = locate_by_radius(ih, rot, tcp, views, lab)
        if method == 'wrist radius':
            return radial, method
    return estimate, source


def wrist_circle(rgb, colour, reference_px, near):
    """Find a curved rim in the holding wrist image, including when part is outside the image."""
    import cv2
    # [src:hand-set] Half-resolution rim search. The perspective diameter can grow substantially after impact.
    small = cv2.resize(rgb, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(small, cv2.COLOR_RGB2LAB).astype(np.float32)
    grey = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_RGB2GRAY), (5,5), 1)
    # [src:hand-set] Hough vote thresholds and minimum disc separation, selected on wrist images.
    circles = cv2.HoughCircles(grey, cv2.HOUGH_GRADIENT, 1, max(8, reference_px / 3),
                               param1=75, param2=16, minRadius=max(6, int(reference_px*.3)),
                               maxRadius=int(reference_px*1.75))  # [src:measured] Visible wrist diameters in the deep-stroke trial spanned more than 2x in some clips.
    if circles is None:
        return None
    yy, xx = np.ogrid[:small.shape[0], :small.shape[1]]
    delta = lab - np.asarray(colour)
    # [src:measured] Match the pickup detector's relative luminance weighting.
    distance = np.sqrt((delta[...,0]/3)**2 + delta[...,1]**2 + delta[...,2]**2)
    choices = []
    theta = np.linspace(0, 2*np.pi, 96, endpoint=False)  # [src:hand-set] Sample the rim at regular angles.
    unit_x, unit_y = np.cos(theta), np.sin(theta)
    gx = cv2.Sobel(grey, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(grey, cv2.CV_32F, 0, 1)
    for rank,(u,v,rad) in enumerate(circles[0]):
        # [src:measured] In the steep holding poses, the wrist-image displacement across the shaft stayed below five pixels.
        if abs(2*u+.5-near[0]) > max(8, .22*reference_px):
            continue
        if np.hypot(2*u-near[0], 2*v-near[1]) > 4 * reference_px:  # [src:measured] Limit jumps beyond the visible ball diameter.
            continue
        ring = (xx-u)**2+(yy-v)**2
        # [src:hand-set] Choose concentric inner and outer samples clear of the rim.
        disc = ring < (.85*rad)**2
        surround = (ring > (1.04*rad)**2) & (ring < (1.22*rad)**2)
        if not disc.any() or not surround.any():
            continue
        # [src:hand-set] Require the learned ball colour inside, and a boundary separating it from the background.
        # [src:hand-set] Require enough colour support and contrast against the surrounding ring.
        fraction = float(np.mean(distance[disc] < 42))
        if fraction > .48 and fraction - np.mean(distance[surround] < 42) > .20:
            separation = fraction - float(np.mean(distance[surround] < 42))
            # [src:hand-set] Prefer a complete contour and a consistent interior, with the Hough vote order breaking ties.
            strength = np.zeros_like(theta)
            for dr in (-2, 0, 2):  # [src:hand-set] Allow a narrow band around the downsampled edge.
                x = np.round(u+(rad+dr)*unit_x).astype(int)
                y = np.round(v+(rad+dr)*unit_y).astype(int)
                inside = (x>=0)&(x<grey.shape[1])&(y>=0)&(y<grey.shape[0])
                strength[inside] = np.maximum(strength[inside], abs(gx[y[inside],x[inside]]*unit_x[inside]+gy[y[inside],x[inside]]*unit_y[inside]))
            # [src:hand-set] Combine gradient support, colour separation and the detector's vote order.
            support = np.mean(strength[strength>0] > 45) if np.any(strength>0) else 0
            # [src:hand-set] Weight colour contrast, rim support and vote rank in image units.
            score = separation + .2*fraction + .7*support - .02*min(rank,12)
            choices.append((score, (2*u+.5, 2*v+.5, 2*rad)))
    return max(choices)[1] if choices else None


def circle_in_hand(ih, rot, tcp, views, lab, previous=None):
    reference = ih.info.get("circle_reference")
    if reference is not None:
        cam, rgb, _ = views[0]
        _, v, _ = cam.project(tcp + rot @ ih.b)
        near = (reference[3], v)
        circle = shared_wrist_rim(rgb, previous, lab, reference[0], reference[3])
        method = "two wrist frames"
        if circle is None:
            circle = wrist_circle(rgb, lab, reference[0], near)
            method = "wrist rim"
        if circle is not None:
            u, v, r = circle
            depth = reference[1] / r
            local = rot.T @ (cam.backproject(depth,u,v)-tcp) + reference[2]
            return replace(ih,b=local), method
    return locate_held_head(ih,rot,tcp,views,lab)


def tracked_circle(anchor, rot, tcp, views, lab, unstruck, previous):
    """Track the opposing wrist-image arcs of the ball; corroborate larger changes in the grasp."""
    if unstruck:
        return anchor, "pickup estimate"
    limit = 1.25 * anchor.r  # [src:hand-set] Wrist-image centre shifts exceeding this many observed ball radii need independent corroboration.
    reference = anchor.info.get("arc_reference")
    if reference is not None:
        cam, image, _ = views[0]
        _, v, _ = cam.project(tcp + rot @ anchor.b)
        near = (reference[3], v)
        arc = shaft_circle(image, lab, reference[0], near)
        if arc is not None:
            centre = rot.T @ (cam.backproject(reference[1]/arc[2], arc[0], arc[1])-tcp) + reference[2]
            if np.linalg.norm(centre-anchor.b) <= limit:
                return replace(anchor,b=centre), "shaft arcs"
            chord = shaft_rim(image, lab, reference[0], near)
            if chord is None:
                chord = wrist_circle(image, lab, reference[0], near)
            if chord is not None and np.linalg.norm(np.asarray(arc)-chord) <= arc[2]/4:
                # [src:hand-set] Resolve a large shift only with agreement on both the centre and the width.
                return replace(anchor,b=centre), "corroborated shaft arcs"
    estimate, method = circle_in_hand(anchor, rot, tcp, views, lab, previous)
    if np.linalg.norm(estimate.b-anchor.b) <= limit:
        return estimate, method
    alternative, source = locate_held_head(anchor, rot, tcp, views, lab)
    if np.linalg.norm(alternative.b-anchor.b) <= limit:
        return alternative, source
    # [src:hand-set] Require independent centre estimates to agree to a fraction of the observed radius.
    if source == "stereo" and np.linalg.norm(alternative.b-estimate.b) < anchor.r/3:
        return alternative, source
    return anchor, "retain previous grasp estimate"


def shared_wrist_rim(rgb, previous, colour, reference_px, u_reference):
    """The ball stays in the wrist image while the keys move behind it during travel."""
    import cv2
    if previous is None:
        return None
    def foreground(view):
        lab = cv2.cvtColor(view, cv2.COLOR_RGB2LAB).astype(np.float32)
        delta = lab - np.asarray(colour)
        delta[...,0] /= 3  # [src:measured] Downweight illumination changes, as in the initial ball detector.
        return (np.linalg.norm(delta,axis=2) < 48).astype(np.uint8)  # [src:hand-set] Include the darker side of the observed ball.
    joint = foreground(rgb) & cv2.dilate(foreground(previous),np.ones((9,9),np.uint8))  # [src:hand-set] Tolerate small inter-view shifts.
    # [src:hand-set] Close small gaps in the foreground outline.
    joint = cv2.morphologyEx(joint,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
    contours,_ = cv2.findContours(joint,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
    choices = []
    for contour in contours:
        if cv2.contourArea(contour) < .25*math.pi*reference_px**2:  # [src:hand-set] Exclude marks much smaller than the pickup view.
            continue
        pts = contour[:,0,:].astype(float)
        # [src:hand-set] Ignore a narrow strip of clipped contour at the image border.
        pts = pts[(pts[:,0]>2)&(pts[:,0]<rgb.shape[1]-3)&(pts[:,1]>2)&(pts[:,1]<rgb.shape[0]-3)]
        if len(pts)<24:  # [src:hand-set] Require a substantial visible outline.
            continue
        u,v,r = _circle_fit(pts)
        for _ in range(2):  # [src:hand-set] Trim intersecting key edges and highlight contours.
            residual = np.abs(np.hypot(pts[:,0]-u,pts[:,1]-v)-r)
            # [src:hand-set] Retain the closest three quarters of the outline when refitting.
            keep = residual <= np.quantile(residual,.75)
            u,v,r = _circle_fit(pts[keep])
        # [src:hand-set] Reject lateral or scale changes implausible for a rim in the holding wrist.
        if abs(u-u_reference) > .25*reference_px or not .55*reference_px < r < 3.5*reference_px:
            continue
        residual = np.abs(np.hypot(pts[:,0]-u,pts[:,1]-v)-r)
        fit = np.mean(residual < max(2., .045*r))  # [src:hand-set] Require a circular outside edge across most of the visible profile.
        # [src:hand-set] Require most outline points to support the fitted circle.
        if fit > .68:
            choices.append((fit,(u+.5,v+.5,r)))
    return max(choices)[1] if choices else None


def shaft_rim(rgb, colour, reference_px, near):
    """Fit the ball's left and right boundaries on rows crossing the projected shaft."""
    import cv2
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    delta = lab - np.asarray(colour)
    delta[...,0] /= 3  # [src:measured] The lit and shaded halves differ mainly in lightness.
    foreground = (np.linalg.norm(delta,axis=2) < 52).astype(np.uint8)  # [src:hand-set] Preserve the darker coloured rim.
    foreground = cv2.morphologyEx(foreground,cv2.MORPH_CLOSE,np.ones((9,9),np.uint8))
    ref_x = int(np.clip(round(near[0]),1,rgb.shape[1]-2))
    ys, widths, centres = [], [], []
    for y in range(1,rgb.shape[0]-1,3):  # [src:hand-set] Each sampled row contributes one pair of edges.
        line = foreground[y]
        if not line[ref_x]:
            continue
        left = np.flatnonzero(line[:ref_x]==0)
        right = np.flatnonzero(line[ref_x+1:]==0)
        if len(left)==0 or len(right)==0:
            continue
        lo, hi = int(left[-1]), int(ref_x+1+right[0])
        w, x = .5*(hi-lo), .5*(hi+lo)
        # [src:hand-set] Accept chords centred near the measured shaft over the working scale range.
        if .25*reference_px < w < 3.5*reference_px and abs(x-ref_x) < max(6,.17*reference_px):
            ys.append(y); widths.append(w); centres.append(x)
    if len(ys) < 7:  # [src:hand-set] A barely visible sliver is insufficient.
        return None
    ys, widths, centres = map(np.asarray,(ys,widths,centres))
    # Each pair of rows defines a circle. Score the visible outline span and refit the supported rows.
    a,b = np.triu_indices(len(ys),1)
    # [src:hand-set] Separate support rows before estimating the curvature.
    usable = ys[b]-ys[a] > .45*reference_px
    a,b = a[usable],b[usable]
    if not len(a):
        return None
    v = (ys[b]**2+widths[b]**2-ys[a]**2-widths[a]**2)/(2*(ys[b]-ys[a]))
    radii = np.hypot(ys[a]-v,widths[a])
    # [src:hand-set] Gate fitted radii and centres against the pickup image.
    valid = (.55*reference_px < radii)&(radii < 3.5*reference_px)&(np.abs(v-near[1]) < 4*reference_px)
    if not valid.any():
        return None
    v,radii = v[valid],radii[valid]
    err = np.abs(np.hypot(ys[None,:]-v[:,None],widths)-radii[:,None])
    # [src:hand-set] Use a small pixel tolerance scaled to the projected radius.
    good = err < np.maximum(2.5,.045*radii[:,None])  # [src:hand-set] Pixel band around the curved outline.
    best = np.argmax(good.sum(axis=1))
    rows = good[best]
    # [src:hand-set] Require enough rows and vertical coverage to fit curvature.
    if rows.sum() < 7 or np.ptp(ys[rows]) < .65*radii[best]:
        return None
    y,w = ys[rows],widths[rows]
    slope,intercept = np.polyfit(y,w*w+y*y,1)
    v = .5*slope
    r = math.sqrt(max(0.,intercept+v*v))
    return float(np.median(centres[rows])+.5), float(v+.5), float(r)

def shaft_circle(rgb, colour, radius_px, centre):
    """Search for opposing arcs on either side of the measured shaft in the wrist image."""
    import cv2
    # [src:hand-set] Search coarsely at quarter resolution, then refine the visible arc at half resolution.
    picked = None
    for scale in (.25, .5):
        frame = cv2.resize(rgb,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
        lab = cv2.cvtColor(frame,cv2.COLOR_RGB2LAB).astype(np.float32)
        delta = lab - np.asarray(colour,dtype=np.float32)
        delta[:,:,0] /= 3  # [src:measured] Use the colour model established by the pickup detector.
        colour_dist = np.linalg.norm(delta,axis=2)
        h,w=colour_dist.shape
        u=centre[0]*scale
        if picked is None:
            # [src:hand-set] Allow the ball to move along the shaft projection and grow as it approaches the camera.
            v,r=np.meshgrid(np.arange(max(-radius_px*.3,centre[1]*scale-radius_px), min(h,centre[1]*scale+radius_px),1),
                            np.arange(max(4,radius_px*scale*.5), min(w/3,radius_px*scale*2.8),1), indexing='ij')
        else:
            v,r=np.meshgrid(picked[0]*scale+np.arange(-3,4),picked[1]*scale+np.arange(-3,4),indexing='ij')
        v,r=v.reshape(-1,1),r.reshape(-1,1)
        if not len(v):return None
        # [src:common-sense] Use both sides of the rim; skip the shaft at the bottom and the central specular highlights.
        # [src:hand-set] Sample both visible lateral arcs at regular angular intervals.
        angles=np.radians(np.arange(-65,66,10))
        dx=np.cos(angles)[None,:]; dy=np.sin(angles)[None,:]
        def indices(side,dr):
            xx=np.rint(u+side*(r+dr)*dx).astype(int)
            yy=np.rint(v+(r+dr)*dy).astype(int)
            return np.clip(yy,0,h-1),np.clip(xx,0,w-1)
        # [src:hand-set] Allow for the finite two-sided edge sample.
        valid=(v+(r+2)*dy>=0)&(v+(r+2)*dy<h-1)
        supports=[];inside_colour=[]
        for side in (-1,1):
            # [src:hand-set] Sample Lab gradients just inside and outside the predicted arc.
            inner=indices(side,-1.4);outer=indices(side,1.4)
            edge=np.linalg.norm(lab[outer]-lab[inner],axis=2)
            # [src:hand-set] Sample the interior away from the outer rim.
            inside=colour_dist[indices(side,-r*.25)]
            # [src:hand-set] Bound the contribution of one sharp background edge and require the inside to match the held object.
            supports.append(np.minimum(edge,90)/90)
            inside_colour.append(np.clip(1-inside/65,0,1))
        n=np.maximum(1,valid.sum(axis=1))
        strength=(np.minimum(*supports)*valid).sum(axis=1)/n
        colour_support=(.5*(inside_colour[0]+inside_colour[1])*valid).sum(axis=1)/n
        # [src:hand-set] A short isolated outline cannot identify a sphere.
        weight=np.minimum(1,n/(len(angles)*.65))
        # [src:hand-set] Combine edge and interior support before accepting an image candidate.
        score=weight*(strength+.45*colour_support)
        best=int(np.argmax(score))
        # [src:hand-set] Minimum combined, edge and colour confidence in image units.
        if score[best]<.32 or strength[best]<.12 or colour_support[best]<.22:return None
        picked=(float(v[best,0]/scale),float(r[best,0]/scale))
    return float(centre[0]),picked[0],picked[1]
