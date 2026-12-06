"""Hand poses for scripts/deposit_coin.py (its private helper): take a thin disc that stands upright in a slotted holder from above,
pass it from one hand to the other in the air, and lower it edge first into a slot.

Pure geometry and inverse kinematics from the robot model (calib, kin). Every scene quantity - where the disc and the slot are, the
disc's size, heights, headings - is a measurement the caller passes in; nothing here knows an asset, a layout or a task.

Hand frame (kin): columns = approach (link6 x), closing axis (link6 y), z6 = approach x closing. A disc held between the finger pads lies
in the hand's approach-z6 plane; the wrist camera sits on the +z6 side of the TCP in that same plane (calib.E_HOME), so it sees a held
disc edge-on and, below the hand, the line along which the disc will go down.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from .. import calib
from ..kin import frame_from_axes

TIP = calib.TIP  # fingertip beyond the TCP along the approach (robot model)
DOWN = np.array([0.0, 0.0, -1.0])

# where the hands meet for a handover: in front of the camera stand, between the arms, high above the table (a choice inside the
# robot's own workspace that both arms reach comfortably; held-out reachability: tasks_dev/deposit_coin/plan_check.py)
HAND_SPOTS = ((0.0, -0.17, 0.98), (0.0, -0.13, 0.98), (0.0, -0.21, 1.0), (0.0, -0.15, 0.94))
HAND_GAP = 0.005  # fingertip to fingertip at the handover (the taking hand's pads then cover the half of the disc the giver leaves free)
PRE_HAND = 0.045  # the taking hand comes in along its approach from this far back


def unit(v):
    v = np.asarray(v, dtype=np.float64)
    return v / max(float(np.linalg.norm(v)), 1e-12)


def wrap_half(a):
    """An undirected line's heading in (-pi/2, pi/2]."""
    a = (a + math.pi) % (2 * math.pi) - math.pi
    if a > math.pi / 2:
        a -= math.pi
    elif a <= -math.pi / 2:
        a += math.pi
    return a


def down_rot(psi, flip=False):
    """Hand straight down holding (or about to hold) a vertical disc whose plane runs along heading psi: closing axis = the disc's
    normal, z6 = +-(cos psi, sin psi, 0) (flip chooses the sign: the side the wrist camera is on)."""
    n = np.array([-math.sin(psi), math.cos(psi), 0.0]) * (-1.0 if flip else 1.0)
    return frame_from_axes(DOWN, n)


def level_rot(d, up_sign=1.0):
    """Hand level, approach along the horizontal unit d, closing axis horizontal across it, z6 = up_sign * (0, 0, 1)."""
    d = unit([d[0], d[1], 0.0])
    u = np.cross(np.array([0.0, 0.0, up_sign]), d)  # a x u = z6  ->  u = z6 x a
    return frame_from_axes(d, u)


def tcp(arms, arm, q):
    p, R = arms.fk(arm, q)
    return p.numpy().astype(np.float64), R.numpy().astype(np.float64)


def solve(arms, arm, pos, R, q_near, seeds=32, iters=60, obstacles=None, margin=0.015):
    q, ok = arms.solve(arm, tuple(float(v) for v in pos), torch.as_tensor(R, dtype=torch.float32), q_near, seeds=seeds, iters=iters)
    if ok and obstacles is not None and len(obstacles):
        ok = bool(arms.clear(arm, q[None], obstacles=obstacles, obstacle_margin=margin)[0])
    return q, bool(ok)


def joint_cost(q, q_ref):
    return float((torch.as_tensor(q) - torch.as_tensor(q_ref)).abs().max())


# ---------------------------------------------------------------------- taking the disc out of its holder


def grasp_height(disc, clear=0.0025, pads=0.0115, frac=0.62, pads_unseen=0.010):
    """Fingertip height for a top grasp of the disc: as deep as `pads` into it, but `clear` above the top of its holder.
    disc['measured_low']: the holder's top was measured (the disc's own pixels told from the holder's in a side view); otherwise
    z_low is only the lowest point of the silhouette and the grip takes the disc's top `pads_unseen` (at most `frac` of what is seen
    of it, never less than `clear` above z_low)."""
    if disc.get("measured_low"):
        return max(disc["z_low"] + clear, disc["z_top"] - pads)
    seen = max(disc["z_top"] - disc["z_low"], 0.0)
    return max(disc["z_low"] + clear, disc["z_top"] - min(pads_unseen, frac * seen))


def pick_frames(psi, flip, allow_tilt):
    vertical = down_rot(psi, flip)
    yield vertical
    if not allow_tilt:
        return
    # [src:hand-set] approach pitches to try when a vertical wrist would be out of reach.
    # Pitch in the disc plane so that the two pads still close across its faces.
    for degrees in (12., -12., 24., -24.):
        angle = math.radians(degrees)
        direction = math.cos(angle) * DOWN + math.sin(angle) * vertical[:, 2].numpy()
        yield frame_from_axes(direction, vertical[:, 1].numpy())


def plan_grasp(arms, arm, q_near, disc, hover=0.07, clear=0.0025, pads=0.011, obstacles=None, allow_tilt=False):
    """Top grasp of a vertical disc: hand straight down, closing across the disc's plane, TCP over the disc's centre.
    disc: dict(c=(x, y) centre of the disc in its plane, psi=plane heading, z_top, z_low (lowest seen point: where the holder hides it)).
    -> dict(arm, flip, R, pos, pre, q, q_pre, z_tip) with the pre-grasp `hover` above, or None."""
    z_tip = grasp_height(disc, clear, pads)
    tip = np.array([disc["c"][0], disc["c"][1], z_tip])
    for pitch_index, frames in enumerate(zip(pick_frames(disc["psi"], False, allow_tilt), pick_frames(disc["psi"], True, allow_tilt))):
        best = None
        for flip, R in zip((False, True), frames):
            pos = tip - TIP * R[:, 0].numpy() if pitch_index else np.array([disc["c"][0], disc["c"][1], z_tip + TIP])
            q, ok = solve(arms, arm, pos, R, q_near, obstacles=obstacles)
            if not ok:
                continue
            pre = pos + np.array([0.0, 0.0, hover])
            qp, okp = solve(arms, arm, pre, R, q)
            if not okp:
                continue
            cost = joint_cost(qp, q_near)
            if best is None or cost < best[0]:
                best = (cost, dict(arm=arm, flip=flip, R=R.numpy().astype(np.float64), pos=pos,
                                   pre=pre, q=q, q_pre=qp, z_tip=z_tip))
        if best is not None:
            return best[1]
    return None


def plan_hover(arms, arm, q_near, xy, z_tcp, psi, flips=(False, True), obstacles=None):
    """Hand straight down with its TCP at (xy, z_tcp), closing across heading psi: a look from above at what is under the hand.
    -> (q, R, flip) of the flip nearest q_near, or None."""
    best = None
    for flip in flips:
        R = down_rot(psi, flip)
        q, ok = solve(arms, arm, (xy[0], xy[1], z_tcp), R, q_near, obstacles=obstacles)
        if ok and (best is None or joint_cost(q, q_near) < best[0]):
            best = (joint_cost(q, q_near), q, R.numpy().astype(np.float64), flip)
    return None if best is None else best[1:]


# ---------------------------------------------------------------------- the disc in the hand


def held_in_hand(arms, arm, q, centre_world):
    """The disc's centre in the TCP frame (along the approach, the closing axis, z6) for a disc whose centre is at centre_world."""
    p, R = tcp(arms, arm, q)
    return R.T @ (np.asarray(centre_world, dtype=np.float64) - p)


def disc_world(arms, arm, q, c_hand):
    p, R = tcp(arms, arm, q)
    return p + R @ np.asarray(c_hand, dtype=np.float64)


# ---------------------------------------------------------------------- handing it over


def plan_handover(arms, giver, c_hand, q_g, q_t, spots=HAND_SPOTS, gap=HAND_GAP, pre=PRE_HAND, obstacles=None):
    """Both hands level, pointing at each other along x: the giving hand holds the disc by one edge with the disc in the vertical plane
    through that line, the taking hand closes on the other edge with its fingertips `gap` from the giver's.
    c_hand: the disc's centre in the giver's TCP frame. -> dict(spot, d, q_g, R_g, p_g, q_t, R_t, p_t, q_t_pre, p_t_pre) or None."""
    taker = 1 - giver
    d = np.array([1.0, 0.0, 0.0]) if giver == 0 else np.array([-1.0, 0.0, 0.0])  # from the giving hand towards the taking one
    for spot in spots:
        hc = np.asarray(spot, dtype=np.float64)
        best_g = None
        for up in (1.0, -1.0):
            Rg = level_rot(d, up).numpy().astype(np.float64)
            pg = hc - Rg @ np.asarray(c_hand, dtype=np.float64)  # the disc's centre at the spot
            qg, ok = solve(arms, giver, pg, Rg, q_g, obstacles=obstacles)
            if ok and (best_g is None or joint_cost(qg, q_g) < best_g[0]):
                best_g = (joint_cost(qg, q_g), qg, Rg, pg)
        if best_g is None:
            continue
        _, qg, Rg, pg = best_g
        tip_g = pg + d * TIP
        best_t = None
        for up in (1.0, -1.0):
            Rt = level_rot(-d, up).numpy().astype(np.float64)
            pt = tip_g + d * (gap + TIP)
            # same height of the approach axis as the giver's TCP: the disc's centre stays on the taker's axis too
            pt[1:] = pg[1:]
            qt, ok = solve(arms, taker, pt, Rt, q_t, obstacles=obstacles)
            if not ok:
                continue
            ppre = pt + d * pre
            qpre, okp = solve(arms, taker, ppre, Rt, qt)
            if not okp:
                continue
            c = joint_cost(qpre, q_t)
            if best_t is None or c < best_t[0]:
                best_t = (c, qt, Rt, pt, qpre, ppre)
        if best_t is None:
            continue
        _, qt, Rt, pt, qpre, ppre = best_t
        return dict(spot=hc, d=d, q_g=qg, R_g=Rg, p_g=pg, q_t=qt, R_t=Rt, p_t=pt, q_t_pre=qpre, p_t_pre=ppre)
    return None


# ---------------------------------------------------------------------- into the slot


def insert_rot(sigma, flip):
    """Hand straight down with z6 along the slot heading sigma (the held disc's plane then contains the slot's line)."""
    return down_rot(sigma, flip)


def plan_insert(arms, arm, q_near, c_hand, r, slot, depth=0.008, pre=0.06, obstacles=None, flips=(False, True)):  # [src:hand-set] depth: see steps.DEPTH
    """Hand straight down over the slot with the disc's plane along it: the disc's centre over the slot's middle, its lowest point
    `depth` below the slot's opening. slot: dict(c=(x, y, z) middle of the opening, sigma=heading). The disc's lowest point when
    the approach points down is its centre's height minus r (its plane is vertical).
    -> dict(flip, R, pos, q, pre_pos, q_pre, c_hand) or None."""
    best = None
    sc = np.asarray(slot["c"], dtype=np.float64)
    for flip in flips:
        R = insert_rot(slot["sigma"], flip).numpy().astype(np.float64)
        off = R @ np.asarray(c_hand, dtype=np.float64)  # TCP -> disc centre, in the world
        centre = np.array([sc[0], sc[1], sc[2] - depth + r])
        pos = centre - off
        q, ok = solve(arms, arm, pos, R, q_near, obstacles=obstacles)
        if not ok:
            continue
        pp = pos + np.array([0.0, 0.0, pre])
        qp, okp = solve(arms, arm, pp, R, q)
        if not okp:
            continue
        cost = joint_cost(qp, q_near)
        if best is None or cost < best[0]:
            best = (cost, dict(flip=flip, R=R, pos=pos, q=q, pre_pos=pp, q_pre=qp, c_hand=np.asarray(c_hand, dtype=np.float64)))
    return None if best is None else best[1]


def slot_look(arms, arm, q_near, slot_xy, z_top, sigma, height=0.14, obstacles=None):
    """Hand straight down over the slot, z6 along it (the wrist camera then looks along the slot from one end), TCP `height` above
    the top of the thing the slot is in. -> (q, R, flip) or None."""
    for h in (height, height + 0.04, height - 0.03):
        got = plan_hover(arms, arm, q_near, slot_xy, z_top + h, sigma, obstacles=obstacles)
        if got is not None:
            return got
    return None


def exposed_grasp(arms, arm, q_now, patch):
    """Reach the exposed edge with the pads closing normal to its observed plane."""
    options = []
    for normal in (patch["normal"], -patch["normal"]):
        rot = frame_from_axes(patch["approach"], normal)
        pos = patch["tip"] - TIP * rot[:, 0].numpy()
        q, ok = solve(arms, arm, pos, rot, q_now)
        # [src:hand-set] clear the lid on the way into the measured pinch.
        pre = pos - 0.035 * patch["approach"]
        if ok:
            qp, ok = solve(arms, arm, pre, rot, q)
        if ok:
            options.append(
                (joint_cost(qp, q_now), pos, rot.numpy().astype(np.float64), qp)
            )
    return min(options, key=lambda p: p[0])[1:] if options else None


def surface_grasp(arms, arm, q_now, shapes):
    for shape in shapes:
        grasp = exposed_grasp(arms, arm, q_now, shape)
        if grasp is not None:
            return (shape, *grasp)
    return None
