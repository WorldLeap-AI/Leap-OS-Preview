"""Dragging a brush that lies on the table, the way the official human demonstrations sweep with it.

There the hand points down with the handle across its fingers, the working part beyond it. A stroke goes along the hand's closing
axis, square to the row of bristles; to bring things sideways the hand is turned about the vertical first, so that the row is again
square to where it goes (a row dragged askew lets things slide along it and round its end). The hand may also be rolled a little
about the brush's own long axis, the bristles trailing, and held lower than where the upright brush would just touch.

plan_drag is rdskills.tooluse.plan_drag_laid with, per leg, a turn of the hand about the vertical and a roll about the tool's axis
(0 everywhere = that function).
"""

import math

import numpy as np
import torch

from .. import calib
from ..motion import densify

TZ = calib.TABLE_Z


def _np(R):
    return np.asarray(R.cpu().numpy() if hasattr(R, "cpu") else R, dtype=np.float64)


def _rot(axis, ang):
    k = np.asarray(axis, dtype=np.float64)
    k = k / np.linalg.norm(k)
    K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return np.eye(3) + math.sin(ang) * K + (1.0 - math.cos(ang)) * (K @ K)


def plan_drag(arms, arm, q_now, tool, R_v, R_hand, legs, back_xy, lim=0.06, min_clear=0.004, half=0.012, roll_step_deg=4.0, yaw_step_deg=5.0):
    """Move a tool that lies on the table without lifting it. legs: [(xy, metres per control step, press, roll, yaw)]: the middle of
    the working edge goes to xy; along the leg the hand's height, roll and yaw change evenly from the leg before's to this leg's.
    press (m): how far below 'the edge just touches the table' the hand is held (negative: the edge carried above the table).
    roll (rad): the hand turned about the tool's own (horizontal) axis so that the working edge lies towards back_xy (2,) from the
    handle: on a stroke away from back_xy the edge then trails.
    yaw (rad): the hand (and the tool with it) turned about the vertical, counter-clockwise seen from above; the middle of the
    working edge stays where the leg puts it. A leg to the point where the edge already is turns in place.
    tool, R_v, R_hand: as for tooluse.plan_drag_laid (R_v: the unleaned rotation the tool model belongs to; R_hand: the hand's).
    -> (joint path, number of legs completed, info). The path is cut where the hand cannot follow."""
    R_v, R_h = _np(R_v), _np(R_hand)
    a_w = R_v @ np.asarray(tool.axis, dtype=np.float64)
    a_w[2] = 0.0
    a_w /= np.linalg.norm(a_w)
    off0 = R_v @ np.asarray(tool.edge, dtype=np.float64)
    back = np.asarray(back_xy, dtype=np.float64)[:2]
    sgn = 1.0 if float(((_rot(a_w, 0.1) @ off0) - off0)[:2] @ back) > 0 else -1.0
    up = np.array([0.0, 0.0, 1.0])

    def pose(roll, press, yaw):
        M = _rot(up, yaw) @ _rot(a_w, sgn * roll)
        off = M @ off0
        return M @ R_h, off, TZ - press - off[2]

    q0 = torch.as_tensor(q_now, dtype=torch.float32)
    p_now, _ = arms.fk(arm, q0)
    p_now = _np(p_now)
    cur = np.array([p_now[0] + off0[0], p_now[1] + off0[1]])  # where the middle of the edge is now (the hand upright, not turned)
    roll, yaw, press = 0.0, 0.0, float(TZ - off0[2] - p_now[2])
    q, traj, done, why = q0, [], 0, None
    for xy, st, press1, roll1, yaw1 in legs:
        a = np.asarray(xy, dtype=np.float64)
        d = a - cur
        n = max(1, int(math.ceil(float(np.linalg.norm(d)) / st)), int(math.ceil(abs(math.degrees(roll1 - roll)) / roll_step_deg)),
                int(math.ceil(abs(math.degrees(yaw1 - yaw)) / yaw_step_deg)), int(math.ceil(abs(press1 - press) / 0.012)))
        seg, qs, good = [], q, True
        for i in range(1, n + 1):
            f = i / n
            R, off, z = pose(roll + (roll1 - roll) * f, press + (press1 - press) * f, yaw + (yaw1 - yaw) * f)
            e = cur + d * f
            qn, okf = arms.follow(arm, torch.tensor([e[0] - off[0], e[1] - off[1], z], dtype=torch.float32), torch.tensor(R, dtype=torch.float32), qs, iters=40)
            if not okf or float((qn - qs).abs().max()) > 0.5:
                good = False
                break
            qs = qn
            seg.append(qn)
        if not good:
            why = "leg %d of %d out of reach at %s" % (done + 1, len(legs), np.round(e, 3).tolist())
            break
        if seg and not bool(arms.clear(arm, torch.stack(seg), table_margin=min_clear - 0.008, half=half, static=False).all()):
            why = "leg %d of %d: hand too low" % (done + 1, len(legs))
            break
        traj += seg
        q, cur, roll, yaw, press = qs, a, roll1, yaw1, press1
        done += 1
    info = {"legs": done, "of": len(legs), "points": len(traj), "why": why, "fingers_up": round(float(-off0[2]), 3)}
    return (densify(q0, traj, lim) if traj else []), done, info
