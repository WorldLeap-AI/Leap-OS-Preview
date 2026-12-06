"""sweep_blocks helper (p_sweep, 2026-12-02): rdskills.tooluse.plan_sweep_laid copied, with one change: the lowest height of the
fingers above the table once the brush lies (the library refuses below 0.02 m) is a parameter. Used only after the library's own
plan has refused for that reason, so it changes nothing in any episode the library could lay the brush in.
Why: with the hanging handover's take point moved to where the head camera sees the handle (REFIT_ALONG) the receiver now also holds
brushes that hang tilted; some of them are then held so that, laid, the fingers would be 12-17 mm above the table, and the episode
ended there ('the brush could not be laid down': development seed 302, C8 4, C9 2, C14 5 of 100, against V4R 1 and B0 0).
The hand's own collision check against the table (arms.clear, as in the library) still applies to every planned pose.
Not merged into the shared library."""
import math

import numpy as np
import torch

from .. import calib
from .. import tooluse as TU
from ..motion import densify

TZ = calib.TABLE_Z
HP_MIN = 0.010  # [src:hand-set] below the 12-17 mm such holds give; arms.clear guards contact with the table


def plan_sweep_laid_low(arms, arm, q_now, tool, R_v, towards, ell, start_xy, end_xy, press=0.003, step=0.008, lim=0.06, min_clear=0.004, half=0.012,
                    clear=0.035, up=True, n_arc=12, lean_deg=(0.0, 20.0, 35.0), lead=0.03, hp_min=HP_MIN):
    """One stroke with a hanging tool (see the note above): lay it down so that the middle of its working edge is at start_xy, drag it
    to end_xy (which must lie along the hand's closing axis from start_xy, within ~15 deg), lift it clear (up=False: leave it lying,
    e.g. to rest it; start_xy == end_xy: only lay it down). tool, R_v, ell: from laid_tool. If only the lift at the end is out of
    reach, the plan ends with the tool still lying (info["lifted"] False): move the arm away before the next stroke.
    lean_deg: the hand may lean about its own closing axis, wrist towards the robot (the tool hangs on that axis, so it lies the same
    whatever the lean; a leaning hand reaches further across the table). The least lean with a path is taken.
    lead: a hanging tool does not hang plumb: its working side is the heavier one, so its far end leads by about this much (m) in the
    direction the working side points. The hand therefore comes down that far BEHIND the touch-down point and arcs over the top of
    it; coming down straight above it, the tool lies down the other way round, working side up (held-out sweep_blocks).
    -> LaidSweep or None (plan_sweep_laid_low.why)."""
    R_v = np.asarray(R_v, dtype=np.float64)
    a, b_ = np.asarray(start_xy, dtype=np.float64), np.asarray(end_xy, dtype=np.float64)
    t = np.array([towards[0], towards[1]], dtype=np.float64)
    t /= np.linalg.norm(t)
    d = b_ - a
    L = float(np.linalg.norm(d))
    plan_sweep_laid_low.why = None
    if L > 1e-3 and abs(float(d @ R_v[:2, 1])) < math.cos(math.radians(15.0)) * L:
        plan_sweep_laid_low.why = "stroke not along the closing axis"
        return None
    off = R_v @ tool.edge  # from the TCP to the middle of the working edge, tool laid
    z = TZ - press - off[2]
    hp = z - TZ  # the fingers' height above the table with the tool laid
    if not hp_min < hp < ell - 0.01:  # (the library: 0.02)
        plan_sweep_laid_low.why = f"fingers would be {hp:.3f} m above the table (tool reaches {ell:.3f})"
        return None
    T0 = np.array([a[0] - off[0], a[1] - off[1], z])
    lh = math.sqrt(ell * ell - hp * hp)
    O = T0[:2] - t * lh  # where the tool's far end touches down
    hang_z = TZ + ell + clear
    phi0 = math.pi / 2 + math.asin(min(max(lead, 0.0), 0.5 * ell) / ell)  # the hand starts behind the touch-down point, the tool's end leading
    P0 = O + t * ell * math.cos(phi0)
    z0 = TZ + ell * math.sin(phi0)
    pts = [np.array([P0[0], P0[1], hang_z]), np.array([P0[0], P0[1], z0 + 0.012]), np.array([P0[0], P0[1], z0 + 0.003])]
    phi_end = math.asin(hp / ell)
    for k in range(1, n_arc + 1):
        phi = phi0 + (phi_end - phi0) * k / n_arc
        xy = O + t * ell * math.cos(phi)
        pts.append(np.array([xy[0], xy[1], TZ + ell * math.sin(phi)]))
    n_lay = len(pts)
    if L > 1e-3:
        n = max(2, int(math.ceil(L / step)))
        pts += [np.array([T0[0] + d[0] * i / n, T0[1] + d[1] * i / n, z]) for i in range(1, n + 1)]
    n_core = len(pts)
    if up:  # up and back along the stroke (the far end of a stroke is where the arm has least room above it)
        last = pts[-1]
        bk = -d / L if L > 1e-3 else np.zeros(2)
        pts += [np.array([last[0] + 0.05 * bk[0], last[1] + 0.05 * bk[1], last[2] + 0.5 * (hang_z - last[2])]),
                np.array([last[0] + 0.10 * bk[0], last[1] + 0.10 * bk[1], hang_z])]
    why = []
    k_axis = R_v[:, 1]
    for lean in lean_deg:
        th = math.radians(lean)
        Rl = TU._rot(k_axis, th) @ R_v
        if lean and Rl[1, 0] < 0:  # the fingers must tip AWAY from the robot (wrist towards it)
            Rl = TU._rot(k_axis, -th) @ R_v
        Rt = torch.tensor(Rl, dtype=torch.float32)
        q0, ok = arms.solve(arm, tuple(pts[0]), Rt, q_now, seeds=32, iters=60)
        if not ok:
            why.append("lean %d: start out of reach" % lean)
            continue
        q, traj, good, lifted = q0, [], True, up
        for k, p in enumerate(pts[1:]):
            qn, okf = arms.follow(arm, torch.tensor(p, dtype=torch.float32), Rt, q, iters=40)
            if not okf or (traj and float((qn - traj[-1]).abs().max()) > 0.5):
                if k + 1 >= n_core:  # only the lift at the end is out of reach: the stroke is still worth making (the caller retreats)
                    lifted = False
                    break
                why.append("lean %d: path not followable at point %d of %d (laying ends at %d)" % (lean, k + 1, len(pts) - 1, n_lay - 1))
                good = False
                break
            q = qn
            traj.append(q)
        if not good:
            continue
        if not bool(arms.clear(arm, torch.stack(traj), table_margin=min_clear - 0.008, half=half, static=False).all()):
            why.append("lean %d: hand too low" % lean)
            continue
        return TU.LaidSweep(arm, q0, densify(q0, traj, lim), Rt, {"fingers_up": round(hp, 3), "touch": np.round(O, 3).tolist(), "lay_pts": n_lay, "stroke": round(L, 3),
                                                                  "lean_deg": lean, "lifted": bool(lifted), "move": round(float((q0 - torch.as_tensor(q_now, dtype=torch.float32)).abs().max()), 2)})
    plan_sweep_laid_low.why = "; ".join(why)
    return None


