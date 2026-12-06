"""在抓取前，沿中转的实际运动参考检查手臂、夹持物与实测盒壁及翻盖。"""
import math

import numpy as np
import torch
from scipy.spatial import cKDTree


def cover(points, resolution):
    # [src:measured] Coarsen the measured hull and keep a bounding sphere for every occupied cell.
    cell = max(4 * resolution, np.finfo(float).eps)
    indices = np.floor(np.asarray(points) / cell)
    centres = (np.unique(indices, axis=0) + .5) * cell
    return centres, math.sqrt(3) * .5 * cell


def gap(tree, xyz, radii):
    distances = tree.query(xyz.reshape(-1, 3), workers=1)[0].reshape(xyz.shape[:-1])
    return float(np.min(distances - radii))


def reference(arms, plan, gain, line):
    _, p0, r0, q0 = plan.way[0]
    _, p1, r1, q1 = plan.way[1]
    same = np.allclose(np.asarray(r0), np.asarray(r1), atol=1e-4)
    # [src:hand-set] the carry's own line speed (13 mm a step times its gain) and joint-step cap, as the executor builds it
    motion = line(arms, plan.arm, q0, p0, p1, r0, 0., q1, v=.013 * gain, eased=True,
                  R1=None if same else r1, what='over', lim=min(.09, .05 * gain))
    if hasattr(motion, 'traj'):
        return torch.stack([q0, *motion.traj])
    # [src:measured] The stage executor falls back to its straight joint reference with a .05 rad step.
    n = max(1, math.ceil(float((q1-q0).abs().max()) / motion.v))
    return q0 + torch.linspace(0., 1., n+1, device=q0.device)[:, None] * (q1-q0)


def evaluate(arms, plan, joints, local_points, radius, wall_tree):
    positions, rotations, _ = arms.fk_batch(plan.arm, joints)
    body, radii = arms.body(plan.arm, joints, half=.5 * plan.g.cw)
    arm_gap = gap(wall_tree, body.cpu().numpy(), radii.cpu().numpy())
    cargo = local_points @ np.swapaxes(rotations.cpu().numpy(), 1, 2) + positions.cpu().numpy()[:, None]
    return arm_gap, gap(wall_tree, cargo, radius)


def choose(arms, options, est, walls, gain, line, audit=None):
    if not len(walls) or not len(est.points):
        return None
    tree = cKDTree(walls)
    points, radius = cover(est.points, est.res)
    # [src:hand-set] Account for the spaces between samples of the regular 15 mm wall mesh.
    margin = max(est.res, .015 / math.sqrt(2))
    seen = set()
    for _, plan in sorted(options, key=lambda opt: opt[0]):
        # [src:hand-set] Try three distinct reaches per spot before the outer search tries another spot.
        signature = (plan.arm, np.asarray(plan.way[0][3]).tobytes(), np.asarray(plan.way[1][3]).tobytes(),
                     np.asarray(plan.pos).tobytes(), float(plan.g.cw), plan.info['grip_turn'])
        if signature in seen:
            continue
        seen.add(signature)
        angle = math.radians(plan.info['grip_turn'])
        c, s = math.cos(angle), math.sin(angle)
        turn = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
        local = (points - plan.pos) @ turn.T @ np.asarray(plan.R)
        joints = reference(arms, plan, gain, line)
        arm_gap, cargo_gap = evaluate(arms, plan, joints, local, radius, tree)
        if audit is not None:
            audit.append([round(1000 * arm_gap), round(1000 * cargo_gap), round(1000 * margin, 1)])
        if min(arm_gap, cargo_gap) >= margin:
            plan.info['stage_clearance_mm'] = [round(1000 * v) for v in (arm_gap, cargo_gap)]
            plan.info['stage_options_checked'] = len(seen)
            return plan
        if len(seen) >= 3:
            break
    return None
