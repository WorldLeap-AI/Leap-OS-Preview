"""Confirm distinct slices through both visually measured slot mouths from two wrist positions."""
from itertools import product

import cv2
import numpy as np
import torch

from .. import calib, flat, seg, skills, two_hands
from ..cameras import robot_mask
from ..motion import JointMove


def slot_geometry(slot):
    return slot.c, slot.d, slot.half, slot.wide


def ray_enters(cam, points, slot):
    centre, along, half, wide = slot
    across = np.cross([0., 0., 1.], along)
    if cam.pos[2] <= centre[2]:
        return np.zeros(points.shape[:-1], dtype=bool)
    ray = points - cam.pos
    with np.errstate(divide='ignore', invalid='ignore'):
        fraction = (centre[2] - cam.pos[2]) / ray[..., 2]
    offset = cam.pos + fraction[..., None] * ray - centre
    return ((fraction > 0) & (fraction <= 1) &
            (np.abs(offset @ along) <= half) & (np.abs(offset @ across) <= wide / 2))


def passes_neighbor(cam, points, slot):
    centre, along, half, wide = slot
    axes = np.array([along, np.cross([0., 0., 1.], along), [0., 0., 1.]])
    origin = (cam.pos - centre) @ axes.T
    travel = (points - cam.pos) @ axes.T
    # [src:hand-set] Occlusion guard spans one opening width below the rim and one half-length above.
    low = np.array([-half, -wide / 2, -wide])
    high = np.array([half, wide / 2, half])
    with np.errstate(divide='ignore', invalid='ignore'):
        a, b = (low - origin) / travel, (high - origin) / travel
    # [src:hand-set] Numerical parallel-ray tolerance in metres.
    static = abs(travel) < 1e-9
    outside = static & ((origin < low) | (origin > high))
    entry = np.maximum(0., np.max(np.where(static, -np.inf, np.minimum(a, b)), axis=-1))
    leave = np.minimum(1., np.min(np.where(static, np.inf, np.maximum(a, b)), axis=-1))
    return (leave > entry) & ~outside.any(axis=-1)


def image_indices(cam, points):
    u, v, z = cam.project(points)
    # [src:hand-set] Keep a one-pixel interpolation guard at the image edge.
    valid = (z > 0) & (u >= 1) & (v >= 1) & (u < cam.W - 1) & (v < cam.H - 1)
    x = np.clip(np.floor(u).astype(int), 0, cam.W - 1)
    y = np.clip(np.floor(v).astype(int), 0, cam.H - 1)
    return y, x, valid


def distinct_masks(rgb, prompts):
    # [src:hand-set] Proposal score .12 follows the existing bread detector. The 40-pixel
    # minimum, .30 retained score and .72 duplicate overlap are fixed mask heuristics.
    detections = seg.segmenter().many(rgb, list(prompts), .12, 40)
    items = [(score, mask) for word in prompts for score, mask in zip(*detections[word]) if score >= .30]
    result = []
    for _, mask in sorted(items, key=lambda item: -item[0]):
        area = mask.sum()
        # Different prompts can produce the same instance, including nested outlines.
        if area and not any((old & mask).sum() > .72 * min(area, old.sum()) for old in result):
            result.append(mask)
    return result


def supported(views, slot, other):
    centre, along, half, width = slot
    # [src:hand-set] Sample depths every quarter tip length, five tracks across the central
    # half-width and 27 points along the central 78 percent of the measured opening.
    depths = np.arange(calib.TABLE_Z - centre[2], 0., calib.TIP / 4)
    if not len(depths):
        return {}
    z, y, x = np.meshgrid(depths, np.linspace(-.25, .25, 5) * width,
                           np.linspace(-.78, .78, 27) * half, indexing='ij')
    across = np.cross([0., 0., 1.], along)
    points = centre + x[..., None]*along + y[..., None]*across + z[..., None]*[0., 0., 1.]
    visible = np.ones(z.shape, dtype=bool)
    colors, cover = [], []
    for rgb, robot, cam, masks in views:
        iy, ix, valid = image_indices(cam, points)
        visible &= valid & ~robot[iy, ix] & ray_enters(cam, points, slot) & ~passes_neighbor(cam, points, other)
        # [src:hand-set] Local 5-pixel Gaussian, sigma 1.5 pixels, limits pixel aliasing.
        value = cv2.GaussianBlur(rgb, (5, 5), 1.5)[iy, ix].astype(float)
        colors.append(value - value.mean(axis=-1, keepdims=True))
        cover.append([mask[iy, ix] for mask in masks])
    # Compare local chromaticity across the two views at the same hypothesized surface.
    # [src:hand-set] Allow a mean chromatic difference of 15 levels on the 8-bit scale.
    visible &= np.abs(colors[0] - colors[1]).mean(axis=-1) < 15.
    choices = {}
    for i, first_mask in enumerate(cover[0]):
        for j, second_mask in enumerate(cover[1]):
            matched = visible & first_mask & second_mask
            length = np.zeros(z.shape[:2], dtype=int)
            longest = 0
            for column in matched.transpose(2, 0, 1):
                length = (length + 1) * column
                longest = max(longest, int(length.max()))
            # [src:calib] Require a continuous strip at least one finger-pad contact length.
            # 1.56 is the distance between the two ends of the sampled longitudinal grid, in half-lengths.
            sample_spacing = 1.56 * half / (z.shape[-1] - 1)
            if (longest - 1) * sample_spacing >= calib.PAD_H:
                choices[i, j] = longest
    return choices


def assign(choices):
    feasible = [(a, b) for a, b in product([None, *choices[0]], [None, *choices[1]])
                if a is None or b is None or (a[0] != b[0] and a[1] != b[1])]
    counts = [sum(value is not None for value in pair) for pair in feasible]
    largest = max(counts)
    winners = [pair for n, pair in zip(counts, feasible) if n == largest]
    return [all(pair[i] is not None for pair in winners) for i in (0, 1)]


def slot_obstacles(slots):
    # Bound the volume above the two visible mouths, including protruding slices.
    obstacles = []
    # [src:hand-set] Sample nine longitudinal sections and three transverse tracks, up to
    # one full opening length in height. Vertical spacing uses the calibrated tip length.
    for c, along, half, width in slots:
        across = np.cross([0., 0., 1.], along)
        for x, y, z in product(np.linspace(-half, half, 9), (-width/2, 0., width/2),
                               np.arange(0., 2*half + calib.TIP, calib.TIP)):
            obstacles.append(c + x*along + y*across + [0., 0., z])
    return np.asarray(obstacles)


def route_clear(arms, arm, q, targets, slots, housing=None):
    obstacles = slot_obstacles(slots)
    if housing is not None:
        box, top = housing
        centre, theta, length, width = box
        axis = np.array([np.cos(theta), np.sin(theta), 0.])
        cross = np.cross([0., 0., 1.], axis)
        # [src:calib] Cover the measured enclosure from the table to its top with
        # samples no farther apart than a fingertip extension.
        def samples(low, high):
            return np.linspace(low, high, 1 + int(np.ceil((high-low)/calib.TIP)))
        points = np.array([np.r_[centre, z] + x*axis + y*cross
                           for x,y,z in product(samples(-length/2,length/2), samples(-width/2,width/2), samples(calib.TABLE_Z,top))])
        obstacles = np.concatenate((obstacles.reshape(-1,3), points))
    origin = q[arm]
    for goal in targets:
        # [src:hand-set] Ten samples per joint-space leg for both clearance checks.
        steps = flat.line_samples(origin, goal, 10)
        if two_hands.path_gap(arms, arm, steps, [q[1-arm]]) < two_hands.MARGIN:
            return False
        if not bool(arms.clear(arm, torch.stack(steps), obstacles=obstacles).all()):
            return False
        origin = goal
    return True


def looks_inside(cam, slots):
    for slot in slots:
        c, along, half, width = slot
        # [src:hand-set] Half of 13 points in the central half-length must
        # be visible at a depth of half a measured half-length.
        points = c + np.linspace(-.5, .5, 13)[:, None]*half*along - [0., 0., .5*half]
        visible = image_indices(cam, points)[2] & ray_enters(cam, points, slot)
        if visible.mean() < .5:
            return False
    return True


def view_route(arms, rig, arm, q, first, slots, tried):
    centre = np.mean([s[0] for s in slots], axis=0)
    shift = min(s[2] for s in slots) * slots[0][1]
    tip, rotation = arms.fk(arm, first)
    # [src:hand-set] Translation proposals of one or 1.5 measured half-lengths in either direction.
    for scale in (1., -1., 1.5, -1.5):
        if scale in tried:
            continue
        # [src:hand-set] IK search budget of ten seeds and 48 iterations.
        goal, ok = arms.solve(arm, tip + torch.as_tensor(scale*shift, dtype=tip.dtype), rotation, first,
                              seeds=10, iters=48)
        if not ok:
            continue
        cameras = [rig.cam(arm, joint) for joint in (first, goal)]
        rays = [(cam.pos - centre) / np.linalg.norm(cam.pos - centre) for cam in cameras]
        # [src:hand-set] Ten degrees is the minimum separation between sight lines.
        if rays[0] @ rays[1] > np.cos(np.radians(10)):
            continue
        if all(looks_inside(cam, slots) for cam in cameras):
            for order in ([first, goal], [goal, first]):
                if route_clear(arms, arm, q, order + [q[arm]], slots):
                    return scale, order
    return None


def mouth_patch(view, slot):
    rgb, robot, cam = view[:3]
    c, along, half, width = slot
    # [src:hand-set] 133 by 77 samples cover the mouth and a surrounding reference ring.
    # Extents are 1.32 longitudinal and 1.9 transverse half-spans of the measured opening.
    x, y = np.meshgrid(np.linspace(-1.32, 1.32, 133), np.linspace(-1.9, 1.9, 77))
    across = np.cross([0., 0., 1.], along)
    points = c + x[..., None]*half*along + y[..., None]*width*.5*across
    u, v, depth = cam.project(points)
    maps = (u.astype('f'), v.astype('f'))
    pixels = cv2.remap(rgb, *maps, cv2.INTER_LINEAR)
    clear = cv2.remap((~robot).astype('uint8'), *maps, cv2.INTER_NEAREST).astype(bool)
    # [src:hand-set] Exclude points within 20 mm of the camera plane.
    return pixels, clear & (depth > .02), x, y


def matches_opening(before, after, slot):
    reference, clear_before, x, y = mouth_patch(before, slot)
    current, clear_after, _, _ = mouth_patch(after, slot)
    # [src:hand-set] Sample the central .82 by .72 fractional half-spans. Ring bounds
    # of 1.06..1.29, 1.4, 1.18..1.52 and .94 place alignment samples outside the opening.
    interior = (abs(x) < .82) & (abs(y) < .72)
    edge = (((abs(x) > 1.06) & (abs(x) < 1.29) & (abs(y) < 1.4)) |
            ((abs(y) > 1.18) & (abs(y) < 1.52) & (abs(x) < .94)))
    best = None
    # Register on the static housing; the interior cannot select its preferred alignment.
    # [src:hand-set] Search three pixels each way. At least 65 percent of the ring and
    # 75 percent of the interior must be observed. Rank alignment by ring residual quartile (75th percentile).
    for dy, dx in product(range(-3, 4), repeat=2):
        visible = np.roll(clear_before, (dy, dx), (0, 1)) & clear_after
        ring, inside = edge & visible, interior & visible
        if ring.sum() < .65*edge.sum() or inside.sum() < .75*interior.sum():
            continue
        delta = current.astype('f') - np.roll(reference, (dy, dx), (0, 1)).astype('f')
        delta -= np.median(delta[ring], axis=0)
        diff = abs(delta).mean(axis=-1)
        key = (float(np.percentile(diff[ring], 75)), abs(dx) + abs(dy))
        if best is None or key < best[0]:
            best = key, diff, ring, inside
    if best is None:
        return False
    _, diff, ring, inside = best
    # [src:hand-set] Threshold residuals at the ring 95th percentile with a 10-level floor.
    # Eight-connected regions represent coherent changes on the rectified pixel grid.
    noise = max(10., float(np.percentile(diff[ring], 95)))
    changed = ((diff > noise) & inside).astype('uint8')
    _, _, stats, _ = cv2.connectedComponentsWithStats(changed, 8)
    # Use the housing itself as a negative control for the largest coherent change.
    control = ((diff > noise) & ring).astype('uint8')
    _, _, control_stats, _ = cv2.connectedComponentsWithStats(control, 8)
    return stats[1:, cv2.CC_STAT_AREA].max(initial=0) <= control_stats[1:, cv2.CC_STAT_AREA].max(initial=0)


def mouth_coverage(view, slot):
    _, _, cam, masks = view
    c, along, half, width = slot
    across = np.cross([0., 0., 1.], along)
    # [src:hand-set] Rasterize the same central opening used by the comparison above
    # (33 by 13 samples, .82 and .72 of the two half-spans).
    x, y = np.meshgrid(np.linspace(-.82, .82, 33)*half, np.linspace(-.36, .36, 13)*width)
    iy, ix, valid = image_indices(cam, c + x[..., None]*along + y[..., None]*across)
    # Hidden mouth pixels cannot supply evidence for an empty opening.
    # [src:hand-set] Reject a view if the robot masks at least a quarter of the grid.
    if not valid.all() or view[1][iy, ix].mean() >= .25:
        return 1.
    return max((m[iy, ix].mean() for m in masks), default=0.)


def classify(views, slots, opening):
    choices = [supported(views, slot, slots[1-i]) for i, slot in enumerate(slots)]
    present = assign(choices)
    answer = ['occupied' if found else 'unknown' for found in present]
    centre = np.mean([s[0] for s in slots], axis=0)
    first = opening[2]
    def camera_error(view):
        observed = view[2]
        angle = np.arccos(np.clip((np.trace(observed.E[:3, :3].T @ first.E[:3, :3]) - 1.) / 2., -1., 1.))
        return np.linalg.norm(observed.pos-first.pos) + np.linalg.norm(centre-first.pos)*angle
    closest = min(views, key=camera_error)
    # [src:calib] The reference revisit allows up to one tip length of equivalent displacement.
    if camera_error(closest) <= calib.TIP:
        for i, slot in enumerate(slots):
            if not choices[i] and all(mouth_coverage(v, slot) == 0. for v in views):
                if matches_opening(opening, closest, slot):
                    answer[i] = 'empty'
    return answer


def wrist_view(ctx, arm):
    cam = ctx.wrist_cam(arm)
    rgb = ctx.rgb(skills.WR[arm]).copy()
    robot = robot_mask(cam, ctx.arms, ctx.q, shape=rgb.shape[:2]).astype(bool)
    return rgb, robot, cam


def inspect(ctx, toaster, ordered, tried, prompts):
    unobserved = ['unknown'] * len(ordered)
    # [src:hand-set] The existing normalized gripper threshold .3 separates open and closed commands.
    if toaster.opening_view is None or len(ordered) != 2 or min(map(float, ctx.grip)) < .3:
        return unobserved
    arm = toaster.arm
    first, opening = toaster.opening_view
    slots = [slot_geometry(slot) for slot in ordered]
    plan = yield from ctx.call(view_route, ctx.arms, ctx.rig, arm, ctx.q.clone(), first, slots, tried, pool='cpu')
    if plan is None:
        alternate = yield from ctx.call(alternate_route, ctx.arms, ctx.rig, ctx.q.clone(), slots, arm, tried, pool='cpu')
        if alternate is None:
            return unobserved
        arm, key, goals = alternate
    else:
        key, goals = plan
    tried.add(key)
    origin = ctx.q[arm].clone()
    views = []
    initial = ctx.rgb(skills.WR[arm]).copy()
    for goal in goals:
        if not (yield from ctx.call(route_clear, ctx.arms, arm, ctx.q.clone(), [goal], slots, pool='cpu')):
            break
        reason = yield from ctx.run({arm: JointMove(goal, 1., what='inspect slots')}, 'inspect slots')
        # [src:hand-set] Allow two frames to settle and require joint tracking within .04 rad.
        yield from ctx.steps(2)
        if reason or float((ctx.q[arm] - goal).abs().max()) > .04:
            break
        view = wrist_view(ctx, arm)
        if np.array_equal(view[0], views[-1][0] if views else initial):
            break
        masks = yield from ctx.call(distinct_masks, view[0], prompts)
        views.append((*view, masks))
    if (yield from ctx.call(route_clear, ctx.arms, arm, ctx.q.clone(), [origin], slots, pool='cpu')):
        yield from ctx.run({arm: JointMove(origin, 1., what='return from slots')}, 'return from slots')
    if len(views) != 2:
        return unobserved
    return (yield from ctx.call(classify, views, slots, opening, pool='cpu'))


def alternate_route(arms, rig, q, slots, previous_arm, tried):
    """Find a fresh top view of the measured mouths when the initial view has no return path."""
    centre = np.mean([s[0] for s in slots], axis=0)
    for arm in (1 - previous_arm, previous_arm):
        key = ('new wrist', arm)
        if key in tried:
            continue
        # [src:hand-set] Reuse the existing scene survey wrist heights, in metres.
        top = rig.plan_top_look(arm, centre, q[arm], heights=(.28, .32, .24, .36))
        if top is None:
            continue
        plan = view_route(arms, rig, arm, q, top['q'], slots, set())
        if plan is not None:
            return arm, key, plan[1]
    return same_end_route(arms, rig, q, slots, previous_arm, tried)


def same_end_route(arms, rig, q, slots, previous_arm, tried):
    """Look down both long openings from two distances beyond their nearer ends."""
    centre = np.mean([slot[0] for slot in slots], axis=0)
    half = min(slot[2] for slot in slots)
    obstacles = slot_obstacles(slots)
    for arm in (previous_arm, 1-previous_arm):
        if not route_clear(arms, arm, q, [q[arm]], slots):
            continue
        along = slots[0][1]
        if (np.asarray(calib.ARM_BASE_POS[arm]) - centre) @ along < 0:
            along = -along
        available = []
        # [src:hand-set] Heights used for scene survey. Try cameras over the near
        # section and beyond it, at .75, two and three measured half-lengths.
        for height, distance in product((.24, .28, .32, .20), (.75, 2., 3.)):
            pos = centre + distance*half*along + [0., 0., height]
            # [src:hand-set] Same ten IK seeds and 48 iterations as the original wrist pair.
            plan = rig.solve_view(arm, pos, centre, q[arm], seeds=10, iters=48, obstacles=obstacles)
            if plan is None:
                continue
            goal, _ = plan
            cam = rig.cam(arm, goal)
            if not looks_inside(cam, slots) or not route_clear(arms, arm, q, [goal], slots):
                continue
            ray = cam.pos-centre
            ray /= np.linalg.norm(ray)
            for best_height, best_distance, other, first in available:
                key = ('along opening', arm, best_height, best_distance, height, distance)
                # [src:hand-set] The original wrist-pair separation of ten degrees.
                if key in tried or ray @ other > np.cos(np.radians(10)):
                    continue
                if route_clear(arms, arm, q, [first, goal, q[arm]], slots):
                    return arm, key, [first, goal]
            available.append((height, distance, ray, goal))
    return None
