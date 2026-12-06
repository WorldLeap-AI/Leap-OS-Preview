"""Resolve a small translation onto verified exterior normals while preserving the observed heading."""
import numpy as np

from .. import planar as PL, push as PU
from . import _push_distal, _push_outline, _push_support


def plan(arms, joints, shape, pressure, delta, height, depth, exterior, blocked, bias, tolerance):
    fit = _push_outline.fit(shape)
    if fit is None or fit["iou"] <= .88:  # [src:measured] use the same resolved exterior required for larger normal pushes
        return None
    polygon = _push_outline.corners(fit["dims"]) @ _push_outline.rot(fit["angle"]).T + fit["xy"]
    cushion = max(shape.res, .0015)  # [src:rl] settled lateral displacement of short normal pushes measured in wrist images

    single = np.linalg.norm(delta) <= 2*tolerance  # [src:measured] one visible footprint correction
    if single:
        bias = .007  # [src:rl] settled extra travel in wrist views of the smallest supported pushes
    spread = .0025  # [src:rl] axial variation measured around that short-stroke response

    def solve(pose, q, edge, outline):
        n = edge["direction"]
        if any(np.linalg.norm(edge["contact"]-point) < 2*PU.FINGER_W and n@old > .85 for point,old in blocked):
            return None
        profile, sites, _ = _push_distal.sites(pose, edge, depth)
        valid = [site for site in sites if site is not None]
        if not valid:
            return None
        lead = max(.020, max(site@n for site in valid) - min(outline@n) + PU.FINGER_W)  # [src:calib] descend outside the measured object
        amount = max(.25*edge["amount"], edge["amount"]-bias)  # [src:measured] retain positive motion while compensating settled travel
        side = int(pose.centroid()[0] > 0)
        return PU.plan_stroke(arms, q, "translate", edge["contact"], n, amount, 0., edge["centre"], (side, 1-side),
                              lead=lead, tip_profile=profile, tip_sites=sites, tip_height=height-depth*.001)

    for edge in _push_support.slides(polygon, delta, pressure, shape.res):
        if edge["amount"] < tolerance:
            continue
        shift = edge["amount"]*edge["direction"]
        rest = delta-shift
        if single:
            travel = max(.25*edge["amount"], edge["amount"]-bias) + bias
            miss = max(np.linalg.norm(delta-(travel+error)*edge["direction"]) for error in (-spread,spread)) + cushion
            if miss > tolerance:
                continue
        stroke = solve(shape, joints, edge, exterior)
        if stroke is None:
            continue
        if single:
            stroke.info.update(one_normal_finish=True,bounded_residual=float(miss))
        elif np.linalg.norm(rest) + cushion > tolerance:
            future = PL.Raster(shape.img, shape.centre+shift, shape.span, shape.res, shape.valid)
            next_q = joints.clone()
            next_q[stroke.arm] = stroke.traj[-1]
            following = _push_support.slides(polygon+shift, rest, pressure+shift, shape.res)
            for second in following:
                # [src:model] Two independently reachable normal pushes resolve the two measured components.
                if abs(edge["direction"]@second["direction"]) > .25 or second["amount"] < tolerance:
                    continue
                residual = rest-second["amount"]*second["direction"]
                if np.linalg.norm(residual)+cushion <= tolerance and solve(future, next_q, second, shape.points()+shift) is not None:
                    stroke.info["next_normal"] = second["direction"].tolist()
                    break
            else:
                continue
        stroke.info["pivot"] = edge["centre"].tolist()
        stroke.info["fine_normal"] = True
        return stroke
    return None
