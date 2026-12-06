"""Use the stem tip and the two crossbar ends to compare reachable exterior turns."""
import math

import numpy as np

from .. import push as PU
from . import _push_distal, _push_outline


def plan(arms, joints, shape, turns, delta, angle, radius, overrun, shift_gain, exterior, height, depth, blocked):
    if not turns or abs(angle)<math.pi/4 or np.linalg.norm(delta)>1.35*radius:  # [src:rl] close placements with a large remaining yaw
        return None
    seen = _push_outline.fit(shape)
    if seen is None or seen["iou"] <= .88:  # [src:measured] all three landmarks must belong to the observed outline
        return None
    centre = shape.centroid()
    vertices = _push_outline.corners(seen["dims"]) @ _push_outline.rot(seen["angle"]).T + seen["xy"]
    marks = np.array([(vertices[3]+vertices[4])*.5, vertices[0], vertices[7]])-centre
    target = marks @ _push_outline.rot(angle).T + delta
    before = np.linalg.norm(target-marks, axis=1).max()
    options = []
    for index, edge in enumerate(turns):
        n = edge["direction"]
        if any(np.linalg.norm(edge["contact"]-p)<2*PU.FINGER_W and n@d>.85 for p,d in blocked):
            continue
        for fraction in (1., .75, .5):  # [src:hand-set] compare a complete correction with two smaller resolved turns
            desired = fraction*edge["amount"]
            rotation = _push_outline.rot(desired)
            shifted = (np.eye(2)-rotation) @ (edge["centre"]-centre)
            after = marks @ rotation.T
            # [src:model] Require the furthest landmark to improve under uncertainty in the table friction centre.
            error = max(np.linalg.norm(target-after-factor*shift_gain*shifted,axis=1).max()
                        for factor in (.75,1.25))  # [src:hand-set] allow variation around the observed turn response
            if error < before-.25*radius:  # [src:measured] improve by a resolved fraction of the visible span
                options.append((error, index, desired))
    side = int(centre[0] > arms.base[:,0].mean().item())
    surfaces = {}
    for error, index, desired in sorted(options):
        edge = turns[index]
        n = edge["direction"]
        if index not in surfaces:
            surfaces[index] = _push_distal.sites(shape,edge,depth)
        profile, sites, _ = surfaces[index]
        valid = [p for p in sites if p is not None]
        if not valid:
            continue
        lead = max(.020,max(p@n for p in valid)-min(exterior@n)+PU.FINGER_W)  # [src:calib] descend outside the full visible boundary
        command = math.copysign(max(.25*abs(desired),abs(desired)-overrun),desired)  # [src:rl] use the current observed turn overtravel
        stroke = PU.plan_stroke(arms,joints,"turn",edge["contact"],n,command,0.,edge["centre"],(side,1-side),
                                lead=lead,tip_profile=profile,tip_sites=sites,tip_height=height-depth*.001)
        if stroke is not None:
            stroke.info["pivot"] = edge["centre"].tolist()
            stroke.info["edge_margin"] = profile[int(stroke.info["flip"]),4]
            stroke.info["landmark_errors"] = (float(before),float(error))
            return stroke
    return None
