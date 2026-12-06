"""Choose where to change supporting edges while moving between the two arms."""
import numpy as np
from .. import planar as PL, push as PU
from . import _push_distal, _push_support


def nearby_support(shape, edge, depth, radius):
    normal = edge["direction"]
    tangent = np.array([-normal[1], normal[0]])
    for pixels in range(1, 5):  # [src:measured] search adjacent cells of the actual wrist silhouette
        distance = pixels*shape.res
        if distance > .20*radius:  # [src:model] stay near the observed centre of pressure
            break
        usable = []
        for offset in (distance,-distance):
            pressure = edge["centre"] + offset*tangent
            sides = _push_support.slides(edge["support_polygon"], edge["amount"]*normal, pressure, shape.res)
            changed = next((s for s in sides if s["direction"]@normal > .98),None)  # [src:measured] stay on the selected external face
            if changed is None:
                continue
            profile, sites, _ = _push_distal.sites(shape,changed,depth)
            valid = [j for j,s in enumerate(sites) if s is not None]
            if not valid:
                continue
            # [src:model] Limit travel as the eccentric lever grows, using the visible planar second moment.
            changed["amount"] = min(changed["amount"], .4*radius**2/distance)  # [src:hand-set] bound the predicted yaw on a displaced force line
            changed["pressure_shift"] = offset
            usable.append((min(profile[j,4] for j in valid),changed,profile,sites))
        if usable:
            _,changed,profile,sites=max(usable,key=lambda item:item[0])
            return changed,profile,sites
    return None


def prefix(arms, joints, shape, polygon, pressure, delta, height, depth, option, first,
           profile, sites, lead, order, radius, palm_clear=None):
    centre = shape.centroid()
    direction = option["direction"]
    move = first.amount * direction
    midpoint = float(arms.base[:, 0].mean())
    end_side = centre[0] + move[0] - midpoint
    # [src:model] Look ahead when a long supported push approaches the overlap of the arm workspaces.
    if (abs(end_side) > 3.5 * radius and end_side * (centre[0] - midpoint) > 0) or first.amount < 3 * radius:
        return first
    transverse = delta - direction * (delta @ direction)
    if np.linalg.norm(transverse) < 2 * radius:
        return first
    size = np.linalg.norm(delta)
    required = size - np.linalg.norm(delta - move) + .5 * radius  # [src:measured] leave a resolved additional gain after changing faces
    cloud = shape.points()
    blocked_by_scene=False
    def check_palm(model, arm, path):
        nonlocal blocked_by_scene
        clear=palm_clear(model,arm,path)
        if not clear:blocked_by_scene=True
        return clear

    test=check_palm if palm_clear is not None else None
    def next_edge(current, shift):
        future = PL.Raster(shape.img, shape.centre + shift, shape.span, shape.res, shape.valid)
        next_q = joints.clone()
        next_q[current.arm] = current.traj[-1]
        following = _push_support.slides(polygon + shift, delta - shift, pressure + shift, shape.res)
        best = None
        for edge in following:
            normal = edge["direction"]
            if abs(direction @ normal) > .6:  # [src:model] seek a different load-bearing side of the workpiece
                continue
            future_profile, future_sites, _ = _push_distal.sites(future, edge, depth)
            if not any(s is not None for s in future_sites):
                alternate=nearby_support(future,edge,depth,radius)
                if alternate is None:
                    continue
                edge,future_profile,future_sites=alternate
            valid = [s for s in future_sites if s is not None]
            runup = max(.020, max(s @ normal for s in valid) - min((cloud + shift) @ normal) + PU.FINGER_W)  # [src:calib] descend behind the predicted whole footprint
            side = int(future.centroid()[0] > midpoint)
            for scale in (1., .65, .4):  # [src:hand-set] shorten the next movement within the arm workspace
                distance = scale * edge["amount"]
                gain = size - np.linalg.norm(delta - shift - distance * normal)
                if distance < 2 * radius or gain < required or (best is not None and gain <= best[0]):
                    continue
                second = PU.plan_stroke(arms, next_q, "translate", edge["contact"], normal, distance,
                                        0., edge["centre"], (side, 1-side), lead=runup,
                                        tip_profile=future_profile, tip_sites=future_sites, tip_height=height-depth*.001, palm_clear=test)
                if second is not None:
                    best = (gain, normal, edge.get("pressure_shift",0.))
                    break
        return best
    continuation=next_edge(first,move)
    if continuation is not None:
        if continuation[2]:
            first.info["crossing_side"]=continuation[1].copy()
            first.info["two_push_gain"]=float(continuation[0])
            first.info["following_pressure_shift"]=float(continuation[2])
        return first
    for fraction in (.8, .65, .5, .35):  # [src:hand-set] change faces at an earlier point of the measured long push
        amount = first.amount * fraction
        shorter = PU.plan_stroke(arms, joints, "translate", option["contact"], direction, amount,
                                 0., option["centre"], order, lead=lead, tip_profile=profile, tip_sites=sites, tip_height=height-depth*.001, palm_clear=test)
        if shorter is None:
            continue
        continuation = next_edge(shorter, amount * direction)
        if continuation is not None:
            shorter.info["crossing_side"] = continuation[1].copy()
            shorter.info["two_push_gain"] = float(continuation[0])
            shorter.info["following_pressure_shift"] = float(continuation[2])
            return shorter
    if not blocked_by_scene:
        return first

    def clearance_stroke(q, shift, axis, ordered_lengths):
        future=PL.Raster(shape.img,shape.centre+shift,shape.span,shape.res,shape.valid)
        side=int(future.centroid()[0]>midpoint)
        options=_push_support.slides(polygon+shift,delta-shift,pressure+shift,shape.res)
        edge=next((o for o in options if o["direction"]@axis>.90),None)  # [src:measured] reidentify the same supported outer edge
        if edge is None:return
        pr,ss,_=_push_distal.sites(future,edge,depth)
        if not any(x is not None for x in ss):
            adjusted=nearby_support(future,edge,depth,radius)
            if adjusted is None:return
            edge,pr,ss=adjusted
        n=edge["direction"]
        runup=max(.020,max(x@n for x in ss if x is not None)-min((cloud+shift)@n)+PU.FINGER_W)  # [src:calib] clear the measured footprint before lowering
        for fraction in ordered_lengths:
            amount=edge["amount"]*fraction
            if amount<2*radius:continue  # [src:model] each transport segment must justify a separate contact
            shot=PU.plan_stroke(arms,q,"translate",edge["contact"],n,amount,0.,edge["centre"],(side,1-side),lead=runup,
                                tip_profile=pr,tip_sites=ss,tip_height=height-depth*.001,palm_clear=test)
            if shot is not None:
                updated=q.clone()
                updated[shot.arm]=shot.traj[-1]
                yield shot,updated

    across=transverse/np.linalg.norm(transverse)
    # [src:hand-set] Search the middle-to-early quarter in sixteenths of the supported travel.
    for fraction in np.arange(8,3,-1)/16:
        amount=first.amount*fraction
        if amount<2*radius:continue  # [src:measured] allow room before changing the side of the observed footprint
        shorter=PU.plan_stroke(arms,joints,"translate",option["contact"],direction,amount,0.,option["centre"],order,
                               lead=lead,tip_profile=profile,tip_sites=sites,tip_height=height-depth*.001,palm_clear=test)
        if shorter is None:continue
        q1=joints.clone()
        q1[shorter.arm]=shorter.traj[-1]
        a=amount*direction
        for second,q2 in clearance_stroke(q1,a,across,(1.,.65,.4)):  # [src:hand-set] shorten a segment that crosses a tall obstacle
            b=a+second.amount*second.direction
            for third,_ in clearance_stroke(q2,b,direction,(1.,.65,.4)):
                gain=size-np.linalg.norm(delta-b-third.amount*third.direction)
                if gain<=required:continue
                shorter.info.update(crossing_side=second.direction.copy(),following_distance=second.amount,
                                    after_crossing_side=third.direction.copy(),after_crossing_distance=third.amount,
                                    two_push_gain=float(size-np.linalg.norm(delta-b)),three_push_gain=float(gain),
                                    following_pressure_shift=0.)
                return shorter
    return first
