"""Compare exterior pushes before and after rotating a supported face toward the destination."""
import math
import numpy as np
from .. import planar as PL
from . import _push_support


def rotation(angle):
    c,s=math.cos(angle),math.sin(angle)
    return np.array([[c,-s],[s,c]])


def slide_length(polygon,delta,pressure,res,radius):
    options=_push_support.slides(polygon,delta,pressure,res)
    residual=delta.copy()
    length=0.
    for opt in options:
        normal=opt["direction"]
        advance=float(normal@residual)
        if advance<=res:continue
        residual-=advance*normal
        # [src:model] Include travel around the footprint to switch the pushing face.
        length+=advance+min(radius,advance)
    return length+2*np.linalg.norm(residual)  # [src:hand-set] poorly supported residuals require additional contacts


def first_turn(polygon,c,pressure,delta,yaw,turns,radius,res,shift_gain):
    if not turns or np.linalg.norm(delta)<3*radius:return None  # [src:model] reserve this comparison for gross transport
    baseline=slide_length(polygon,delta,pressure,res,radius)
    sign=math.copysign(1.,yaw)
    max_angle=min(abs(yaw),abs(turns[0]["amount"]))
    normals=_push_support.sides(polygon)[1]
    bearing=math.atan2(delta[1],delta[0])
    candidates={max_angle}
    for n in normals:
        partial=sign*PL.wrap(bearing-math.atan2(n[1],n[0]))
        if 0.<partial<max_angle:candidates.add(partial)
    choice=None
    best=baseline-.5*radius  # [src:hand-set] require a gain larger than small contact/heading variations
    for magnitude in candidates:
        if magnitude<math.radians(12):continue  # [src:hand-set] do not interrupt a long push for a minor heading correction
        yaw_now=sign*magnitude
        rot=rotation(yaw_now)
        for turn in turns:
            shift=shift_gain*(rot-np.eye(2))@(c-turn["centre"])
            # [src:model] Express the remaining translation in the rotated footprint frame.
            remaining=rot.T@(delta-shift)
            cost=slide_length(polygon,remaining,pressure,res,radius)
            if max_angle-magnitude>math.radians(8):cost+=radius  # [src:model] another contact must finish the turn
            if cost<best:
                best=cost
                choice=dict(turn,amount=yaw_now,route_gain=baseline-cost)
    return choice
