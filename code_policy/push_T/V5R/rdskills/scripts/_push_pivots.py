"""Use the observed outline to plan two exterior corner pushes whose rotations cancel or end at the requested angle."""
import math
import numpy as np
from .. import planar as PL,push as PU


def rotation(phi):
    co,si=math.cos(phi),math.sin(phi)
    return np.array([[co,-si],[si,co]])


def corners(shape,radius2):
    edges,centre=PL.hull_edges(shape)
    edges=[e for e in edges if e.solid>.6]  # [src:hand-set] push material on a supported edge
    opts={-1:[],1:[]}
    for sign in opts:
        for rank in range(len(edges)):
            corner=PU._turn(edges,centre,sign,math.pi,rank)
            if corner is None:break
            n=corner["direction"]
            lever=float((corner["contact"][0]-centre[0])*n[1]-(corner["contact"][1]-centre[1])*n[0])
            offset=radius2/lever*np.array([-n[1],n[0]])
            opts[sign].append(dict(corner,centre=centre+offset,offset=offset))
    return opts


def plan_corners(shape,delta,yaw,radius2,tol_m,tol_rad,shift_gain,angle_gain,follow=False):
    opts=corners(shape,radius2)
    distance=np.linalg.norm(delta)
    if not any(opts.values()):return None
    angles=[yaw] if abs(yaw)>tol_rad else []
    if not follow:
        # [src:hand-set] sample rotations at both ends of the outline while retaining angular range for the second push.
        angles += list(np.radians(np.r_[-75:-5:5,10:80:5]))
    radius=math.sqrt(radius2)
    start_error=math.hypot(distance,radius*yaw)
    I=np.eye(2)
    best=None
    for a in angles:
        b=PL.wrap(yaw-a)
        if max(abs(a),abs(b))/angle_gain>math.radians(100):continue  # [src:hand-set] limit wrist travel per push
        A=rotation(a)
        second=opts[1 if b>0 else -1] if abs(b)>tol_rad*.5 else [None]
        B=rotation(b)
        for first in opts[1 if a>0 else -1]:
            d1=(I-A)@first["offset"]
            # [src:model] A second outside contact is uncertain. Bound the displacement and remaining angular arc after the first one.
            intermediate=math.hypot(np.linalg.norm(delta-shift_gain*d1),radius*PL.wrap(yaw-a))
            if intermediate>start_error+max(tol_m,.25*start_error):continue

            for nxt in second:
                d2=np.zeros(2) if nxt is None else A@(I-B)@nxt["offset"]
                residual=np.linalg.norm(delta-shift_gain*(d1+d2))
                # [src:model] prefer short moves and fewer changes of contact when endpoint predictions agree.
                cost=residual+tol_m*(.30*(nxt is not None)+.24*(abs(a)+abs(b)))
                if best is None or cost<best[0]:
                    best=cost,residual,dict(first,amount=float(a/angle_gain),pair_follow=nxt is not None)
    if best is None:return None
    if not follow and best[1]>max(tol_m*.8,.58*distance):return None  # [src:hand-set] require a substantial predicted improvement
    return best[2]
