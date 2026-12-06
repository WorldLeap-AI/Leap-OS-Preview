"""Inspect an exterior straight push while the pusher is still travelling."""
import math

import numpy as np
from .. import planar as PL, push as PU, skills as S
from ..motion import JointMove, Path, densify


def stop_reason(centre,theta,observed,target,goal_angle,normal,radius,linear_tolerance,angular_tolerance):
    travel=observed["centre"]-centre
    progress=float(travel@normal)
    desire=float((target-centre)@normal)
    if progress<=linear_tolerance*.5:
        return None
    if desire>=linear_tolerance and progress>=desire-linear_tolerance*.5:
        return "requested translation seen"
    drift=abs(PL.wrap(observed["theta"]-theta))
    remaining=abs(PL.wrap(observed["theta"]-goal_angle))
    if drift>math.radians(24) and remaining>angular_tolerance and remaining>abs(PL.wrap(theta-goal_angle))+.5*angular_tolerance:
        return "rotation moving away from goal"
    transverse=abs(normal[0]*travel[1]-normal[1]*travel[0])
    if transverse>.65*radius and transverse>.5*progress:
        return "transverse slip"
    return None


def withdraw(arms,arm,q,height):
    tcp,R=arms.fk(arm,q)
    pos=np.asarray(tcp)
    poses=[(pos+[0.,0.,height*k/4],R) for k in range(1,5)]
    path=PU._follow(arms,arm,q,poses)
    return densify(q,path,.09) if path is not None else None  # [src:hand-set] retreat vertically with a moderate angular speed


def run(ctx,stroke,c,theta,target,goal_angle,radius,height,look,linear_tol,angular_tol):
    arm=stroke.arm
    other=1-arm
    motions={arm:JointMove(stroke.q_above,0.,v=.18,tol=.02,cap=50,what="push_above")}
    if float((ctx.q[other]-ctx.shell.q_wide[other]).abs().max())>.05:
        motions[other]=JointMove(ctx.shell.q_wide[other],0.,v=.13,tol=.03,cap=60,what="retreat")
    yield from ctx.run(motions,"push_above")
    begin,_=ctx.arms.fk(arm,stroke.q_above)
    begin=np.asarray(begin)[:2]
    # [src:calib] The closed finger's leading surface is separated from the tool centre by its pushing-face offset.
    lead=max(0.,float((stroke.start-begin)@stroke.direction)-stroke.info.get("pushing_face",PU.FACE))
    interval=max(linear_tol,.38*radius)  # [src:hand-set] sufficient motion between independent image registrations
    previous=-interval/2
    ctx.note("start","translate")
    for i,qref in enumerate(stroke.traj):
        ctx.tq[arm]=qref.clone()
        ctx.tg[arm]=0.
        yield
        if not stroke.n_down<=i<stroke.n_down+stroke.n_push:continue
        tcp,_=ctx.arms.fk(arm,ctx.q[arm])
        distance=float((np.asarray(tcp)[:2]-begin)@stroke.direction)-lead
        if distance<previous+interval:continue
        previous=distance
        pose=yield from look(arm,c+stroke.direction*max(0.,distance),theta)
        if pose is None:continue
        why=stop_reason(c,theta,pose,target,goal_angle,stroke.direction,radius,linear_tol,angular_tol)
        ctx.note("in-stroke sight",distance,pose["centre"].tolist(),pose["theta"],why)
        if why is None:continue
        up=yield from ctx.call(withdraw,ctx.arms,arm,ctx.q[arm].clone(),max(.05,2*height),pool="cpu")  # [src:measured] clear the observed object before re-approach
        if up is not None:
            yield from ctx.run({arm:Path(up,0.,settle_tol=.02,cap=4,what="withdraw")},"withdraw")
            ctx.note("done","translate")
            return pose
    yield from ctx.run({arm:Path([stroke.traj[-1]],0.,settle_tol=.02,cap=4,what="settle")},"settle")
    ctx.note("done","translate")
    return None
