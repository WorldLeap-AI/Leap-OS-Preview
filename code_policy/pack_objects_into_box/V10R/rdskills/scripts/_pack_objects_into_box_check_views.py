"""盒内一个待核实物的两处标定近视点。只依赖观测、机器人模型与相机外参。"""
import math
from .. import skills as S
from . import _pack_objects_into_box_lib as P, _pack_objects_into_box_par as PAR
import numpy as np
import torch


def pick_target(ctx, box, names):
    """Use a visibly skewed elongated mask, else the most recent occupied target region."""
    found = yield from S.see(ctx, names, threshold=.3, max_area=40000)
    height = P.TZ + .5 * box.wall_h  # [src:measured] initial ray plane in the measured box
    options = []
    for f in found:
        if sum(g.prompt == f.prompt for g in found) != 1:
            continue
        ys, xs = np.nonzero(f.mask)
        if not len(xs):
            continue
        plane = ctx.head.to_plane(xs+.5, ys+.5, height)
        plane = plane[np.isfinite(plane).all(1)]
        if len(plane) < 3:
            continue
        xy = np.median(plane[:,:2],axis=0)
        if np.any(np.abs(box.frame(xy)) > [box.s_in,box.t_in]):
            continue
        cov = np.cov(plane[:,:2].T)
        val, vec = np.linalg.eigh(cov)
        u = vec[:,1]
        skew = abs(math.sin(math.atan2(u[1],u[0])-box.yaw))
        ratio = 1-val[0]/max(1e-12,val[1])
        options.append((ratio*skew, f.score, f.prompt, xy))
    if options:
        _,_,noun,xy=max(options,key=lambda opt:opt[:2])
        return noun, np.r_[xy,height]
    if box.contents:
        s0,s1,t0,t1,h=box.contents[-1]
        return None,np.r_[box.env((s0+s1)/2,(t0+t1)/2),P.TZ+.5*h]
    return None,None


def clear_route(ctx, arm, start, end, obstacles):
    # [src:hand-set] sample joints at most 4 degrees apart, including both endpoints.
    steps=max(2,1+math.ceil(float((end-start).abs().max())/math.radians(4)))
    f=torch.linspace(0,1,steps,device=start.device)[:,None]
    path=start+(end-start)*f
    if not ctx.arms.clear(arm,path,obstacles=obstacles,obstacle_margin=.01).all():  # [src:hand-set] clearance for modelling error
        return False
    other=ctx.q[1-arm].expand(len(path),-1)
    gap=ctx.arms.gap(path,other) if arm==0 else ctx.arms.gap(other,path)
    return bool((gap>=.04).all())  # [src:hand-set] spare room along the observation path


def plan(ctx, target, obstacles, avoid, elevations):
    for arm in sorted((0,1),key=lambda a:np.linalg.norm(ctx.wrist_cam(a).pos-target)):
        if float(ctx.tg[arm]) < .9:  # [src:calib] only an open, unoccupied hand is used for looking
            continue
        start=ctx.q[arm].clone()
        # [src:hand-set] try the centre and both sides of the target, 22-30 cm away (the wrist camera's near views in this script)
        for azim in (0,35,-35,65,-65):
            goal=ctx.rig.plan_look(arm,target,start,dists=(.25,.28,.22,.30),elevs_deg=elevations,azims_deg=(azim,),obstacles=obstacles)
            if goal is None:
                continue
            cam=ctx.rig.cam(arm,goal['q'])
            sight=(cam.pos-target)/np.linalg.norm(cam.pos-target)
            if avoid is not None and abs(float(sight@avoid))>math.cos(math.radians(22)):  # [src:hand-set] stereo baseline
                continue
            if clear_route(ctx,arm,start,goal['q'],obstacles):
                return arm,start,goal['q'],sight
    return None


def look_pair(ctx,box,names,take,stamp,focus=None):
    if focus is None:
        noun,target=yield from pick_target(ctx,box,names)
    else:
        noun,target=focus
    if target is None:
        return
    walls=PAR.walls_now(box)
    external,_=S.obstacles_except(ctx,None)
    if len(external):
        frame=np.abs(box.frame(external[:,:2]))
        external=external[np.any(frame>np.array([box.length,box.width])*.5,axis=1)]
        walls=np.concatenate((walls,external))
    avoid=None
    for kind,elevations in [('nearhigh',(78,68,85)),('nearside',(43,52,35))]: # [src:hand-set] upper and oblique views
        result=yield from ctx.call(plan,ctx,target,walls,avoid,elevations,pool='cpu')
        if result is None:
            ctx.note('verification view unavailable',kind,noun)
            continue
        arm,start,goal,sight=result
        move=PAR.JointMove(goal,1.,v=.13,tol=.015,cap=60,what='verification_view')  # [src:hand-set] measured-box observation speed
        yield from ctx.run({arm:move},'verification_view')
        q0=ctx.q[arm].clone()
        yield from ctx.steps(2)
        cam=ctx.wrist_cam(arm);dist=np.linalg.norm(cam.pos-target)
        uv=cam.project(target)
        # [src:hand-set] a still camera (< 0.01 rad), the target in the image and 20-31 cm away (the planned distances and a margin)
        if float((ctx.q[arm]-q0).abs().max())<=.01 and uv[2]>0 and 0<uv[0]<cam.W and 0<uv[1]<cam.H and .20<=dist<=.31:
            ctx.note('verification view',kind,noun,round(float(dist),3),np.round(target,4).tolist())
            yield from take(ctx,box,f'empty_{stamp}_{kind}',(arm,))
            avoid=(cam.pos-target)/dist
        if not clear_route(ctx,arm,ctx.q[arm],start,walls):
            break
        move=PAR.JointMove(start,1.,v=.13,tol=.015,cap=60,what='verification_back')
        yield from ctx.run({arm:move},'verification_back')
