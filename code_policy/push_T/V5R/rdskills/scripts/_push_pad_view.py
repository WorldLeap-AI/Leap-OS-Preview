"""Recenter a clipped printed target in the unobstructed part of the same closed wrist camera."""
import math
import cv2
import numpy as np
import torch
from .. import cameras,calib,push as PU
from ..motion import densify,Path
from . import _push_outline


def clipped(frame):
    raster=frame["raster"]
    free=cv2.erode(raster.valid.astype("uint8"),np.ones((5,5),np.uint8)).astype(bool)
    return bool(np.any(raster.img & ~free))  # [src:measured] contour adjacent to the projection boundary


def plan(arms,rig,q,frame,height=0.):
    target=np.r_[frame["xy"],calib.TABLE_Z+height]
    polygon=_push_outline.corners(frame["dims"])@_push_outline.rot(frame["angle"]).T
    pts=np.c_[target[:2]+1.25*polygon,np.full(len(polygon),target[2])]  # [src:hand-set] allow the absent part to extend past the fitted edge
    if height>0.:
        pts=np.vstack((pts,pts-[0.,0.,height]))  # [src:measured] frame both the top and the footprint of a solid workpiece
    proposals=[]
    for arm in (0,1):
        cam=rig.cam(arm,q[arm])
        if cam.view_dir[2]>-.65 or not .04<cam.pos[2]-target[2]<.45:continue
        free=cv2.distanceTransform((~cameras.finger_free_region(cam,arm,rig,q[arm],0.)).astype(np.uint8),cv2.DIST_L2,3)
        for dx in (.28,.4,.52,.64,.76):  # [src:hand-set] aim inside the usable sensor field
          for dy in (.22,.36,.50,.64,.78):
            ray=cam.rays(cam.W*dx,cam.H*dy)
            if ray[2]>-.6:continue
            for lift in (0.,.4*max(frame["dims"])):
                depth=(target[2]-cam.pos[2]-lift)/ray[2]
                offset=target-depth*ray-cam.pos
                u,v,z=cam.project(pts-offset)
                if min(z)<=0 or min(u)<4 or max(u)>=cam.W-4 or min(v)<4 or max(v)>=cam.H-4:continue
                pix=np.rint(np.c_[u,v]).astype(np.int32)
                x,y,width,rows=cv2.boundingRect(pix)
                if free[y:y+rows,x:x+width].min()<3:continue  # [src:calib] include the entire bounding rectangle outside the finger mask
                proposals.append((np.linalg.norm(offset),arm,offset))
    for _,arm,offset in sorted(proposals,key=lambda e:e[0]):
        pos,R=arms.fk(arm,q[arm]);p=np.asarray(pos)
        poses=[(p+ratio*offset,R) for ratio in (.33,.67,1.)]
        path=PU._follow(arms,arm,q[arm],poses)
        if path is None:continue
        traj=densify(q[arm],path,.10)  # [src:hand-set] small closed-wrist shifts over the pad
        if not traj:continue
        final_cam=rig.cam(arm,traj[-1])
        u,v,z=final_cam.project(pts)
        if min(z)<=0 or min(u)<3 or max(u)>=final_cam.W-3 or min(v)<3 or max(v)>=final_cam.H-3:continue
        x,y,width,rows=cv2.boundingRect(np.rint(np.c_[u,v]).astype(np.int32))
        blocked=cameras.finger_free_region(final_cam,arm,rig,traj[-1],0.)
        if blocked[y:y+rows,x:x+width].any():continue
        active=torch.stack([q[arm],*traj]);fixed=q[1-arm].expand_as(active)
        if height>0. and not bool(arms.clear(arm,active,table_margin=height+calib.FINGER_THICK,half=0.).all()):continue
        left,right=(active,fixed) if arm==0 else (fixed,active)
        if float(arms.gap(left,right,half=(0.,0.)).min())>=.025:return arm,traj  # [src:calib] clear the stationary arm along the whole path
    return None


def remeasure(ctx,frame,area):
    if not clipped(frame):return frame
    path=yield from ctx.call(plan,ctx.arms,ctx.rig,ctx.q.clone(),frame,pool="cpu")
    if path is None:return frame
    arm,traj=path
    yield from ctx.run({arm:Path(traj,0.,settle_tol=.02,cap=4,what="centre printed outline")},"centre printed outline")
    yield from ctx.steps(2)  # [src:calib] acquire a settled image after the wrist shift
    view=ctx.wrist_cam(arm),ctx.rgb(calib.WRIST_NAMES[arm]).copy()
    fresh=yield from ctx.call(_push_outline.observe,[view],frame["xy"],0.,area,None,True,pool="cpu")
    if fresh is None or clipped(fresh):return frame
    if np.linalg.norm(fresh["xy"]-frame["xy"])>.30*max(frame["dims"]):return frame  # [src:measured] stay on the same printed outline
    ctx.note("complete printed outline",frame["xy"].tolist(),fresh["xy"].tolist(),fresh["iou"])
    return fresh
