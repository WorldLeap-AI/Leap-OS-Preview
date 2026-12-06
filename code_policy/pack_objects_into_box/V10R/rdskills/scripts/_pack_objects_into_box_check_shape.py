"""用至少两个标定视角检验已测物体是否以指令要求的姿态放置，并给出可复测的姿态。"""
import math
import cv2
import numpy as np


def centre(polygon):
    moments=cv2.moments(polygon.astype(np.float32))
    if moments['m00']<=0:
        return None
    return np.array([moments['m10'],moments['m01']])/moments['m00']


def fit_pose(images, source, support_heights, point, box_yaw, want):
    shell, xy0, source_z, height, axis, front=source
    views=[]
    for cam,poly in images:
        hull=cv2.convexHull(poly.astype(np.float32))
        mid=centre(hull)
        if mid is not None:
            views.append((cam,hull,mid,cv2.contourArea(hull)))
    if len(views)<2:
        return None
    centred=shell[:,:2]-xy0
    options=[]
    for support in sorted(set(support_heights)):
        level=source_z+support+height/2
        targets=[cam.to_plane(*mid,level)[:2] for cam,_,mid,_ in views]
        if not np.isfinite(targets).all():
            continue
        for turn in np.deg2rad(np.arange(-180,180,15)):  # [src:hand-set] sample a full revolution with a regular calibrated angular grid
            co,si=math.cos(turn),math.sin(turn)
            rotated=centred@np.array([[co,si],[-si,co]])
            trial=shell.copy()
            trial[:,2]+=support
            xy=np.median(targets,axis=0)
            for refine in range(3):  # [src:hand-set] align projected outline centroids before comparing overlap
                trial[:,:2]=rotated+xy
                shifts=[];overlap=[]
                for (cam,hull,mid,area),target in zip(views,targets):
                    u,v,d=cam.project(trial)
                    if d.min()<=0:
                        break
                    p=cv2.convexHull(np.column_stack((u,v)).astype(np.float32))
                    c=centre(p)
                    if c is None:
                        break
                    shifts.append(target-cam.to_plane(*c,level)[:2])
                    common,_=cv2.intersectConvexConvex(hull,p)
                    overlap.append(common/max(1.,area+cv2.contourArea(p)-common))
                if len(overlap)!=len(views) or not np.isfinite(shifts).all():
                    break
                if refine<2:
                    xy+=np.median(shifts,axis=0)
                else:
                    options.append((min(overlap),turn,xy.copy(),support))
    if not options:
        return None
    best=max(options,key=lambda o:o[0])
    if best[0]<.70:  # [src:hand-set] each silhouette must support the shape independently
        return None
    possible=[o for o in options if o[0]>=best[0]-.05]  # [src:hand-set] keep visually indistinguishable poses
    if any(np.linalg.norm(o[2]-point[:2])>.025 for o in possible):  # [src:hand-set] independent triangulation must agree
        return None
    goal=box_yaw if math.cos(want-box_yaw)>=0 else box_yaw+math.pi
    turns=np.array([o[1] for o in possible])
    axis_errors=abs((np.degrees(axis+turns-goal)+90)%180-90)
    # [src:hand-set] accept only clearly aligned / ask to repair only clearly misaligned.
    axis_ok=True if max(axis_errors)<15 else False if min(axis_errors)>30 else None
    front_ok=None
    if front is not None:
        front_errors=abs((np.degrees(front+turns-goal)+180)%360-180)
        front_ok=True if max(front_errors)<60 else False if min(front_errors)>120 else None
    # A detection can reject alignment even when its sign or support remains ambiguous.
    # [src:hand-set] Regrasp needs reliable angle, height and centre as well as a binary verdict.
    spread=np.abs((turns-best[1]+math.pi)%(2*math.pi)-math.pi)
    unique=bool(spread.max()<=math.radians(20) and all(abs(o[3]-best[3])<=.008 and np.linalg.norm(o[2]-best[2])<=.008 for o in possible))
    return dict(axis=axis_ok,front=front_ok,overlap=best[0],turn=best[1],xy=best[2],support=best[3],unique=unique)
