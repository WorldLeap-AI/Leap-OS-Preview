"""按当前关节、目标相机外形与当局测得篮位，检验到达和夹起全过程。"""
import numpy as np
import torch
from rdskills import belt_move as bm,calib
from rdskills.scripts import _pick_from_conveyor_by_image_clearpath as basket,_pick_from_conveyor_by_image_route as route


def transit(arms,q,est,c,now):
    travel=route.move_refs(q[c.arm],c.q_start,bm.V_MOVE)
    if route.first_hit(arms,c.arm,travel,now,[route.column(est,c.t_ref)],c.v):
        return None
    ticks=np.r_[now,now+route.LAG+np.arange(len(travel)),np.arange(c.t_start,c.t_start+len(c.traj))]
    seq=torch.stack([q[c.arm],*travel,*c.traj])
    n=1+len(travel)
    # [src:model] 行至起点时指开口还在收，整段空手行程按全开外廓复核。
    half=max(0.,.054*c.open_cmd-.0095)
    coarse,radii=arms.body(c.arm,seq[:n],calib.OPEN_GAP/2)
    narrow,_=arms.body(c.arm,seq[n:],half)
    body=torch.cat([coarse,narrow])
    if not arms.clear(0,seq[:n],table_margin=0.,half=calib.OPEN_GAP/2).all():return None
    if float(arms.gap(seq[:n],q[1].expand_as(seq[:n]),half=(calib.OPEN_GAP/2,)*2).min())<route.GAP:return None
    return ticks,seq,body.numpy(),radii.numpy()


def safe(arms,q,est,c,now,tree,bu):
    trip=transit(arms,q,est,c,now)
    if trip is None:return False
    ticks,seq,points,radii=trip
    if not arms.clear(0,seq,table_margin=0.,half=max(0.,.054*c.open_cmd-.0095)).all():return False
    gap=float(arms.gap(seq,q[1].expand_as(seq),half=(max(0.,.054*c.open_cmd-.0095),calib.OPEN_GAP/2)).min())
    if gap<route.GAP:return False
    elapsed=ticks-c.t_ref;witness=float('inf')
    if tree is not None:
        moving=points.copy()
        moving[:,:,:2]-=elapsed[:,None,None]*c.v[None,None,:]
        ds=tree.query(moving.reshape(-1,3))[0].reshape(moving.shape[:2])
        witness=float((ds-radii).min())
        if witness<est.res:return False
    axes,walls=basket.rails(bu)
    fixed=points.copy();fixed[:,:,:2]=(fixed[:,:,:2]-bu['H'][:2])@axes
    margin=float('inf')
    for lo,hi in walls:
        d=np.maximum(lo-fixed,fixed-hi)
        margin=min(margin,float((np.linalg.norm(np.maximum(d,0),axis=2)+np.minimum(d.max(axis=2),0)-radii).min()))
    if margin<calib.FINGER_THICK:return False
    carry=torch.stack(c.traj[max(0,c.t_close-c.t_start):])
    skin=basket.payload(est,c,c.g.cw/2)
    held=basket.frame_cloud(arms,carry,skin,axes,bu)
    if basket.gaps(held,walls,np.zeros(3)).min()<calib.FINGER_THICK:return False
    c.info.update(basket_gap_mm=round(1000*margin),arm_gap_mm=round(1000*gap),
                  neighbour_gap_mm=round(1000*witness) if np.isfinite(witness) else None)
    return True
