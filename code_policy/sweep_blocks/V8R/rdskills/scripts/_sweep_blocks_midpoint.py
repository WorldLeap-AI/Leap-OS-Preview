"""在给手已稳定持刷的同一交接姿态，按刷柄可见端与给手夹点选较靠中间的位置。"""
import numpy as np
import torch
from .. import calib
from ..motion import Line

def plan(arms,receiver,giver_q,points,grip,axis,Rtake,q_reference,old_pos,pre_d,registered):
    # [src:hand-set] 至少16个重建点才估计端部。
    if len(points)<16:return None,{'why':'没有足够点定位垂下的刷柄'}
    end=float(np.percentile(points[:,2],2))  # [src:measured] 鲁棒低端来自本次视觉重建，在给手夹刷头时对应柄端。
    centre=.5*(float(grip[2])+end)
    delta=centre-old_pos[2]
    info=dict(tail_mm=round(1000*(old_pos[2]-end),1),requested_mm=round(1000*delta,1))
    if delta<=.003:return None,{**info,'why':'原夹点已在中点内侧'}  # [src:calib] 差小于腕位IK位置允差时保持原夹点。
    R=torch.tensor(Rtake,dtype=torch.float32)
    for frac in (1.,.5):  # [src:hand-set] 给手可能挡住正中点，退到中点和原位之间再实际验路。
        height=old_pos[2]+frac*delta
        band=points[np.abs(points[:,2]-height)<.5*calib.PAD_H]
        old_band=points[np.abs(points[:,2]-old_pos[2])<.5*calib.PAD_H]
        if min(len(band),len(old_band))<12:continue  # [src:measured] 沿用原交接截面的最少视觉点数。
        xy=old_pos[:2].copy()
        if registered:
            xy+=np.median(band[:,:2],0)-np.median(old_band[:,:2],0)
        pos=np.r_[xy,height];pre=pos-pre_d*axis
        final,ok1=arms.follow(receiver,torch.tensor(pos,dtype=torch.float32),R,q_reference,iters=40)
        if not ok1:continue
        start,ok2=arms.follow(receiver,torch.tensor(pre,dtype=torch.float32),R,final,iters=40)
        if not ok2:continue
        # [src:measured] 与原接手直线相同的移动、末段速度、终止允差和安全检查。
        approach=Line(arms,receiver,start,pre,pos,R,1.,v=.012,lim=.08,v_end=.005,end_len=.02,settle_tol=.01,cap=40,what='take_in')
        if not approach.ok or not approach.traj:continue
        path=torch.stack([start,*approach.traj]);giver=giver_q.expand(len(path),-1)
        qs=(giver,path) if receiver==1 else (path,giver)
        clearance=float(arms.gap(*qs).min())
        if clearance<=0:continue  # [src:model] 原交接规划的机械臂表面间距门限；沿新的进路逐点检查。
        return (pos,pre,final,start),{**info,'shift_mm':round(1000*frac*delta,1),'room_mm':round(1000*clearance,1)}
    return None,{**info,'why':'中点与半步均不能安全进手'}
