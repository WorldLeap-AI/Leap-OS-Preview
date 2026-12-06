"""在簸箕内可见候选少于起始物件时，仍持刷和箕，换清晰视线确认外物。"""
import numpy as np
import torch,cv2
from .. import calib,tooluse
from ..cameras import robot_mask
from ..motion import Path
def clear_pair(arms,arm,other_q,path,widths):
    moving=torch.stack(path);still=other_q.expand(len(path),-1)
    left,right=(moving,still) if arm==0 else (still,moving)
    return float(arms.gap(left,right,half=widths).min())>.005  # [src:measured] 复用簸箕横移时的双臂余隙。

def grip_widths(ctx):
    return tuple(.5*calib.gap_of_reading(float(r)) for r in ctx.grip)

def flat_path(arms,arm,q,other_q,tool,Rv,points,press,widths):
    _,R=arms.fk(arm,q)
    path,n,info=tooluse.plan_drag_laid(arms,arm,q,tool,Rv,R,points,steps=.008,press=press,half=widths[arm])  # [src:measured] 沿用标准铺刷路径的步长。
    if not path or n!=len(points):return None,info
    if not clear_pair(arms,arm,other_q,path,widths):return None,'另一臂相距过近'
    return Path(path,0.,settle_tol=.02,cap=6,what='flat_brush'),info  # [src:measured] 原扫笔的路径跟踪允差。



def survey(cam,rgb,own,pan_p,brush_p,small_p):
    from .sweep_blocks import _look_job,SMALL_SUM
    # [src:measured] 复用原头图的小物面积上限和候选评分，先保留完整掩码核对自身。
    kw=dict(min_area=40,max_area=60000,weights=None)
    pans,brush,items=_look_job(cam,rgb,None,[(pan_p,dict(kw,threshold=.15)),(brush_p,dict(kw,threshold=.08)),
                                            (small_p,dict(kw,threshold=.1,max_area=3000,consensus=True))])
    if not pans:return None
    yy,xx=np.nonzero(pans[0][1]); hull=cv2.convexHull(np.column_stack((xx,yy)).astype(np.float32))
    out=[]
    for score,m,*_ in items:
        if score<SMALL_SUM:continue
        y,x=np.nonzero(m)
        # [src:hand-set] 丢弃被图边裁切或与自身、刷子掩码显著重叠的检出，保留可解释的正证据。
        if x.min()==0 or y.min()==0 or x.max()==cam.W-1 or y.max()==cam.H-1:continue
        if np.count_nonzero(m&own)>.3*len(x) or (brush and np.count_nonzero(m&brush[0][1])>.3*len(x)):continue
        uv=float(np.median(x)+.5),float(np.median(y)+.5)
        if cv2.pointPolygonTest(hull,uv,True)>=-2:continue  # [src:hand-set] 排除轮廓边缘两像素的不确定区。
        pt=cam.to_plane(np.array([uv[0]]),np.array([uv[1]]),calib.TABLE_Z+.01)[0][:2]  # [src:calib] 同原头图的小物平面。
        if np.isfinite(pt).all() and all(lo<=v<=hi for v,(lo,hi) in zip(pt,calib.TABLE_XY)):out.append(pt)
    # [src:measured] 同一帧的箕轮廓定位开口，两侧通道与块在一个相机坐标系测量。
    stride=max(1,len(xx)//4000)
    cloud=cam.to_plane(xx[::stride]+.5,yy[::stride]+.5,calib.TABLE_Z+.015)
    return out,cloud[np.isfinite(cloud).all(1),:2]



