"""用当前篮体、指体和持物形状检验搬运轨迹；若会扫过篮壁，让右手先避开再递回。"""
import numpy as np
import torch
from .. import calib, grasp_search as gs
from ..motion import Line

def payload(estimate,catch,half):
    points=(estimate.points-np.asarray(catch.tcp_ref))@np.asarray(catch.R)
    points=points[::max(1,len(points)//450)]
    fingers=[]
    for side in (-1.,1.):
        for u in np.linspace(gs.TIP-gs.FINGER_LEN,gs.TIP,8):
            for w in (-gs.PAD_HALF,0.,gs.PAD_HALF):
                fingers.append([u,side*(half+gs.PAD_HALF),w])
    return np.vstack((points,fingers))

def rails(bu):
    """规划时量得的四边和中央把手；空篮中部允许下探。各值均来自当局量测。"""
    h=bu['half'];a=2.5*h;b=bu['room'][1]+.025
    rim=bu['rim_z'];handle=bu['H'][2];depth=max(calib.PAD_H,handle-rim)
    pad=gs.PAD_HALF;u=np.array(bu['d'][:2]);u/=np.linalg.norm(u);v=np.array([-u[1],u[0]])
    slabs=[]
    def span(lo,hi):slabs.append([lo,hi])
    for side in (-1,1):
        span([side*a-pad,-b,rim-depth],[side*a+pad,b,rim+pad])
        span([-a,side*b-pad,rim-depth],[a,side*b+pad,rim+pad])
    # 实测横把上缘、夹持位置和厚度；两旁立柱与篮沿接在一起。
    bar=max(pad,bu.get('thick',0)*.5)
    span([-bar,-b,handle-bar],[bar,b,handle+bar])
    for side in (-1,1):
        span([-bar,side*b-2*pad,rim],[bar,side*b+2*pad,handle])
    return np.stack((u,v),1),np.asarray(slabs)

def frame_cloud(arms,q,local,axes,bu):
    xyz,rot,_=arms.fk_batch(0,q)
    cloud=local@rot.numpy().transpose(0,2,1)+xyz.numpy()[:,None]
    cloud[:,:,:2]=(cloud[:,:,:2]-bu['H'][:2])@axes
    return cloud

def gaps(cloud,slabs,shift):
    pts=cloud-shift
    distance=np.full(pts.shape[:2],np.inf)
    for lo,hi in slabs:
        outer=np.maximum(lo-pts,pts-hi)
        distance=np.minimum(distance,outer.max(axis=2))
    return distance.min(1)

def detour(arms,q,qgoal,est,c,bu,half):
    seq=q[0]+torch.linspace(0.,1.,27)[:,None]*(qgoal-q[0])
    axes,slabs=rails(bu)
    cloud=frame_cloud(arms,seq,payload(est,c,half[0]),axes,bu)
    base=gaps(cloud,slabs,np.zeros(3))
    if (base<gs.PAD_HALF).sum()<2:return None
    right,R=arms.fk(1,q[1]);right=right.numpy()
    h=float(bu['half']);keep=gs.PAD_HALF
    candidates=[]
    # [src:measured] 绕开篮体的搜索尺度用本局空放半区与指垫长度。
    for da in (0.,h,-h,2*h,-2*h):
        for db in (0.,-h,h,-2*h,2*h):
            for dz in (0.,-gs.PAD_H,-2*gs.PAD_H):
                delta=np.r_[np.array([da,db])@axes.T,dz]
                if not np.any(delta):continue
                candidates.append((float(np.linalg.norm(delta)),delta,np.array([da,db,dz])))
    for _,delta,shift in sorted(candidates,key=lambda n:n[0]):
        safe=gaps(cloud,slabs,shift)
        if safe.min()<keep:continue
        # 已知交接顺序。左手不动时两次移动篮子，也必须逐段让开左指和持物。
        stages=np.linspace(0.,1.,11)[:,None,None]*shift
        if min(gaps(cloud[:1],slabs,stages).min(),gaps(cloud[-1:],slabs,stages).min())<keep:continue
        motion=Line(arms,1,q[1],right,right+delta,R,0.,v=.012)
        if not motion.ok:continue
        rseq=torch.stack([q[1],*motion.traj])
        loc=np.linspace(0,len(rseq)-1,min(len(rseq),13)).astype(int)
        for_path=arms.gap(seq,rseq[-1].expand_as(seq),half=half)
        out=arms.gap(q[0].expand_as(rseq[loc]),rseq[loc],half=half)
        back=arms.gap(qgoal.expand_as(rseq[loc]),rseq[loc],half=half)
        if min(float(t.min()) for t in (for_path,out,back))<calib.TIP:continue
        return motion,right,R,dict(shift=delta.round(4).tolist(),old_mm=round(1000*base.min()),safe_mm=round(1000*safe.min()))
    return None

def request(ctx,B,motion):
    packet={'move':motion,'done':False,'cancel':False}
    B.present_request=packet
    while not packet['done']:
        if ctx.result.get('basket')=='not held':return False
        yield
    return ctx.result.get('basket')=='held'
