"""仍握两件工具时，按机器人投影选择能看清上一视角遮挡区域的贴桌让刷路线。"""
import numpy as np
from .. import calib,skills
from ..cameras import robot_mask
from . import _sweep_blocks_review as review

def choose(arms,cam,arm,q,tool,Rv,lip,half,side,history,press,widths):
    point,_=arms.fk(arm,q[arm]);edge=np.asarray(point[:2])+(Rv@tool.edge)[:2]
    away=edge-lip;length=np.linalg.norm(away)
    if length<.01:return None,{'why':'刃与箕口重叠'}  # [src:measured] 小于头图定位误差。
    away/=length;across=np.array([-away[1],away[0]])
    # [src:calib] 格点只采标定桌面，步长取当前刃宽的十分之一，格点计数代表能看清的桌面面积。
    (xlo,xhi),(ylo,yhi)=calib.TABLE_XY
    spacing=max(.008,tool.row*.1)
    X,Y=np.meshgrid(np.arange(xlo,xhi,spacing),np.arange(ylo,yhi,spacing))
    xy=np.c_[X.ravel(),Y.ravel()]
    uv=cam.project(np.c_[xy,np.full(len(xy),calib.TABLE_Z+.01)])[:2]
    u,v=np.rint(uv).astype(int)
    valid=(u>=0)&(u<cam.W)&(v>=0)&(v<cam.H)
    # [src:measured] 箕内区域用实际口沿和半宽剔除；原识别器过去见过的小物附近优先观察。
    valid&=(side*(xy[:,0]-lip[0])>0)|(np.abs(xy[:,1]-lip[1])>half)
    u=u[valid];v=v[valid];xy=xy[valid]
    before=robot_mask(cam,arms,q,grow=1.)[v,u]
    if not before.any():return None,{'why':'工作区里没有机械臂遮挡'}
    xy=xy[before];u=u[before];v=v[before]
    weights=np.ones(len(u))
    if len(history):
        distance=np.linalg.norm(xy[:,None]-np.asarray(history)[None,:,:],axis=2).min(1)
        weights+=np.exp(-.5*(distance/tool.row)**2)  # [src:measured] 朝初次无遮挡头图的小物周围一个刷宽加权。
    best=None;score=0;record=None
    for scale in (1.,1.75):  # [src:hand-set] 两个让位幅度均相对本局实测刷宽。
        for direction in (away,across,-across,-away):
            dest=edge+scale*tool.row*direction
            # [src:measured] 平放的刷不得途经箕口内；按本刷半宽保守扩展簸箕的容纳带。
            way=edge+np.linspace(0,1,9)[:,None]*(dest-edge)
            crosses=(side*(way[:,0]-lip[0])<0)&(np.abs(way[:,1]-lip[1])<half+.5*tool.row)
            if crosses.any():continue
            path,_=review.flat_path(arms,arm,q[arm],q[1-arm],tool,Rv,[dest],press,widths)
            if path is None:continue
            new=list(q);new[arm]=path.traj[-1]
            exposed=~robot_mask(cam,arms,new,grow=1.)[v,u]
            # [src:measured] 新刷头自己的宽带仍会挡住头相机；不把它的投影算入面积。
            hand,_=arms.fk(arm,new[arm]);shaft=dest-np.asarray(hand[:2])
            f=np.clip((xy-np.asarray(hand[:2]))@shaft/max(shaft@shaft,1e-8),0.,1.)
            near=np.linalg.norm(xy-np.asarray(hand[:2])-f[:,None]*shaft,axis=1)
            exposed&=near>.3*tool.row
            value=float(weights[exposed].sum())
            if value>score:
                score=value;best=path;record=dict(grid=int(exposed.sum()),old=int(len(xy)),target=dest.round(3).tolist())
    return best,record or {'why':'没有可行的让位能多看见桌面'}

def reveal(ctx,state,lip,pan_p,brush_p,small_p):
    arm=state['to_arm'];tool=state['tool'];p,_=ctx.arms.fk(arm,ctx.q[arm])
    press=float(calib.TABLE_Z-p[2]-(state['R_v']@tool.edge)[2])
    move,details=yield from ctx.call(choose,ctx.arms,ctx.head,arm,[v.clone() for v in ctx.q],tool,state['R_v'],np.asarray(lip),state['hb']['half'],state['side'],state['things'],press,review.grip_widths(ctx),pool='cpu')
    ctx.note('table view plan',details)
    if move is None:return None
    move.free=False
    yield from ctx.run({arm:move},'uncover_table')
    if min(float(g) for g in ctx.grip)<skills.HELD_READ:return None
    own=robot_mask(ctx.head,ctx.arms,ctx.q,grow=1.)
    return (yield from ctx.call(review.survey,ctx.head,ctx.rgb('cam_head').copy(),own,pan_p,brush_p,small_p))
