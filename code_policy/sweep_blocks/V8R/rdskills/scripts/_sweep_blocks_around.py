"""先从可见小物侧面绕到件后，再沿原方向向箕内推；各段保持平放刷的腕姿。"""
import numpy as np
from . import _sweep_blocks_review as flat

def paths(arms,arm,q,tool,Rv,point,goal,widths):
    d=point-goal;d=d/np.linalg.norm(d);cross=np.array([-d[1],d[0]])
    edge=arms.fk(arm,q[arm])[0].numpy()[:2]+(Rv@tool.edge)[:2]
    # [src:measured] 用实测刃宽决定件后净距和退出抬升，沿用原接触笔的下压量。
    row=tool.row;up=-.45*row;stand=point+d*max(.025,.4*row)
    options=[]
    offset=(edge-point)@cross
    # [src:measured] 从当前刷子所在侧绕，保留一个可见刃宽的侧方净距，再沿件后方横向进入。
    sign=1. if offset>=0 else -1.
    for sgn in (sign,-sign):
        across=sgn*max(abs(offset),row)
        corner1=edge+cross*(across-offset)
        corner2=stand+cross*across
        options.append(([corner1,corner2,stand],[.003,.003,.003]))
    reason=[]
    for pts,press in options:
        first,why=flat.flat_path(arms,arm,q[arm],q[1-arm],tool,Rv,pts,press,widths)
        if first is None:reason.append(why);continue
        second,why=flat.flat_path(arms,arm,first.traj[-1],q[1-arm],tool,Rv,[goal,stand],[.003,up],widths)
        if second is None:reason.append(why);continue
        return (first,second),dict(waypoints=np.array(pts).round(3).tolist(),goal=goal.round(3).tolist(),steps=[len(first.traj),len(second.traj)])
    return None,reason

def work(ctx,state,point,goal):
    arm=state['to_arm']
    moves,why=yield from ctx.call(paths,ctx.arms,arm,[v.clone() for v in ctx.q],state['tool'],state['R_v'],np.asarray(point),np.asarray(goal),flat.grip_widths(ctx),pool='cpu')
    ctx.note('approach route',why)
    if moves is None:return False
    for move,name in zip(moves,('go_behind_item','inward_and_return')):
        move.free=False
        yield from ctx.run({arm:move},name)
        ctx.note('target phase ended',name,[float(v) for v in ctx.grip])
    return True
