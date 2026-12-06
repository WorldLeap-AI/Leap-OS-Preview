"""箱内松爪后的局部退手。只有不可能原地竖升时，才缩短竖升或循原下降段退回。"""
import numpy as np
from ..motion import Line, Path


def recording(test, history, ctx, arm):
    history.append(ctx.q[arm].clone())
    def sample():
        history.append(ctx.q[arm].clone())
        return test()
    return sample


def checked_rise(ctx,arm,original,point,top,grip,speed,limit,descent):
    if getattr(original,'what',None)!='rise_joint':
        return original
    q=ctx.q[arm]
    _,rotation=ctx.arms.fk(arm,q)
    # [src:hand-set] shorten the unreachable vertical segment progressively while keeping the measured hand orientation.
    for fraction in (1.,.75,.5,.25):
        end=point+fraction*(top-point)
        trial=Line(ctx.arms,arm,q,point,end,rotation,grip,v=speed,lim=limit,cap=200,what='rise_vertical')  # [src:hand-set] the Line cap the script uses
        if trial.ok:
            ctx.note('box rise: shorter vertical',arm,round(float(end[2]-point[2]),4))
            return trial
    if len(descent)>1:
        # [src:measured] retrace the last descent from its actual joint samples, after checking that it leads upwards.
        xyz=np.stack([ctx.arms.fk(arm,z)[0].numpy() for z in reversed(descent)])
        # [src:calib] allow the arm's four-millimetre IK position tolerance on an upward exit.
        if xyz[-1,2]>point[2]+.004 and np.min(xyz[:,2])>=point[2]-.004:
            ctx.note('box rise: retrace descent',arm,round(float(xyz[-1,2]-point[2]),4))
            return Path(list(reversed(descent)),grip,cap=30,what='rise_retrace')
    ctx.note('box rise: descent not usable',arm)
    return original
