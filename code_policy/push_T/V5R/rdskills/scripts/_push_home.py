"""Clear both open finger envelopes before opening on withdrawal."""
import itertools
import numpy as np
from .. import calib


def clear(arms,q,centre,radius,top):
    # [src:calib] Enclose the complete open fingers and the swept volume between closed and open.
    extent=calib.OPEN_GAP*.5+calib.FINGER_THICK
    lateral=max(calib.PAD_H,calib.FINGER_THICK)
    corners=np.array(list(itertools.product((calib.TIP-calib.FINGER_LEN,calib.TIP),
                                            (-extent,extent),(-lateral,lateral))))
    for arm in (0,1):
        tcp,rotation=arms.fk(arm,q[arm])
        world=corners@np.asarray(rotation).T+np.asarray(tcp)
        lo,hi=world.min(axis=0),world.max(axis=0)
        if lo[2]>top+calib.FINGER_THICK:continue
        nearest=np.clip(centre,lo[:2],hi[:2])
        if np.linalg.norm(nearest-centre)<=radius+calib.FINGER_THICK:return False
    return True


def direct(arms,q,goal,centre,radius,top):
    import torch
    # [src:calib] Test unloaded joint interpolation at half cruise spacing, with the full open-hand envelopes.
    count=max(2,int(np.ceil(float((goal-q).abs().max())/.09))+1)
    f=torch.linspace(0.,1.,count,device=q.device)[:,None,None]
    poses=q[None]+f*(goal-q)[None]
    if any(not bool(arms.clear(a,poses[:,a]).all()) for a in (0,1)):return False
    if any(not clear(arms,pose,centre,radius,top) for pose in poses):return False
    # [src:model] Independent arms may advance at different rates on the same joint-space path.
    gaps=arms.gap(poses[:,0].repeat_interleave(count,dim=0),poses[:,1].repeat(count,1))
    return bool((gaps>calib.FINGER_THICK).all())


def return_motion(ctx,centre,radius,top):
    from .. import skills as S
    from ..motion import JointMove
    if not (yield from ctx.call(direct,ctx.arms,ctx.q.clone(),ctx.q_start.clone(),centre,radius,top,pool="cpu")):
        yield from S.go_home(ctx,v=.18)
        return
    # [src:calib] Use the measured unloaded acceleration with the original clearance and joint cruise speed.
    moves={a:JointMove(ctx.q_start[a],1.,v=.18,acc=.045,tol=.02,cap=80,what="home") for a in (0,1)}
    ctx.note("clear return to start")
    yield from ctx.run(moves,"go_home")
