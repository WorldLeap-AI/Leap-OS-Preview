"""Stop an exterior stroke when the gripper encoder moves away from its closed reading."""
from ..motion import Path
from ._push_watch import withdraw


def run(ctx,stroke,motion,height):
    arm=stroke.arm
    threshold=.006  # [src:calib] fraction of full encoder travel, above closed-pose quantisation
    while float(ctx.grip[arm])<=threshold:
        try:
            tick=next(motion)
        except StopIteration as end:
            return False,end.value
        yield tick
    motion.close()
    ctx.tq=ctx.q.clone()
    ctx.tg.zero_()
    ctx.note("encoder opening under closed command",arm,float(ctx.grip[arm]))
    up=yield from ctx.call(withdraw,ctx.arms,arm,ctx.q[arm].clone(),max(.05,2*height),pool="cpu")
    if up is not None:
        yield from ctx.run({arm:Path(up,0.,settle_tol=.02,cap=4,what="clear closed tip")},"clear closed tip")
    return True,None
