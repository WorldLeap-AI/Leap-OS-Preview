"""仅在独立多视图一致找到错向实物后，把可安全上提的物件拿到桌面重新定向。"""
import dataclasses
import numpy as np
import torch
from scipy.spatial import cKDTree
from .. import skills as S
from ..motion import Line
from . import _pack_objects_into_box_lib as P
from . import _pack_objects_into_box_par as PAR
from ._pack_objects_into_box_check_views import clear_route
from . import _pack_objects_into_box_check_live as vision


def same_seen(found,kind,xy,scale):
    # [src:measured] allow the head ray to meet the table away from the centre of a tall object.
    near=[g for g in found if g.prompt==kind and np.linalg.norm(g.xy[:2]-xy)<=scale]
    return near[0] if len(near)==1 else None


def remove_receipt(ctx,box,record):
    box.contents[:]=[f for f in box.contents if f is not record["foot"]]
    receipts=ctx.mem.get("pack_receipts",[])
    receipts[:]=[r for r in receipts if r is not record]


def clear_stage(ctx,plan,est,box,obstacles):
    """Check the approach, the vertical extraction, and the model of the object across the rim."""
    arm=plan.arm
    if plan.info.get("wall_grasp") or not clear_route(ctx,arm,ctx.q[arm],plan.q_pre,obstacles):
        return False
    if not len(plan.way) or plan.way[-1][0]!="release":
        return False
    # [src:measured] a horizontal carry only after the lowest point clears the wall or flap.
    if est.points[:,2].min()+plan.way[0][1][2]-plan.pos[2] < P.TZ+box.top_h+est.res:
        return False
    pts=np.asarray(est.points)
    # [src:measured] boundary cloud at the measured resolution, conservative clearance to fixed obstacles.
    tree=cKDTree(obstacles) if len(obstacles) else None
    spacing=max(est.res, .003)  # [src:hand-set] retain surface samples at least as finely as the inspection voxel size
    cell=np.floor(pts/spacing).astype(int)
    pts=pts[np.unique(cell,axis=0,return_index=True)[1]]
    rel=(pts-np.asarray(plan.pos))@plan.R.numpy()
    pose=plan.pre
    rot=plan.R
    joints=plan.q_pre
    legs=[('down',plan.pos,plan.R),('lift',plan.lift,plan.R)]+[(n,p,r) for n,p,r,_ in plan.way]
    for name,goal,new_rot in legs:
        move=Line(ctx.arms,arm,joints,pose,goal,rot,0.,v=.008,lim=.045,R1=new_rot,what='stage_preview')  # [src:hand-set] sample the actual Cartesian approach
        if not move.ok or not move.traj:
            return False
        track=torch.stack(move.traj)
        opened=plan.g.half if name=='down' else plan.g.cw/2
        # [src:hand-set] the fingertips may approach the tabletop but cannot cross walls or other contents.
        ok=ctx.arms.clear(arm,track,table_margin=-.001,obstacles=obstacles,obstacle_margin=.004,half=opened)
        if not ok.all():
            return False
        other=ctx.q[1-arm].expand(len(track),-1)
        gap=ctx.arms.gap(track,other) if arm==0 else ctx.arms.gap(other,track)
        if not (gap>=.04).all():  # [src:hand-set] spare room between the complete arm models
            return False
        if name!='down' and tree is not None:
            # [src:measured] both intermediate hand poses and the ego-relative cloud follow the grasp.
            for q in track:
                tcp,r=ctx.arms.fk(arm,q)
                world=rel@r.numpy().T+tcp.numpy()
                if tree.query(world,k=1)[0].min()<2*est.res:
                    return False
        pose,rot,joints=goal,new_rot,track[-1]
    return True


def repair(ctx,record,box,want,container,prompts_box,done):
    from .pack_objects_into_box import _queue, _moved_est, _spread, _grasps, _arm_order
    from .. import fronts
    kind=record["kind"];pose=record["pose"];est=record["est"]
    if not pose or kind in fronts.GENERIC:
        return False
    found=yield from S.see(ctx,[kind],threshold=.3,max_area=40000) # [src:hand-set] use the task's usual recognition setting
    scale=max(.025,.5*float(est.height)) # [src:hand-set] include the coarse head projection's error before remeasurement
    seen=same_seen(found,kind,pose['xy'],scale)
    if seen is None:
        return False
    yield from S.scene(ctx)
    if record['state']=='outside':
        frames=yield from vision.capture(ctx,[kind],(None,0,1))
        fresh,new_pose=yield from ctx.call(vision.inspect,record,frames,box,want,pool='cpu')
        if fresh!='outside' or np.linalg.norm(new_pose['xy']-pose['xy'])>scale:
            return False
        seen.info['kind']=kind
        remove_receipt(ctx,box,record)
        return bool((yield from _queue(ctx,box,want,container,prompts_box,done,[seen])))
    if record['state']!='wrong heading' or not pose.get('unique'):
        return False
    # The new close views, not a commanded release pose, locate the object for this grasp.
    current=_moved_est(est,pose['xy'],pose['turn'])
    current.points[:,2]+=pose['support'];current.table_z+=pose['support']
    front=P.wrap(record['front']+pose['turn']) if record['front'] is not None else None
    other_contents=[f for f in box.contents if f is not record['foot']]
    geometry=dataclasses.replace(box,contents=other_contents)
    external,_=S.obstacles_except(ctx,seen.mask)
    if len(external):
        frame=np.abs(box.frame(external[:,:2]))
        external=external[np.any(frame>np.array([box.length,box.width])/2,axis=1)]
    walls=PAR.walls_now(geometry)
    obstacles=np.concatenate((walls,external)) if len(external) else walls
    spots=_spread(P.free_spots(box,*current.size,current.yaw,external))
    cands=yield from _grasps(ctx,current,{},front,fronts.FRONT_RULES.get(kind))
    arms=_arm_order(current,box)
    transit=box.top_h+current.res*2+.025  # [src:measured] above the highest measured flap, with a small transport clearance
    knobs=dict(wallx=1.) # [src:common-sense] prohibit grasps through container walls
    for spot in spots:
        def veto(plan):
            return not clear_stage(ctx,plan,current,geometry,obstacles)
        ok,plan,why=yield from P.pick_place(ctx,current,cands,arms,0.,geometry,dict(xy=spot),transit,.003,0.,obstacles,external,
                                            retries=0,kn=knobs,veto=veto) # [src:hand-set] ordinary table release clearance
        if why in ('no plan','veto'):
            continue
        if not ok:
            ctx.note('orientation repair: stage failed',kind,why)
            return False
        yield from S.retreat(ctx,plan.arm)
        found=yield from S.see(ctx,[kind],threshold=.3,max_area=40000)
        g=same_seen(found,kind,spot,.08) # [src:hand-set] the normal relay acceptance radius
        ctx.note('orientation repair: table witness',kind,bool(g))
        if g is None:
            return False
        remove_receipt(ctx,box,record)
        g.info['kind']=kind
        return bool((yield from _queue(ctx,box,want,container,prompts_box,done,[g])))
    ctx.note('orientation repair: no clear route',kind)
    return False
