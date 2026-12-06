"""在测得的窄下段从侧面进指，复核从张指到夹住为止的指柱行程。"""
import math
import numpy as np
import torch
from .. import belt_move as bm, calib, grasp, grasp_search as gs
from ..kin import frame_from_axes
from . import _pick_from_conveyor_by_image_slant as slant
from ._pick_from_conveyor_by_image_round_profile import measure


def qualifies(est, original, model):
    if original is None or original.g.kind!='top' or model is None:
        return False
    # [src:hand-set] 两个视角的每张轮廓均须有九成双向覆盖。
    if any(min(lo,hi)<.90 for _,lo,hi in model.fit):
        return False
    # [src:model] 能从侧面包住下段，但从顶面降指只够夹到窄弦。
    opening=calib.OPEN_GAP
    pad=original.tcp_ref+original.R[:,0]*(calib.TIP-calib.PAD_H/2)
    return (2*model.radii[-1]>opening-est.res and
            model.radii[-1]-model.radii[0]>est.res and
            np.linalg.norm(pad[:2]-model.centre)>.5*model.radii[-1])


def skin(model,z):
    return np.interp(z,[0.,model.height],model.radii[[0,-1]])


def grasp_poses(est,model):
    # [src:model] 采样手指、指根横梁距物体的间隙。间距小于当局外形体素。
    across=np.array([-gs.FINGER_HALF,0.,gs.FINGER_HALF])
    length=np.linspace(calib.TIP-calib.FINGER_LEN,calib.TIP,26)
    half=calib.OPEN_GAP/2
    fingers=np.array([[d,y,z] for d in length for sign in (-1.,1.) for y in (sign*half,sign*(half+calib.FINGER_THICK)) for z in across])
    beam=np.array([[calib.TIP-calib.FINGER_LEN,y,z] for y in np.linspace(-calib.BEAM_HALF[0],calib.BEAM_HALF[0],37) for z in np.linspace(-calib.BEAM_HALF[1],calib.BEAM_HALF[1],9)])
    samples=np.concatenate([fingers,beam])
    # [src:hand-set] 在指垫长至半物高之间试四层、从正面及斜向进指，保留整段扫掠间隙。
    for h in np.linspace(calib.PAD_H,model.height/2,4):
        if 2*skin(model,h+gs.FINGER_HALF)+est.res>calib.OPEN_GAP:continue
        for elevation in np.radians([25,35,15,45,5]):
            for yaw in np.radians([90,65,115,40,140,15,165]):
                a=np.array([math.cos(elevation)*math.cos(yaw),math.cos(elevation)*math.sin(yaw),-math.sin(elevation)])
                u=np.array([-math.sin(yaw),math.cos(yaw),0.])
                R=frame_from_axes(a,u).numpy().astype(float)
                centre=np.r_[model.centre,est.table_z+h]
                tcp=centre-a*(calib.TIP-calib.PAD_H/2)
                base=samples@R.T+tcp
                if base[:,2].min()<est.table_z+est.res/2:continue
                back=max(model.radii[-1]+gs.FINGER_HALF,bm.LOWLEAN_BACK)
                sweep=base[None]-np.linspace(0,back,16)[:,None,None]*a
                z=sweep[:,:,2]-est.table_z
                within=(z>=0)&(z<=model.height)
                dist=np.linalg.norm(sweep[:,:,:2]-model.centre,axis=2)-skin(model,z)
                if np.any(within & (dist<est.res*.5)):continue
                # 节点按夹轴与指片记录。确定抓法后用实际闭合姿态跟随带速。
                angle=math.atan2(u[1],u[0]);width=float(2*skin(model,h))
                g=grasp.Grasp(tcp.copy(),angle,half,width,0.,float(h),False,'under_lid')
                yield g,R,tcp,back,math.pi/2-elevation


def choose(arms,q,est,c,now,minimum,others,meet,check=None,model=None):
    if model is None:model=measure(est)
    if not qualifies(est,c,model):return None,('轮廓或原夹点不满足',)
    pool=[p for p in grasp_poses(est,model) if slant.clear_of([p[0]],others)]
    if not pool:return None,('下段入指不清',)
    stats=[]
    # [src:model] 在原交会时钟按起位、悬停、闭抓和举起点批量求解，随后逐步验证整条样条。
    for x in meet:
        sets=[];poses=[]
        for g,R,tcp,back,tilt in pool:
            tg=c.t_ref+round((x-tcp[0])/c.v[0])
            alt=bm.Catch(c.arm,g,R,tcp,c.v,c.t_ref,tg,back,x,1.,tilt=tilt,lift=c.lift)
            alt.t_start=alt.t_pre
            if (minimum is not None and alt.t_g<minimum) or alt.t_pre<now+bm.SLACK+6:continue
            k=len(poses);Rt=torch.as_tensor(R,dtype=torch.float32)
            poses.extend((alt.pose_at(t),Rt) for t in (alt.t_pre,alt.t_hover,alt.t_g,alt.t_close,alt.t_end))
            sets.append((k,alt))
        if not sets:continue
        sols=arms.solve_many(c.arm,poses,q[c.arm],seeds=6,iters=40)
        valid=[]
        for k,alt in sets:
            choices=sols[k:k+5]
            if not all(ok for _,ok in choices):continue
            start=choices[0][0];move=bm.move_steps(q[c.arm],start)
            if now+move+bm.SLACK>alt.t_start:continue
            alt.q_start=start
            valid.append((move,alt))
        stats.append((x,len(sets),len(valid)))
        for move,alt in sorted(valid,key=lambda pair:pair[0]):
            bm.build_path(arms,alt)
            if not alt.ok:continue
            seq=torch.stack(alt.traj)
            if not arms.clear(c.arm,seq,table_margin=0.,half=calib.OPEN_GAP/2).all():continue
            fixed=q[1-c.arm].expand_as(seq)
            gap=arms.gap(seq,fixed) if c.arm==0 else arms.gap(fixed,seq)
            if float(gap.min())<calib.TIP:continue
            if check is not None and not check(alt):continue
            alt.info.update(under_lid=True,move=move,kind=alt.g.kind,x_meet=alt.x_meet,
                           t_g=alt.t_g,t_pre=alt.t_pre,arm=alt.arm,cw=alt.g.cw,
                           diameter_mm=np.rint(2000*model.radii[[0,-1]]).astype(int).tolist(),
                           shift_mm=np.rint(1000*(alt.tcp_ref-c.tcp_ref)).astype(int).tolist(),
                           side=False,tcp_ref=alt.tcp_ref.round(4).tolist(),
                           tilt_deg=round(math.degrees(alt.tilt),1))
            return alt,stats
    return None,stats

def candidate(arms,q,head,est,c,now,minimum,riders,bu,meet):
    from scipy.spatial import cKDTree
    from . import _pick_from_conveyor_by_image_track as track
    from . import _pick_from_conveyor_by_image_wall_transit as transit
    profile=measure(est)
    if not qualifies(est,c,profile):
        return None,None
    parts=[];unmapped=[]
    for detections,views,places in riders:
        if len(detections)>=3 and (views or np.linalg.norm(c.v)*(detections[-1].t-detections[0].t)>.08):  # [src:measured] 单头图须有至少约一掌宽的随带视差。
            neighbour=track.shape_job(head,detections,c.v,c.t_ref,views)
            if neighbour is not None and neighbour.ok:
                parts.append(neighbour.points)
                continue
        unmapped.extend(places)
    tree=cKDTree(np.concatenate(parts)) if parts else None
    def clear(alt):
        return transit.safe(arms,q,est,alt,now,tree,bu)
    alt,checks=choose(arms,q,est,c,now,minimum,unmapped,meet,check=clear,model=profile)
    return alt,dict(wall_mm=np.rint(2000*profile.radii[[0,-1]]).astype(int).tolist(),
                    mapped=len(parts),unmapped=len(unmapped)//3,search=checks if alt is None else None)
