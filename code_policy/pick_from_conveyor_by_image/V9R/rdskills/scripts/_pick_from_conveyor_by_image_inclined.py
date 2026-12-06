"""把带坐标中的双侧接触轨迹变换到不同方位，用当前关节检验截获与举起。"""
import math
import numpy as np
import torch
from rdskills import calib,grasp,belt_move as bm
from ._pick_from_conveyor_by_image_opposed import poses,sample,pad_points,distance

def bad_entry(c,model,table):
    ring=model.copy();ring[:2]=0
    tip=c.tcp_ref+c.a*calib.TIP-np.r_[model[:2],0.]
    half=max(0.,.054*c.open_cmd-.0095)
    geom=sample(True)
    paths=[tip+pad_points(c.R,s,half,*geom) for s in (-1,1)]
    # 原位姿两指整条入场和指体；体素分辨率内的微差不作为替换依据。
    gap=min(distance(p,ring,table).min() for p in paths)
    return float(gap)

def grasp_poses(model,table):
    opts=poses(model,table);used=set();selected=[]
    for o in opts:
        s,R,tcp,half,inn,out,gaps=o
        key=tuple(np.round(R.flatten(),2))
        if key in used or min(gaps)<.002:continue  # [src:calib] 留半个外形体素分辨率的进指净空。
        used.add(key);selected.append(o)
        if len(selected)>=6:break
    for n,o in enumerate(selected):
        s,R,tcp,half,inn,out,gaps=o
        for yaw in np.deg2rad(np.arange(0.,360.,30.)):
            co,si=np.cos(yaw),np.sin(yaw)
            Z=np.array([[co,-si,0],[si,co,0],[0.,0.,1.]])
            p=Z@tcp+np.r_[model[:2],0.]
            for flip in (1,-1):
                orientation=Z@R@np.diag([1.,flip,flip])
                if orientation[1,0]<-.18:continue
                direction=math.atan2(orientation[1,1],orientation[0,1])
                width=2*half-inn[0]-out[0]
                g=grasp.Grasp(p.copy(),direction,half,width,-s,float(p[2]-table),False,'inclined_rim')
                g.info.update(inner_normal_z=round(inn[2],2),outer_normal_z=round(out[2],2),skin_gaps_mm=(1000*np.array(gaps)).round(1).tolist())
                yield n,g,p,orientation,half

def choose(arms,q,est,c,model,now,minimum,meet,check,others=()):
    from rdskills.scripts import _pick_from_conveyor_by_image_slant as slant
    base=bad_entry(c,model,est.table_z)
    if base>=-est.res:return None,('原开指没有明确穿入',round(1000*base,1))
    pool=[p for p in grasp_poses(model,est.table_z) if slant.clear_of([p[1]],others)]
    stats=[]
    for x in meet:
        options=[];work=[]
        for rank,g,p,R,half in pool:
            tg=c.t_ref+round((x-p[0])/c.v[0]);tilt=math.acos(np.clip(-R[2,0],-1,1))
            back=max(.05,(2*model[2]-est.table_z+bm.CLEAR-(p+calib.TIP*R[:,0])[2])/-R[2,0])
            alt=bm.Catch(0,g,R,p,c.v,c.t_ref,tg,back,x,calib.open_cmd(half),tilt,lift=c.lift)
            alt.t_start=alt.t_pre
            if alt.t_pre<now+bm.SLACK+6 or (minimum is not None and tg<minimum):continue
            k=len(work);rt=torch.tensor(R,dtype=torch.float32)
            work.extend([(alt.pose_at(t),rt) for t in (alt.t_start,alt.t_hover,tg,alt.t_close,alt.t_end)])
            options.append((k,rank,alt))
        if not work:continue
        solved=arms.solve_many(0,work,q[0],seeds=5,iters=35)
        hits=[]
        for k,rank,alt in options:
            if not all(ok for _,ok in solved[k:k+5]):continue
            alt.q_start=solved[k][0];move=bm.move_steps(q[0],alt.q_start)
            if now+move+bm.SLACK>alt.t_start:continue
            hits.append((move+.5*rank,alt))
        stats.append((x,len(options),len(hits)))
        for _,alt in sorted(hits,key=lambda pair:pair[0]):
            bm.build_path(arms,alt)
            if not alt.ok or not check(alt):continue
            alt.info.update(inclined_rim=True,previous_grasp_kind=c.g.kind,old_gap_mm=round(1000*base,1),kind=alt.g.kind,arm=0,t_g=alt.t_g,t_pre=alt.t_pre,
                            x_meet=alt.x_meet,cw=alt.g.cw,tcp_ref=alt.tcp_ref.round(4).tolist(),tilt_deg=round(math.degrees(alt.tilt),1),**alt.g.info)
            return alt,stats
    return None,stats

def candidate(arms,q,head,est,c,now,minimum,riders,bu,meet,photos):
    from scipy.spatial import cKDTree
    from . import _pick_from_conveyor_by_image_track as track
    from . import _pick_from_conveyor_by_image_ring_photo as photo
    from . import _pick_from_conveyor_by_image_round_edges as edge
    from . import _pick_from_conveyor_by_image_rim_transit as transit
    ring=photo.measure(photos,c.t_ref,c.v,est.table_z)
    if ring is None:return None,None
    result=edge.fit(est,ring)
    if result is None:return None,None
    model,fits=result
    coverage=min(min(f[1:]) for f in fits)
    if coverage<.86:return None,None  # [src:hand-set] 上方与侧面都须有可见的大部分轮廓支持。
    parts=[];unmapped=[]
    for detections,views,places in riders:
        if len(detections)>=3 and (views or np.linalg.norm(c.v)*(detections[-1].t-detections[0].t)>.08):
            neighbour=track.shape_job(head,detections,c.v,c.t_ref,views)
            if neighbour is not None and neighbour.ok:
                parts.append(neighbour.points)
                continue
        unmapped.extend(places)
    tree=cKDTree(np.concatenate(parts)) if parts else None
    def clear(alt):
        return transit.safe(arms,q,est,alt,now,tree,bu)
    alt,checks=choose(arms,q,est,c,model,now,minimum,meet,clear,others=unmapped)
    return alt,dict(coverage=round(coverage,3),section_mm=np.rint(1000*np.r_[model[2]-est.table_z,model[3:]]).astype(int).tolist(),
                    mapped=len(parts),unmapped=len(unmapped)//3,search=checks if alt is None else None)
