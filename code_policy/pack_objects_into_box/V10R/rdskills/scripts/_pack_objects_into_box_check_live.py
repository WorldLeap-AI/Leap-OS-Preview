"""松手后记录独立的视觉证据。预留下次放置的区域与已被看清的结果分别存储。"""
import math
import cv2
import numpy as np
from scipy.spatial import ConvexHull,QhullError
from .. import skills as S, fronts
from ..cameras import triangulate
from . import _pack_objects_into_box_check_metric as metric
from . import _pack_objects_into_box_check_shape as shape


def new_receipt(ctx,kind,est,front,foot):
    records=ctx.mem.setdefault("pack_receipts",[])
    # A repeated attempt at a different location cannot confirm the earlier release on its own.
    current=dict(kind=kind,est=est,front=front,foot=foot,views={},state="unseen",pose=None)
    try:
        current["shell"]=est.points[ConvexHull(est.points).vertices]
    except QhullError:
        current["shell"]=None
    records.append(current)
    ctx.mem["pack_release_count"]=ctx.mem.get("pack_release_count",0)+1
    return current


def contours(rgb,exclude,names):
    result=S.S.segmenter().many(rgb,names,.15,30)  # [src:hand-set] retain small visible parts for a later multi-view test
    observations=[]
    for noun,(scores,masks) in result.items():
        for score,mask in zip(scores,masks):
            clean=mask & ~exclude
            if clean.sum()<30: # [src:hand-set] reject masks with too few pixels for an outline
                continue
            loops,_=cv2.findContours(clean.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
            if not loops:
                continue
            poly=cv2.approxPolyDP(max(loops,key=cv2.contourArea),1.,True)[:,0,:] # [src:calib] one-pixel contour tolerance
            cut=bool(clean[:2].any() or clean[-2:].any() or clean[:,:2].any() or clean[:,-2:].any())
            observations.append([noun,float(score),float(clean.sum()/mask.sum()),cut,poly])
    return observations


def part_contours(rgb,excluded,whole):
    prompts=dict(fronts.PARTS)
    for n in ('hammer','mallet'):
        prompts[n]=(('hammer head',1.),('handle',-.5))
    for n in ('shoe','sneaker','boot','slipper'):
        prompts[n]=(('toe of shoe',1.),('heel of shoe',-1.))
    nouns={r[0] for r in whole if r[0] in prompts and metric.clean_polygon(whole,r[0]) is not None}
    parts=sorted({text for noun in nouns for text,_ in prompts[noun]})
    if not parts:
        return []
    # [src:hand-set] identify the semantic part inside the independently observed whole silhouette.
    pred=S.S.segmenter().many(rgb,parts,.30,12)
    result=[]
    for noun in sorted(nouns):
        masks=[r for r in whole if r[0]==noun]
        if len(masks)!=1 or masks[0][3] or masks[0][2]<.90:  # [src:hand-set] one uncut whole, at least 90 % of it outside the hand
            continue
        own=np.zeros(rgb.shape[:2],np.uint8)
        cv2.fillPoly(own,[np.asarray(masks[0][4],np.int32)],1)
        for word,sign in prompts[noun]:
            scores,raw=pred[word]
            match=[]
            for sc,m in zip(scores,raw):
                clean=m & ~excluded
                # [src:hand-set] a part mask of >= 12 pixels, 90 % of it outside the hand and 75 % of it on its whole
                if clean.sum()<12 or float(clean.sum())<.9*m.sum() or (own & clean).sum()<.75*clean.sum():
                    continue
                contours,_=cv2.findContours(clean.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
                if not contours:
                    continue
                poly=cv2.approxPolyDP(max(contours,key=cv2.contourArea),1.,True)[:,0,:]
                if len(poly)>=3:
                    match.append([("part",noun,word),sign,1.,False,poly.tolist()])
            if len(match)==1:
                result.append(match[0])
    return result


def capture(ctx,names,cameras,parts=False):
    got=[]
    if not names:
        return got
    q0=ctx.q.clone()
    yield from ctx.steps(2) # [src:hand-set] let camera joint readback settle
    snapshots=[]
    for arm in cameras:
        if arm is None:
            name="cam_head";cam=ctx.head;mask=S.robot_mask(cam,ctx.arms,ctx.q)
        else:
            if float((ctx.q[arm]-q0[arm]).abs().max())>.01: # [src:hand-set] discard a moving camera
                continue
            name=S.WR[arm];cam=ctx.wrist_cam(arm);mask=S.wrist_self_mask(ctx,arm)
        snapshots.append((cam,ctx.rgb(name).copy(),mask))
    for cam,rgb,mask in snapshots:
        observations=yield from ctx.call(contours,rgb,mask,names)
        if parts and observations:
            landmarks=yield from ctx.call(part_contours,rgb,mask,observations)
            observations.extend(landmarks)
        got.append((cam,observations))
    return got


def front_witness(frames,noun,box_yaw,want):
    """Locate the same named part and whole in separated views and recover the signed direction."""
    observations={}
    for cam,contours in frames:
        parent=metric.clean_polygon(contours,noun)
        if parent is None:
            continue
        for label,sign,_,_,poly in contours:
            if not isinstance(label,(tuple,list)) or len(label)!=3 or label[:2] not in (("part",noun),["part",noun]):
                continue
            samples=observations.setdefault((label[2],sign),[])
            if all(np.linalg.norm(cam.pos-c.pos)>=.015 for c,_,_ in samples):  # [src:hand-set] distinct optical centres
                samples.append((cam,parent,np.array(poly,np.float32)+.5))
    goal=box_yaw if math.cos(want-box_yaw)>=0 else box_yaw+math.pi
    votes=[]
    for (_,sign),samples in observations.items():
        centre=metric.metric_position([(c,p) for c,p,_ in samples],triangulate)
        landmark=metric.metric_position([(c,p) for c,_,p in samples],triangulate)
        if centre is None or landmark is None:
            continue
        delta=(landmark[0][:2]-centre[0][:2])*np.sign(sign)
        length=np.linalg.norm(delta)
        if length<max(.012,3*(centre[1]+landmark[1])):  # [src:hand-set] displacement must exceed localisation error
            continue
        direction=float(delta @ np.array([math.cos(goal),math.sin(goal)]))/length
        if abs(direction)>math.cos(math.radians(50)):  # [src:hand-set] accept only a clearly signed direction
            votes.append(bool(direction>0))
    return votes[0] if votes and all(v==votes[0] for v in votes) else None


def inspect(record,frames,box,want):
    item=record["kind"];est=record["est"]
    images=[]
    for cam,obs in frames:
        poly=metric.clean_polygon(obs,item)
        if poly is not None and not any(np.linalg.norm(c.pos-cam.pos)<.015 for c,_ in images): # [src:hand-set] distinct optical centres
            images.append((cam,poly))
    pos=metric.metric_position(images,triangulate)
    if pos is None:
        return "unseen",None
    point,rms=pos
    sizes=[box.s_in,box.t_in,box.wall_h,box.top_h]
    interior=metric.inside(point,box.centre,box.yaw,sizes,est.table_z,est.height,rms)
    if interior is False:
        return "outside",dict(xy=point[:2],z=point[2],views=len(images))
    if interior is None or record["shell"] is None:
        return "unseen",None
    support={0.0}|{round(float(f[4]),3) for f in box.contents if f is not record['foot']}
    source=(record["shell"],est.centre,est.table_z,est.height,est.yaw,record["front"])
    pose=shape.fit_pose(images,source,support,point,box.yaw,want)
    if pose is None:
        return "inside only",None
    observed_axis=metric.relative_axis(images,point,box.yaw)
    axis_ok=None
    if observed_axis is not None:
        degrees=math.degrees(observed_axis)
        outline_axis=True if degrees<15 else False if degrees>30 else None  # [src:hand-set] independent shape fit and broad angle bands
        if outline_axis is not None and outline_axis==pose['axis']:
            axis_ok=outline_axis
    landmark_front=front_witness(frames,item,box.yaw,want)
    front_ok=landmark_front if landmark_front is not None and landmark_front==pose['front'] else None
    pose.update(axis=axis_ok,front=front_ok,views=len(images))
    if axis_ok is False or front_ok is False:
        return "wrong heading",pose
    if axis_ok is True and front_ok is True:
        return "confirmed",pose
    return "inside only",pose


def assess(ctx,records,frames,box,want):
    for record in records:
        result,pose=yield from ctx.call(inspect,record,frames,box,want,pool="cpu")
        record.update(state=result,pose=pose)
        ctx.note("placement witness",record["kind"],result,0 if pose is None else pose.get("views",0))
    all_records=ctx.mem.get("pack_receipts",[])
    from collections import Counter
    seen=Counter(r["kind"] for r in all_records)
    confirmed=[r for r in all_records if r["state"]=="confirmed" and seen[r["kind"]]==1]
    done=ctx.mem.get("pack_done")
    if done is not None:
        done[:]=[(r["kind"],"independent post-release views") for r in confirmed]
    ctx.result["placed"]=ctx.result["placed_n"]=len(confirmed)
    ctx.result["visually_confirmed"]=[r["kind"] for r in confirmed]
    return ctx.result["visually_confirmed"]
