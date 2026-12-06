"""Locate a whole holder when the original selected mask ends at its narrow upright."""
import cv2
import numpy as np
from .. import calib, seg
from . import _store_laptop_and_headphones_holder as H
from . import _store_laptop_and_headphones_scene_features as S

def selected_post(prior):
    if prior is None:return None
    mask=prior["mask"]
    n,labels,stats,_=cv2.connectedComponentsWithStats(mask.astype("uint8"))
    if n<2:return None
    selected=labels==(1+int(np.argmax(stats[1:,-1])))
    # [src:common-sense] The upright must account for most of the first segmented object.
    if selected.sum()<=mask.sum()/2 or H.covers(selected,mask):return None
    axis=H.axis_pixels(selected)
    return None if axis is None else (prior["score"],axis,selected)

def wrist_region(head,wrist,post):
    # [src:measured] Use the ray through the observed bottom only to centre the search image.
    # The supporting post can start above the table. Confirm both ends independently before using any measurement.
    cam,wc=head[0],wrist[0]
    a=post[1]
    foot=cam.to_plane(a[-1,0],a[-1,1],calib.TABLE_Z)
    ray=cam.rays(a[0,0],a[0,1])
    den=ray[:2]@ray[:2]
    if den<1e-8:return None
    t=(foot[:2]-cam.pos[:2])@ray[:2]/den
    if t<=0 or not np.isfinite(foot).all():return None
    pk=np.r_[foot[:2],cam.pos[2]+t*ray[2]]
    u,v,d=wc.project(np.stack([pk,foot]))
    if min(d)<=0:return None
    return np.column_stack((u,v))

def square(view,centre,side):
    cam,rgb,hide=view
    x,y=centre;x0=max(0,int(np.floor(x-side/2)));y0=max(0,int(np.floor(y-side/2)))
    x1=min(cam.W,int(np.ceil(x+side/2))+1);y1=min(cam.H,int(np.ceil(y+side/2))+1)
    # [src:hand-set] Reject empty or sub-descriptor-width search regions.
    if min(x1-x0,y1-y0)<16:return None
    return np.s_[y0:y1,x0:x1]

def local_posts(head,view,a):
    projected=wrist_region(head,view,a)
    if projected is None:return []
    # [src:measured] A window with twice the projected span leaves room around both endpoints.
    roi=square(view,projected.mean(0),2*np.linalg.norm(projected[1]-projected[0]))
    if roi is None:return []
    cam,rgb,hidden=view
    # [src:instruction] The localized search must still identify the headphone stand's supporting post.
    scores,masks=seg.segmenter().many(rgb[roi].copy(),[H.POST],.1,30)[H.POST]
    result=[]
    for score,m in zip(scores,masks):
        if score<.5 or hidden[roi][m].mean()>.5:continue
        mask=np.zeros_like(hidden);mask[roi]=m&~hidden[roi]
        if not mask.any():continue
        axis=H.axis_pixels(mask)
        if axis is not None:result.append((float(score),axis,mask))
    return result

def identify(head,wrists,roles):
    a=selected_post(roles.get("stand"));laptop=roles.get("lap")
    if a is None or laptop is None:return None
    seen=[];head_features=None;head_names={}
    for eye,view in enumerate(wrists):
        roi=wrist_region(head,view,a)
        if roi is None or square(view,roi.mean(0),2*np.linalg.norm(roi[1]-roi[0])) is None:continue
        def confirmed_posts(rods):
            for b in rods:
                world=H.post_pair(head,view,a,b)
                if world is not None:yield b,world
        candidates=list(confirmed_posts(H.rods(view)))
        if not candidates:candidates=list(confirmed_posts(local_posts(head,view,a)))
        if not candidates:continue
        if head_features is None:head_features=S.features(head)
        context=S.scene(head,view,head_features,S.features(view),{"lap":laptop}).get("lap",(0,0.))
        # [src:calib] Require at least three separated feature cells on the independently named laptop,
        # spread at least from a finger midpoint to its tip. This verifies the camera correspondence away from the post.
        if context[0]<3 or context[1]<calib.FINGER_LEN/2:continue
        for b,world in candidates:
            # [src:measured] Two then three post lengths frame the upright with its connected crown and foot.
            for scale in (2,3):
                if scale not in head_names:head_names[scale]=H.crop_names(head,a[2],scale)
                got=H.choose(head,view,a,b,head_names[scale],H.crop_names(view,b[2],scale),world)
                if got is not None:
                    role,mask=got
                    seen.append((role,eye,mask,world[1]));break
    if not seen:return None
    best=max(seen,key=lambda x:x[0]["score"])
    if any(np.linalg.norm(other[3]-best[3])>calib.FINGER_THICK for other in seen):return None
    return best[:3]

