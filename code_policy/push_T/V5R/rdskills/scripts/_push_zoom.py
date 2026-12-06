"""Look again at small objects in magnified crops using the same camera geometry and semantic prompts."""
import cv2
import numpy as np
from .. import skills as S, seg
from ..cameras import Cam,robot_mask


def detect(cam,rgb,exclude,prompts):
    model=seg.segmenter()
    H,W=rgb.shape[:2]
    crop_w,crop_h=round(.61*W),round(.63*H)  # [src:hand-set] overlapping crops retain small shapes near a boundary
    found=[]
    for y in (0,H-crop_h):
        for x in (0,W-crop_w):
            sx,sy=W/crop_w,H/crop_h
            fx,fy,cx,cy=cam.K
            cropped=Cam((fx*sx,fy*sy,(cx-x)*sx,(cy-y)*sy),cam.E,shape=(H,W))
            tile=cv2.resize(rgb[y:y+crop_h,x:x+crop_w],(W,H))
            ex=cv2.resize(exclude[y:y+crop_h,x:x+crop_w].astype(np.uint8),(W,H),interpolation=cv2.INTER_NEAREST)>0
            for score,mask,text,xy in seg.candidates(model,cropped,tile,prompts,exclude=ex,threshold=.10):  # [src:hand-set] shortlist for a joint shape comparison
                if mask[0].any() or mask[-1].any() or mask[:,0].any() or mask[:,-1].any():
                    continue
                full=np.zeros((H,W),bool)
                full[y:y+crop_h,x:x+crop_w]=cv2.resize(mask.astype(np.uint8),(crop_w,crop_h),interpolation=cv2.INTER_NEAREST)>0
                if not full.any(): continue
                f=S.Found(float(score),full,text,np.asarray(xy))
                hsv=seg.median_hsv(rgb,full)
                f.info.update(hsv=hsv,colour=seg.colour_name(hsv),area_px=int(full.sum()))
                found.append(f)
    result=[]
    for item in sorted(found,key=lambda v:-v.score):
        if any((item.mask&f.mask).sum()>.65*min(item.mask.sum(),f.mask.sum()) for f in result):  # [src:hand-set] merge detections in overlapping crops
            continue
        result.append(item)
    return result


def look(ctx,prompts):
    mask=robot_mask(ctx.head,ctx.arms,ctx.q)
    return (yield from ctx.call(detect,ctx.head,ctx.rgb("cam_head").copy(),mask,list(dict.fromkeys(prompts))))
