"""从开场已经命名的电脑内键区判断，是否需要用当下两眼重新检查铰链正反。"""
import numpy as np
from .. import calib

def contained_keyboards(predicted,body,hidden):
    # [src:model] The opening image must name the keyboard as a part of the selected notebook.
    scores,masks=predicted
    accepted=[]
    for score,raw in zip(scores,masks):
        visible=raw&~hidden
        if score>=.5 and visible.sum()>=30 and (body&visible).sum()>=.7*visible.sum():
            accepted.append(visible)
    return accepted

def beyond_hinge(cam,keyboard,lid):
    if keyboard is None or not len(keyboard):return False
    hinge,ex,ey=lid['hinge'],lid['ex'],lid['ey']
    for mask in keyboard:
        y,x=np.nonzero(mask);stride=max(1,len(y)//1024)
        for dz in (-calib.FINGER_THICK,0.,calib.FINGER_THICK):
            points=cam.to_plane(x[::stride]+.5,y[::stride]+.5,hinge[2]+dz)[:,:2]-hinge[:2]
            if not np.isfinite(points).all():return False
            # [src:measured] Check each supported reading at three nearby deck heights. All named key regions
            # must be in the measured notebook span, with most of their area on the far side of the reported hinge.
            a,b=points@ex,points@ey
            if abs(np.median(a))>lid['half_w'] or abs(np.median(b))>lid['depth'] or np.quantile(b,.25)<=calib.FINGER_THICK:return False
    return True

