"""Register a previously measured outline against the observable parts of the current colour silhouettes."""
import math
import cv2
import numpy as np
from .. import calib,planar as PL,skills as S


def fit(kernel,view,visible,pred,theta,res):
    """All arrays have a common metric pixel pitch. Hidden pixels contribute neither evidence nor penalty."""
    base=np.asarray(kernel,np.float32)
    side=base.shape[0]
    radius=(view.shape[0]-side)//2
    origin=np.array([(side-1)/2]*2)
    actual=float(view.sum())
    if actual<.28*base.sum() or actual>2.0*base.sum():  # [src:hand-set] require enough of the previously identified surface
        return None
    view=np.asarray(view,np.float32)
    visible=np.asarray(visible,np.float32)
    scored=[]
    def scores(phi):
        rotated=PL._warp(base,phi,origin,np.zeros(2),side)
        inter=cv2.matchTemplate(view,rotated,cv2.TM_CCORR)
        seen=cv2.matchTemplate(visible,rotated,cv2.TM_CCORR)
        iou=inter/np.maximum(1.,actual+seen-inter)
        iou[seen<.43*base.sum()]=-1.  # [src:hand-set] a single small edge cannot resolve translation and yaw
        return iou
    def add(phi):
        grid=scores(phi)
        _,val,_,location=cv2.minMaxLoc(grid)
        scored.append((val,phi,*location,grid))
    for deg in range(-180,180,12):  # [src:hand-set] a sliding corner can turn the block beyond the nominal motion estimate
        add(theta+math.radians(deg))
    coarse=max(scored,key=lambda x:x[0])
    for deg in range(-9,10,3):
        add(coarse[1]+math.radians(deg))
    best=max(scored,key=lambda x:x[0])
    val,phi,x,y,_=best
    if val<.8 or min(x,y,2*radius-x,2*radius-y)<=1:  # [src:hand-set] reject a poor or search-boundary fit
        return None
    Y,X=np.ogrid[:2*radius+1,:2*radius+1]
    separated=(X-x)**2+(Y-y)**2>(.008/res)**2  # [src:hand-set] disambiguate materially different fits
    rival=-1.
    for _,other,_,_,grid in scored:
        if abs(PL.wrap(other-phi))>math.radians(15):
            rival=max(rival,float(grid.max()))
        elif separated.any():
            rival=max(rival,float(grid[separated].max()))
    if val-rival<.06:  # [src:hand-set] a visible stem alone can have two equally plausible orientations
        return None
    return np.asarray(pred)+res*np.array([x-radius,y-radius]),PL.wrap(phi),val,val-rival


def locate(views,template,pred,angle,h):
    centre=template.centroid()
    extent=float(np.linalg.norm(template.points()-centre,axis=1).max())
    res=max(template.res,.0015)  # [src:hand-set] resolution for an intermediate visual correction
    side=2*math.ceil(extent/res)+5
    margin=math.ceil(.9*extent/res)  # [src:measured] allow the initial guess to miss by nearly an outline radius
    span=(side+2*margin)*res
    base=template.resample(centre,side*res,res).img
    seen=np.zeros((side+2*margin,side+2*margin),np.float32)
    valid=np.zeros_like(seen)
    for cam,rgb,lab,mask,weight in views:
        if lab is None:continue
        colour=S.colour_dist(rgb,lab)<S.SAME_COLOUR
        a=PL.plane_raster(cam,colour,calib.TABLE_Z,pred,span,res,mask)
        b=PL.plane_raster(cam,colour,calib.TABLE_Z+h,pred,span,res,mask)
        known=a.valid & b.valid
        seen+=weight*(a.img & b.img & known)
        valid+=weight*known
    # [src:model] Fuse views per cell, giving every physical patch at most one vote.
    fraction=np.divide(seen,valid,out=np.zeros_like(seen),where=valid>0)
    result=fit(base,fraction,valid>0,pred,angle,res)
    if result is None:return None
    c,phi,iou,margin=result
    return dict(c=centre,t=c-centre,centre=c,theta=phi,iou=iou,margin=margin)
