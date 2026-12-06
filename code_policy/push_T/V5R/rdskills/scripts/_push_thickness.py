"""量测斜视轮廓与俯视轮廓的视差，比较不同高度的立体外包络。"""
import cv2
import numpy as np
from .. import calib

def silhouette(cam,mask):
    contours,_=cv2.findContours(np.ascontiguousarray(mask,dtype=np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    if not contours:return None
    contour=max(contours,key=cv2.contourArea)
    hull=cv2.convexHull(contour).reshape(-1,2)
    # [src:hand-set] Require a resolved, uncropped silhouette.
    if len(hull)<4 or cv2.contourArea(hull)<150:return None
    if (hull.min(axis=0)<2).any() or (hull.max(axis=0)>[cam.W-3,cam.H-3]).any():return None
    return hull

def estimate(top,side,span):
    cam,mask=top;low,pixels=side
    a=silhouette(cam,mask);b=silhouette(low,pixels)
    if a is None or b is None:return None
    # [src:model] Orthographic support distances of both silhouettes within their calibrated perspective images.
    angles=np.arange(64)*np.pi/32
    dirs=np.stack((np.cos(angles),np.sin(angles)),axis=1)
    obs=(b@dirs.T).max(axis=0)
    def cost(h):
        P=cam.to_plane(a[:,0],a[:,1],calib.TABLE_Z+h)
        both=np.vstack([P,P-[0,0,h]])
        u,v,z=low.project(both)
        if np.any(z<=0):return np.inf
        ext=(np.stack([u,v],axis=1)@dirs.T).max(axis=0)
        delta=abs(ext-obs)
        return np.mean(np.sort(delta)[:int(.85*len(delta))])
    # [src:measured] Search within the measured planar extent at image-fitting resolution.
    heights=np.linspace(.001,span*.85,65)
    errors=np.array([cost(h) for h in heights])
    j=np.argmin(errors)
    if not 0<j<len(heights)-1:return None
    return float(heights[j]),float(errors[j]),float(min(errors[0],errors[-1])-errors[j])

def measure(est):
    images=est.info.get("images",{})
    masks={}
    widths=max(est.size[:2])
    for kind in ("low","top"):
        view=next((v for v in est.views if v.name==kind),None)
        look=next((v for v in est.info.get("looks",[]) if v.get("kind")==kind and v.get("lab")),None)
        if view is None or look is None or kind not in images:return None
        cam=view.cam
        delta=cv2.cvtColor(images[kind],cv2.COLOR_RGB2LAB).astype(np.float32)-look["lab"]
        delta[:,:,0]*=.18  # [src:measured] appearance varies in luminance across the side and top faces
        binary=(np.linalg.norm(delta,axis=2)<22).astype(np.uint8)
        _,labels,stats,centres=cv2.connectedComponentsWithStats(binary,8)
        u,v,z=cam.project(np.r_[est.centre[:2],calib.TABLE_Z+est.height*(1. if kind=="top" else .5)])
        if z<=0:return None
        options=[i for i in range(1,len(centres)) if stats[i,-1]>120 and np.linalg.norm(centres[i]-[u,v])<max(30,cam.K[0]*widths/z)]  # [src:measured] restrict the search to the observed object
        if not options:return None
        i=min(options,key=lambda idx:np.linalg.norm(centres[idx]-[u,v]))
        component=labels==i
        if np.count_nonzero(component&view.mask)<.5*min(stats[i,-1],np.count_nonzero(view.mask)):return None  # [src:hand-set] both image segmentations must identify the same object
        masks[kind]=(cam,component)
    result=estimate(masks["top"],masks["low"],widths)
    if result is None or result[1]>4.5 or result[2]<2.:return None  # [src:measured] require a resolved minimum of the cross-view silhouette discrepancy, in pixels
    return result
