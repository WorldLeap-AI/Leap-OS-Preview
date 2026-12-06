"""Estimate the frame of a measured T outline from its crossbar, shoulders and stem."""
import math
import cv2
import numpy as np
from scipy.optimize import least_squares
from .. import calib, planar as PL, skills as S


def rot(a):
    cs,sn=math.cos(a),math.sin(a)
    return np.array([[cs,-sn],[sn,cs]])


def corners(p):
    length,width,cap,stem=p
    lo,hi=-length/2,length/2
    neck=lo+cap
    return np.array([[lo,-width/2],[neck,-width/2],[neck,-stem/2],[hi,-stem/2],
                     [hi,stem/2],[neck,stem/2],[neck,width/2],[lo,width/2]])


def fit(shape):
    outlines,_=cv2.findContours(shape.img.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
    if not outlines:return None
    boundary=max(outlines,key=cv2.contourArea)
    # [src:measured] Compress pixel staircases at a scale relative to the observed footprint.
    poly=cv2.approxPolyDP(boundary,max(1.,.02*math.sqrt(shape.area)/shape.res),True).reshape(-1,2)
    if len(poly)<6:return None
    sides=np.roll(poly,-1,axis=0)-poly
    length=np.linalg.norm(sides,axis=1)
    direction=np.sum(length**2*np.exp(4j*np.arctan2(sides[:,1],sides[:,0])))
    if abs(direction)<.6*(length@length):return None
    centre=shape.centroid()
    contour=shape.to_world(boundary[:,0,0],boundary[:,0,1])-centre
    points=shape.points()-centre
    best=None
    for quarter in range(4):
        a=np.angle(direction)/4+quarter*math.pi/2
        uv=points@rot(a)
        low,high=np.quantile(uv,[.002,.998],axis=0)
        L,W=high-low
        if min(L,W)<=5*shape.res:continue
        yy=uv[:,1]-(low[1]+high[1])/2
        tip=abs(yy[uv[:,0]>low[0]+.7*L])
        if len(tip)<5:continue
        stem=2*np.quantile(tip,.97)
        if not .14*W<stem<.78*W:continue  # [src:hand-set] a recognisable stem is narrower than its crossbar
        wing=uv[abs(yy)>(stem+W)/4,0]
        if len(wing)<5:continue
        cap=np.quantile(wing,.97)-low[0]
        if not .12*L<cap<.75*L:continue
        local=(low+high)/2
        start=np.r_[rot(a)@local,a,L,W,cap,stem]
        def residual(params):
            pts=(contour-params[:2])@rot(params[2])
            v=corners(params[3:]);edge=np.roll(v,-1,axis=0)-v
            diff=pts[:,None,:]-v[None,:,:]
            t=np.clip(np.sum(diff*edge,axis=2)/np.maximum(1.e-12,np.sum(edge**2,axis=1)),0,1)
            dis=diff-t[:,:,None]*edge
            return np.sqrt(np.min(np.sum(dis**2,axis=2),axis=1)+1.e-16)
        # [src:measured] Bound dimensions relative to this silhouette and down-weight partly hidden edges.
        extent=np.array([.12*L,.12*W,math.radians(12),.20*L,.20*W,.35*cap,.35*stem])
        sol=least_squares(residual,start,bounds=(start-extent,start+extent),loss='soft_l1',f_scale=max(shape.res,.012*min(L,W)),max_nfev=22)
        p=sol.x
        verts=corners(p[3:])@rot(p[2]).T+p[:2]+centre
        pix=np.rint(shape.to_px(verts)).astype(np.int32)
        mask=cv2.fillPoly(np.zeros_like(shape.img,np.uint8),[pix],1).astype(bool)
        overlap=np.count_nonzero(mask&shape.img)/max(1,np.count_nonzero(mask|shape.img))
        if best is None or overlap>best[0]:best=(overlap,p)
    if best is None or best[0]<.84:return None  # [src:hand-set] use all of the shoulders and stem only on a complete silhouette
    quality,p=best
    return dict(xy=centre+p[:2],angle=p[2],dims=p[3:],iou=quality)


def observe(views, centre, height, area, colour, flat):
    size=math.sqrt(area)
    candidates=[]
    for cam,rgb in views:
        u,v,z=cam.project(np.r_[centre,calib.TABLE_Z+height/2])
        if not (.04<z<.43 and 0<u<cam.W and 0<v<cam.H and cam.view_dir[2]<-.65):
            continue  # [src:hand-set] close, downward view for a complete metric silhouette
        if flat:
            radius=max(2,round(cam.K[0]*.14*size/z))  # [src:measured] sample a local patch inside the observed pad
            patch=rgb[max(0,int(v)-radius):int(v)+radius,max(0,int(u)-radius):int(u)+radius]
            if not patch.size:continue
            lab=cv2.cvtColor(rgb,cv2.COLOR_RGB2LAB).astype(np.float32)
            ref=np.median(cv2.cvtColor(np.ascontiguousarray(patch),cv2.COLOR_RGB2LAB).reshape(-1,3),axis=0)
            diff=lab-ref
            diff[:,:,0]/=10  # [src:measured] retain the printed surface through illumination gradients
            pixels=np.linalg.norm(diff,axis=2)<8
        else:
            if colour is None:continue
            pixels=S.colour_dist(rgb,colour)<22  # [src:measured] chroma of the identified block
        _,labels,stats,cs=cv2.connectedComponentsWithStats(pixels.astype(np.uint8),8)
        near=[i for i in range(1,len(cs)) if stats[i,-1]>=200 and np.linalg.norm(cs[i]-[u,v])<cam.K[0]*size/z]
        for i in sorted(near,key=lambda i:np.linalg.norm(cs[i]-[u,v]))[:2]:
            span=3.6*size  # [src:measured] enough surrounding the observed outline to see the complete stem
            shape=PL.footprint([(cam,labels==i,None)],height,centre,span,max(.0006,size/60))
            if not .65*area<shape.area<1.5*area:continue  # [src:instruction] seek two matching outlines
            frame=fit(shape)
            if frame is not None and frame["iou"]>=.94:
                frame["raster"]=shape
                candidates.append(frame)
    return max(candidates,key=lambda frame:frame["iou"]) if candidates else None


def remaining(cur, block, pad, coarse):
    angle=PL.wrap(pad["angle"]-block["angle"])
    if abs(PL.wrap(angle-coarse["theta"]))>math.radians(18):return None  # [src:hand-set] require agreement on the stem direction
    ratio=pad["dims"]/block["dims"]
    if np.min(ratio)<.70 or np.max(ratio)>1.45:return None  # [src:instruction] compare corresponding observed surfaces
    c=cur.centroid()
    target=pad["xy"]+rot(angle)@(c-block["xy"])
    if np.linalg.norm(target-coarse["centre"])>.35*math.sqrt(cur.area):return None
    return dict(c=c,centre=target,t=target-c,theta=angle,iou=min(block["iou"],pad["iou"]),
                anchor_delta=pad["xy"]-block["xy"],anchor_distance=float(np.linalg.norm(pad["xy"]-block["xy"])))
