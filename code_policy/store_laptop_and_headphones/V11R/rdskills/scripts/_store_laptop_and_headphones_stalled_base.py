"""Fit the current keyboard plane to printed features and intersect it with the independent screen plane."""
import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from .. import calib

# [src:hand-set] Use locally normalized patches, distributed image support and held-back pixel reprojection checks.
def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1.e-10)


def pixels(cam,p):
    u,v,d=cam.project(p);return np.stack([u,v],axis=-1),d


def apply(p,params,centre):
    return Rotation.from_rotvec(params[:3]).apply(p-centre)+centre+params[3:]


def fit_face(tracks_,h):
    if any(t is None for t in tracks_):return
    def residual(param,t):
        pts,uv,cam,*_=t
        projected,_=pixels(cam,apply(pts,param,h));return projected-uv
    def solve(ts):
        return least_squares(lambda p:np.concatenate([residual(p,t).ravel()/np.sqrt(len(t[0])) for t in ts]),
                             np.zeros(6),loss='soft_l1',f_scale=.15,x_scale=[.07]*3+[.008]*3,max_nfev=55).x
    # Only inliers spread over both image axes can constrain a moving plane.
    fused=solve(tracks_);used=[];quality=[]
    for t in tracks_:
        error=np.linalg.norm(residual(fused,t),axis=-1);live=error<1.8
        _,uv,cam,ref,centre=t
        if sum(live)<8 or live.mean()<.70 or len(np.unique(ref[live]>centre,axis=0))<3:return
        used.append((t[0][live],uv[live],cam,ref[live],centre))
        quality.append((int(live.sum()),round(float(np.median(error[live])),2)))
    fused=solve(used)
    if np.linalg.norm(fused[3:])>.045 or np.linalg.norm(fused[:3])>.40:return
    # Hold out alternate corners in each eye. Their errors must remain small without fitting those observations.
    train=[];hold=[]
    for t in used:
        order=np.lexsort((t[3][:,0],t[3][:,1]));ix=order[::2];iy=order[1::2]
        train.append((t[0][ix],t[1][ix],*t[2:]));hold.append((t[0][iy],t[1][iy],*t[2:]))
    alt=solve(train);q=[np.quantile(np.linalg.norm(residual(alt,t),axis=-1),.85) for t in hold]
    if max(q)>1.8:return
    return fused,quality+[(0,round(float(max(q)),2))]

def normalized_tracks(cam,first,second,mask,hidden,z):
    a=cv2.cvtColor(first,cv2.COLOR_RGB2GRAY);b=cv2.cvtColor(second,cv2.COLOR_RGB2GRAY)
    pts=cv2.goodFeaturesToTrack(a,140,.01,3,mask=mask.astype('uint8'))
    if pts is None:return
    params=dict(winSize=(15,15),maxLevel=3)
    flow,alive,_=cv2.calcOpticalFlowPyrLK(a,b,pts,None,**params)
    if flow is None:return
    back,rev,_=cv2.calcOpticalFlowPyrLK(b,a,flow,None,**params)
    if back is None:return
    u=pts[:,0];v=flow[:,0];ij=np.rint(v).astype(int)
    good=(alive[:,0]&rev[:,0]).astype(bool)&(np.linalg.norm(back[:,0]-u,axis=1)<.7)
    good&=(ij[:,0]>6)&(ij[:,0]<cam.W-7)&(ij[:,1]>6)&(ij[:,1]<cam.H-7)
    good[good]&=~hidden[ij[good,1],ij[good,0]]
    for i in np.where(good)[0]:
        aa=cv2.getRectSubPix(a,(9,9),tuple(u[i])).astype(float);bb=cv2.getRectSubPix(b,(9,9),tuple(v[i])).astype(float)
        aa-=aa.mean();bb-=bb.mean()
        norms=np.linalg.norm(aa)*np.linalg.norm(bb)
        if norms<30 or np.sum(aa*bb)/norms<.80:good[i]=False
    if good.sum()<10:return
    u=u[good]+.5;v=v[good]+.5
    xyz=cam.to_plane(*u.T,z)
    return xyz,v,cam,u,np.median(u,0)


def keyboard_at(ref,cur,body,lid):
    cam,old,hidden=ref
    axis=np.r_[lid['ex'],0.];along=np.r_[lid['ey'],0.]
    hinge=np.asarray(lid['hinge']);hw=lid['half_w'];depth=lid['depth'];up=np.array([0.,0.,1.])
    hull=np.stack([hinge+s*hw*axis-d*depth*along for s,d in ((-1,.08),(1,.08),(1,.92),(-1,.92))])
    u,v,z=cam.project(hull)
    if min(z)<=0:return
    mask=np.zeros_like(hidden,dtype='uint8')
    cv2.fillConvexPoly(mask,np.rint(np.c_[u,v]-.5).astype('int32'),1)
    track=normalized_tracks(cam,old,cur[1],(mask>0)&body&~hidden,cur[2],hinge[2])
    if track is None:return
    fit=fit_face([track],hinge)
    if fit is None:return
    par,quality=fit
    point=apply(hinge,par,hinge);rot=Rotation.from_rotvec(par[:3]);norm=rot.apply(up);ax=rot.apply(axis)
    delta=track[0]-hinge
    if np.ptp(delta@axis)<hw*.8 or np.ptp(delta@along)<depth*.35:return
    cells=[(delta@axis>0),(delta@along<-depth/2)]
    if len(np.unique(np.stack(cells,axis=1),axis=0))<3:return
    return point,norm,ax,quality


def hinge_on_deck(endpoint,free_edge,screen_axis,deck):
    p,n,ex,_=deck;ray=unit(free_edge-endpoint);den=n@ray
    if abs(den)<.35:return
    real=free_edge+ray*((p-free_edge)@n/den)
    projected=screen_axis-ex*(screen_axis@ex)
    if np.linalg.norm(projected)*np.linalg.norm(free_edge-real)>calib.FINGER_THICK:return
    return real
