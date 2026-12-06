"""从上游头腕相机多侧二维支持线独立求环体外截面高度，保留实测最窄孔。"""
import cv2
import numpy as np
from scipy.optimize import least_squares

theta,phi=np.meshgrid(np.arange(0,2*np.pi,np.pi/24),np.arange(0,2*np.pi,np.pi/12))
radial=np.stack([np.cos(theta),np.sin(theta)],-1)
observation_dirs=np.stack([np.cos(theta.flatten()[:48]),np.sin(theta.flatten()[:48])],1)[::2]

def xyz(params, hole, table):
    x,y,outer,h=params
    width=(outer-hole)/2
    radius=(outer+hole)/2+width*np.cos(phi)
    xy=np.array([x,y])+radius[:,:,None]*radial
    return np.concatenate([xy,(table+h*(1+np.sin(phi)))[:,:,None]],axis=-1).reshape(-1,3)

def fit(shape, ring):
    observations=[]
    for view in shape.views:
        if view.truncated:continue
        mask=view.mask
        if view.unknown is not None and (mask&view.unknown).sum()>.04*mask.sum():continue
        conts=cv2.findContours(mask.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]
        if not conts:continue
        cont=max(conts,key=cv2.contourArea)
        if len(cont)<5 or cv2.contourArea(cont)<.85*mask.sum():continue
        pixels=cont[:,0].astype(float)+.5
        dis=view.cam.project(np.array([ring[:3]]))[2][0]
        observations.append((view,np.max(pixels@observation_dirs.T,axis=0),dis/view.cam.K[0]))
    work=[]
    for name in ('head','wrist'):
        group=[o for o in observations if o[0].name.startswith(name)]
        if not group:return None
        work.append(group[0])
        if len(group)>1:work.append(group[-1])
    def residual(params):
        cloud=xyz(params,ring[4],shape.table_z)
        out=[]
        for view,edges,scale in work:
            u,v,_=view.cam.project(cloud)
            out.extend((np.max(np.stack([u,v],1)@observation_dirs.T,axis=0)-edges)*scale)
        return np.array(out)
    radius=ring[3];h=max(shape.res,.5*(shape.top-shape.table_z))
    init=np.r_[ring[:2],radius,h]
    lo=init-np.r_[[radius*.6]*2,radius*.25,h*.75]
    hi=init+np.r_[[radius*.6]*2,radius*.25,h]
    est=least_squares(residual,init,bounds=(lo,hi),loss='soft_l1',f_scale=shape.res,max_nfev=40)
    cloud=xyz(est.x,ring[4],shape.table_z)
    fractions=[]
    for view,edges,scale in observations:
        u,v,_=view.cam.project(cloud)
        pts=np.stack([u,v],axis=1)
        projected=np.zeros_like(view.mask,np.uint8)
        cv2.fillConvexPoly(projected,cv2.convexHull(np.rint(pts-.5).astype(np.int32)),1)
        common=(projected&view.mask).sum()
        fractions.append((view.name,common/max(1,view.mask.sum()),common/max(1,projected.sum())))
    result=ring.copy();result[:2]=est.x[:2];result[2]=shape.table_z+est.x[3];result[3]=est.x[2]
    return result,fractions
