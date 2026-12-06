"""Confirm independent tabletop objects through their observed features in the two calibrated photographs."""
import cv2
import numpy as np
from .. import calib

def features(view):
    # [src:hand-set] One bounded full-resolution descriptor set per camera image.
    rgb=view[1];gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    kp,desc=cv2.SIFT_create(nfeatures=1400,contrastThreshold=.013).detectAndCompute(gray,(~view[2]).astype('uint8'))
    return None if desc is None else (np.array([k.pt for k in kp])+.5,desc)

def scene(head,wrist,head_features,wrist_features,roles):
    if head_features is None or wrist_features is None:return {}
    a,da=head_features;b,db=wrist_features
    if min(len(da),len(db))<2:return {}
    matcher=cv2.BFMatcher()
    # [src:hand-set] Mutual ratio checks discard ambiguous descriptor correspondences.
    def pairs(x,y):return {(p.queryIdx,p.trainIdx) for p,q in matcher.knnMatch(x,y,k=2) if p.distance<.82*q.distance}
    keep=sorted(pairs(da,db)&{(j,i) for i,j in pairs(db,da)})
    if not keep:return {}
    ia,ib=np.array(keep).T
    aa,bb=a[ia],b[ib];cam,wc=head[0],wrist[0]
    u=cam.rays(*aa.T);v=wc.rays(*bb.T)
    c=(u*v).sum(1);base=wc.pos-cam.pos
    den=1-c*c
    t=(u@base-c*(v@base))/np.maximum(den,1e-9)
    s=(c*(u@base)-v@base)/np.maximum(den,1e-9)
    X=cam.pos+t[:,None]*u;Y=wc.pos+s[:,None]*v
    xyz=(X+Y)/2
    # [src:calib] Independent objects must really rise off the calibrated table. The rays must meet to within a quarter finger thickness.
    ok=(t>0)&(s>0)&(np.linalg.norm(X-Y,axis=1)<calib.FINGER_THICK/4)&(xyz[:,2]>calib.TABLE_Z+calib.FINGER_THICK)
    xy=aa.astype(int)
    results={}
    for name,r in roles.items():
        if r is None or name not in ('hp','lap','rack','support'):continue
        picked=xyz[ok&r['mask'][xy[:,1],xy[:,0]]]
        occupied=np.unique(np.floor(picked/calib.FINGER_THICK).astype(int),axis=0)
        results[name]=(len(occupied),float(np.linalg.norm(np.ptp(picked,axis=0))) if len(picked)>1 else 0.)
    return results

