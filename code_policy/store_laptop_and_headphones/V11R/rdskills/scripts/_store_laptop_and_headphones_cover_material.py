"""Verify that material inside all four proposed edges is continuously connected to the face around its print."""
import numpy as np
from .. import calib

def rgb_at(view,pts):
    cam,image,hidden=view
    u,v,d=cam.project(pts);x=np.clip(np.floor(u).astype(int),0,cam.W-1);y=np.clip(np.floor(v).astype(int),0,cam.H-1)
    valid=(d>0)&(u>=0)&(u<cam.W)&(v>=0)&(v<cam.H)&~hidden[y,x]
    return image[y,x].astype(float),valid

def strips(views,corners,mark):
    # [src:measured] Sample the local face away from the printed mark; each camera supplies its own material appearance.
    radius=.16*min(np.linalg.norm(corners[1]-corners[0]),np.linalg.norm(corners[2]-corners[1]))
    angles=np.arange(24)*2*np.pi/24
    unit=np.column_stack((np.cos(angles),np.sin(angles),np.zeros_like(angles)))
    agrees=np.zeros((4,21),bool);observed=np.zeros_like(agrees)
    for shot in views:
        ring,good=rgb_at(shot,np.vstack((mark+radius*unit,mark+1.5*radius*unit)))
        if good.sum()<12:continue
        colour=np.median(ring[good],axis=0)
        # [src:hand-set] Use the face's observed colour spread plus the existing edge detector's RGB noise floor.
        spread=np.linalg.norm(ring[good]-colour,axis=1)
        tol=max(12.,2*float(np.quantile(spread,.85)))
        for i,begin in enumerate(corners):
            stop=corners[(i+1)%4];u=stop-begin;u/=np.linalg.norm(u)
            toward=corners.mean(0)-(begin+stop)/2;toward-=u*(u@toward);toward/=np.linalg.norm(toward)
            sample=begin+np.linspace(.1,.9,21)[:,None]*(stop-begin)
            close,ok=rgb_at(shot,sample+(calib.FINGER_THICK/2)*toward)
            inner,seen=rgb_at(shot,sample+calib.FINGER_THICK*toward)
            both=ok&seen;observed[i]|=both
            agrees[i]|=both&(np.linalg.norm(close-colour,axis=1)<=tol)&(np.linalg.norm(inner-colour,axis=1)<=tol)
    return agrees.sum(1),observed.sum(1)
def confirms(views,corners,mark):
    agree,n= strips(views,corners,mark)
    # [src:hand-set] At least half of every measured side must be visible in the two cameras together,
    # and a majority of its visible strip agrees with that same face. Across each pair of opposite sides,
    # one must show the material clearly over three quarters of its visible length.
    share=agree/np.maximum(n,1)
    return bool((n>=11).all() and (share>.5).all() and min(max(share[::2]),max(share[1::2]))>=.75)

