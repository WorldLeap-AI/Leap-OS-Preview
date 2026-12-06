"""Agree on the hinge, free edge, and semantic identity in independently calibrated views."""
import numpy as np
from .. import calib
from . import _store_laptop_and_headphones_surround as scene
from ._store_laptop_and_headphones_stalled_stereo import track, search, measure
from ._store_laptop_and_headphones_stalled_base import keyboard_at, hinge_on_deck, unit

# [src:hand-set] Mask confidence and inner-face grid require both named surfaces to be visible.
def reconstruct(opening,body,initial,history):
    cam,first,hidden=opening
    if not history:return
    geom=dict(initial);current=None;count=0
    for head,wrist in history:
        current=None
        pose=track(cam,first,head[1],hidden,head[2],geom)
        if pose is None:continue
        fits=search(head,[wrist],geom,pose)
        # [src:hand-set] Local epipolar patches must corroborate the cross-view appearance fit.
        if not fits or fits[0][0]<.65:continue
        endpoints,detail=measure(head,wrist,geom,pose,fits[0])
        if endpoints is None:continue
        if not np.isfinite(endpoints).all():continue
        a,b,r,l=endpoints;ex=unit(r-l)
        geom=dict(geom,hinge=a,top=b,ex=unit(ex[:2]),L=np.linalg.norm(b-a))
        current=(a,b,ex,detail);first=head[1];hidden=head[2];count+=1
    if current is None or count<2:return
    head,wrist=history[-1]
    if not scene.same_scene(cam,opening[1],head[1],body,opening[2],head[2],initial):return
    deck=keyboard_at(opening,head,body,initial)
    if deck is None:return
    a,b,ex,detail=current
    h=hinge_on_deck(a,b,ex,deck)
    if h is None:return
    _,deck_normal,deck_x,_=deck
    # [src:calib] The arc model assumes an approximately level base. Compare height differences with a finger thickness.
    if abs(deck_normal[:2]@initial['ey'])*initial['depth']>calib.FINGER_THICK:return
    if abs(deck_x[2])*2*initial['half_w']>calib.FINGER_THICK:return
    side=unit(ex[:2]);long=np.r_[-side[1],side[0],0.]
    if long[:2]@initial['ey']<=0:return
    length=np.linalg.norm(b-h);rise=(b-h)/length
    theta=np.arctan2(rise[2],-rise@long)
    # [src:common-sense] Require a visibly raised screen and a length consistent with the independent opening measurement.
    if b[2]-h[2]<=2*calib.FINGER_THICK or abs(length-initial['L'])>2*calib.FINGER_THICK:return
    return dict(initial,hinge=h,top=b,L=length,ex=side,ey=long[:2],angle=theta),dict(
        frames=count,patches=detail[2],angle=round(float(np.degrees(theta)),1))


def cover(shot,points,masks):
    cam,_,hidden=shot
    u,v,d=cam.project(points)
    x,y=np.floor(u).astype(int),np.floor(v).astype(int)
    inside=(d>0)&(x>=0)&(y>=0)&(x<cam.W)&(y<cam.H)
    inside[inside]&=~hidden[y[inside],x[inside]]
    if inside.sum()<12:return 0.
    return max((float(m[y[inside],x[inside]].mean()) for score,m in masks if score>=.45),default=0.)


def named(views,lid,predictions):
    h=lid['hinge'];side=np.r_[lid['ex'],0.];d=lid['top']-h
    # [src:hand-set] Sample the inner face; masks often end inside the bezel or before the hinge.
    x,y=np.meshgrid(np.linspace(-.8,.8,15)*lid['half_w'],np.linspace(.15,.85,11))
    panel=h+x.ravel()[:,None]*side+y.ravel()[:,None]*d
    deck=h+x.ravel()[:,None]*side-y.ravel()[:,None]*lid['depth']*np.r_[lid['ey'],0.]
    hscreen,hskeys=predictions[0];wscreen,_=predictions[1]
    evidence=(cover(views[0],panel,hscreen),cover(views[1],panel,wscreen),cover(views[0],deck,hskeys))
    return min(evidence)>.5,evidence
