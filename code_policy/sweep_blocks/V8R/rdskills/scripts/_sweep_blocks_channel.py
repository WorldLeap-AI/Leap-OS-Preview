"""给口前侧方的可见外物选择一个刷刃能穿过开口的入箕点。"""
import numpy as np
from .. import calib

def goal(point,mouth,axis,half,depth,row):
    axis=np.asarray(axis,dtype=float)
    axis=axis/np.linalg.norm(axis)
    cross=np.array([-axis[1],axis[0]])
    rel=np.asarray(point)-mouth
    forward=float(rel@axis)
    width=half-.5*row  # [src:measured] 口沿两侧各留出实测刷刃半宽。
    if forward<=0 or width<=0:return None
    inward=float(np.clip(.4*depth,.04,.07))  # [src:measured] 沿用原扫笔由箕深给出的入箕距离。
    v=float(rel@cross)
    # 刷心在口面上的横坐标是 (inward*v + forward*y)/(forward+inward)；
    # 入箕终点和穿越口沿处都需容下整个刷刃。
    low=max(-width,(-width*(forward+inward)-inward*v)/forward)
    high=min(width,(width*(forward+inward)-inward*v)/forward)
    if low>high:return None
    y=float(np.clip(v,low,high))
    return np.asarray(mouth)-inward*axis+y*cross


def mouth_from_grip(prior,grip,points):
    """用持柄手到最近测得箕口的方向区分口和柄，再用本帧掩码量箕口。"""
    axis=prior-grip[:2];length=np.linalg.norm(axis)
    if length<.02:return None
    axis=axis/length;normal=np.array([-axis[1],axis[0]])
    rel=points-prior;u,v=rel@axis,rel@normal
    # [src:measured] 沿着上一次看过的箕口往柄方向分带，宽带对应箕身，窄带是柄。
    edges=np.arange(-length,.041,.01);bins=[]
    for low,high in zip(edges,edges[1:]):
        sample=v[(u>=low)&(u<high)]
        if len(sample)<8:continue
        left,right=np.percentile(sample,[3,97])
        bins.append((.5*(low+high),left,right))
    if len(bins)<4:return None
    widths=[r-l for x,l,r in bins]
    wide=[b for b in bins if b[2]-b[1]>=.6*max(widths)]
    if len(wide)<3:return None
    front=wide[-1][0]+.005;back=wide[0][0]-.005
    centre=float(np.median([.5*(r+l) for x,l,r in wide]))
    if abs(front)>.03 or abs(centre)>.03:return None
    half=.5*float(np.median([r-l for x,l,r in wide]))
    mouth=prior+front*axis+centre*normal
    depth=front-back
    return dict(axis=np.r_[axis,0.],body=np.r_[mouth-.5*depth*axis,calib.TABLE_Z],near=-.5*depth,far=.5*depth,half=half)
