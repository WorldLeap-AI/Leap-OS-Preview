"""把一件当前看到的剪影外形和它先前直立时自己量到的外形比较。"""
import numpy as np


def profile(est, axis):
    P=np.asarray(est.points,dtype=np.float64)
    axis=np.asarray(axis,dtype=np.float64)
    side=np.array([-axis[1],axis[0],0.])
    side=side/np.linalg.norm(side) if np.linalg.norm(side)>1e-6 else np.array([0.,1.,0.])
    across=np.cross(axis,side)
    pos=P@axis
    # [src:hand-set] 分八段量横截面，只轻微剪去体素外缘的离群点。
    lo,hi=np.quantile(pos,(0.005,0.995))
    if hi-lo <= 2*est.res:
        return None
    edges=np.linspace(lo,hi,9)
    diam=[]
    for a,b in zip(edges[:-1],edges[1:]):
        Q=P[(pos>=a)&(pos<=b)]
        if len(Q)<2:
            return None
        diam.append(np.sqrt(np.ptp(Q@side)*np.ptp(Q@across)))
    # [src:measured] 原先贴桌的平底在端面仍有宽度，圆头的末端逐渐收窄。
    for edge in (lo,hi):
        Q=P[np.abs(pos-edge)<=est.res]
        if len(Q)<2:return None
        diam.append(np.sqrt(np.ptp(Q@side)*np.ptp(Q@across)))
    return np.array([hi-lo,*diam])


def assess(reference,est):
    if reference is None or not est.ok or not est.height_seen:
        return "unknown",None
    ref=np.asarray(reference)
    # [src:measured] 躺倒的轴沿平面内的长方向，方向正负由原先从脚到头的直径变化决定。
    scores=[]
    tilted=lying_axis(est)
    for name,axis in [('upright',np.array([0.,0.,1.])),('lying',tilted),('lying',-tilted)]:
        shape=profile(est,axis)
        if shape is None:continue
        err=abs(shape[0]-ref[0])+np.mean(abs(shape[1:]-ref[1:]))
        scores.append((float(err),name,axis))
    if not scores:return "unknown",None
    scores.sort(key=lambda x:x[0])
    err,name,axis=scores[0]
    alt=next((r[0] for r in scores if r[1]!=name),np.inf)
    # [src:hand-set] 两种姿势都解释不了外形，或两者只差两格体素时再观察。
    if err>0.4*ref[0] or alt-err<2*est.res:
        return "unknown",None
    if name=="lying" and len(scores)>1 and scores[1][1]=="lying" and scores[1][0]-err<est.res:
        return name,None
    return name,axis


def lying_axis(est):
    xy=est.points[:,:2]
    _,vec=np.linalg.eigh(np.cov(xy.T))
    flat=np.r_[vec[:,-1],0.]
    # [src:measured] 在平面长方向上估计长轴的仰角。物体一端往往翘起，不能假定整条轴平行于桌面。
    along=xy@flat[:2]
    z=est.points[:,2]
    _,axis2=np.linalg.eigh(np.cov(np.stack([along,z])))
    projection,vertical=axis2[:,-1]
    if projection<0:projection,vertical=-projection,-vertical
    tilted=(flat*projection+np.array([0.,0.,vertical]) if projection>abs(vertical) else flat)  # [src:model] 躺倒假设的长轴更靠近水平
    return tilted

def patterns(est,axis,images,descriptor):
    """把标定的可见表面投回原 RGB，按物体轴分段记录表面涂装。"""
    if est is None or not est.ok:return []
    P=est.points
    z=P@axis
    edges=np.quantile(z,[0,.25,.5,.75,1])  # [src:hand-set] 四段等体素样本的外观从脚端排到头端
    out=[]
    for view in est.views:
        if view.name not in images or view.truncated:continue
        rgb=images[view.name]
        u,v,depth=view.cam.project(P)
        valid=(depth>0)&(u>=0)&(u<rgb.shape[1])&(v>=0)&(v<rgb.shape[0])
        ids=np.flatnonzero(valid)
        if not len(ids):continue
        u,v=u[ids].astype(int),v[ids].astype(int)
        key=v*rgb.shape[1]+u
        order=np.lexsort((depth[ids],key))
        first=order[np.r_[True,np.diff(key[order])!=0]]
        first=first[view.mask[v[first],u[first]]]
        if not len(first):continue
        groups=np.searchsorted(edges[1:-1],z[ids[first]])
        shares=[]
        for i in range(4):
            part=first[groups==i]
            if len(part)<20:break  # [src:hand-set] 每段至少二十个可见像素才能描述涂装
            mask=np.zeros(view.mask.shape,bool);mask[v[part],u[part]]=True
            shares.append(descriptor(rgb,mask))
        if len(shares)==4:out.append(shares)
    return out


def appearance_direction(ref,obs,images,descriptor,distance):
    axis=lying_axis(obs)
    now=patterns(obs,axis,images,descriptor)
    if not ref or len(now)<2:return None
    gaps=[]
    for current in now:
        differences=[]
        for template in ref:
            forward=np.mean([distance(a,b) for a,b in zip(template,current)])
            backward=np.mean([distance(a,b) for a,b in zip(template,reversed(current))])
            differences.append(backward-forward)
        gaps.append(float(np.median(differences)))
    # [src:hand-set] 两幅新腕图各自选同一方向，且四段平均外观距离的优势超过 0.03。
    if min(gaps)>0.03:return axis
    if max(gaps)<-0.03:return -axis
    return None
