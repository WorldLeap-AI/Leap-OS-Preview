"""Fit scaled outlines of measured members of the same set to calibrated camera masks."""
import itertools
import cv2
import numpy as np


def profile(est):
    # [src:measured] 每个已见水平层的横截面积决定等面积半径，用同件自身的测高归一化。
    pts=np.asarray(est.points)
    if not est.ok or not len(pts) or est.height<=0:return None
    z=pts[:,2]-est.table_z
    # [src:calib] 相邻两体素合层，绕直立轴的横截圆按16个方位投影。
    layer=np.floor(z/(2*est.res)).astype(int)
    angles=np.arange(16)*(2*np.pi/16)
    rings=[]
    for j in np.unique(layer):
        xy=pts[layer==j,:2].astype(np.float32)
        if len(xy)<3:continue
        radius=(cv2.contourArea(cv2.convexHull(xy))/np.pi)**.5
        height=float(np.median(z[layer==j]))
        if radius>0 and height<=est.height:
            rings.extend(np.column_stack((radius*np.cos(angles),radius*np.sin(angles),np.full(len(angles),height))))
    if not rings:return None
    return np.vstack(([0.,0.,0.],rings,[0.,0.,est.height]))/est.height


def outline(view):
    if view.truncated or not view.bounds_top:return None
    contours,_=cv2.findContours(view.mask.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    if not contours:return None
    hull=cv2.convexHull(max(contours,key=cv2.contourArea)).reshape(-1,2)
    if len(hull)<3:return None
    if (hull.min(0)<=0).any() or (hull.max(0)>=[view.cam.W-1,view.cam.H-1]).any():return None
    # [src:calib] 八条图像切线变换到相机中心的八个切面，取像素中心坐标。
    theta=np.arange(8)*np.pi/4
    u,v=np.cos(theta),np.sin(theta)
    b=((hull+.5)@np.stack((u,v))).max(0)
    fx,fy,cx,cy=view.cam.K
    normals=np.column_stack((u*fx,-v*fy,b-u*cx-v*cy))@view.cam.E[:3,:3].T
    normals/=np.linalg.norm(normals,axis=1,keepdims=True)
    return view,normals


def fit(template,pair,table):
    normals=np.concatenate([n for _,n in pair])
    rhs=np.concatenate([n@(v.cam.pos-[0.,0.,table]) for v,n in pair])
    support=(template@normals.T).max(0)
    system=np.column_stack((normals[:,:2],support))
    result,_,rank,_=np.linalg.lstsq(system,rhs,rcond=None)
    if rank!=3 or result[2]<=0 or not np.isfinite(result).all():return None
    world=template*result[2]+np.r_[result[:2],table]
    scores=[]
    for v,_ in pair:
        u,y,depth=v.cam.project(world)
        if np.any(depth<=0):return None
        vertices=np.floor(np.column_stack((u,y))).astype(np.int32)
        if (vertices.min(0)<0).any() or (vertices.max(0)>=[v.cam.W,v.cam.H]).any():return None
        mask=np.zeros(v.mask.shape,np.uint8)
        cv2.fillConvexPoly(mask,cv2.convexHull(vertices),1)
        # [src:measured] 头腕两幅完整剪影各须有三分之二交并，与原对象核对使用相同的实拍轮廓口径。
        scores.append(np.count_nonzero(mask&v.mask)/max(1,np.count_nonzero(mask|v.mask)))
    return (result,min(scores)) if min(scores)>2/3 else None


def from_family(references,views,found,est):
    head=next((v for v in views if v.name=="head"),None)
    if head is None or est is None:return None,[]
    # [src:measured] 头图确认对象身份，每次与一幅独立腕图联合定中心和高度。
    if not np.array_equal(head.mask,found.mask):return None,[]
    h=outline(head)
    if h is None:return None,[]
    wrists=[(v.name,outline(v)) for v in views if v is not head]
    fits=[]
    for k,ref in references:
        shape=profile(ref)
        if shape is None:continue
        for name,other in wrists:
            if other is None:continue
            got=fit(shape,(h,other),ref.table_z)
            if got is not None:
                p,score=got
                fits.append((k,name,p,score))
    detail=[(k,n,np.round(p,4).tolist(),round(score,3)) for k,n,p,score in fits]
    if len({k for k,_,_,_ in fits})<2:return None,detail
    # [src:calib] 各种合格解释应指向同一实物且测高相符，两端各留两格体素的测量余量。
    res=max(ref.res for _,ref in references)
    if any(np.linalg.norm(a[2][:2]-b[2][:2])>4*res or abs(a[2][2]-b[2][2])>4*res
           for a,b in itertools.combinations(fits,2)):return None,detail
    heights=[p[2] for _,_,p,_ in fits]
    return (float(min(heights)-2*res),float(max(heights)+2*res)),detail
