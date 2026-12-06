"""用头图和腕图的实际轮廓估计直立回转体各高度的半径，检查两种视角的重投影。"""
from dataclasses import dataclass
import cv2
import numpy as np
from scipy.optimize import least_squares

# [src:hand-set] 每圆40个边点、每图24个支持方向；下上两端定出直壁，途中各层复投。
theta=np.linspace(0,2*np.pi,40,endpoint=False)
circle=np.stack([np.cos(theta),np.sin(theta)],axis=1)
level=np.array([0.,.30,.67,.95,1.])
angles=np.linspace(0,2*np.pi,24,endpoint=False)
directions=np.stack([np.cos(angles),np.sin(angles)],axis=1)


@dataclass
class Profile:
    centre: np.ndarray
    height: float
    radii: np.ndarray
    fit: list


def rings(params,table):
    center=params[:2];height=params[2];radii=params[3]+(params[4]-params[3])*level
    xy=center[None,None,:]+radii[:,None,None]*circle[None,:,:]
    z=np.broadcast_to((table+height*level)[:,None,None],(len(level),len(circle),1))
    return np.concatenate([xy,z],axis=-1).reshape(-1,3)


def outline(cam,points):
    x,y,_=cam.project(points)
    return np.stack([x,y],axis=1)


def measure(shape):
    # [src:hand-set] 用主体连续轮廓。手臂遮挡、占比过小、截断及不相交的观测分别略去。
    views=[]
    for v in shape.views:
        if v.truncated:continue
        mask=v.mask
        if v.name.startswith('wrist'):
            # 侧面和腕图共同保留的体素才支持此处有目标。把超出其投影的相连前景另计。
            x,y,z=v.cam.project(shape.points)
            uv=np.stack((x,y),axis=1)
            visible=(z>.03)&(x>=0)&(x<v.cam.W)&(y>=0)&(y<v.cam.H)
            if visible.sum()<8:continue
            footprint=np.zeros(mask.shape,np.uint8)
            border=cv2.convexHull(np.rint(uv[visible]-.5).astype(np.int32))
            cv2.fillConvexPoly(footprint,border,1)
            pad=max(2,int(np.ceil(v.cam.K[0]*shape.res/np.median(z[visible]))))
            footprint=cv2.dilate(footprint,np.ones((2*pad+1,2*pad+1),np.uint8))
            mask=mask & footprint.astype(bool)
            if mask.sum()<.55*v.mask.sum():continue
        if v.unknown is not None and np.sum(v.unknown & mask)>.06*mask.sum():continue
        contours,_=cv2.findContours(mask.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        if not contours:continue
        contour=max(contours,key=cv2.contourArea)
        if len(contour)<5 or cv2.contourArea(contour)<.85*mask.sum():continue
        uv=contour[:,0,:].astype(float)+.5;extent=np.max(uv@directions.T,axis=0)
        z=v.cam.project(np.r_[shape.centre,shape.table_z+shape.height/2][None])[-1][0]
        views.append((v,extent,z/np.mean(v.cam.K[:2]),mask))
    if not any(x[0].name.startswith('head') for x in views) or not any(x[0].name.startswith('wrist') for x in views):
        return None
    head=[v for v in views if v[0].name.startswith('head')]
    wrist=[v for v in views if v[0].name.startswith('wrist')]
    take=lambda items:[items[0],items[-1]] if len(items)>1 else items
    work=take(head)+take(wrist)
    def errors(params):
        xyz=rings(params,shape.table_z);out=[]
        for v,extent,scale,_ in work:
            uv=outline(v.cam,xyz)
            out.extend((np.max(uv@directions.T,axis=0)-extent)*scale)
        return np.array(out)
    radius=min(shape.size)/2
    center=np.array(shape.centre);h=shape.height
    init=np.r_[center,h,np.full(2,radius)]
    # [src:measured] 搜索范围随本轮三维外形变化，损失尺度取其体素边长。
    lo=np.r_[center-radius,h*.55,np.full(2,.2*radius)]
    hi=np.r_[center+radius,h*1.55,np.full(2,1.65*radius)]
    result=least_squares(errors,init,bounds=(lo,hi),loss='soft_l1',f_scale=shape.res,max_nfev=55)
    xyz=rings(result.x,shape.table_z);fits=[]
    for v,_,_,mask in views:
        projected=outline(v.cam,xyz)
        prediction=np.zeros_like(v.mask,np.uint8)
        hull=cv2.convexHull(np.rint(projected-.5).astype(np.int32))
        cv2.fillConvexPoly(prediction,hull,1)
        inter=(prediction & mask).sum()
        fits.append((v.name,round(inter/max(1,mask.sum()),3),round(inter/max(1,prediction.sum()),3)))
    return Profile(result.x[:2],float(result.x[2]),result.x[3]+(result.x[4]-result.x[3])*level,fits)
