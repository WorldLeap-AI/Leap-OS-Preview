"""用标定轮廓中圆头的切线约束顶部，不调用传感器以外的信息。"""
from copy import copy
import cv2
import numpy as np
from scipy.optimize import minimize_scalar

def project(K,E,points):
    c=(np.asarray(points)-E[:3,3])@E[:3,:3]
    return np.stack((K[2]-K[0]*c[:,0]/c[:,2],K[3]+K[1]*c[:,1]/c[:,2]),axis=1)


def principal_arc(data):
    if 'low_m' not in data or not bool(data['low_bounds']):
        return ()
    xy=data['xy']; table=float(data['table_z'])
    K,E=data['low_K'],data['low_E']
    h,wi=data['low_shape']
    mask=np.unpackbits(data['low_m'],axis=1)[:,:wi].astype('uint8')
    bad=np.unpackbits(data['low_unknown'],axis=1)[:,:wi].astype('uint8')
    ctr=np.r_[xy,table+float(data['height'])]
    # [src:hand-set] 用2毫米竖直线段确定图像中的向上方向；投影不足半像素时放弃。
    origin,above=project(K,E,[ctr,ctr+[0.,0.,.002]])
    up=above-origin
    if np.linalg.norm(up)<.5:
        return ()
    up/=np.linalg.norm(up); side=np.array([up[1],-up[0]])
    contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
    if not contours:
        return ()
    outline=max(contours,key=cv2.contourArea).reshape(-1,2)
    # [src:hand-set] 忽略距遮挡两像素内的边界；清楚边界至少二十个像素。
    clear=cv2.dilate(bad,np.ones((5,5),'uint8'))[outline[:,1],outline[:,0]]==0
    edge=outline[clear]+.5-origin
    if len(edge)<20:
        return ()
    right=edge@side; top=edge@up
    span=np.ptp(right)
    # [src:hand-set] 用35个横向格覆盖轮廓，中央一半取上缘，格宽约一像素。至少八格可见才拟合。
    width=max(.9,span/35)
    samples=[]
    for offset in np.arange(-span*.25,span*.25+width*.1,width):
        idx=np.flatnonzero(abs(right-offset)<=width/2)
        if len(idx):
            samples.append(idx[np.argmax(top[idx])])
    if len(samples)<8:
        return ()
    uv=edge[samples]+origin
    rays=np.column_stack(((uv[:,0]-K[2])/K[0],(K[3]-uv[:,1])/K[1],-np.ones(len(uv))))@E[:3,:3].T
    rays/=np.linalg.norm(rays,axis=1,keepdims=True)
    eye=E[:3,3]
    def tangent(z):
        v=np.r_[xy,table+z]-eye
        dist=np.linalg.norm(np.cross(rays,v),axis=1)
        return np.median(dist),np.sqrt(np.mean((dist-np.median(dist))**2))
    # 圆头近似只依赖外弧的切线；半径和误差都完整保留，先独立检验该假设。
    upper=axial(data)
    if upper is None:
        return ()
    def loss(z):
        r,error=tangent(z)
        return error+max(0.,(z+r)-upper)
    # [src:hand-set] 在轴向上界内先分64个子区间再作有界一维细化。
    grid=np.linspace(0.,upper,65)
    i=int(np.argmin([loss(z) for z in grid]))
    pos=minimize_scalar(loss,bounds=(grid[max(0,i-1)],grid[min(len(grid)-1,i+1)]),method='bounded')
    r,error=tangent(pos.x)
    return float(pos.x+r),float(r),float(error)


def axial(data):
    # [src:hand-set] 用1毫米采样测既有25厘米视觉外壳范围。
    h=np.arange(.001,.251,.001)
    ctr=np.column_stack((np.broadcast_to(data['xy'],(len(h),2)),data['table_z']+h))
    tops=[]
    for n in ('low','head','top'):
        if n+'_m' not in data or not bool(data[n+'_bounds']):
            continue
        rows,cols=data[n+'_shape'];uv=np.floor(project(data[n+'_K'],data[n+'_E'],ctr)).astype(int)
        inside=(uv[:,0]>=0)&(uv[:,0]<cols)&(uv[:,1]>=0)&(uv[:,1]<rows)
        mask=np.unpackbits(data[n+'_m'],axis=1)[:,:cols].astype(bool)
        hidden=np.unpackbits(data[n+'_unknown'],axis=1)[:,:cols].astype(bool)
        consistent=np.zeros(len(h),bool); known=np.zeros(len(h),bool)
        u,v=uv[inside].T
        consistent[inside]=mask[v,u]|hidden[v,u]
        known[inside]=~hidden[v,u]
        if not consistent.any():
            continue
        top=np.flatnonzero(consistent)[-1]
        if top<len(h)-1 and known[top:top+2].all():
            tops.append(h[top])
    return min(tops,default=None)



def adjust(est):
    data={"xy":np.asarray(est.centre),"height":est.height,"table_z":est.table_z}
    for v in est.views:
        data[v.name+"_K"]=np.asarray(v.cam.K)
        data[v.name+"_E"]=v.cam.E
        data[v.name+"_shape"]=v.mask.shape
        data[v.name+"_bounds"]=v.bounds_top
        data[v.name+"_m"]=np.packbits(v.mask,axis=1)
        data[v.name+"_unknown"]=np.packbits(v.unknown if v.unknown is not None else np.zeros_like(v.mask),axis=1)
    cap=principal_arc(data)
    if not cap:
        return None
    height,radius,error=cap
    # [src:measured] 拟合残差须小于原体素精度，头部横截面半径须装得下；不可跨过可见视锥。
    if error>est.res or not est.res<radius<=.5*max(est.size)+est.res:
        return None
    floor=est.table_z
    res=est.res
    old=est.points
    keep=old[old[:,2]<=floor+height]
    if height>est.height+res/2:
        z=np.arange(old[:,2].max()+res,floor+height+res/2,res)
        delta=np.arange(-np.ceil(radius/res),np.ceil(radius/res)+1)*res
        x,y,zgrid=np.meshgrid(delta,delta,z,indexing="ij")
        sphere=(x*x+y*y+(zgrid-(floor+height-radius))**2)<=radius**2
        p=np.column_stack((x[sphere]+est.centre[0],y[sphere]+est.centre[1],zgrid[sphere]))
        # [src:calib] 各相机实测可见范围内核验球冠体素，近裁面沿用相机2厘米约束。
        for v in est.views:
            if not len(p):
                return None
            u,t,d=v.cam.project(p)
            u,t=np.floor(u).astype(int),np.floor(t).astype(int)
            ok=(u>=0)&(u<v.cam.W)&(t>=0)&(t<v.cam.H)&(d>.02)
            inside=np.zeros(len(p),bool)
            mask=v.mask if v.unknown is None else (v.mask | v.unknown)
            inside[ok]=mask[t[ok],u[ok]]
            p=p[inside]
        if len(p):
            keep=np.concatenate([keep,p.astype(old.dtype)])
    # [src:hand-set] 至少八个体素且最高层与实测上界在一格内才保留。
    if len(keep)<8 or abs(float(keep[:,2].max())+res/2-floor-height)>res:
        return None
    corrected=copy(est)
    corrected.points=keep
    corrected.height=height
    return corrected
