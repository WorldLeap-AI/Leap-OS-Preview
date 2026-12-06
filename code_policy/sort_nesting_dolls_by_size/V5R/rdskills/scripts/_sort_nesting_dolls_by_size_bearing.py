"""看直立旋转对称件，两条轮廓水平切线与圆心等距；多幅图共同求平面圆心和外半径。"""
import cv2
import numpy as np


def silhouette(cam_k, cam_e, mask, unknown, prior):
    outlines,_=cv2.findContours(mask.astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
    if not outlines:
        return None
    edge=max(outlines,key=cv2.contourArea).reshape(-1,2)
    if len(edge)<8:
        return None
    eye=cam_e[:2,3]
    x,y=edge.T
    rays=np.column_stack(((x+.5-cam_k[2])/cam_k[0],(cam_k[3]-y-.5)/cam_k[1],-np.ones(len(x))))@cam_e[:3,:3].T
    ref=np.arctan2(prior[1]-eye[1],prior[0]-eye[0])
    angles=np.angle(np.exp(1j*(np.arctan2(rays[:,1],rays[:,0])-ref)))
    i,j=np.argmin(angles),np.argmax(angles)
    if angles[j]-angles[i]>=np.pi:
        return None
    if unknown is not None:
        hidden=cv2.dilate(unknown.astype('uint8'),np.ones((3,3),'uint8'))
        if hidden[y[i],x[i]] or hidden[y[j],x[j]]:
            return None
    for k in (i,j):
        if x[k]<=0 or x[k]>=mask.shape[1]-1 or y[k]<=0 or y[k]>=mask.shape[0]-1:
            return None
    return eye,ref+angles[i],ref+angles[j]


def intersection(observations):
    if len(observations)<2:
        return None
    A=[]; b=[]
    for eye,l,r in observations:
        for angle,sign in ((l,1),(r,-1)):
            normal=sign*np.array([-np.sin(angle),np.cos(angle)])
            A.append([*normal,-1.]); b.append(normal@eye)
    centre,_,rank,sv=np.linalg.lstsq(A,b,rcond=None)
    if rank!=3 or centre[2]<=0:
        return None
    return centre[:2],centre[2],np.max(np.abs(np.asarray(A)@centre-b)),sv[-1]/sv[0]



def measured_axis(est):
    observed=[]
    for view in est.views:
        if view.truncated:
            continue
        pair=silhouette(view.cam.K,view.cam.E,view.mask,view.unknown,est.centre)
        if pair is not None:
            observed.append(pair)
    fit=intersection(observed)
    if fit is None:
        return None
    xy,radius,error,condition=fit
    # [src:hand-set] 误差至多放大十倍；实际轮廓切线的共同残差须在一个体素内。
    if condition<.10 or error>est.res:
        return None
    # [src:measured] 整件应在实测足迹内，拟合尺度受已观测外包络的约束。
    if np.linalg.norm(xy-est.centre)>max(est.size)/2 or not est.res<radius<=max(est.size)/2+est.res:
        return None
    views=[(v.cam.K,v.cam.E,v.mask,v.unknown,v.dilate) for v in est.views if not v.truncated]
    if not occupies_rim(xy,radius,est.res,est.height,est.table_z,views):
        return None
    return xy

def occupies_rim(xy,radius,res,height,table,views):
    # [src:hand-set] 沿圆周等角采样，相邻点约一格体素，至少十二点。
    count=max(12,int(np.ceil(2*np.pi*radius/res)))
    angles=np.arange(count)*2*np.pi/count
    circle=xy+np.column_stack((np.cos(angles),np.sin(angles)))*radius
    zs=np.arange(res/2,height+res,res)
    if not len(zs):
        return False
    points=np.empty((len(zs),count,3))
    points[:,:,:2]=circle;points[:,:,2]=zs[:,None]+table
    valid=np.ones(len(zs),bool)
    for K,E,mask,unknown,dilate in views:
        p=(points.reshape(-1,3)-E[:3,3])@E[:3,:3]
        depth=-p[:,2]
        u=np.rint(K[2]+K[0]*p[:,0]/np.maximum(depth,1e-8)-.5).astype(int)
        v=np.rint(K[3]-K[1]*p[:,1]/np.maximum(depth,1e-8)-.5).astype(int)
        inside=(u>=0)&(v>=0)&(u<mask.shape[1])&(v<mask.shape[0])&(depth>0)
        permitted=mask if unknown is None else (mask|unknown)
        r=max(1,dilate)
        wide=cv2.dilate(permitted.astype('uint8'),np.ones((2*r+1,2*r+1),'uint8'))
        member=np.zeros(len(u),bool)
        member[inside]=wide[v[inside],u[inside]]
        valid &= member.reshape(len(zs),count).all(axis=1)
        if not valid.any():
            return False
    return bool(valid.any())


