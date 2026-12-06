"""夹爪横梁随手沿预抓到夹紧的直线扫过的包围盒，与邻件可见中轴的距离。"""
import numpy as np


def spine_gaps(pos,rotation,neighbours,table,res,tip,length,beam,pre):
    if not len(neighbours):
        return np.zeros(0)
    # [src:model] kin.body 的横梁位于指尖后一个指长，长短两轴用标定的实物半宽。
    lo=np.array([tip-length-pre,-beam[0],-beam[1]])
    hi=np.array([tip-length,beam[0],beam[1]])
    heights=np.array([h for _,_,h in neighbours])
    z=np.arange(0,max(heights)+res,res)
    xy=np.array([c for c,_,_ in neighbours])
    pts=np.empty((len(xy),len(z),3))
    pts[:,:,:2]=xy[:,None,:]
    pts[:,:,2]=table+np.minimum(z[None,:],heights[:,None])
    local=(pts-pos)@rotation
    outside=np.maximum(np.maximum(lo-local,local-hi),0)
    return np.linalg.norm(outside,axis=2).min(axis=1)
