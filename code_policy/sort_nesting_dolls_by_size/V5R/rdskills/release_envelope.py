"""用腕部实测的分层外轮廓检查放下时邻件与横梁的整个投影。"""
from itertools import product
import cv2
import numpy as np


def profile(est, centre):
    points=np.asarray(est.points)
    if not len(points) or not est.height_seen:
        return None
    # [src:measured] 腕部剪影体素的高度和横向半径，保留体素半对角线的不确定度。
    res=est.res
    axis=np.asarray(est.centre)
    bins=np.floor((points[:,2]-est.table_z)/res).astype(int)
    levels,idx=np.unique(bins,return_inverse=True)
    radial=np.zeros(len(levels))
    np.maximum.at(radial,idx,np.linalg.norm(points[:,:2]-axis,axis=1))
    return np.asarray(centre),est.table_z+(levels+.5)*res,radial+res/np.sqrt(2),res


def swept_gap(start,finish,rotation,profiles,tip,length,beam,margin):
    # [src:model] 横梁长宽及碰撞壳来自手模型。对实际翻腕姿态取底、顶，覆盖完整竖直下放。
    face=np.array([[tip-length,x,y] for x,y in product((-beam[0],beam[0]),(-beam[1],beam[1]))])
    corners=np.concatenate((start+face@rotation.T,finish+face@rotation.T))
    polygon=cv2.convexHull(np.asarray(corners[:,:2],np.float32))
    zmin=corners[:,2].min()-margin
    zmax=corners[:,2].max()+margin
    gaps=[]
    for centre,z,r,res in profiles:
        hit=(z+res/2>=zmin) & (z-res/2<=zmax)
        if not np.any(hit):
            continue
        # [src:measured] 用该高度带见到的最大半径；搬移后即便绕竖直轴有转动也覆盖腕图的轮廓。
        signed=cv2.pointPolygonTest(polygon,(float(centre[0]),float(centre[1])),True)
        gaps.append(-signed-r[hit].max()-margin)
    return float(min(gaps)) if gaps else None
