"""根据实测障碍物足迹和高度寻找可低位转运的路径。"""
from heapq import heappop,heappush
import math
import numpy as np


def route(p,q,circles,max_height,x_bounds,y_bounds,res):
    """按障碍物高度试飞越层，每层求经外接多边形顶点的最短净空折线。"""
    p,q=np.asarray(p),np.asarray(q)
    if np.linalg.norm(p-q)<=res:
        return None
    centres=np.array([c for c,r,h in circles]);radii=np.array([r for c,r,h in circles]);hs=np.array([h for c,r,h in circles])
    if not len(hs):
        return None
    # [src:hand-set] 八边形外接圆盘，整条线段另按实际圆盘验净空，顶点留一格测量余量。
    count=8
    angles=np.arange(count)*2*math.pi/count
    ring=np.column_stack((np.cos(angles),np.sin(angles)))
    for ceiling in np.unique(np.r_[0.,hs[hs<max_height-res]]):
        high=hs>ceiling
        C,R=centres[high],radii[high]
        if not len(C):
            return [p,q],float(ceiling)
        if np.any(np.linalg.norm(C-p,axis=1)<R) or np.any(np.linalg.norm(C-q,axis=1)<R):
            continue
        bends=(C[:,None,:]+(R/math.cos(math.pi/count)+res)[:,None,None]*ring[None]).reshape(-1,2)
        inside=(bends[:,0]>=x_bounds[0])&(bends[:,0]<=x_bounds[1])&(bends[:,1]>=y_bounds[0])&(bends[:,1]<=y_bounds[1])
        bends=bends[inside]
        bends=bends[np.all(np.linalg.norm(bends[:,None,:]-C[None,:,:],axis=2)>=R,axis=1)]
        pts=np.vstack([p,q,bends]);delta=pts[None,:,:]-pts[:,None,:]
        sq=np.sum(delta**2,axis=2);clear=sq>res**2
        for centre,r in zip(C,R):
            rel=centre-pts
            along=np.clip(np.sum(rel[:,None,:]*delta,axis=2)/np.maximum(sq,1e-12),0,1)
            nearest=rel[:,None,:]-along[:,:,None]*delta
            clear &= np.sum(nearest**2,axis=2)>=r*r
        edges=np.where(clear,np.sqrt(sq),np.inf)
        best={0:0.}; prev={}; heap=[(0.,0)]
        while heap:
            distance,node=heappop(heap)
            if distance!=best[node]:
                continue
            if node==1:
                ids=[1]
                while ids[-1]!=0:
                    ids.append(prev[ids[-1]])
                return [pts[i] for i in reversed(ids)],float(ceiling)
            for other in np.flatnonzero(clear[node]):
                new=distance+edges[node,other]
                if new<best.get(other,np.inf):
                    best[other]=new;prev[other]=node;heappush(heap,(new,other))
    return None
