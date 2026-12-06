"""Choose the distal push pose from the observed silhouette and the calibrated closed-tip surfaces."""
import numpy as np


def choose(points,opt,model,depth,res):
    table=model['table'][depth-3]
    material=model['material'][depth-3];seam=model['seam'][depth-3]
    station=model['stations'];pitch=station[1]-station[0]
    n=opt['direction'];t=np.array([-n[1],n[0]])
    anchor=opt['centre'] if opt['kind']=='translate' else opt['contact']
    rel=points-anchor;s=rel@n;y=rel@t
    # [src:calib] Try transverse placements across the distal pad and neighbouring misregistrations.
    shifts=np.arange(-10,11,2);uncertainty=2
    pad=max(abs(shifts))+uncertainty+1;ns=len(station)
    offsets=station[None,:]+pitch*shifts[:,None]
    score=np.zeros((len(table),len(shifts)));margin=np.full_like(score,np.inf)
    nominal=None;crossed=None;advance=None;face_ok=None
    for yaw in (0.,-.21,.21):  # [src:hand-set] allow yaw during a short external push
        cs,sn=np.cos(yaw),np.sin(yaw);front=cs*s-sn*y;side=sn*s+cs*y
        idx=np.rint((side-station[0])/pitch).astype(int)+pad
        boundary=np.full(ns+2*pad,np.inf)
        keep=(idx>=0)&(idx<len(boundary));np.minimum.at(boundary,idx[keep],front[keep])
        for dy in (0,-uncertainty,uncertainty):
            lines=boundary[pad+shifts[:,None]+dy+np.arange(ns)]
            with np.errstate(invalid='ignore'):
                clear=lines[None,:,:]-material[:,None,:]
                first=clear.min(axis=2)
                port=(lines[None,:,:]-seam[:,None,:]).min(axis=2)
                spare=np.where(np.isfinite(first),port-first,-np.inf)
            margin=np.minimum(margin,spare)
            active=np.isfinite(clear)&(clear<=first[:,:,None]+res)
            span=offsets[None,:,:]+dy*pitch
            centre=(active*span).sum(axis=2)/np.maximum(1,active.sum(axis=2))
            score=np.maximum(score,abs(centre))
            if yaw==0 and dy==0:
                nominal=centre;advance=first
                if 'support_polygon' in opt:
                    from ._push_support import sides
                    verts=opt['support_polygon']-anchor
                    ends,normals=sides(verts)
                    depth_at=np.full_like(offsets,np.inf);sound=np.zeros_like(offsets,dtype=bool)
                    for a,b,normal in zip(verts,ends,normals):
                        amin=a@t;amax=b@t
                        if abs(amax-amin)<1.e-8:continue
                        u=(offsets-amin)/(amax-amin);x=a@n+u*((b-a)@n)
                        hit=(u>=0)&(u<=1)&(x<depth_at)
                        depth_at[hit]=x[hit];sound[hit]=normal@n>.96
                    face_ok=~(active&~sound[None,:,:]).any(axis=2)
                crossed=np.minimum(-np.where(active,span,np.inf).min(axis=2),np.where(active,span,-np.inf).max(axis=2))
    cost=.65*score+abs(nominal)+.18*abs(shifts*pitch)+.0015*abs(table[:,0,None])/45
    valid=(margin>=max(.003,2*res))&np.isfinite(advance)
    if 'support_polygon' in opt:valid&=(crossed>=res)&face_ok
    if opt['kind']=='turn':valid&=abs(advance)<.016  # [src:calib] keep the same external corner within the end pad
    profiles=np.full((2,5),np.nan);sites=[None,None]
    stats=[]
    for flip in (0,1):
        c=np.where(valid&(table[:,4,None]==flip),cost,np.inf)
        i,j=np.unravel_index(c.argmin(),c.shape)
        if np.isfinite(c[i,j]):
            profiles[flip]=[*table[i,:4],min(.05,margin[i,j])]
            sites[flip]=anchor+n*advance[i,j]+t*shifts[j]*pitch
            stats.append((int(table[i,0]),float(margin[i,j]),float(nominal[i,j]),float(crossed[i,j])))
    return profiles,sites,stats
