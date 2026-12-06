"""Match an actual rolled finger's leading contour to the observed pushing edge."""
import numpy as np

def locate(points,anchor,n,stations,front,res):
    axis=np.array([-n[1],n[0]])
    rel=points-anchor
    s=rel@n;y=rel@axis
    pitch=stations[1]-stations[0]
    # [src:calib] Search lateral placements within the closed finger's measured leading band.
    band=np.isfinite(front)&(front>np.max(front)-.001)
    reach=max(.004,.65*np.ptp(stations[band])) if band.any() else .004
    pad=int(np.ceil(reach/pitch))+3
    bins=np.rint((y-stations[0])/pitch).astype(int)+pad
    edge=np.full(len(stations)+2*pad,np.inf)
    inside=(bins>=0)&(bins<len(edge))
    np.minimum.at(edge,bins[inside],s[inside])
    estimates={}
    for i in range(-pad+1,pad):
        line=edge[pad+i:pad+i+len(stations)]
        seen=np.isfinite(front)&np.isfinite(line)
        if not seen.any():continue
        separation=line[seen]-front[seen]
        crop=separation<=separation.min()+max(res,.001)
        yload=stations[seen][crop]+i*pitch
        estimates[i]=(abs(float(yload.mean())),separation.min(),len(yload)*pitch)
    best=None
    for i,(bias,advance,width) in estimates.items():
        if i-2 not in estimates or i+2 not in estimates:continue
        loss=bias+.45*max(estimates[i-2][0],estimates[i+2][0])+.05*abs(i*pitch)
        if best is None or loss<best[0]:best=loss,anchor+n*advance+axis*i*pitch,bias,width
    return best
