"""Find a visible external face whose normal load can straddle the pressure line."""
import numpy as np


def sides(polygon):
    ends=np.roll(polygon,-1,axis=0)
    edges=ends-polygon
    lengths=np.linalg.norm(edges,axis=1)
    area=np.sum(polygon[:,0]*ends[:,1]-polygon[:,1]*ends[:,0])
    normals=np.sign(area)*np.stack((-edges[:,1],edges[:,0]),axis=1)/np.maximum(lengths[:,None],1.e-9)
    return ends,normals


def slides(polygon,delta,pressure,res):
    ends,normals=sides(polygon)
    options=[]
    for a,b,n in zip(polygon,ends,normals):
        t=np.array([-n[1],n[0]])
        progress=float(delta@n)
        if progress<res or ((a-pressure)@t)*((b-pressure)@t)>=0:continue
        if any(np.linalg.norm(v["direction"]-n)<1.e-4 for v in options):continue
        point=pressure+n*((a-pressure)@n)
        options.append(dict(kind="translate",direction=n,centre=pressure,contact=point,
                            amount=progress,support_polygon=polygon))
    return sorted(options,key=lambda o:-o["amount"])


def patch(polygon,anchor,n,stations,front,res,points=None):
    finite=np.isfinite(front)
    stations=stations[finite];front=front[finite]
    if not len(stations):return None
    t=np.array([-n[1],n[0]])
    ends,normals=sides(polygon)
    front_band=front>=front.max()-res
    width=np.ptp(stations[front_band])
    if width<2*res:return None
    # [src:model] Intersect each ray with the complete exterior contour, including the shoulders.
    offsets=np.arange(-width*.65,width*.65+res,res)
    y=offsets[:,None]+stations
    hit=np.full(y.shape,np.inf)
    alignment=np.zeros(y.shape)
    for a,b,normal in zip(polygon-anchor,ends-anchor,normals):
        ay=float(a@t);by=float(b@t)
        if abs(by-ay)<1.e-8:continue
        u=(y-ay)/(by-ay)
        x=a@n+u*((b-a)@n)
        update=(u>=0)&(u<=1)&(x<hit)
        hit[update]=x[update];alignment[update]=normal@n
    gap=hit-front
    first=gap.min(axis=1)
    loaded=np.isfinite(gap)&(gap<=first[:,None]+res)
    # [src:measured] Count only front stations supported by an actual near-normal object face.
    compatible=loaded&(alignment>.96)
    left=np.where(compatible,y,np.inf).min(axis=1)
    right=np.where(compatible,y,-np.inf).max(axis=1)
    span=np.minimum(-left,right)
    for i in np.argsort(-span):
        if span[i]<max(res,.1*width):break  # [src:hand-set] support the pressure line on both sides
        if (loaded[i]&~compatible[i]).any():continue
        if points is not None:
            # [src:measured] Confirm that the measured material reaches the predicted face on both sides.
            rel=points-anchor
            transverse=rel@t
            station=transverse-offsets[i]
            inside=(station>=stations[0])&(station<=stations[-1])
            observed_gap=rel[inside]@n-np.interp(station[inside],stations,front)
            if not len(observed_gap) or abs(observed_gap.min()-first[i])>3*res:continue
            support=transverse[inside][observed_gap<=observed_gap.min()+2*res]
            if support.min()>-res or support.max()<res:continue
        contact=anchor+n*first[i]+t*offsets[i]
        return contact,float(span[i])
    return None


def order_progress(supported,other,delta,radius):
    distance=np.linalg.norm(delta)
    # [src:measured] The footprint radius sets the scale of changing contact sides.
    threshold=min(.25*distance,.5*radius)  # [src:rl] near-perpendicular loaded slides repeatedly left the target distance unchanged
    useful=[];weak=[]
    for opt in supported+other:
        advance=min(opt["amount"],max(0.,float(opt["direction"]@delta)))
        reduction=distance-np.linalg.norm(delta-advance*opt["direction"])
        if reduction>=threshold:useful.append(opt)
        else:weak.append((reduction,opt))
    return useful,[opt for _,opt in sorted(weak,key=lambda item:-item[0])]


def next_approach(options,points,centre,delta,radius,limits,lead):
    """Leave room on the far side of the piece for the following exterior push."""
    ready=[];crowded=[]
    for opt in options:
        if opt["kind"]!="translate" or opt["amount"]<=radius:
            ready.append(opt)
            continue
        move=opt["amount"]*opt["direction"]
        residual=delta-move
        length=np.linalg.norm(residual)
        if length<=radius:
            ready.append(opt)
            continue
        n=residual/length
        rear=float(np.max((centre-points)@n))
        approach=centre+move-n*(rear+lead)
        # [src:calib] Work with the same measured reachable region used to acquire the original objects.
        outside=np.maximum(limits[:,0]-approach,approach-limits[:,1]).max()
        if outside>0:crowded.append((outside,opt))
        else:ready.append(opt)
    return ready+[opt for _,opt in sorted(crowded,key=lambda entry:entry[0])],len(crowded)
