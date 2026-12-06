"""Locate a shut laptop face by its own interior print and independently visible outside edges in two camera images."""
from itertools import product
import cv2
import numpy as np
from .. import calib, seg

THICK=calib.FINGER_THICK
# [src:hand-set] Image contrast, sampling, geometric matching and mask agreement cutoffs.
# The sampling area scales with the previously observed outline. The image plane grid spacing is in metres.
SCALE=.0015
WORDS=['laptop','closed laptop','laptop lid','laptop keyboard']
def marks(shot,lap):
    cam,rgb,hide=shot
    u,v,d=cam.project(np.r_[lap['centre'],lap['z_top']])
    if d<=0:return []
    radius=round(cam.K[0]*lap['width']*.55/d)
    x,y=max(0,int(u-radius)),max(0,int(v-radius))
    r,b=min(cam.W,int(u+radius)),min(cam.H,int(v+radius))
    if min(b-y,r-x)<12:return []
    im=cv2.cvtColor(rgb[y:b,x:r],cv2.COLOR_RGB2GRAY)
    im=cv2.GaussianBlur(im,(3,3),.5)
    # Look for a compact print with locally contrasting albedo surrounded by a smooth surface.
    side=max(5,(radius//3)|1)
    kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(side,side))
    out=[]
    for polarity,op in ((-1,cv2.MORPH_BLACKHAT),(1,cv2.MORPH_TOPHAT)):
        local=cv2.morphologyEx(im,op,kernel)
        for thresh in (16,32,48):
            binary=(local>thresh).astype('uint8')
            n,lab,st,centroids=cv2.connectedComponentsWithStats(binary,8)
            for i in range(1,n):
                xx,yy,w,h,area=st[i]
                if not .022*radius<min(w,h)<=max(w,h)<.5*radius or area<5 or area<.23*w*h:continue
                if xx<2 or yy<2 or xx+w+2>=r-x or yy+h+2>=b-y:continue
                centre=centroids[i]+[x+.5,y+.5]
                if np.linalg.norm(centre-[u,v])>.74*radius:continue
                ys,xs=np.where(lab[yy:yy+h,xx:xx+w]==i)
                if np.mean(hide[yy+y+ys,xx+x+xs])>.2:continue
                margin=max(3,min(w,h)//3)
                x0,y0=max(0,xx-margin),max(0,yy-margin)
                x1,y1=min(r-x,xx+w+margin),min(b-y,yy+h+margin)
                patch=im[y0:y1,x0:x1];ink=(lab[y0:y1,x0:x1]==i)
                inside=patch[ink];ring=(cv2.dilate(ink.astype('uint8'),np.ones((2*margin+1,)*2,'uint8'))>0)&~ink
                back=patch[ring]
                if len(back)<8:continue
                contrast=polarity*(float(np.median(inside))-np.median(back))
                if contrast<=max(16.,np.ptp(np.quantile(back,[.1,.9]))):continue
                if any(p==polarity and np.linalg.norm(centre-c)<1.5 for c,p,*_ in out):continue
                out.append((centre,polarity,(w,h),float(contrast)))
    return out


def rectified(view,lap,z):
    cam,rgb,hidden=view
    step=.0015
    xs=np.arange(-.85*lap['width'],.85*lap['width'],step)
    ys=np.arange(-1.15*lap['depth'],1.15*lap['depth'],step)
    X,Y=np.meshgrid(xs,ys)
    pts=np.empty((*X.shape,3));pts[:,:,:2]=lap['centre']+X[...,None]*lap['ex']+Y[...,None]*lap['ey'];pts[:,:,2]=z
    u,v,d=cam.project(pts)
    uv=((u-.5).astype('float32'),(v-.5).astype('float32'))
    im=cv2.remap(rgb,*uv,cv2.INTER_LINEAR)
    valid=(d>0)&(u>=1)&(u<cam.W-1)&(v>=1)&(v<cam.H-1)&~cv2.remap(hidden.astype('uint8'),*uv,cv2.INTER_NEAREST).astype(bool)
    return im,valid,xs,ys

def lines(im,valid,mid,lap):
    gray=cv2.cvtColor(im,cv2.COLOR_RGB2GRAY)
    res=cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(gray)[0]
    out=[]
    if res is None:return out
    for row in res[:,0]:
        line=row.reshape(2,2);delta=line[1]-line[0];length=np.linalg.norm(delta)
        if length<12:continue
        direction=delta/length
        across=np.array([-direction[1],direction[0]])
        points=np.linspace(*line,19);ix=np.rint(points).astype(int)
        if np.any(ix<0) or np.any(ix>=[im.shape[1],im.shape[0]]):continue
        if np.mean(valid[ix[:,1],ix[:,0]])<.75:continue
        dist=(mid-line.mean(0))@across
        if dist<0:across=-across;dist=-dist
        # A border of the lid bounds the coloured face that contains the printed mark.
        toward=points+across*4;away=points-across*4
        a=np.rint(toward).astype(int);b=np.rint(away).astype(int)
        if np.any(a<0) or np.any(b<0) or np.any(a>=[im.shape[1],im.shape[0]]) or np.any(b>=[im.shape[1],im.shape[0]]):continue
        colour=im[a[:,1],a[:,0]].astype(float);outside=im[b[:,1],b[:,0]].astype(float)
        # Sample a ring around the printed mark on the visible face.
        mx,my=np.rint(mid).astype(int)
        angles=np.arange(16)*2*np.pi/16
        radius=.14*min(lap['width'],lap['depth'])/.0015
        sample=np.rint(mid+np.column_stack((np.cos(angles),np.sin(angles)))*radius).astype(int)
        if np.any(sample<0) or np.any(sample>=[im.shape[1],im.shape[0]]):continue
        sample=sample[valid[sample[:,1],sample[:,0]]]
        if len(sample)<7:continue
        face=np.median(im[sample[:,1],sample[:,0]],axis=0)
        e=np.linalg.norm(colour-face,axis=1);o=np.linalg.norm(outside-face,axis=1)
        if np.median(o-e)<12 or np.mean(e<o)<.75:continue
        out.append((line,direction,across,dist))
    return out

def edges(views,lap,P):
    by=[]
    for view in views:
        im,valid,xs,ys=rectified(view,lap,P[2])
        mid=np.array([((P[:2]-lap['centre'])@v-origin[0])/.0015 for v,origin in zip((lap['ex'],lap['ey']),(xs,ys))])
        by.append(lines(im,valid,mid,lap))
    both=[]
    for a in by[0]:
        for b in by[1]:
            qa,da,na,wa=a;qb,db,nb,wb=b
            endpoints=np.max(np.abs((qb-qa.mean(0))@na))
            if na@nb<.97 or endpoints*.0015>calib.FINGER_THICK/3:continue
            # Two sights need to see overlapping portions of the same side.
            intervals=[sorted((q-qa.mean(0))@da) for q in (qa,qb)]
            common=min(i[1] for i in intervals)-max(i[0] for i in intervals)
            if common<.2*min(np.ptp(i) for i in intervals):continue
            both.append((na,(wa+wb)/2,common,qa,qb))
    return by,both

def outline_support(views,corners,mark):
    midpoint=corners.mean(0)
    agreements=np.zeros((4,25),bool)
    for cam,img,occluded in views:
        def sample(points):
            u,v,d=cam.project(points)
            x=np.clip(np.floor(u).astype(int),0,cam.W-1);y=np.clip(np.floor(v).astype(int),0,cam.H-1)
            return img[y,x].astype(float),(d>0)&(u>=0)&(v>=0)&(u<cam.W)&(v<cam.H)&~occluded[y,x]
        angles=np.arange(24)*2*np.pi/24
        radius=.16*min(np.linalg.norm(corners[1]-corners[0]),np.linalg.norm(corners[2]-corners[1]))
        ring=mark+radius*np.column_stack((np.sin(angles),np.cos(angles),np.zeros_like(angles)))
        pixels,valid=sample(ring)
        if valid.sum()<8:continue
        colour=np.median(pixels[valid],axis=0)
        for i,start in enumerate(corners):
            stop=corners[(i+1)%4];along=(stop-start)/np.linalg.norm(stop-start)
            side=midpoint-(stop+start)/2;side-=along*(along@side);side/=np.linalg.norm(side)
            xy=start+np.linspace(.05,.95,25)[:,None]*(stop-start)
            inside,vi=sample(xy+side*THICK/2);outside,vo=sample(xy-side*THICK/2)
            diff=np.linalg.norm(outside-colour,axis=1)-np.linalg.norm(inside-colour,axis=1)
            agreements[i]|=vi&vo&(diff>12)
    return np.array([[span.mean() for span in np.array_split(edge,3)] for edge in agreements])

def rectangles(views,lap,P):
    by,paired=edges(views,lap,P)
    candidates=[[],[],[],[]]
    anchor_ids={id(q) for _,_,span,qa,qb in paired if span*SCALE>THICK for q in (qa,qb)}
    for ll in by:
        for q,_,n,d in ll:
            index=int(abs(n[1])>abs(n[0]))
            length=np.linalg.norm(q[1]-q[0])*SCALE
            old_span=lap['width'] if index==1 else lap['depth']
            if length<old_span/5:continue
            axis=2*index+int(n[index]<0)
            candidates[axis].append((n,d*SCALE,length,id(q) in anchor_ids))
    found=[]
    for lines in product(*candidates):
        (left,right,front,back)=lines
        # Anchor the reconstructed plane with two independent directions in both cameras.
        if not (left[3] or right[3]) or not (front[3] or back[3]):continue
        ns=np.stack([q[0] for q in lines]);ds=np.asarray([q[1] for q in lines])
        ex=ns[0]-ns[1];ex/=np.linalg.norm(ex);ey=np.array([-ex[1],ex[0]])
        if ey@ns[2]<0:ey=-ey
        axes=np.stack((ex,-ex,ey,-ey))
        span=np.array([ds[2]+ds[3],ds[2]+ds[3],ds[0]+ds[1],ds[0]+ds[1]])
        if np.any(np.linalg.norm(ns-axes,axis=1)*span/2>THICK/2):continue
        if not .6*lap['width']<=sum(ds[:2])<=1.5*lap['width'] or not .6*lap['depth']<=sum(ds[2:])<=1.5*lap['depth']:continue
        # Each line fits the independently oriented sides, then their intersections determine the true mid-edge.
        corners=[]
        for a,b in ((0,2),(1,2),(1,3),(0,3)):
            corners.append(np.linalg.solve(ns[[a,b]],-ds[[a,b]]))
        corners=np.asarray(corners)
        uv=corners@np.stack([lap['ex'],lap['ey']]);corners=np.column_stack((uv+P[:2],np.repeat(P[2],4)))
        support=outline_support(views,corners,P)
        if np.any(support.mean(1)<.5) or np.any(support.max(1)<.7):continue
        found.append((sum(q[2] for q in lines),corners))
    if not found:return None
    best=max(found,key=lambda v:v[0])[1]
    if any(np.linalg.norm(c-best,axis=1).max()>THICK for _,c in found):return None
    return best


def membership(shot,corners,answers):
    cam,im,hidden=shot
    u,v,d=cam.project(corners)
    if np.min(d)<=0:return 0.,0.
    roi=np.zeros(hidden.shape,'uint8')
    cv2.fillConvexPoly(roi,np.rint(np.column_stack((u-.5,v-.5))).astype('int32'),1)
    visible=roi.astype(bool)&~hidden
    if visible.sum()<32:return 0.,0.
    cover=[]
    for word in WORDS[:3]:
        scores,ms=answers[word]
        for sc,m in zip(scores,ms):
            if sc<.5:continue
            cover.append(np.count_nonzero(m&visible)/max(visible.sum(),np.count_nonzero(m&~hidden)))
    keys=0.
    for sc,m in zip(*answers[WORDS[3]]):
        if sc>=.5:keys=max(keys,(m&visible).sum()/visible.sum())
    return max(cover,default=0.),keys


def named(views,rect):
    for shot in views:
        answers=seg.segmenter().many(shot[1],WORDS,.2,200)
        cover,keys=membership(shot,rect,answers)
        if cover<=.5 or keys>=.15:return False
    return True
