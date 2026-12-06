"""Inspect the actual crown above the initially selected shaft from a new viewpoint when the first measurements failed."""
from itertools import combinations
import cv2
import numpy as np
from .. import calib,seg
from . import _store_laptop_and_headphones_holder as H
from . import _store_laptop_and_headphones_selected_stem as S
from . import _store_laptop_and_headphones_scene_features as SC
from . import _store_laptop_and_headphones_see as V
from . import _store_laptop_and_headphones_top as TP
NAMES=H.NAMES

def lines_in(view,roi,pred):
    gray=cv2.cvtColor(view[1][roi],cv2.COLOR_RGB2GRAY)
    detected=cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(gray)[0]
    if detected is None:return []
    origin=np.array([roi[1].start,roi[0].start])+.5
    direction=pred[1]-pred[0];length=np.linalg.norm(direction);direction/=length
    lines=[]
    for raw in detected[:,0]:
        points=raw.reshape(2,2)+origin
        points=points[np.argsort(points[:,1])]
        d=points[1]-points[0];size=np.linalg.norm(d)
        # [src:measured] Keep long parallel boundaries within the window estimated from the head's upright.
        if not .45*length<size<1.8*length or d@direction<.96*size:continue
        if np.linalg.norm(points.mean(0)-pred.mean(0))>.85*length:continue
        lines.append(points)
    return lines

def physical_axis(head,wrist,a,b):
    normals=[];rhs=[]
    for shot,rod in ((head,a),(wrist,b)):
        cam=shot[0];rays=cam.rays(*rod[1].T)
        ns=np.column_stack((-rays[:,1],rays[:,0]))
        ns/=np.linalg.norm(ns,axis=1)[:,None]
        normals.extend(ns);rhs.extend(ns@cam.pos[:2])
    N=np.array(normals);xy,_,rank,_=np.linalg.lstsq(N,rhs,rcond=None)
    if rank!=2 or np.linalg.cond(N)>15 or np.abs(N@xy-rhs).max()>calib.FINGER_THICK/3:return None
    xyz=[];widths=[]
    for shot,rod in ((head,a),(wrist,b)):
        cam=shot[0];rays=cam.rays(*rod[1].T)
        t=(rays[:,:2]@(xy-cam.pos[:2]))/(rays[:,:2]**2).sum(axis=1)
        if t.min()<=0:return None
        z=cam.pos[2]+t*rays[:,2];p=np.column_stack((np.tile(xy,(len(z),1)),z))
        if z[0]<=z[-1] or z[-1]<calib.TABLE_Z:return None
        # [src:measured] A common upright has the same apparent transverse width in metric units.
        px=[np.count_nonzero(rod[2][int(v)]) for u,v in rod[1]]
        widths.append(float(np.median(px*cam.project(p)[2]/cam.K[0])));xyz.append(p)
    h,w=[p[:,2] for p in xyz]
    common=min(h[0],w[0])-max(h[-1],w[-1])
    if common<2*max(widths) or common<.75*min(h[0]-h[-1],w[0]-w[-1]):return None
    if abs(widths[0]-widths[1])>calib.FINGER_THICK/2:return None
    return xyz[0]

def rods_from_lines(head,view,a):
    pred=S.wrist_region(head,view,a)
    if pred is None:return []
    roi=S.square(view,pred.mean(0),2*np.linalg.norm(pred[1]-pred[0]))
    if roi is None:return []
    lines=lines_in(view,roi,pred);found=[]
    for u,v in combinations(lines,2):
        low=max(u[0,1],v[0,1]);high=min(u[1,1],v[1,1])
        height=high-low
        if height<.75*min(np.ptp(u[:,1]),np.ptp(v[:,1])):continue
        def bounds(line):
            ys=np.array([low,high])
            xs=np.interp(ys,line[:,1],line[:,0]);return np.column_stack((xs,ys))
        aa,bb=bounds(u),bounds(v)
        widths=bb[:,0]-aa[:,0]
        if np.sign(widths[0])!=np.sign(widths[1]) or abs(widths).min()<3 or abs(widths).max()>.5*height:continue
        # [src:measured] The measured boundaries enclose an uninterrupted, slender interval.
        poly=np.stack((aa[0],aa[1],bb[1],bb[0]))
        mask=np.zeros_like(view[2],np.uint8);cv2.fillConvexPoly(mask,np.rint(poly-.5).astype('int32'),1)
        mask=mask.astype(bool)
        if view[2][mask].mean()>.15:continue
        axis=H.axis_pixels(mask)
        if axis is None:continue
        b=(1.,axis,mask);world=physical_axis(head,view,a,b)
        if world is None:continue
        # [src:measured] Although the second outer edge may end early, the longer one must physically span the entire head-observed shaft.
        longest=max((u,v),key=lambda l:np.ptp(l[:,1]));xx,yy,dd=view[0].project(world)
        if min(yy)<longest[0,1] or max(yy)>longest[-1,1]:continue
        xx_edge=np.interp(yy,longest[:,1],longest[:,0]);err=np.abs(xx-xx_edge)-np.abs(widths).mean()/2
        if (np.abs(err)*dd/view[0].K[0]).max()>calib.FINGER_THICK/3:continue
        found.append((b,world))
    return found

def full_post_window(view,world):
    cam=view[0];delta=world[0]-world[-1]
    # [src:measured] The head axis samples avoid six percent at each end of its detected post.
    u,v,d=cam.project(np.stack((world[0]+delta*(.06/.88),world[-1]-delta*(.06/.88))))
    if min(d)<=0:return None
    ends=np.rint(np.column_stack((u,v))-.5).astype(int)
    if (ends<0).any() or (ends>=[cam.W,cam.H]).any():return None
    region=np.zeros((cam.H,cam.W),np.uint8);cv2.line(region,tuple(ends[0]),tuple(ends[1]),1)
    return region.astype(bool)

def names(view,mask,scale):
    cam,rgb,hidden=view;x,y,w,h=cv2.boundingRect(mask.astype('uint8'))
    side=scale*max(w,h);cx,cy=x+w/2,y+h/2
    roi=np.s_[max(0,int(cy-side/2)):min(cam.H,int(cy+side/2)+1),max(0,int(cx-side/2)):min(cam.W,int(cx+side/2)+1)]
    # [src:hand-set] These are camera-view proposals. Final acceptance requires the newly acquired view.
    raw=seg.segmenter().many(rgb[roi].copy(),list(H.NAMES),.10,25);result={}
    for word,(scores,masks) in raw.items():
        parts=[]
        for score,m in zip(scores,masks):
            if hidden[roi][m].mean()>.5:continue
            full=np.zeros_like(hidden);full[roi]=m&~hidden[roi]
            parts.append((float(score),full))
        result[word]=parts
    return result

def connected_cap(view,rod,named,world):
    cam=view[0]
    # [src:measured] Follow only the connected piece that contains the imaged shaft.
    _,labels,_,_=cv2.connectedComponentsWithStats(named.astype('uint8'))
    counts=np.bincount(labels[rod[2]])
    if len(counts)<2:return None
    i=1+np.argmax(counts[1:])
    if counts[i]<.70*rod[2].sum():return None
    span=world[0]-world[-1];join=world[0]+span*(.06/.88)
    u,v,d=cam.project(join)
    if d<=0:return None
    widths=[rod[2][int(y)].sum() for _,y in rod[1]]
    # [src:measured] The part above the visible joint, including one shaft width at the connection, contains the crown.
    mask=(labels==i)&(np.arange(cam.H)[:,None]<=v+np.median(widths)/2)
    if not mask.any():return None
    n,parts,_,_=cv2.connectedComponentsWithStats(mask.astype('uint8'))
    px=np.clip(int(u),0,cam.W-1);py=np.clip(int(v),0,cam.H-1)
    iy,ix=np.where(mask)
    near=(ix-px)**2+(iy-py)**2;j=near.argmin()
    if near[j]>max(widths)**2:return None
    cap=parts==parts[iy[j],ix[j]]
    if np.count_nonzero(cap.any(axis=0))<2*np.median(widths):return None
    return cap

def hull_for_look(head,wrist,hm,wm,world,height):
    centre=world[:,:2].mean(0);span=world[0,2]-world[-1,2]
    # [src:measured] Take the common cross-section at the top of the visibly broad cap above the pole.
    # Extending the silhouette cones above this observed height can move their intersection toward the cameras.
    step=calib.FINGER_THICK/3;grid=np.arange(-span,span+step/2,step)
    xx,yy=np.meshgrid(centre[0]+grid,centre[1]+grid)
    pts=np.stack((xx,yy,np.full_like(xx,height)),axis=-1);ok=np.ones(xx.shape,bool)
    for shot,mask in ((head,hm),(wrist,wm)):
        cam=shot[0];u,v,d=cam.project(pts)
        inside=(d>0)&(u>=0)&(u<cam.W)&(v>=0)&(v<cam.H)
        ok&=inside&mask[v.astype(int).clip(0,cam.H-1),u.astype(int).clip(0,cam.W-1)]
    if ok.sum()<4:return None
    # [src:calib] Keep the connected material crossing the independently reconstructed support axis.
    _,labels,_,_=cv2.connectedComponentsWithStats(ok.astype('uint8'))
    ij=np.unravel_index(np.argmin((xx-centre[0])**2+(yy-centre[1])**2),xx.shape)
    tag=labels[ij]
    if not tag:return None
    sheet=pts[labels==tag];extent=np.ptp(sheet[:,:2],axis=0)
    if extent.max()>2*span-step or extent.min()<calib.FINGER_THICK:return None
    return np.median(sheet,axis=0),np.linalg.norm(extent)/2

def choose(head,view,a,b,world,hh,ww):
    high=world[0,2];low=world[-1,2];xy=world[:,:2].mean(0)
    heights=np.arange(high,high+.75*(high-low),calib.FINGER_THICK/4)
    pts=np.column_stack((np.tile(xy,(len(heights),1)),heights))
    options=[]
    for word in H.NAMES:
        for hs,hmask in hh[word]:
            hm=connected_cap(head,a,hmask,world)
            if hm is None:continue
            ch=H.cross_sections(head,a,hm,pts)
            for ws,wmask in ww[word]:
                wm=connected_cap(view,b,wmask,world)
                if wm is None:continue
                both=np.flatnonzero(ch&H.cross_sections(view,b,wm,pts))
                if not len(both):continue
                longest=max(np.split(both,np.where(np.diff(both)>1)[0]+1),key=len)
                if len(longest)<4:continue
                target=hull_for_look(head,view,hm,wm,world,heights[longest[-1]])
                if target is not None:options.append((min(hs,ws),word,hm,wm,*target))
    return options

def proposals(head,wrists,roles):
    lap=roles.get('lap');a=S.selected_post(roles.get('stand'))
    if a is None or lap is None:return None
    features=None;hn={};options=[]
    for eye,view in enumerate(wrists):
        rods=rods_from_lines(head,view,a)
        if not rods:continue
        if features is None:features=SC.features(head)
        cnt=SC.scene(head,view,features,SC.features(view),{'lap':lap}).get('lap',(0,0.))
        if cnt[0]<3 or cnt[1]<calib.FINGER_LEN/2:continue
        for b,world in rods:
            window=full_post_window(view,world)
            if window is None:continue
            # [src:measured] Four observed shaft lengths include the shaft and both attached parts in the crop.
            sc=4
            if sc not in hn:hn[sc]=names(head,a[2],sc)
            for opt in choose(head,view,a,b,world,hn[sc],names(view,window,sc)):options.append((*opt,eye))
    if not options:return None
    best=max(options,key=lambda p:p[0])
    if any(np.linalg.norm(p[4]-best[4])>calib.FINGER_THICK for p in options):return None
    score,word,hm,wm,aim,radius,eye=best
    return dict(score=score,word=word,head_cap=hm,wrist_cap=wm,aim=aim,radius=radius,eye=eye)

def confirm(head,wrist,shot,proposal):
    cam,rgb,hidden=shot
    # [src:instruction] Retain the object name as well as names of its hanging surface in the new view.
    nouns=(*NAMES,"headphone stand top","curved headband rest","headband rest on top of a headphone stand")
    words=(*nouns,"object")
    answers=seg.segmenter().many(rgb,list(words),.10,120)
    masks=V._cands(answers,words,hidden,min_area=120,max_area=220000,thr=.10)
    named=[m for score,m,name in masks if name in nouns and score>=.20]
    candidates=seg.dedup(masks,overlap=.8)
    valid=[]
    for score,m,name in candidates:
        if TP.cut(m,hidden):continue
        # [src:hand-set] An independently named fresh mask must cover most of the candidate supporting face.
        if not any((m&part).sum()>.75*m.sum() for part in named):continue
        ca,_=TP.plate_from(head[0],proposal['head_cap'],[],shot,[(score,m,name)])
        if ca is None:continue
        cb,_=TP.plate_from(wrist[0],proposal['wrist_cap'],[],shot,[(score,m,name)])
        if cb is None:continue
        thick=calib.FINGER_THICK
        # [src:calib] Require the same location and a consistent principal axis from both calibrated pairs.
        axis=min(np.linalg.norm(ca['axis']-cb['axis']),np.linalg.norm(ca['axis']+cb['axis']))
        if np.linalg.norm(ca['top']-cb['top'])>thick or axis*min(ca['length'],cb['length'])/2>thick:continue
        # [src:measured] Stay inside the reobserved cap's measured extent and close to the initial coarse height.
        if np.linalg.norm(ca['top'][:2]-proposal['aim'][:2])>proposal['radius'] or abs(ca['top'][2]-proposal['aim'][2])>2*thick:continue
        valid.append((min(ca['info']['fit'],cb['info']['fit']),ca))
    if not valid:
        # [src:instruction] A named whole holder and a separately segmented face on it must both be present.
        # Keeping unmerged masks here preserves genuine parts nested in a more confident whole.
        whole=[m for score,m,name in masks if name in NAMES and score>=.20]
        parts=[]
        for probability,m,name in masks:
            # [src:hand-set] Most of the part belongs to the whole and the whole extends visibly beyond the part.
            if not any((m&parent).sum()>.75*m.sum() and (parent&~m).sum()>.20*m.sum() for parent in whole):continue
            result=measure(head,wrist,shot,proposal,m)
            if result is not None:parts.append((probability,result))
        if not parts:return None
        best=max(parts,key=lambda v:v[0])[1]
        # [src:calib] Distinct segmentations must agree to half a finger on the centre and on both ends.
        for _,r in parts:
            turn=min(np.linalg.norm(r["axis"]-best["axis"]),np.linalg.norm(r["axis"]+best["axis"]))
            if np.linalg.norm(r["top"]-best["top"])>calib.FINGER_THICK/2 or turn*r["length"]/2>calib.FINGER_THICK/2:return None
        return best
    best=max(valid,key=lambda p:p[0])[1]
    if any(np.linalg.norm(other['top']-best['top'])>calib.FINGER_THICK for _,other in valid):return None
    return best


def face_outline(shot,mask,z):
    cam=shot[0]
    loops,_=cv2.findContours(mask.astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    loop=max(loops,key=cv2.contourArea).reshape(-1,2)+.5
    pts=cam.to_plane(*loop.T,z)[:,:2]
    centre,(u,v),angle=cv2.minAreaRect(pts.astype('float32'))
    if min(u,v)<=0:return None
    ratio=cv2.contourArea(pts.astype('float32'))/(u*v)
    return np.array(centre),u,v,np.radians(angle),ratio
def pixels(view,pts):
    c,rgb,hide=view
    u,v,d=c.project(pts);ix=u.astype(int).clip(0,c.W-1);iy=v.astype(int).clip(0,c.H-1)
    return rgb[iy,ix].astype(float),(d>0)&(u>=0)&(v>=0)&(u<c.W)&(v<c.H)&~hide[iy,ix],ix,iy
def measure(head,wrist,shot,pr,mask):
    f=calib.FINGER_THICK;aim=pr['aim'];r=pr['radius']
    if TP.cut(mask,shot[2]):return
    u,v,d=shot[0].project(aim);x,y=int(u),int(v)
    if d<=0 or not(0<=x<shot[0].W and 0<=y<shot[0].H) or not mask[y,x]:return
    a=face_outline(shot,mask,aim[2]);b=face_outline(shot,mask,aim[2]+f)
    if a is None or b is None:return
    # The crown bounds a single broad face. An outline tapering to the narrow stalk and expanding to the foot fails this test.
    # [src:hand-set] A single supporting face occupies most of its oriented rectangle.
    if a[4]<.77:return
    delta=b[0]-a[0]
    # [src:calib] One finger of height must produce a measurable shift in horizontal centre.
    if np.linalg.norm(delta)<f/4:return
    dz=f*((aim[:2]-a[0])@delta)/(delta@delta)
    # [src:measured] Look for the face at the observed crown height, within its projected extent and a quarter-finger of image sampling.
    if not -f/4<=dz<=r:return
    z=aim[2]+dz
    c,L,S,ang,fill=face_outline(shot,mask,z);centre=np.r_[c,z]
    # [src:calib] The centre independently measured in the two earlier images must remain within half a finger.
    if np.linalg.norm(c-aim[:2])>f/2:return
    # The crown centre must remain visible in the broad section in the two older eye images.
    for view,m in ((head,pr['head_cap']),(wrist,pr['wrist_cap'])):
        _,ok,i,j=pixels(view,centre[None])
        if not ok[0] or not m[j[0],i[0]]:return
    axis=np.array([np.cos(ang),np.sin(ang)])
    if abs(axis[0])<abs(axis[1]):axis=np.array([-axis[1],axis[0]]);L,S=S,L
    side=np.array([-axis[1],axis[0]])
    # [src:hand-set] Fifteen samples per side cover the central three fifths clear of the curved edges.
    gx,gy=np.meshgrid(np.linspace(-.30,.30,15)*L,np.linspace(-.30,.30,15)*S)
    pts=np.c_[c+gx.ravel()[:,None]*axis+gy.ravel()[:,None]*side,np.full(gx.size,z)]
    colours=[];sel=np.ones(len(pts),bool)
    for eye,m in ((head,pr['head_cap']),(wrist,pr['wrist_cap']),(shot,mask)):
        rgb,visible,i,j=pixels(eye,pts);sel&=visible&m[j,i];colours.append(rgb)
    # [src:hand-set] At least half the interior samples must be visible in all three images.
    if sel.mean()<.5:return
    A,B,D=[v[sel] for v in colours]
    near=np.linalg.norm(D-np.median(D,axis=0),axis=1)
    scores=[np.median(np.linalg.norm(A-D,axis=1)),np.median(np.linalg.norm(B-D,axis=1)),np.median(np.linalg.norm(A-B,axis=1)),np.quantile(near,.85)]
    # [src:measured] Newly observed material should differ from either original image by no more than
    # the observed difference between those two images plus the spread of the material in the close view.
    if max(scores[:2])>scores[2]+scores[3]:return
    yaw=V.wrap_half(float(np.arctan2(axis[1],axis[0])))
    axis=np.array([np.cos(yaw),np.sin(yaw)])
    return dict(top=centre,axis=axis,length=L,depth=S,centre=c,back=None,pole=None,base=None,yaw=yaw,
                info=dict(by="separate crown in three views",top=np.round(centre,4).tolist(),width=round(L,4),depth=round(S,4),
                          fill=round(fill,3),seen=round(float(sel.mean()),3)))
