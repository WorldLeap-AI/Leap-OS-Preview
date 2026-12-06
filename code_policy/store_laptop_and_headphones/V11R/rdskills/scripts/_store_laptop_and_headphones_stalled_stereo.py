"""Track independent texture patches in the fixed head and bracing wrist images."""
import cv2
import numpy as np
from .. import calib

# [src:hand-set] Patch grids, contrast, pixel fit tolerances and inlier counts are visual feature settings.
# [src:calib] Depth and tilt hypotheses are tested against independent calibrated projections.
def track(cam,first,now,hidden0,hidden1,geom):
    origin=geom["hinge"];ex=np.r_[geom["ex"],0.]
    up=geom["top"]-origin;length=np.linalg.norm(up);up=up/length
    normal=np.cross(ex,up);normal/=np.linalg.norm(normal)
    basis=np.stack((ex,up,normal),axis=1)
    half=float(geom["half_w"])
    corners=origin+np.array([[-half,0,0],[half,0,0],[half,length,0],[-half,length,0]])@basis.T
    u,v,z=cam.project(corners)
    if min(z)<=0:return
    mask=np.zeros((cam.H,cam.W),np.uint8);cv2.fillConvexPoly(mask,np.rint(np.c_[u,v]).astype(np.int32),255)
    mask=cv2.erode(mask,np.ones((5,5),np.uint8));mask[hidden0]=0
    a=cv2.cvtColor(first,cv2.COLOR_RGB2GRAY);b=cv2.cvtColor(now,cv2.COLOR_RGB2GRAY)
    xy=cv2.goodFeaturesToTrack(a,140,.008,2.5,mask=mask,blockSize=3)
    if xy is None or len(xy)<8:return
    params=dict(winSize=(13,13),maxLevel=3,criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,30,.01))
    p1,ok1,_=cv2.calcOpticalFlowPyrLK(a,b,xy,None,**params)
    if p1 is None:return
    p0,ok2,_=cv2.calcOpticalFlowPyrLK(b,a,p1,None,**params)
    if p0 is None:return
    xy=xy[:,0];p1=p1[:,0];p0=p0[:,0]
    col,row=np.rint(p1).astype(int).T
    valid=ok1.ravel().astype(bool)&ok2.ravel().astype(bool)&(np.linalg.norm(p0-xy,axis=1)<.8)
    valid&=(col>=0)&(row>=0)&(col<cam.W)&(row<cam.H)
    valid[valid]&=~hidden1[row[valid],col[valid]]
    xy=xy[valid];p1=p1[valid]
    if len(xy)<8:return
    h,keep=cv2.findHomography(xy,p1,cv2.RANSAC,1.0)
    if h is None:return
    keep=keep.ravel().astype(bool);xy=xy[keep];p1=p1[keep]
    if len(xy)<8:return
    rays=cam.rays(xy[:,0],xy[:,1]);dist=((origin-cam.pos)@normal)/(rays@normal)
    xyz=(cam.pos+rays*dist[:,None]-origin)@basis;xyz[:,2]=0.
    if np.ptp(xyz[:,0])<half*.9 or np.ptp(xyz[:,1])<length*.45:return
    fx,fy,cx,cy=cam.K;K=np.array([[fx,0,cx],[0,fy,cy],[0,0,1.]])
    flip=np.diag([1.,-1.,-1.]);rot0=flip@cam.Ei[:3,:3]@basis
    rvec=cv2.Rodrigues(rot0)[0];tvec=flip@(cam.Ei[:3,:3]@origin+cam.Ei[:3,3])
    ok,rvec,tvec=cv2.solvePnP(xyz,p1.astype(float),K,None,rvec,tvec,True,flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:return
    rot=cam.E[:3,:3]@flip@cv2.Rodrigues(rvec)[0];hinge=cam.pos+cam.E[:3,:3]@flip@tvec.ravel()
    top=hinge+rot[:,1]*length
    proj=cv2.projectPoints(xyz,rvec,tvec,K,None)[0][:,0]
    return hinge,top,rot,len(xy),float(np.median(np.linalg.norm(proj-p1,axis=1)))

def pixels(shot,world):
    cam,img,hidden=shot
    u,v,z=cam.project(world)
    ok=(u>2)&(v>2)&(u<cam.W-3)&(v<cam.H-3)&(z>0)
    ij=np.stack([u,v],axis=1)
    inside=np.nonzero(ok)[0]
    if len(inside):
        x=np.rint(u[inside]).astype(int);y=np.rint(v[inside]).astype(int)
        ok[inside]&=~hidden[y,x]
    color=cv2.remap(img,u.astype(np.float32)[None],v.astype(np.float32)[None],cv2.INTER_LINEAR)[0]
    return ok,color.astype(float),ij


def correlation(a,b):
    a=a-np.mean(a,axis=0);b=b-np.mean(b,axis=0)
    va=np.linalg.norm(a,axis=0);vb=np.linalg.norm(b,axis=0)
    good=(va>3*np.sqrt(len(a)))&(vb>3*np.sqrt(len(b)))
    if not np.any(good):return -1.
    return float(np.mean((a[:,good]*b[:,good]).sum(axis=0)/(va[good]*vb[good])))


def search(head,wrists,geom,pose):
    origin,top,R=pose[:3];ex,d,normal=R.T;length=np.linalg.norm(top-origin);width=2*geom["half_w"]
    centre=(top+origin)/2
    ray=centre-head[0].pos;ray=ray/np.linalg.norm(ray)
    xs,ys=np.meshgrid(np.linspace(-.43,.43,29)*width,np.linspace(-.41,.41,23)*length)
    x,y=xs.ravel(),ys.ravel()
    corners=np.array([[-width/2,-length/2],[width/2,-length/2],[width/2,length/2],[-width/2,length/2]])
    base_corners=centre+corners[:,0,None]*ex+corners[:,1,None]*d
    _,_,ref_uv=pixels(head,base_corners)
    angular=np.arctan2(calib.FINGER_THICK,length)
    estimates=[]
    for delta in np.linspace(-3,3,25)*calib.FINGER_THICK:
        c=centre+delta*ray
        for tilt in np.linspace(-2,2,9)*angular:
            direction=np.cos(tilt)*d+np.sin(tilt)*normal
            n=np.cross(ex,direction)
            corner=c+corners[:,0,None]*ex+corners[:,1,None]*direction
            _,_,uv=pixels(head,corner)
            discrepancy=np.linalg.norm(uv-ref_uv,axis=1)
            if max(discrepancy)>2.5:continue
            world=c+x[:,None]*ex+y[:,None]*direction
            left,colors,_=pixels(head,world)
            for shot in wrists:
                cam=shot[0]
                to_wrist=(cam.pos-c)/np.linalg.norm(cam.pos-c)
                to_head=(head[0].pos-c)/np.linalg.norm(head[0].pos-c)
                if (to_wrist@n)*(to_head@n)<=0 or abs(to_wrist@n)<.14:continue
                visible,col,_=pixels(shot,world)
                both=visible&left
                if both.sum()<55 or np.ptp(x[both])<.24*width or np.ptp(y[both])<.25*length:continue
                score=correlation(colors[both],col[both])
                estimates.append((score,cam.name,int(both.sum()),c-direction*length/2,c+direction*length/2,
                                  delta,float(np.degrees(tilt)),max(discrepancy)))
    estimates.sort(key=lambda z:z[0],reverse=True)
    return estimates

def get_view(view,points):
    cam,rgb,hide=view
    shape=points.shape[:-1]
    u,v,z=cam.project(points.reshape(-1,3))
    uv=np.stack([u-.5,v-.5],1).reshape(*shape,2).astype('f')
    if np.prod(shape)>15000:raise ValueError(shape)
    grid=uv.reshape(shape[0],-1,2)
    image=cv2.remap(rgb,grid,None,cv2.INTER_LINEAR).reshape(*shape,3).astype('f')
    mask=cv2.remap(hide.astype('uint8'),grid,None,cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT,borderValue=1).reshape(shape)
    return image,(mask==0)&(z.reshape(shape)>.03)


def plane(points):
    centre=points.mean(0)
    _,s,v=np.linalg.svd(points-centre,full_matrices=False)
    return centre,v[-1],s


def measure(head,wrist,g,pose,fit):
    h,t=fit[3:5];length=np.linalg.norm(t-h)
    d=(t-h)/length;ex=pose[2][:,0]
    hw=g['half_w']
    x,y=np.meshgrid(np.linspace(-.84,.84,13)*hw,np.linspace(.12,.88,9)*length)
    centre=h+x.ravel()[:,None]*ex+y.ravel()[:,None]*d
    u,v=np.meshgrid(np.arange(-3,4)*.0018,np.arange(-3,4)*.0018)
    patch=centre[:,None]+u.ravel()[None,:,None]*ex+v.ravel()[None,:,None]*d
    A,see=get_view(head,patch)
    dir0=patch-head[0].pos;dir0/=np.linalg.norm(dir0,axis=-1,keepdims=True)
    ray=centre-head[0].pos;ray/=np.linalg.norm(ray,axis=1,keepdims=True)
    levels=np.arange(-24,25)*.0015
    scores=[]
    for z in levels:
        B,seen=get_view(wrist,patch+dir0*z)
        valid=see&seen
        ar=A-A.mean(1,keepdims=True);br=B-B.mean(1,keepdims=True)
        na=np.linalg.norm(ar,axis=1);nb=np.linalg.norm(br,axis=1)
        corr=(ar*br).sum(1)/np.maximum(na*nb,1.)
        ok=valid.all(1)&(np.median(na,axis=1)>28)&(np.median(nb,axis=1)>28)
        scores.append(np.where(ok,np.median(corr,axis=1),-2.))
    scores=np.asarray(scores);i=scores.argmax(0);j=np.arange(len(centre))
    best=scores[i,j]
    far=np.abs(levels[:,None]-levels[i])>calib.FINGER_THICK
    distant=np.where(far,scores,-2).max(0)
    # Texture must select an interior depth and visibly disagree with a finger-thickness displacement.
    keep=(i>0)&(i<len(levels)-1)&(best>.82)&(best-distant>.12)
    xyz=centre+levels[i,None]*ray
    lab=np.column_stack([x.ravel()/hw,y.ravel()/length])
    diag=[len(j),int(keep.sum())]
    if keep.sum()<8:return None,diag
    X=xyz[keep];coords=lab[keep]
    # RANSAC fits independent reprojections and requires support spanning both dimensions of the face.
    rng=np.random.default_rng(0);candidates=[]
    for z in range(90):
        p0,p1,p2=X[rng.choice(len(X),3,replace=False)]
        n=np.cross(p1-p0,p2-p0);norm=np.linalg.norm(n)
        if norm<.0002:continue
        inlier=np.abs((X-p0)@n/norm)<.003
        if inlier.sum()<8:continue
        spread=np.ptp(coords[inlier],axis=0)
        if min(spread[0]/2,spread[1])<.22:continue
        candidates.append((int(inlier.sum()),inlier))
    if not candidates:return None,diag
    num,chosen=max(candidates,key=lambda v:v[0]);diag.append(num)
    if num/len(X)<.65:return None,diag
    X=X[chosen];coords=coords[chosen]
    p,n,_=plane(X)
    def meet(origin,normal,targets):
        a=targets-head[0].pos
        return head[0].pos+a*(((origin-head[0].pos)@normal)/(a@normal))[:,None]
    targets=np.stack((pose[0],pose[1],pose[1]+hw*ex,pose[1]-hw*ex))
    ep=meet(p,n,targets)
    # Fit separate checkerboard cells. The planes must predict the ends outside the shared print.
    ii=np.where(keep)[0][chosen];split=(ii//13+ii%13)%2
    if min(sum(split==0),sum(split==1))<4:return None,diag
    alternatives=[]
    for tag in (0,1):
        a,b,s=plane(X[split==tag])
        if s[1]<.008:return None,diag
        alternatives.append(meet(a,b,targets))
    spread=np.linalg.norm(alternatives[0]-alternatives[1],axis=1).max()
    diag.extend([round(1000*spread,1),round(np.median(best[keep][chosen]),3)])
    if spread>calib.FINGER_THICK:return None,diag
    return ep,diag
