"""使用当前视觉轮廓定位近似圆的外缘和内部有闭边的开口，不依赖目标颜色。"""
import cv2,numpy as np

def features(rgb,mask):
    m=mask.astype(np.uint8);cs=cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)[0]
    if not cs:return None
    outer=max(cs,key=cv2.contourArea)
    if len(outer)<20:return None
    xy,axes,theta=cv2.fitEllipse(outer);r=.25*sum(axes)
    if r<10 or min(axes)/max(axes)<.56:return None
    ell=cv2.ellipse2Poly(tuple(np.rint(xy).astype(int)),tuple(np.maximum(1,np.rint(np.array(axes)/2)).astype(int)),int(theta),0,360,5)
    if abs(cv2.contourArea(outer)-cv2.contourArea(ell))>.18*cv2.contourArea(ell):return None
    x,y,w,h=cv2.boundingRect(outer);gray=cv2.cvtColor(rgb[y:y+h,x:x+w],cv2.COLOR_BGR2GRAY)
    Y,X=np.ogrid[y:y+h,x:x+w];radius=np.hypot(X-xy[0],Y-xy[1])
    ann=(radius>=.48*r)&(radius<=.75*r)&(m[y:y+h,x:x+w]>0)
    middle=(radius<.45*r)
    if min(ann.sum(),middle.sum())<20:return None
    inner=np.quantile(gray[middle],.04);wall=np.median(gray[ann])
    if wall-inner<max(12.,.8*(np.quantile(gray[ann],.75)-np.quantile(gray[ann],.25))):return None
    circles=[]
    for mix in (.22,.38,.54):
        dark=((gray<inner+(wall-inner)*mix)&middle).astype(np.uint8)
        lines=cv2.findContours(dark,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)[0]
        opts=[]
        for contour in lines:
            if len(contour)<10:continue
            center,diam,alpha=cv2.fitEllipse(contour);center=np.array(center)+[x,y]
            r1,r2=np.array(diam)/2;area=cv2.contourArea(contour)
            if min(r1,r2)<2.5 or min(r1,r2)/max(r1,r2)<.48 or np.linalg.norm(center-xy)>.30*r:continue
            if not .08<np.sqrt(r1*r2)/r<.42 or abs(area/(np.pi*r1*r2)-1)>.23:continue
            # 轮廓不能来自中心搜索圆的截断边。
            if (radius[contour[:,0,1],contour[:,0,0]]>.445*r).sum()>len(contour)*.08:continue
            opts.append((area,center,np.array(diam),alpha))
        if not opts:return None
        circles.append(max(opts,key=lambda q:q[0]))
    core=circles[1]
    if max(np.linalg.norm(z[1]-core[1]) for z in circles)>.3*min(core[2]):return None
    return np.asarray(xy),np.asarray(axes),core[1],core[2],core[3],theta

"""双视角下把外轮廓和内部圆孔转换成随传送带平移的公制几何。"""
import numpy as np



def ellipse_world(cam,center,diam,angle,z,offset):
    theta=np.arange(0,2*np.pi,2*np.pi/36)
    basis=np.array([[np.cos(np.radians(angle)),-np.sin(np.radians(angle))],[np.sin(np.radians(angle)),np.cos(np.radians(angle))]])
    uv=center+np.c_[np.cos(theta),np.sin(theta)]@(np.diag(diam/2)@basis.T)
    p=cam.to_plane(uv[:,0],uv[:,1],z)-offset
    return p[:,:2]

def crossing(a,b,p0,p1,off0,off1):
    d0=a.rays(*p0);d1=b.rays(*p1);c0=a.pos-off0;c1=b.pos-off1
    delta=c1-c0;dot=d0@d1;den=1.-dot*dot
    if den<=.002:return None
    s=(d0@delta-dot*d1@delta)/den;t=(dot*d0@delta-d1@delta)/den
    p,q=c0+s*d0,c1+t*d1
    if min(s,t)<=0 or np.linalg.norm(p-q)>.004:return None
    return (p+q)/2

def locate(views,tref,v,table):
    seen=[]
    for cam,im,mask,t in views:
        feat=features(im,mask)
        if feat is not None:seen.append((cam,feat,np.r_[v*(t-tref),0.]))
    pairs=[]
    for i,(a,f,off) in enumerate(seen):
        for b,g,drift in seen[i+1:]:
            edge=crossing(a,b,f[0],g[0],off,drift)
            core=crossing(a,b,f[2],g[2],off,drift)
            if edge is None or core is None:continue
            if not table+.005<edge[2]<table+.12:continue
            if abs(edge[2]-core[2])>.045:continue
            sides=[];holes=[]
            for cam,h,o in ((a,f,off),(b,g,drift)):
                wall=ellipse_world(cam,h[0],h[1],h[5],edge[2],o)
                aperture=ellipse_world(cam,h[2],h[3],h[4],edge[2],o)
                sides.append(wall);holes.append(aperture)
            outer=np.array([np.percentile(np.linalg.norm(p-p.mean(0),axis=1),80) for p in sides])
            radii=np.array([np.percentile(np.linalg.norm(p-p.mean(0),axis=1),20) for p in holes])
            if np.ptp(outer)>.008 or np.ptp(radii)>.005:continue
            ctr=np.mean([p.mean(0) for p in holes],axis=0)
            if np.linalg.norm(np.mean([p.mean(0) for p in sides],0)-ctr)>.30*outer.mean():continue
            pairs.append([*ctr,edge[2],outer.mean(),radii.min()])
    if not pairs:return None
    return np.median(pairs,axis=0)

def measure(looks,tref,v,table):
    views=[(view.cam,view.rgb[:,:,::-1],view.mask,t) for row in (looks or []) if row is not None for view,t in [row] if not view.truncated and getattr(view,'rgb',None) is not None]
    return locate(views,tref,v,table)

