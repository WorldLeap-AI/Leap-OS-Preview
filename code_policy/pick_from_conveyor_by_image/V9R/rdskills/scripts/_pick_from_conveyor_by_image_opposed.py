"""两指不等高地捏住同一段环壁。内指只进入上段开口，低侧外指须托到外壁下半部。"""
import numpy as np
from rdskills import calib

def pad_points(direction,side,opening,half_width,thick):
    a,j,b=direction.T
    depth,width=half_width
    return (-depth[:,None]*a + (side*opening+side*thick[:,None])*j + width[:,None]*b)

def sample(shaft=False):
    depth=np.linspace(0,calib.FINGER_LEN if shaft else calib.PAD_H,33 if shaft else 12)
    for_side=np.linspace(-1,1,5)
    d,w,h=np.meshgrid(depth,for_side,[0.,.5,1.] if shaft else [0.],indexing='ij')
    return (d.flatten(),w.flatten()*(.0055+.0055*np.minimum(d.flatten()/.010,1.))),h.flatten()*calib.FINGER_THICK

def distance(points,ring,table):
    mid=ring[2];H=mid-table
    outer,hole=ring[3:];tube=(outer-hole)/2;major=(outer+hole)/2
    radial=np.linalg.norm(points[:,:2],axis=1)
    u=(radial-major)/tube;v=(points[:,2]-mid)/H
    return (np.hypot(u,v)-1)*min(tube,H)

def contact(p,sgn,R,opening,ring,table,margin):
    depth,thick=sample(False);pts=p+pad_points(R,sgn,opening,depth,thick)
    # 生产闭合时两个指面同步收进，单独计算第一次碰到材料的行程。
    first=None
    for squeeze in np.arange(0,.0205,.001):
        now=pts-sgn*squeeze*R[:,1]
        ds=distance(now,ring,table)
        if ds.min()>0:continue
        patch=now[ds<margin]
        if len(patch)<4:return None
        rad=np.linalg.norm(patch[:,:2],axis=1);outer,hole=ring[3:];major=(outer+hole)/2;tube=(outer-hole)/2
        z=ring[2];H=z-table
        N=np.c_[patch[:,:2]/rad[:,None]*((rad-major)/tube**2)[:,None],(patch[:,2]-z)/H**2]
        norm=(N/np.linalg.norm(N,axis=1)[:,None]).mean(0)
        align=norm@(sgn*R[:,1])
        return squeeze,float(align),float(norm[2]),len(patch),np.mean(patch,axis=0)
    return first

def poses(ring,table):
    ring=ring.copy();ring[:2]=0
    H=ring[2]-table;outer,hole=ring[3:];mid=ring[2]
    geom=sample(True);opts=[]
    for beta in np.deg2rad([8,14,20,26,32,38]):
      j=np.array([np.cos(beta),0.,-np.sin(beta)])
      down=np.array([-np.sin(beta),0.,-np.cos(beta)])
      for tang in np.deg2rad([0,15,30,45]):
        a=down*np.cos(tang)+np.array([0.,np.sin(tang),0.])
        R=np.stack([a,j,np.cross(a,j)],1)
        for z in mid+H*np.array([-.2,0,.20,.40,.60,.80]):
          for frac in (0.,.25,-.25):
            inn=np.array([frac*hole,0.,z])
            for stop in (.002,.005,.008):
              # 从孔内指中轴到外指内面的径向距离约为实测外半径。
              gap=(outer+stop-inn[0])/j[0]-calib.FINGER_THICK/2
              half=gap/2
              if gap>calib.OPEN_GAP:continue
              p=inn+j*(half+.5*calib.FINGER_THICK)
              opened=[p+pad_points(R,sgn,half,*geom) for sgn in (-1,1)]
              if min(o[:,2].min() for o in opened)<table+.0015:continue
              # 开着的两指完整指体在入场中不得刮过上半环。所有姿态的接近轴都朝下。
              gaps=[distance(o,ring,table).min() for o in opened]
              if min(gaps)<.001:continue
              inn_c=contact(p,-1,R,half,ring,table,.0015);out_c=contact(p,1,R,half,ring,table,.0015)
              if inn_c is None or out_c is None:continue
              if min(inn_c[1],out_c[1])<.6 or out_c[2]>-.12 or inn_c[2]<.05:continue
              stagger=abs(inn_c[0]-out_c[0])
              if stagger>calib.FINGER_THICK/2:continue
              score=min(gaps)-stagger+.01*min(inn_c[1],out_c[1])-.01*out_c[2]
              opts.append((score,R,p-calib.TIP*a,half,inn_c,out_c,gaps))
    return sorted(opts,key=lambda o:-o[0])
