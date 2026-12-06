"""固定头眼周围的静态纹理须保持同一像素位置；不根据桌面的颜色或物体类别作决定。"""
import cv2
import numpy as np
from .. import calib

def witnesses(cam, opening, current, body, original_robot, robot, lid):
    # [src:measured] Search the local tabletop neighborhood in the calibrated head image, excluding the
    # selected notebook, old robot and present robot. Its observed width supplies the search radius.
    center=(np.asarray(lid['front'])[:2]+np.asarray(lid['hinge'])[:2])/2
    radius=4*lid['half_w']
    u,v,_=cam.project(np.array([np.r_[center+[sx*radius,sy*radius],calib.TABLE_Z] for sx in (-1,1) for sy in (-1,1)]))
    sel=np.zeros((cam.H,cam.W),np.uint8)
    cv2.fillConvexPoly(sel,cv2.convexHull(np.int32(np.c_[u,v])),1)
    sel[body|original_robot|robot]=0
    # [src:hand-set] Leave a full patch on the same visible surface. Space the witnesses over the image.
    sel=cv2.erode(sel,np.ones((11,11),np.uint8))
    old=cv2.cvtColor(opening,cv2.COLOR_RGB2GRAY)
    points=cv2.goodFeaturesToTrack(old,100,.02,9,mask=sel)
    if points is None:return 0,[]
    now=cv2.cvtColor(current,cv2.COLOR_RGB2GRAY)
    good=[]
    for pt in points[:,0]:
        x,y=np.rint(pt).astype(int)
        a=old[y-4:y+5,x-4:x+5].astype(float);b=now[y-4:y+5,x-4:x+5].astype(float)
        if a.shape!=(9,9) or b.shape!=(9,9):continue
        a-=a.mean();b-=b.mean();den=np.linalg.norm(a)*np.linalg.norm(b)
        if den<=0:continue
        # [src:hand-set] Require a strong local texture match and similar observed material after allowing
        # for a small lighting change. The surrounding scene can contain other items moved by the hand.
        if (a*b).sum()/den<.85:continue
        aa=np.median(opening[y-4:y+5,x-4:x+5],axis=(0,1))
        bb=np.median(current[y-4:y+5,x-4:x+5],axis=(0,1))
        if np.abs(aa-bb).max()>16:continue
        good.append((float(x),float(y)))
    return len(points),good

def same_scene(cam,opening,current,body,old_robot,robot,lid):
    count,points=witnesses(cam,opening,current,body,old_robot,robot,lid)
    # [src:hand-set] A majority of visible features must stay fixed and their convex hull must contain
    # the notebook. Three matches can form the enclosing triangle.
    if len(points)<3 or 2*len(points)<=count:return False
    center=(np.asarray(lid['front'])[:2]+np.asarray(lid['hinge'])[:2])/2
    u,v,_=cam.project(np.r_[center,lid['deck_z']])
    return cv2.pointPolygonTest(cv2.convexHull(np.float32(points)),(float(u),float(v)),False)>=0

