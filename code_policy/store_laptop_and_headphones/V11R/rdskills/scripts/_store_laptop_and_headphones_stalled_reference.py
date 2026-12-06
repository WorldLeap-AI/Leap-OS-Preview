"""从两个已识别整机轮廓的前方直边测量键盘底座前沿，不要求识别整块屏幕。"""
from itertools import combinations
import cv2
import numpy as np
from .. import calib
from ..cameras import triangulate

def image_edges(view,lid):
    cam=view.cam;mask=view.mask
    f=np.r_[lid["front"],lid["deck_z"]];ex=np.r_[lid["ex"],0.];ey=np.r_[lid["ey"],0.]
    targets=np.array([f-lid["half_w"]*ex,f+lid["half_w"]*ex,f+lid["depth"]*ey])
    u,v,z=cam.project(targets)
    if min(z)<=0:return []
    model=np.c_[u,v];axis=model[1]-model[0];span=np.linalg.norm(axis)
    if span<=0:return []
    axis/=span;centre=model[:2].mean(0);height=lid["deck_z"]
    # [src:calib] skip borders and occluders within half a projected finger of an endpoint, at least two image pixels.
    pad=max(2,int(np.ceil(calib.FINGER_THICK*cam.K[0]/max(z)/2)))
    hidden=view.unknown
    if hidden is not None: hidden=cv2.dilate(hidden.astype(np.uint8),np.ones((2*pad+1,2*pad+1),np.uint8)).astype(bool)
    contours=cv2.findContours(mask.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]
    if not contours:return []
    c=max(contours,key=cv2.contourArea)
    boundary=cv2.morphologyEx(mask.astype(np.uint8),cv2.MORPH_GRADIENT,np.ones((2*pad+1,2*pad+1),np.uint8))
    out=[];seen=set()
    for contour in (c,cv2.convexHull(c)):
        perimeter=cv2.arcLength(contour,True)
        # [src:hand-set] simplify the measured outline at a few pixel scales relative to its perimeter.
        for frac in (.007,.015,.03):
            poly=cv2.approxPolyDP(contour,frac*perimeter,True)[:,0,:]
            for a,b in zip(poly,np.roll(poly,-1,axis=0)):
                if (b-a)@axis<0:a,b=b,a
                key=tuple(np.r_[a,b])
                if key in seen:continue
                seen.add(key)
                px=np.array([a,b],dtype=float)+.5;mid=px.mean(0);delta=px[1]-px[0]
                size=np.linalg.norm(delta)
                # [src:hand-set] retain long aligned segments near the front region of the measured deck.
                if not .55*span<=size<=1.5*span or delta@axis < .9*size:continue
                if np.linalg.norm(mid-centre)>.6*span:continue
                ab=cam.to_plane(px[:,0],px[:,1],height)
                if not np.all(np.isfinite(ab)):continue
                along=(ab.mean(0)-f)@ey
                if abs(along)>.5*lid["depth"]:continue
                # [src:hand-set] an observed edge must have continuous image support and visible endpoints.
                q=np.rint(a[None]+np.linspace(0,1,25)[:,None]*(b-a)).astype(int)
                x,y=q.T
                if min(x)<=pad or min(y)<=pad or max(x)>=cam.W-pad or max(y)>=cam.H-pad:continue
                if hidden is not None and (hidden[y,x].mean()>.15 or hidden[y[[0,-1]],x[[0,-1]]].any()):continue
                if boundary[y,x].mean()<.8:continue
                out.append((px,float(np.linalg.norm(mid-centre)/span)))
    # [src:hand-set] limit correspondence search to the five closest plausible lines in each view.
    return sorted(out,key=lambda x:x[1])[:5]

def measure(views,lid,required_view=None):
    candidates=[]
    available=[(v,image_edges(v,lid)) for v in views]
    for (v1,a),(v2,b) in combinations(available,2):
        if required_view is not None and required_view not in (v1.name, v2.name):
            continue
        cams=v1.cam,v2.cam
        for first,c1 in a:
            for second,c2 in b:
                quads=(first,second);xyz=[]
                try:
                    for i in (0,1):xyz.append(triangulate(cams,[q[i] for q in quads])[0])
                except np.linalg.LinAlgError:continue
                xyz=np.asarray(xyz)
                if not np.isfinite(xyz).all():continue
                f=xyz.mean(0);axis=xyz[1]-xyz[0];width=np.linalg.norm(axis[:2])
                if width==0:continue
                # [src:hand-set] both reconstructed ends must be consistent with the observed width and front direction.
                if width<1.45*lid["half_w"] or width>2.55*lid["half_w"]:continue
                if axis[:2]@lid["ex"]<.9*width or abs(axis[2])>calib.FINGER_THICK:continue
                # [src:hand-set] compare with the approximate height and position in units of the measured deck depth.
                if abs(f[2]-lid["deck_z"])>.35*lid["depth"] or np.linalg.norm(f[:2]-lid["front"])>.55*lid["depth"]:continue
                errors=[];uncertainty=[]
                for cam,q in zip(cams,quads):
                    u,v,z=cam.project(xyz)
                    if np.any(z<=0):break
                    errors.extend(np.linalg.norm(np.c_[u,v]-q,axis=1)*z/cam.K[0])
                    rays=cam.rays(q[:,0],q[:,1])
                    other=cams[1] if cam is cams[0] else cams[0]
                    baseline=np.linalg.norm(np.cross(other.pos-cam.pos,rays),axis=1)
                    uncertainty.extend(z*z/(np.maximum(baseline,1e-9)*cam.K[0]))
                # [src:calib] two-view triangulation must resolve half a finger and agree within that distance.
                if len(errors)!=4 or max(errors)>calib.FINGER_THICK/2 or max(uncertainty)>calib.FINGER_THICK/2:continue
                # [src:measured] rank by reprojection error and stereo distance uncertainty.
                score=max(errors)+.5*max(uncertainty)
                candidates.append((score,c1+c2,f,axis[:2]/width,width,v1.name,v2.name))
    if not candidates:return None
    candidates.sort(key=lambda x:(x[0],x[1]))
    _, _, front, axis, width, first, second = candidates[0]
    return dict(front=front, ex=axis, width=width, views=(first, second))


def ends(edge):
    half_axis = np.r_[edge["ex"], 0.] * (edge["width"] / 2.)
    return np.array([edge["front"] - half_axis, edge["front"] + half_axis])


def push_profile(views, lid, required_view=None):
    """Measure the open screen's free edge, and intersect its plane with the observed deck."""
    top_prior = lid.get("top")
    if top_prior is None:
        return None
    deck = measure(views, lid, required_view)
    if deck is None:
        return None
    screen = measure(views, dict(lid, front=top_prior[:2], deck_z=top_prior[2]), required_view)
    if screen is None:
        return None
    front = deck["front"]
    top = screen["front"]
    ex = deck["ex"]
    ey = np.array([-ex[1], ex[0]])
    # [src:calib] In the deck's transverse direction both screen ends must match the corresponding deck ends.
    if max(abs((ends(screen) - ends(deck))[:, :2] @ ex)) > calib.FINGER_THICK:
        return None
    # [src:calib] Parallel edges should have less than a finger's longitudinal skew end-to-end.
    if abs(screen["ex"] @ ey) * screen["width"] > calib.FINGER_THICK:
        return None
    rise = float(top[2] - front[2])
    angle = float(lid["angle"])
    if rise <= 0 or not 0 < angle < np.pi or abs(np.sin(angle)) < 1e-6:
        return None
    depth = (top[:2] - front[:2]) @ ey + rise * np.cos(angle) / np.sin(angle)
    # [src:calib] Independent hinge estimate: project the original hinge centre onto the measured deck.
    prior_depth = (lid["hinge"][:2] - front[:2]) @ ey
    if depth <= 0 or abs(depth-prior_depth) > calib.FINGER_THICK:
        return None
    hinge = np.r_[front[:2] + depth*ey, front[2]]
    length = rise / np.sin(angle)
    measured_top = hinge + length * np.r_[-np.cos(angle)*ey, np.sin(angle)]
    geometry = dict(lid, front=front[:2], deck_z=float(front[2]), ex=ex, ey=ey, hinge=hinge,
                    top=measured_top, L=float(length), depth=float(depth), half_w=float(screen["width"]/2),
                    yaw=float(np.arctan2(ex[1], ex[0])), _fixed=True)
    return deck, screen, geometry
