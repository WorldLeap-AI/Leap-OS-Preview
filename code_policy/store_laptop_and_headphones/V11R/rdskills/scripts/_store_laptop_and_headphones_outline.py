"""Check a measured open laptop against the visible screen and keyboard assembly in independent cameras."""
import cv2
import numpy as np
from .. import calib
from . import _store_laptop_and_headphones_contradicted_deck as deck

def projection(cam, shape):
    side = np.r_[shape['ex'],0.] * shape['half_w']
    hinge, top = shape['hinge'], shape['top']
    front = np.r_[shape['front'],shape['deck_z']]
    image = np.zeros((cam.H,cam.W),np.uint8)
    depths = []
    for edge in (top,front):
        points = np.asarray([hinge-side,hinge+side,edge+side,edge-side])
        u,v,d = cam.project(points)
        if (d<=0).any() or not np.isfinite([u,v,d]).all():
            return
        depths.extend(d)
        pixels = np.rint(np.c_[u-.5,v-.5]).astype(np.int32)
        cv2.fillConvexPoly(image,pixels,1)
    # [src:calib] Use the nearest corner and the longer focal length to express the image discrepancy in metres.
    return image.astype(bool),min(depths)/max(cam.K[:2])


def absent_area(view, shape, named):
    cam,_,robot = view
    proj = projection(cam,shape)
    if proj is None:
        return
    covered,scale = proj
    visible = named & ~robot
    if visible.sum()<100:
        return
    # [src:measured] Keep occluded projected geometry in the model. Only visible pixels can contradict it.
    distance = cv2.distanceTransform((~covered).astype(np.uint8),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
    return visible & (distance*scale>calib.FINGER_THICK), visible


def misses_visible_body(view,shape,named):
    discrepancy = absent_area(view,shape,named)
    # [src:hand-set] At least a tenth of the selected object's visible pixels must lie outside both faces.
    return discrepancy is not None and discrepancy[0].sum()>.1*discrepancy[1].sum()


def recovered_pixels(view, original, revised, named):
    gap = absent_area(view,original,named)
    proj = projection(view[0],revised)
    if gap is None or proj is None:
        return False
    missing,visible = gap
    if missing.sum()<=.1*visible.sum():
        return False
    mask,scale = proj
    distance=cv2.distanceTransform((~mask).astype(np.uint8),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
    # [src:calib] The newly measured outline must explain the same missing pixels within a third of a finger.
    return np.quantile(distance[missing]*scale,.9)<=calib.FINGER_THICK/3


def checked(opening,left,right,current,selected,keyboards,original):
    views=(opening,left,right,current)
    parts=[deck.stereo.named(view) for view in views]
    if any(p is None for p in parts):
        return
    revised=deck.bound_shape(views,selected,keyboards,original,parts)
    if revised is None or original['ey']@revised['ey']<=0.:
        return
    if not recovered_pixels(opening,original,revised,selected):
        return
    if not any(misses_visible_body(view,original,part[2]) and recovered_pixels(view,original,revised,part[2])
               for view,part in zip((left,right),parts[1:3])):
        return
    extra = absent_area(current,revised,parts[3][2])
    if extra is None or extra[0].sum()>.1*extra[1].sum():
        return
    # [src:calib] The revised placement must change a contact position by more than one finger thickness.
    if max(np.linalg.norm(revised['front']-original['front']),np.linalg.norm(revised['top']-original['top']))<=calib.FINGER_THICK:
        return
    return revised
