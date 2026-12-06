"""Track the same rigid workpiece using dimensions from earlier unobstructed wrist images."""
import cv2
import numpy as np
from scipy.optimize import least_squares
from ._push_outline import corners, rot


def update(frame,history):
    if frame is None:return None
    shape=frame["raster"]
    # [src:measured] Discard artificial contours in a two-pixel band around the observed field.
    interior=cv2.erode(shape.valid.astype("uint8"),np.ones((5,5),np.uint8)).astype(bool)
    cropped=bool(np.any(shape.img & ~interior))
    dimensions=np.median(history,axis=0) if history else None
    raw=frame["dims"]
    if not cropped and frame["iou"]>.95:  # [src:hand-set] learn dimensions only from a complete, close-fitting silhouette
        history.append(raw.copy())
        del history[:-9]  # [src:hand-set] keep a short history of independent close looks
    if dimensions is None:return frame
    if not cropped and np.max(np.abs(dimensions-raw))<=4*shape.res:return frame  # [src:measured] no resolved clipping
    contours,_=cv2.findContours(shape.img.astype("uint8"),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
    if not contours:return frame
    boundary=max(contours,key=cv2.contourArea)[:,0]
    boundary=boundary[interior[boundary[:,1],boundary[:,0]]]
    if len(boundary)<12:return frame  # [src:hand-set] enough contour samples for a planar pose
    points=shape.to_world(boundary[:,0],boundary[:,1])-frame["xy"]
    polygon=corners(dimensions)
    sides=np.roll(polygon,-1,axis=0)-polygon
    squared=(sides*sides).sum(axis=1)
    scale=max(dimensions)
    def residual(p):
        local=(points-p[:2])@rot(frame["angle"]+p[2]/scale)
        delta=local[:,None,:]-polygon
        along=np.clip((delta*sides).sum(axis=2)/squared,0.,1.)
        offsets=delta-sides*along[:,:,None]
        return np.sqrt((offsets**2).sum(axis=2).min(axis=1)+1.e-16)
    # [src:hand-set] Local registration in pixel units, near the complete free fit.
    p=least_squares(residual,np.zeros(3),bounds=(-.18*scale,.18*scale),loss="soft_l1",f_scale=shape.res,max_nfev=18).x
    return dict(frame,xy=frame["xy"]+p[:2],angle=frame["angle"]+p[2]/scale,dims=dimensions,rigid=True)
