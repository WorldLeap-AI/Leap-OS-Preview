"""Reconstruct both laptop faces when visible keys contradict the direction of the original depth measurement."""
import cv2
import numpy as np
from .. import calib
from . import _store_laptop_and_headphones_surface_stereo as stereo
from . import _store_laptop_and_headphones_three as three
from . import _store_laptop_and_headphones_surround as surround


def beyond_visible_span(cam, keyboards, lid):
    if not keyboards:
        return False
    hinge = lid['hinge']
    for mask in keyboards:
        rows, cols = np.nonzero(mask)
        if len(cols) < 30:
            return False
        stride = max(1,len(cols)//1024)
        for dz in (-calib.FINGER_THICK, 0., calib.FINGER_THICK):
            points = cam.to_plane(cols[::stride]+.5, rows[::stride]+.5, hinge[2]+dz)[:,:2]-hinge[:2]
            # [src:calib] The named keyboard stays within the display width and on the opposite side of the proposed hinge.
            if (not np.isfinite(points).all() or np.quantile(abs(points@lid['ex']),.75)>lid['half_w']
                    or np.quantile(points@lid['ey'],.25)<=calib.FINGER_THICK):
                return False
    return True


def on_observed_deck(cam, mask, lid):
    rows,cols = np.nonzero(mask)
    if len(cols)<30:
        return False
    stride = max(1,len(cols)//1024)
    points = cam.to_plane(cols[::stride]+.5,rows[::stride]+.5,lid['deck_z'])[:,:2]-lid['hinge'][:2]
    lateral,depth = points@lid['ex'], -(points@lid['ey'])
    # [src:measured] At the reconstructed height the keys belong inside the measured deck perimeter.
    # [src:hand-set] Most visible key pixels must lie on the correct side in both observations.
    inside = (abs(lateral)<lid['half_w']) & (depth>0.) & (depth<lid['depth'])
    return inside.mean()>.75 and np.quantile(depth,.25)>calib.FINGER_THICK


def same_keyboard(first, second):
    # [src:measured] Both detections refer to a single exposure. Check their named outlines
    # at native pixel resolution before associating the remeasured shape with the contradiction.
    kernel = np.ones((3,3), np.uint8)
    def edge(mask):
        region = mask.astype(np.uint8)
        return (region-cv2.erode(region,kernel)).astype(bool)
    a,b=edge(first),edge(second)
    if not a.any() or not b.any():
        return False
    for source,target in ((a,b),(b,a)):
        distance = cv2.distanceTransform((~target).astype(np.uint8),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
        if np.quantile(distance[source],.75)>1.:
            return False
    return True


def checked(opening, left, right, current, selected, keyboards, original):
    views = (opening,left,right,current)
    parts = [stereo.named(view) for view in views]
    revised = bound_shape(views,selected,keyboards,original,parts)
    if revised is not None and original['ey']@revised['ey']<0.:
        return revised


def bound_shape(views,selected,keyboards,original,parts):
    opening,left,right,current = views
    if parts[0] is None:
        return
    mark=parts[0][1] & ~opening[2]
    if not any(same_keyboard(initial,mark) for initial in keyboards):
        return
    revised = three.with_masks(*views,selected,parts)
    if revised is None:
        return
    # [src:calib] Keep the measured outline of the same laptop. Reject a different display width.
    if abs(original['half_w']-revised['half_w'])>calib.FINGER_THICK:
        return
    if not surround.same_scene(opening[0],opening[1],current[1],selected,opening[2],current[2],revised):
        return
    for view,part in ((opening,parts[0]),(current,parts[3])):
        if not on_observed_deck(view[0],part[1]&~view[2],revised):
            return
    return revised

