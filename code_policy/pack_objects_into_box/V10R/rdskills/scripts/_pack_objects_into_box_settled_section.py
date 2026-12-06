"""Check whether both actual pads would meet opposed material as the fingers close at this measured hand pose."""
import numpy as np
from .. import calib,holding


def capturable(est,grasp,pos,rotation,reading):
    xyz=(np.asarray(est.points)-pos)@np.asarray(rotation)
    if not len(xyz):return False
    x,y,z=xyz.T
    cell=float(est.res)
    # [src:model] Use the physical pad surfaces, the measured opening, and the fingers' commanded approach opening.
    opening=min(calib.OPEN_GAP/2,float(grasp.half),calib.gap_of_reading(float(reading))/2)
    height=calib.TIP-x
    face=(height>=0)&(height<=calib.PAD_H)&(np.abs(z)<=holding.PAD_HALF_W)
    if not face.any():return False
    # [src:measured] The crossbeam must remain above the observed material. A pad must be able to close on both sides of the thickness.
    if np.any((height>=calib.FINGER_LEN-cell/2)&(np.abs(y)<=calib.BEAM_HALF[0])&(np.abs(z)<=calib.BEAM_HALF[1])):return False
    inner=y[face];lo,hi=inner.min(),inner.max()
    if min(-lo,hi)<cell or max(-lo,hi)+cell/2>opening:return False
    normal_band=(np.abs(z)<=holding.PAD_HALF_W)&(height>=calib.PAD_H)&(height<=calib.FINGER_LEN)
    if np.any(normal_band&(np.abs(y)>=opening-cell/2)&(np.abs(y)<=opening+calib.FINGER_THICK)):return False
    # [src:measured] Opposite faces need overlapping support along the finger height and pad width, at least a measured voxel in each.
    left=face&(y<=lo+cell);right=face&(y>=hi-cell)
    for coord in (height,z):
        overlap=min(coord[left].max(),coord[right].max())-max(coord[left].min(),coord[right].min())
        if overlap<cell:return False
    return True

