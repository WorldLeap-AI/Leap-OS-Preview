"""用实测三维体素确认斜着接近时两边指垫有对面的接触，指背不先碰到。"""
import numpy as np
from .. import calib,holding


def opposing(est,grasp,pos,R):
    # [src:model] X is the tool approach direction, Y the closing line; Z lies along a pad.
    points=(np.asarray(est.points)-pos)@np.asarray(R)
    cell=float(est.res)
    x,y,z=points.T
    side=np.abs(z)<=holding.PAD_HALF_W+cell/2
    h=calib.TIP-x
    opened=min(float(grasp.half),calib.OPEN_GAP/2)
    # [src:model] assembled open fingers and their crossbeam must clear the measured item as the pads come down.
    hit_finger=(np.abs(y)>=opened-cell/2)&(np.abs(y)<=opened+calib.FINGER_THICK+cell/2)
    if np.any(side&(h>=-cell/2)&(h<=calib.FINGER_LEN+cell/2)&hit_finger):
        return False
    inside_beam=(np.abs(y)<=calib.BEAM_HALF[0])&(np.abs(z)<=calib.BEAM_HALF[1])
    if np.any(inside_beam&(h>=calib.FINGER_LEN-cell/2)):
        return False
    pad=side&(h>=-cell/2)&(h<=calib.PAD_H+cell/2)
    if not np.any(pad):return False
    lo,hi=np.min(y[pad]),np.max(y[pad])
    if not lo<0<hi or max(abs(lo),abs(hi))>=opened:
        return False
    # [src:measured] each side must lie within one hull cell of the original closing width.
    if abs(lo+grasp.cw/2)>cell or abs(hi-grasp.cw/2)>cell:
        return False
    left=pad&(y<=lo+cell);right=pad&(y>=hi-cell)
    for coordinate in (z,h):
        overlap=min(coordinate[left].max(),coordinate[right].max())-max(coordinate[left].min(),coordinate[right].min())
        # [src:measured] reject isolated opposed voxels; demand a shared contact span along both pad axes.
        if overlap<cell:return False
    return True
