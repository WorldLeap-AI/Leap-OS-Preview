"""Resolve an ambiguous same-wrist silhouette before leaving the current viewing pose."""
from .. import planar as PL


def recover(template,seen,local,border):
    if seen is None:return None
    if local is not None and local["iou"]>.82:return None  # [src:hand-set] keep a well-explained local fit
    fraction=seen.area/max(template.area,template.res**2)
    if not .55<fraction<1.55:return None  # [src:measured] require adequate visible material
    wide=PL.register(template,seen)
    minimum=.82 if border else .72  # [src:hand-set] require stronger shape evidence when the mask touches the image border
    if wide is None or wide["iou"]<minimum:return None
    if local is not None and wide["iou"]<local["iou"]+.075:return None  # [src:hand-set] preserve orientation continuity on ties
    return wide
