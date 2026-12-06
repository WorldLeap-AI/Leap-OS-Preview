"""Fit the block height using its registered silhouette and the observed matching pad."""
import numpy as np
from .. import planar as PL


def refine(views,centre,span,height,template,pad):
    if len(views)<2 or len(pad.points())<12:return None
    def quality(shape):
        if shape.area<=0 or not .40<shape.area/pad.area<1.7:return 0.  # [src:instruction] the two outlines must register
        fit=PL.register(shape,pad,coarse_deg=10.,res=max(.001,shape.res*2))  # [src:hand-set] robust footprint comparison at image scale
        return 0. if fit is None else fit["iou"]
    initial=quality(template)
    if initial>.78:return None
    best=initial,None,None
    for fraction in (.28,.43,.60,.78,1.2):  # [src:hand-set] sample measured height uncertainty on both sides of the first multi-view estimate
        z=height*fraction
        raster=PL.footprint(views,z,centre,span=span)
        candidate=quality(raster)
        if candidate>best[0]:best=candidate,z,raster
    if best[0]<max(.66,initial+.10):return None  # [src:hand-set] retain the measured height unless the same visual template fits markedly better
    return best[1],best[2],initial,best[0]
