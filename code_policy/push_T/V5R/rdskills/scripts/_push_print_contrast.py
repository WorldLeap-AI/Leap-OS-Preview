"""Measure faint printed outlines using their local brightness against the surrounding table."""
import math
import cv2
import numpy as np
from .. import calib,planar as PL
from . import _push_outline as outline


def observe(views,centre,area):
    size=math.sqrt(area);best=None
    for cam,rgb in views:
        u,v,z=cam.project(np.r_[centre,calib.TABLE_Z])
        if z<=0 or not (0<=u<cam.W and 0<=v<cam.H) or cam.view_dir[2]>-.60:continue  # [src:model] use a near-overhead wrist view
        scale=cam.K[0]*size/z
        radius=math.ceil(1.5*scale)  # [src:measured] include the silhouette and nearby supporting surface
        x0=max(0,int(u)-radius);x1=min(cam.W,int(u)+radius+1)
        y0=max(0,int(v)-radius);y1=min(cam.H,int(v)+radius+1)
        gray=cv2.cvtColor(rgb[y0:y1,x0:x1],cv2.COLOR_RGB2LAB)[:,:,0]
        blur=cv2.GaussianBlur(gray,(0,0),max(.7,scale/80))  # [src:calib] suppress table texture finer than the projected outline
        window=(np.arange(x0,x1)[None,:]-u)**2+(np.arange(y0,y1)[:,None]-v)**2<(1.05*scale)**2
        values=blur[window]
        if len(values)<32:continue
        boundaries=np.percentile(values,[8,22,40,60,78,92])
        levels=np.unique(np.rint((boundaries[1:]+boundaries[:-1])*.5))
        # [src:model] The mark can be lighter or darker than the supporting surface.
        candidates=[]
        for level in levels:
            for mask in (blur>level,blur<level):
                _,labels,stats,means=cv2.connectedComponentsWithStats(mask.astype('uint8'),8)
                for i in range(1,len(means)):
                    x,y,ww,hh,count=stats[i];offset=means[i]+[x0-u,y0-v]
                    if x==0 or y==0 or x+ww==x1-x0 or y+hh==y1-y0:continue
                    if np.linalg.norm(offset)>.48*scale or not .65*scale**2<count<1.5*scale**2:continue
                    candidates.append((abs(count/scale**2-1),labels==i))
        for _,component in sorted(candidates,key=lambda item:item[0])[:6]:
            mask=np.zeros((cam.H,cam.W),bool);mask[y0:y1,x0:x1]=component
            raster=PL.footprint([(cam,mask,None)],0.,centre,3.6*size,max(.0006,size/60))
            if not .75*area<raster.area<1.3*area:continue  # [src:measured] match the measured area of the workpiece
            frame=outline.fit(raster)
            if frame is None or frame['iou']<.95:continue  # [src:hand-set] both shoulders and the stem must be visible
            if best is None or frame['iou']>best['iou']:
                frame['raster']=raster;best=frame
    return best
