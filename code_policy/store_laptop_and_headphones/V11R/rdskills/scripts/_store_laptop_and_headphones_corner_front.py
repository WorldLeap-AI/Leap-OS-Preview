"""Recover the front of a closed panel from two visible corner terminations and a cross-view fragment between them."""
from itertools import product
import numpy as np
from .. import calib
from . import _store_laptop_and_headphones_printed as printed

from . import _store_laptop_and_headphones_cover_material as material

panel=printed.panel
def between(views,lap,mark):
    by,paired=panel.edges(views,lap,mark)
    # [src:calib] The common part of each side must span two finger thicknesses in both cameras.
    eligible=[piece for piece in paired if piece[2]*panel.SCALE>2*calib.FINGER_THICK]
    sides=([q for q in eligible if q[0][0]>.9],
           [q for q in eligible if q[0][0]<-.9],
           [q for q in eligible if q[0][1]<-.9])
    if not all(sides):return []
    basis=np.stack((lap['ex'],lap['ey']))
    options=[]
    for left,right,back in product(*sides):
        for eye in (0,1):
            # Take the endpoints toward the near side in one image; the front fragment must come from the other.
            left_line,right_line=left[3+eye],right[3+eye]
            tips=np.stack([line[np.argmin(line[:,1])] for line in (left_line,right_line)])
            for edge,_,normal,dist in by[1-eye]:
                if normal[1]<.9:continue
                span=np.linalg.norm(edge[1]-edge[0])*panel.SCALE
                # [src:calib] A short front fragment must exceed one finger thickness.
                if span<calib.FINGER_THICK:continue
                # [src:measured] Both side terminations meet the other image's actual line; neither lies on its extension along the side.
                cross_err=np.max(np.abs((tips-edge.mean(0))@normal))*panel.SCALE
                if cross_err>calib.FINGER_THICK/3:continue
                left_to_right=tips[1]-tips[0];width_pixels=np.linalg.norm(left_to_right)
                if width_pixels<=0:continue
                along=(edge-tips[0])@(left_to_right/width_pixels)
                # [src:measured] The visible front fragment lies between the observed side ends, clear of both corner curves.
                if np.min(along)*panel.SCALE<calib.FINGER_THICK or (width_pixels-np.max(along))*panel.SCALE<calib.FINGER_THICK:continue
                ns=np.stack([left[0],right[0],normal,back[0]])
                ds=panel.SCALE*np.array([left[1],right[1],dist,back[1]])
                ex=ns[0]-ns[1];ex/=np.linalg.norm(ex);ey=np.array([-ex[1],ex[0]])
                if ey@normal<0:ey=-ey
                # [src:calib] Four sides must meet at right angles within half a finger of error at either corner.
                boundary=np.stack((ex,-ex,ey,-ey))
                spans=np.array([sum(ds[2:]),sum(ds[2:]),sum(ds[:2]),sum(ds[:2])])
                if np.any(np.linalg.norm(ns-boundary,axis=1)*spans/2>calib.FINGER_THICK/2):continue
                # [src:measured] Use the same broad consistency range with the previous dimension measurement as the original rectangular fit.
                if not (.6*lap['width']<=sum(ds[:2])<=1.5*lap['width'] and .6*lap['depth']<=sum(ds[2:])<=1.5*lap['depth']):continue
                points=np.array([np.linalg.solve(ns[[a,b]],-ds[[a,b]]) for a,b in ((0,2),(1,2),(1,3),(0,3))])
                rect=np.column_stack((mark[:2]+points@basis,np.repeat(mark[2],4)))
                support=panel.outline_support(views,rect,mark)
                # [src:measured] On the three long sides keep the existing material-continuity check; the front is anchored by the opposite eye's visible fragment.
                if (support[1:].mean(1)<.5).any() or (support[1:].max(1)<.7).any():continue
                # [src:measured] Opposite corners may be rounded. Use the line common to the two corners to confirm the other eye's boundary.
                residuals=[np.mean(abs((q[4]-q[3].mean(0))@q[0]))*panel.SCALE for q in (left,right,back)]
                options.append((max(residuals),cross_err,rect))
    return options

def locate(views,lap):
    if lap is None or lap.get('open') or any(lap.get(k) is None for k in ('front','ex','ey','centre','width','depth','z_top')):return None
    head,wrist=views;solutions=[]
    for mark in panel.marks(head,lap):
        candidates=[]
        # [src:calib] Sweep the existing three-finger height interval to align the ink with its surrounding lid.
        for offset in np.arange(-3*calib.FINGER_THICK,3*calib.FINGER_THICK+panel.SCALE/4,panel.SCALE):
            z=lap['z_top']+offset;match=printed.evidence(head,wrist,mark,z)
            if match is None or not match[0] or match[1]<=1/3 or min(match[2:4])<=.5:continue
            shifted=[printed.evidence(head,wrist,mark,z,v*calib.FINGER_THICK) for v in (lap['ex'],-lap['ex'],lap['ey'],-lap['ey'])]
            if any(other is None or other[1]>=match[1] for other in shifted):continue
            P=head[0].to_plane(*mark[0],z)
            for err,tip_err,rect in between(views,lap,P):
                if err<=panel.SCALE and material.confirms(views,rect,P):candidates.append((match[1],err,tip_err,rect))
        if not candidates:continue
        best=max(candidates,key=lambda c:(c[0],-c[1],-c[2]))[3]
        # [src:calib] Competing corner constructions cannot put a grasp a finger thickness apart.
        if any(np.linalg.norm(other[3]-best,axis=1).max()>calib.FINGER_THICK for other in candidates):return None
        solutions.append(best)
    if not solutions or any(np.linalg.norm(rect-solutions[0],axis=1).max()>calib.FINGER_THICK/2 for rect in solutions):return None
    return solutions[0]

