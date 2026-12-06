"""Remeasure a marginal displacement from a complete, unoccluded wrist silhouette."""
import math
import numpy as np
from .. import calib,planar as PL,skills as S
from ..motion import Path
from . import _push_outline,_push_pad_view


def measure(ctx, current, template, pose, prompts, height, colour, area):
    frame=yield from ctx.call(_push_outline.fit,current,pool="cpu")
    if frame is None:return None
    view=yield from ctx.call(_push_pad_view.plan,ctx.arms,ctx.rig,ctx.q.clone(),frame,height,pool="cpu")
    if view is None:return None
    arm,path=view
    ctx.note("uncropped wrist exposure",arm,len(path))
    yield from ctx.run({arm:Path(path,0.,settle_tol=.02,cap=4,what="centre solid outline")},"centre solid outline")  # [src:calib] use the same closed-camera settling tolerance as for the print
    yield from ctx.steps(2)  # [src:calib] expose a settled wrist image
    camera=ctx.wrist_cam(arm)
    rgb=ctx.rgb(calib.WRIST_NAMES[arm]).copy()
    observed,info=yield from ctx.call(S._plane_look_job,camera,rgb,list(prompts),S.wrist_self_mask(ctx,arm),
                                      pose["centre"],height,None,template.span,colour,area)
    if observed is None or info.get("border",True):
        ctx.note("uncropped wrist incomplete",arm,bool(info.get("found")),bool(info.get("border",True)))
        return None
    result=yield from ctx.call(PL.register,template,observed,pose["theta"],math.radians(18),pool="cpu")  # [src:measured] a stationary object must retain its previous heading
    if result is None or result["iou"]<.85:return None  # [src:hand-set] require a complete, strong registration
    if np.linalg.norm(result["centre"]-pose["centre"])>.25*math.sqrt(area):return None  # [src:measured] remain on the identified workpiece
    if abs(PL.wrap(result["theta"]-pose["theta"]))>math.radians(12):return None  # [src:hand-set] reject inconsistent registration
    result["full_view_tried"]=True
    result["border"]=False
    ctx.note("uncropped exterior recheck",arm,pose["iou"],result["iou"],pose["centre"].tolist(),result["centre"].tolist())
    return result
