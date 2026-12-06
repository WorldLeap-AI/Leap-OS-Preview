"""Match measured outlines by alternating closed-tip edge strokes and wrist views."""

import math

import numpy as np

from .. import calib, planar as PL, push as PU, skills as S
from . import _push_print_contrast, _push_pad_view, _push_rigid, _push_transport, _push_zoom, _push_pivots, _push_track, _push_watch
from ..cameras import robot_mask
from . import _push_thickness, _push_distal, _push_support, _push_working, _push_outline
from . import _push_height, _push_guard, _push_home, _push_relook
from . import _push_fine_slide, _push_turn_first, _push_uncropped
from . import _push_crossing, _push_palm
from ..ground import colour_words, phrase_prompts, script


TZ = calib.TABLE_Z
REACH_X, REACH_Y = 0.52, (-0.36, 0.25)  # the part of the table the hands can work on (robot geometry), for candidate targets
ALIGNED_M, ALIGNED_RAD = 0.006, math.radians(6.0)  # [src:hand-set] visual alignment tolerance
FLAT_H = 0.0025  # [src:common-sense] the target is printed on the table: with no other height, its hull is one voxel (inspect's res) high
SPAN_K = 3.0  # [src:hand-set] the outline rasters' window is this many times the object's measured length (room for a first centre guess that is off)


def guard_motion(ctx, stroke, motion, height):
    guarded=_push_working.run(ctx,stroke,motion,height)
    return (yield from _push_distal.monitor(ctx,stroke,guarded,height))


def _rnd(d):
    return {k: (np.round(v, 4).tolist() if isinstance(v, np.ndarray) else (round(v, 4) if isinstance(v, float) else v)) for k, v in d.items()}


def _locate(ctx, arm, pred_c, pred_th, yaw_look, template, prompts, h, lab, area):
    """Where the object is now: a close wrist look where it should be, registered to its template; if it is not found well there, the
    hand backs off, the head camera finds it again and the arm on its side looks. -> registration (template -> now) or None."""
    T = None
    seen, info = yield from S.plane_look(ctx, arm, pred_c, yaw_look, prompts, h, lab_ref=lab, area_ref=area)
    if seen is not None:
        T = yield from ctx.call(PL.register, template, seen, pred_th, math.radians(60.0), pool="cpu")
        wide=yield from ctx.call(_push_relook.recover,template,seen,T,info.get("border",False),pool="cpu")
        if wide is not None:
            ctx.note("same-wrist wide registration",None if T is None else T["iou"],wide["iou"],wide["theta"])
            T=wide
    if T is not None:T["border"]=bool(info.get("border"))
    ctx.note("look", info, None if T is None else {"iou": round(T["iou"], 3), "c": np.round(T["centre"], 4).tolist(), "th": round(math.degrees(T["theta"]), 1)})
    if T is not None and T["iou"] >= 0.6:
        return T
    yield from S.retreat(ctx, arm)
    again = yield from S.see(ctx, prompts, threshold=0.2)
    if not again:
        return T if T is not None and T["iou"] >= 0.4 else None
    if lab is not None:  # only things of the object's own colour (its target can have the same shape)
        rgb = ctx.rgb("cam_head")
        same = [f for f in again if (lambda q: q is not None and S.lab_dist(q, lab) < S.SAME_COLOUR)(S.lab_of(rgb, f.mask))]
        if not same:
            return T if T is not None and T["iou"] >= 0.6 else None
        again = same
    near = min(again, key=lambda f: np.linalg.norm(np.nanmedian(ctx.head.mask_points_on_plane(f.mask, TZ + 0.5 * h), 0)[:2] - pred_c) - 0.05 * f.score)
    pc = np.nanmedian(ctx.head.mask_points_on_plane(near.mask, TZ + 0.5 * h), 0)[:2]
    arm_l = 1 if pc[0] > 0 else 0
    best = T
    for a in (arm_l, 1 - arm_l):
        seen, info = yield from S.plane_look(ctx, a, pc, 0.0, prompts, h, lab_ref=lab, area_ref=area)
        if seen is None:
            continue
        T2 = yield from ctx.call(PL.register, template, seen, pool="cpu")  # any yaw
        if T2 is not None:T2["border"]=bool(info.get("border"))
        ctx.note("relook", info, None if T2 is None else {"iou": round(T2["iou"], 3), "c": np.round(T2["centre"], 4).tolist(), "th": round(math.degrees(T2["theta"]), 1)})
        if T2 is not None and (best is None or T2["iou"] > best["iou"]):
            best = T2
        if best is not None and best["iou"] >= 0.6:
            break
    return best if best is not None and best["iou"] >= 0.4 else None


@script(r"push the (?P<obj>.+?) to (?:align it|match)(?: precisely| exactly)? with the (?P<target>.+?)\.?$")
def push_to_target(ctx, obj, target):
    # [src:instruction] Keep the fingertips together during every motion near the work.
    state = {"home": False}
    for event in _align(ctx, obj, target, state):
        if not state["home"]:
            ctx.tg.zero_()
        yield event


def _align(ctx, obj, target, state):
    p_obj, p_tgt = phrase_prompts(obj)[:1], [target] + [" ".join(target.split()[1:])] * (len(target.split()) > 2)
    live = {}  # the current attempt's parts (its stroke loop and its own check), set when its setup has worked

    fixed_goal={}  # [src:instruction] the printed target stays fixed while the coloured workpiece moves
    blocked_faces=[]  # [src:measured] avoid repeating an obstructed closed contact

    def attempt():
        """Find, measure and match the object and its target (V3R's setup), then push. On success the attempt leaves its stroke loop
        and its check in `live`. -> True when the setup worked."""
        if not fixed_goal:live.clear()
        yield from S.observe_pose(ctx)
        f_obj = yield from S.see(ctx, p_obj, threshold=0.2)
        scene = yield from S.scene(ctx)
        weak_initial = not f_obj
        zoomed = []
        if not f_obj:
            extra=phrase_prompts(obj)+["letter T","T shape"]  # [src:instruction] shape and noun supplied by the request
            zoomed=yield from _push_zoom.look(ctx,extra+p_tgt)
            f_obj=zoomed or scene
            ctx.note("magnified detection",len(zoomed),len(scene))
        if not f_obj:
            ctx.result["fail"] = "object not found"
            return False
        # The object and its target can look alike (same outline), and the detector's score does not say which is which. The phrases'
        # colour words decide first: a thing of the colour the instruction gives the target is not the object, if there is another one.
        cw_o, cw_t = colour_words(obj), [w for w in colour_words(target) if w not in colour_words(obj)]
        in_reach = lambda f: abs(f.xy[0]) < REACH_X and REACH_Y[0] < f.xy[1] < REACH_Y[1]
        cand = [f for f in f_obj if in_reach(f) and f.score >= 0.3 * f_obj[0].score] or f_obj[:1]
        first = {id(f) for w in cw_o for f in S.by_colour(cand, w)}
        last = set() if cw_o else {id(f) for w in cw_t for f in S.by_colour(cand, w)}
        cand = [f for f in cand if id(f) in first] + [f for f in cand if id(f) not in first and id(f) not in last] + [f for f in cand if id(f) in last]
        if id(cand[0]) != id(f_obj[0]):
            ctx.note("object by colour", cand[0].info.get("colour"), "not", f_obj[0].info.get("colour"))
        blk = cand[0]

        found = yield from S.see(ctx, p_tgt + p_obj, threshold=0.1)
        if weak_initial:
            found=found+(zoomed or scene)
        image = ctx.rgb("cam_head").copy()

        def targets(blk):
            return [f for f in found if (f.mask & blk.mask).sum() < 0.3 * f.mask.sum()
                    and 0.3 * blk.mask.sum() < f.mask.sum() < 4 * blk.mask.sum() and in_reach(f)]

        def thumbnail(f):
            pts = ctx.head.mask_points_on_plane(f.mask, TZ)
            centre = np.nanmedian(pts, axis=0)[:2]
            width = np.ptp(pts[:, :2], axis=0)
            span = 1.5 * np.linalg.norm(width)  # [src:measured] fit the candidate at every orientation
            return PL.footprint([(ctx.head, f.mask, None)], 0., centre, span=span, res=span/90)  # [src:hand-set] coarse shape check

        def rank_pairs():
            rasters, chroma = {}, {}
            def raster(f):
                if id(f) not in rasters:
                    rasters[id(f)] = thumbnail(f)
                return rasters[id(f)]
            def saturation(f):
                if id(f) not in chroma:
                    pix = np.median(image[f.mask],axis=0)
                    chroma[id(f)] = np.ptp(pix) / max(np.max(pix), 1.0)
                return chroma[id(f)]
            pairs = []
            for obj_f in cand:
                for pad_f in targets(obj_f):
                    a,b = raster(obj_f),raster(pad_f)
                    scale = np.sqrt(a.area*b.area)
                    if not scale:
                        continue
                    pose = PL.register(a,b,coarse_deg=12.0,res=np.sqrt(scale)/28, fine_shift=a.res)  # [src:hand-set] shortlist similar SAM outlines
                    if pose is None:
                        continue
                    score = pose["iou"]
                    if any(w in ("grey","gray") for w in cw_t):
                        # [src:instruction] A neutral pad reflects the lighting with little saturation.
                        score += 0.25 * (saturation(obj_f)-saturation(pad_f))  # [src:hand-set] secondary cue for otherwise similar silhouettes
                    if first and id(obj_f) in first:
                        score += 0.2  # [src:instruction] prefer the stated object colour
                    pairs.append((score,obj_f,pad_f))
            return sorted(pairs,key=lambda item:-item[0])

        if fixed_goal:
            compatible=[]
            for item in cand:
                seen_lab=S.lab_of(image,item.mask)
                if seen_lab is not None and fixed_goal["head_lab"] is not None and S.lab_dist(seen_lab,fixed_goal["head_lab"])<S.SAME_COLOUR:
                    compatible.append(item)
            if compatible:
                blk=min(compatible,key=lambda item:np.linalg.norm(item.xy[:2]-fixed_goal["last_c"]))
                cand=[blk]+[item for item in compatible if item is not blk]
            pairs=[]
        else:
            pairs=yield from ctx.call(rank_pairs,pool="cpu")
        if weak_initial and not pairs and not fixed_goal:
            ctx.result["fail"]="no matching magnified pair"
            return False
        if pairs:
            quality,blk,proposed = pairs[0]
            if weak_initial and quality<.67:  # [src:hand-set] require a matching pair before approaching a weak semantic detection
                ctx.result["fail"]="uncertain magnified pair"
                return False
            cand = [blk] + [f for f in cand if f is not blk]
            f_tgt = [proposed] + [f for f in targets(blk) if f is not proposed]
            ctx.note("paired outlines", round(quality,3),list(blk.xy[:2]),list(proposed.xy[:2]))
        else:
            f_tgt = [] if fixed_goal else targets(blk)
        # the object: height, outline and colour (low + top looks); if the first target candidate is on the other arm's side, that arm
        # looks at it at the same time
        a_blk = 1 if blk.xy[0] > 0 else 0
        e_first = None
        if f_tgt and (1 if f_tgt[0].xy[0] > 0 else 0) != a_blk and abs(f_tgt[0].xy[0] - blk.xy[0]) > 0.25:
            est, e_first = yield from ctx.parallel(S.inspect(ctx, blk, p_obj, looks=("low", "top"), keep_images=True, v=0.18, arm=a_blk, only_arm=True),
                                                   S.inspect(ctx, f_tgt[0], p_tgt + p_obj, looks=("top",), guess_height=FLAT_H, v=0.18, arm=1 - a_blk, only_arm=True))
        else:
            est = yield from S.inspect(ctx, blk, p_obj, looks=("low", "top"), keep_images=True, v=0.18)
        # [src:calib] The wrist silhouette hull resolves height in inspection voxels.
        # If the putative movable outline has little height in both estimates, inspect its matching partner from the side.
        voxel=.0025  # [src:calib] S.inspect reconstruction spacing
        mono=est.info.get("h_mono") if est is not None and est.ok else None
        if pairs and f_tgt and mono is not None and mono<=2*voxel and est.height<=5*voxel+1.e-8:
            # [src:rl] Repeat views of the same flat printed outline varied by two inspection voxels.
            other=f_tgt[0]
            raised=yield from S.inspect(ctx,other,p_obj+p_tgt,looks=("low","top"),res=voxel,keep_images=True,v=.18)
            if raised is not None and raised.ok and raised.height_seen>=.5:
                cross=yield from ctx.call(_push_thickness.measure,raised,pool="cpu")
                other_mono=raised.info.get("h_mono")
                # [src:model] Require independent height evidence at the second silhouette before changing roles.
                independent=(cross is not None and cross[0]>est.height+2*voxel) or (other_mono is not None and other_mono>mono+2*voxel)
                ctx.note("paired height comparison",float(est.height),float(mono),float(raised.height),other_mono,None if cross is None else cross[0])
                # [src:calib] The upper voxel of a flat silhouette is uncertain. Confirm the partner independently in three height estimates.
                consistent=(cross is not None and other_mono is not None and min(cross[0],other_mono)>mono+2*voxel
                            and abs(cross[0]-raised.height)<=voxel and abs(cross[0]-other_mono)<=2*voxel
                            and min(cross[0],raised.height)>est.height+.5*voxel)
                if (independent and raised.height>=est.height+2*voxel) or consistent:
                    flat,first_est=blk,est
                    blk,est,e_first=other,raised,first_est
                    f_tgt=[flat]+[item for item in targets(blk) if item is not flat]
                    pairs=[]
                    ctx.note("raised workpiece confirmed",list(blk.xy[:2]),list(flat.xy[:2]))
        trusted_pair=bool(pairs and pairs[0][0]>.78 and pairs[0][1] is blk)  # [src:hand-set] require a strong joint image match
        if est is not None and est.ok and (est.height_seen < 0.5 or est.height < 0.006) and len(cand) > 1 and not trusted_pair:
            # No view from the side saw it stand above the table: it is flat, or the low look missed it. Something flat cannot be pushed
            # (it is more likely the target). If the other look-alike does stand above the table, that one is the object.
            est2 = yield from S.inspect(ctx, cand[1], p_obj, looks=("low", "top"), keep_images=True, v=0.18)
            ctx.note("first choice has no height; the other one", None if est2 is None else {"ok": bool(est2.ok), "seen": est2.height_seen, "h": round(est2.height, 4)})
            if est2 is not None and est2.ok and est2.height_seen >= 0.5 and est2.height >= 0.008:
                blk, est, e_first = cand[1], est2, None
                f_tgt = targets(blk)
        if est is None or not est.ok:
            ctx.result["fail"] = "no estimate"
            return False
        if est.height_seen < 0.5:
            # the height is still a guess (the low look did not find it), and the outline and every later close look are laid out at that
            # height: one more low look from other sides before any pushing
            est3 = yield from S.inspect(ctx, blk, p_obj, looks=("low", "top"), keep_images=True, v=0.18, azims=(60.0, -30.0, 90.0))
            ctx.note("height looked for again", None if est3 is None else {"ok": bool(est3.ok), "seen": est3.height_seen, "h": round(est3.height, 4)})
            if est3 is not None and est3.ok and est3.height_seen >= 0.5:
                est = est3
        head_lab = S.lab_of(image,blk.mask)
        def block_model(est):
            h = est.height
            span = round(SPAN_K * float(max(est.size)), 3)  # [src:measured] the raster window: SPAN_K x the object's measured length
            views = [(v.cam, v.mask, v.unknown) for v in est.views if v.name in ("head", "top")]
            template = PL.footprint(views, h, np.array(est.centre), span=span)
            stereo=yield from ctx.call(_push_thickness.measure,est,pool="cpu")
            if stereo is not None and abs(stereo[0]-h)>.003:  # [src:calib] revise only beyond the multiview voxel resolution
                ctx.note("thickness from side and top",h,*stereo)
                h=stereo[0]
                template=PL.footprint(views,h,np.array(est.centre),span=span)
            if trusted_pair and stereo is None:
                target_mask=pairs[0][2].mask
                target_centre=np.nanmedian(ctx.head.mask_points_on_plane(target_mask,TZ),axis=0)[:2]
                pad_views=[(ctx.head,target_mask,None)]
                if e_first is not None:
                    pad_views.extend((v.cam,v.mask,v.unknown) for v in e_first.views if v.name=="top")
                reference=PL.footprint(pad_views,0.,target_centre,span=span)
                corrected=yield from ctx.call(_push_height.refine,views,np.array(est.centre),span,h,template,reference,pool="cpu")
                if corrected is not None:
                    previous_h=h
                    h,template,initial_fit,new_fit=corrected
                    ctx.note("height from matching footprints",previous_h,h,initial_fit,new_fit)
            return h,span,template

        h,span,template=yield from block_model(est)
        top_look=next((look for look in est.info.get("looks",[]) if look.get("kind")=="top"),{})
        if np.count_nonzero(template.img)<10:  # [src:model] planar registration needs at least ten measured silhouette cells
            distance=top_look.get("dist")
            if distance is not None:distance+=max(est.size[:2])
            new_est=yield from S.inspect(ctx,blk,p_obj,looks=("low","top"),keep_images=True,v=.18,arm=int(blk.xy[0]>0),
                                        only_arm=True,azims=(60.,-30.,90.),top_distance=distance)  # [src:measured] inspect the same object from fresh side and wider top views
            if new_est is not None and new_est.ok:
                est=new_est
                h,span,template=yield from block_model(est)
                top_look=next((look for look in est.info.get("looks",[]) if look.get("kind")=="top"),{})
            count=int(np.count_nonzero(template.img))
            ctx.note("remeasured empty footprint",count)
            if count<10:
                ctx.result["fail"]="no usable workpiece silhouette"
                return False
        mono=est.info.get("h_mono")
        if pairs and top_look.get("top_cut") and mono is not None and h-mono>6*voxel:
            # [src:measured] A cropped block can appear too tall and too narrow to match the separately observed printed outline.
            reference_centre=np.nanmedian(ctx.head.mask_points_on_plane(f_tgt[0].mask,TZ),axis=0)[:2]
            reference_views=[(ctx.head,f_tgt[0].mask,None)]
            if e_first is not None:
                reference_views.extend((v.cam,v.mask,v.unknown) for v in e_first.views if v.name=="top")
            reference=PL.footprint(reference_views,0.,reference_centre,span=span)
            first=yield from ctx.call(PL.register,template,reference,pool="cpu")
            first_iou=first["iou"] if first is not None else 0.
            if first_iou<.65:  # [src:measured] weak shape agreement requires an independent unobstructed observation
                distance=top_look["dist"]+max(est.size[:2])
                other=yield from S.inspect(ctx,blk,p_obj,looks=("low","top"),keep_images=True,
                                           v=.18,arm=int(blk.xy[0]>0),only_arm=True,top_distance=distance)
                if other is not None and other.ok and any(a.get("kind")=="top" and a.get("top_cut") is False for a in other.info["looks"]):
                    nh,nspan,nshape=yield from block_model(other)
                    second=yield from ctx.call(PL.register,nshape,reference,pool="cpu")
                    if second is not None and second["iou"]>first_iou and abs(nh-mono)<abs(h-mono):
                        ctx.note("complete block reinspection",h,nh,first_iou,second["iou"])
                        est,h,span,template=other,nh,nspan,nshape
        depth=_push_distal.working_depth(h)
        looks = [k for k in est.info.get("looks", []) if k.get("lab")]
        lab = next((k["lab"] for k in looks if k.get("kind") == "top"), looks[-1]["lab"] if looks else None)
        area = template.area
        T_tc = {"theta": 0.0, "t": np.zeros(2), "c": template.centroid(), "iou": 1.0, "centre": template.centroid()}
        strokes = 0
        search_hint=None
        fresh, lost = True, False  # fresh: T_tc comes from a look and nothing has moved since; lost: the last look did not find it

        selected_pad_frame=None
        def match(f_tgt, e_first):
            """The target: a flat outline on the table (top look), the candidate whose shape matches the object's best."""
            nonlocal selected_pad_frame
            selected_pad_frame=None
            pad, T_tp = None, None
            for k, cand in enumerate(f_tgt[:3]):
                if k == 0 and e_first is not None:
                    e_p = e_first
                else:
                    e_p = yield from S.inspect(ctx, cand, p_tgt + p_obj, looks=("top",), guess_height=FLAT_H, v=0.18)
                vw = [(v.cam, v.mask, v.unknown) for v in (e_p.views if e_p is not None else []) if v.name in ("head", "top")]
                centre = np.nanmedian(ctx.head.mask_points_on_plane(cand.mask, TZ), 0)[:2]
                r=PL.footprint(vw,0.,centre,span=span) if len(vw)>=2 else None
                T=None if r is None else (yield from ctx.call(PL.register,template,r,pool="cpu"))
                wrist_views=[(ctx.wrist_cam(a),ctx.rgb(S.WR[a]).copy()) for a in (0,1)]
                measured=yield from ctx.call(_push_outline.observe,wrist_views,centre,0.,area,None,True,pool="cpu")
                contrast=False
                corroborated=False
                if measured is None and T is not None and T["iou"]>.75:
                    # [src:model] A registered gross silhouette predicts the centre of the corresponding rigid printed shape.
                    body_frame=yield from ctx.call(_push_outline.fit,template,pool="cpu")
                    if body_frame is not None:
                        anchor=PL.apply(T,body_frame["xy"])
                        resolved=yield from ctx.call(_push_print_contrast.observe,wrist_views,anchor,area,pool="cpu")
                        if resolved is not None:
                            allowance=.10*min(body_frame["dims"][:2])  # [src:hand-set] require agreement within a small fraction of the visible width
                            angular=math.atan2(allowance,max(body_frame["dims"][:2]))
                            corroborated=(np.linalg.norm(resolved["xy"]-anchor)<=allowance
                                          and abs(PL.wrap(resolved["angle"]-body_frame["angle"]-T["theta"]))<=angular
                                          and not _push_pad_view.clipped(resolved))
                            if corroborated:
                                measured,contrast=resolved,True
                if measured is None and k==0 and trusted_pair and (T is None or T["iou"]<.65):
                    # [src:measured] A low-contrast print can share its table's chroma but have distinct brightness edges.
                    # Use the alternative only when the normal image and template registration have not resolved the proposed mark.
                    measured=yield from ctx.call(_push_print_contrast.observe,wrist_views,centre,area,pool="cpu")
                    contrast=measured is not None
                if measured is not None:
                    measured=yield from _push_pad_view.remeasure(ctx,measured,area)
                    colour_pad=measured["raster"]
                    appearance=yield from ctx.call(PL.register,template,colour_pad,pool="cpu")
                    if appearance is not None and appearance["iou"]>.72 and (T is None or appearance["iou"]>T["iou"]):
                        r,T=colour_pad,appearance
                        if contrast:ctx.note("printed brightness outline",measured["xy"].tolist(),measured["iou"],appearance["iou"])
                        ctx.note("pad measured at inspection",measured["xy"].tolist(),measured["angle"],appearance["iou"])
                if corroborated and appearance is not None and appearance["iou"]>.72:
                    ctx.note("registered print edges",measured["xy"].tolist(),measured["angle"],measured["iou"],float(np.linalg.norm(measured["xy"]-anchor)))
                elif contrast and r is not colour_pad:measured=None
                if trusted_pair and cand is pairs[0][2] and (T is None or T["iou"]<.65):
                    # [src:measured] Revisit the same detector proposal using its observed colour before changing identity.
                    ref=S.lab_of(image,cand.mask)
                    close,_=yield from S.plane_look(ctx,int(centre[0]>0),centre,0.,p_tgt,0.,span=span,lab_ref=ref,area_ref=area)
                    fresh_fit=None if close is None else (yield from ctx.call(PL.register,template,close,pool="cpu"))
                    if fresh_fit is not None and (T is None or fresh_fit["iou"]>T["iou"]):
                        r,T=close,fresh_fit
                    if T is None or T["iou"]<.65:
                        head_pad=PL.footprint([(ctx.head,cand.mask,None)],0.,centre,span=span)
                        head_fit=yield from ctx.call(PL.register,template,head_pad,pool="cpu")
                        if head_fit is not None and head_fit["iou"]>.82:  # [src:hand-set] require a complete known outline in the fixed camera
                            r,T=head_pad,head_fit
                    ctx.note("paired target revisited",None if T is None else T["iou"])
                if T is None:continue
                ctx.note("target candidate", np.round(centre, 3).tolist(), None if T is None else round(T["iou"], 3))
                if T is not None and (T_tp is None or T["iou"] > T_tp["iou"]):
                    pad, T_tp = r, T
                    selected_pad_frame=measured
                if T_tp is not None and T_tp["iou"] > 0.75:
                    break
            return pad, T_tp

        def uncover():
            """Slide the block towards the centre of the working area and look again."""
            c = template.centroid()
            direction = -c / max(np.linalg.norm(c), template.res)
            delta = direction * max(est.size)  # [src:measured] clear one observed outline width
            stroke = yield from edge_stroke(template, delta, 0.0, uncovering=True)
            if stroke is None:
                return None, []
            stopped,_=yield from guard_motion(ctx,stroke,S.run_stroke(ctx,stroke),h)
            if stopped:
                blocked_faces.append((stroke.start.copy(),stroke.direction.copy()))
                return None,[]
            T_new = yield from _locate(ctx, stroke.arm, c + stroke.direction * stroke.amount,
                                       0.0, stroke.yaw, template, p_obj, h, lab, area)
            if T_new is None:
                return None, []
            yield from S.observe_pose(ctx)
            found = yield from S.see(ctx, p_tgt + p_obj, threshold=0.1)
            c_now, rgb, keep = PL.move_raster(template, T_new).centroid(), ctx.rgb("cam_head"), []
            for f in found:
                q = S.lab_of(rgb, f.mask)
                if not in_reach(f) or float(np.linalg.norm(np.asarray(f.xy)[:2] - c_now)) < 0.04 or (lab is not None and q is not None and S.lab_dist(q, lab) < S.SAME_COLOUR):
                    continue  # out of reach, or the object itself
                if 0.3 * blk.mask.sum() < f.mask.sum() < 4 * blk.mask.sum():
                    keep.append(f)
            hit = {id(f) for w in colour_words(target) for f in S.by_colour(keep, w)}
            return T_new, [f for f in keep if id(f) in hit] + [f for f in keep if id(f) not in hit]

        # [src:model] Estimate the centre of table friction in the measured template frame.
        # A push that yaws left has passed to the right of this centre.
        pressure_body = np.zeros(2)
        linear_overrun = .005  # [src:rl] settled travel beyond the command in paired wrist images of straight exterior strokes
        normal_overrun = .008  # [src:rl] settled overtravel measured in paired wrist views of short exterior normal pushes
        angular_overrun = math.radians(5.5)  # [src:rl] excess yaw seen after small closed-tip corner pushes
        turn_shift_gain = 1.0  # [src:model] update the uniform-support prediction from wrist observations
        staged_turn = False
        follow_corner=False
        crossing_side=None
        crossing_limit=None
        return_side=None
        return_limit=None
        palm_scene=yield from ctx.call(_push_palm.PalmClearance, ctx.head, scene, h, pool="cpu")

        def rot(yaw):
            co, si = math.cos(yaw), math.sin(yaw)
            return np.array([[co, -si], [si, co]])

        def exterior_points(shape):
            c=shape.centroid()
            footprint=shape.points()
            size=np.linalg.norm(footprint-c,axis=1).max()
            span=4*size  # [src:measured] include possible displacement relative to the registered outline
            res=max(.001,span/120)  # [src:hand-set] resolve the clearance around a finger
            cloud=[footprint]
            views=[(ctx.head,ctx.rgb("cam_head"),head_lab,robot_mask(ctx.head,ctx.arms,ctx.q))]
            for arm in (0,1):
                views.append((ctx.wrist_cam(arm),ctx.rgb(S.WR[arm]),lab,S.wrist_self_mask(ctx,arm)))
            for cam,rgb,colour,self_mask in views:
                if colour is None:continue
                raw=S.colour_dist(rgb,colour)<.8*S.SAME_COLOUR  # [src:hand-set] nearby material sharing the object's observed appearance
                low=PL.plane_raster(cam,raw,TZ,c,span,res,self_mask)
                top=PL.plane_raster(cam,raw,TZ+h,c,span,res,self_mask)
                low.img &= low.valid & top.valid & top.img
                pts=low.points()
                if len(pts):cloud.append(pts)
            return np.vstack(cloud)

        def edge_stroke(shape, delta, angle, uncovering=False):
            c = shape.centroid()
            requested_delta = delta
            order = (int(c[0] > 0), int(c[0] <= 0))
            cloud = shape.points() - c
            radius2 = np.mean(np.sum(cloud * cloud, axis=1))  # [src:measured] planar second moment of the visible outline
            distance = np.linalg.norm(delta)
            near = distance <= np.sqrt(radius2)  # [src:model] use gross transport outside one radius of gyration
            turns, slides = [], []
            if abs(angle) > ALIGNED_RAD:
                edges = [e for e in PL.hull_edges(shape)[0] if e.solid > 0.6]  # [src:hand-set] contact a supported face
                for rank in range(len(edges)):
                    opt = PU._turn(edges, c, angle, math.radians(105), rank=rank)  # [src:hand-set] limit one continuous wrist rotation
                    if opt is None:
                        continue
                    n = opt["direction"]
                    lever = float((opt["contact"][0]-c[0])*n[1]-(opt["contact"][1]-c[1])*n[0])
                    # [src:model] A normal force also translates the block. With uniform support the instantaneous
                    # rotation centre is displaced perpendicular to that force by the second moment divided by its lever.
                    opt["centre"] = c + radius2 / lever * np.array([-n[1], n[0]])
                    turns.append(opt)
            corner=None
            if distance<2.2*np.sqrt(radius2) and (distance>ALIGNED_M or follow_corner):
                corner=_push_pivots.plan_corners(shape,delta,angle,radius2,ALIGNED_M,ALIGNED_RAD,turn_shift_gain,1.,follow_corner)
            stage = False
            turn_first = near
            if turns and distance < 3*np.sqrt(radius2):  # [src:model] compensate turn drift in the final neighbourhood
                for opt in turns:
                    pivot=opt["centre"]
                    displacement=(rot(opt["amount"])-np.eye(2))@(c-pivot)
                    opt["shift"]=displacement
                    opt["stage_error"]=np.linalg.norm(delta-turn_shift_gain*opt["shift"])
                turns.sort(key=lambda opt:opt["stage_error"])
                best=turns[0]
                turn_first=staged_turn or best["stage_error"]<=max(ALIGNED_M,0.85*distance)  # [src:hand-set] rotate first if the rotation also advances the footprint
                if not turn_first:
                    delta=delta-turn_shift_gain*best["shift"]
                    distance=np.linalg.norm(delta)
                    stage=True
            if distance > ALIGNED_M:
                axis = delta / distance
                for deg in (0, 30, -30, 60, -60):  # [src:hand-set] other forward faces if a direct push cannot be reached
                    a = math.radians(deg)
                    direction = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]]) @ axis
                    requested = float(direction @ delta)
                    pressure = c + rot(T_tc["theta"]) @ pressure_body
                    opt = PU._nudge(shape, pressure, direction * max(shape.res, requested))
                    if opt is not None:
                        slides.append(opt)
            if depth<3:return None
            exterior=exterior_points(shape)
            if near and distance > ALIGNED_M and abs(angle) <= ALIGNED_RAD and not (uncovering or stage or follow_corner):
                pressure = c + rot(T_tc["theta"]) @ pressure_body
                normal_push = yield from ctx.call(_push_fine_slide.plan, ctx.arms, ctx.q.clone(), shape, pressure, delta, h,
                                                  depth, exterior, blocked_faces, normal_overrun, ALIGNED_M, pool="cpu")
                if normal_push is not None:
                    if normal_push.info.get("one_normal_finish"):
                        ctx.note("single finishing normal",normal_push.amount,normal_push.info["bounded_residual"])
                    ctx.note("short supported normal", normal_push.amount, "next_normal" in normal_push.info, normal_overrun)
                    return normal_push
            route=None
            weak_slides=[]
            if distance>np.sqrt(radius2):
                seen=yield from ctx.call(_push_outline.fit,shape,pool="cpu")
                if seen is not None and seen["iou"]>.88:
                    polygon=_push_outline.corners(seen["dims"])@rot(seen["angle"]).T+seen["xy"]
                    preferred=_push_support.slides(polygon,delta,c+rot(T_tc["theta"])@pressure_body,shape.res)
                    if not uncovering and not stage and turns:
                        route=_push_transport.first_turn(polygon,c,c+rot(T_tc["theta"])@pressure_body,delta,angle,turns,np.sqrt(radius2),shape.res,turn_shift_gain)
                    for action in slides:action["amount"]=min(action["amount"],np.sqrt(radius2))
                    # [src:model] A normal can support the fingers yet point almost across the requested translation.
                    # Try a reachable forward contact before spending a full approach on negligible progress.
                    slides,weak_slides=_push_support.order_progress(preferred,slides,delta,np.sqrt(radius2))
            ranked=(turns+slides) if turn_first else (slides+turns)
            ranked+=weak_slides
            if route is not None:ranked=[route]+ranked
            if corner is not None:
                ranked=[corner]+ranked
            if not uncovering and distance>2*np.sqrt(radius2):
                bounds=np.array([[-REACH_X,REACH_X],REACH_Y])
                ranked,limited=_push_support.next_approach(ranked,shape.points(),c,delta,np.sqrt(radius2),bounds,max(.020,2*PU.FINGER_W))  # [src:model] preserve space behind the next measured exterior edge
                if limited:ctx.note("following exterior approach",limited)
            different=[]
            if crossing_side is not None and distance>2*np.sqrt(radius2):
                expected=rot(T_tc["theta"])@crossing_side
                different=[opt for opt in ranked if opt["kind"]=="translate" and "support_polygon" in opt and opt["direction"]@expected>.90]  # [src:measured] reidentify the planned support side in the new wrist measurement
                if different:
                    ranked=different+[opt for opt in ranked if all(opt is not chosen for chosen in different)]
                    ctx.note("reobserved crossing side",different[0]["direction"].tolist())
            for opt in ranked:
                n=opt["direction"]
                planned_side=any(opt is side for side in different)
                if any(np.linalg.norm(opt["contact"]-p)<2*PU.FINGER_W and n@d>.85 for p,d in blocked_faces):continue
                # [src:calib] Place the leading exterior finger ahead of the closed seam for every edge and either sign of turn.
                profile,sites,_=yield from ctx.call(_push_distal.sites,shape,opt,depth,pool="cpu")
                if all(site is None for site in sites) and planned_side:
                    alternate=yield from ctx.call(_push_crossing.nearby_support,shape,opt,depth,np.sqrt(radius2),pool="cpu")
                    if alternate is not None:
                        opt,profile,sites=alternate
                        if any(np.linalg.norm(opt["contact"]-p)<2*PU.FINGER_W and n@d>.85 for p,d in blocked_faces):continue
                        ctx.note("reobserved shifted exterior face",opt["pressure_shift"],opt["amount"])
                if all(site is None for site in sites):continue
                if planned_side and crossing_limit is not None:
                    opt=dict(opt,amount=min(opt["amount"],crossing_limit))
                rear=max(site@n for site in sites if site is not None)-float(np.min(exterior@n))
                lead=max(.020,rear+PU.FINGER_W)  # [src:model] start the descent outside the full measured outline
                for fraction in (1.0, 0.65, 0.35, 0.18):  # [src:hand-set] shorten an unreachable stroke
                    desired=opt["amount"]*fraction
                    overrun=angular_overrun if opt["kind"]=="turn" else linear_overrun
                    # [src:model] Keep the direction and some travel even if the latest bias estimate exceeds a small correction.
                    command=math.copysign(max(.25*abs(desired),abs(desired)-overrun),desired)
                    stroke = yield from ctx.call(PU.plan_stroke, ctx.arms, ctx.q.clone(), opt["kind"],
                                                 opt["contact"], opt["direction"], command,
                                                 0.0, opt["centre"], order, lead=lead,tip_profile=profile,tip_sites=sites,tip_height=h-depth*.001,palm_clear=palm_scene.clear if planned_side else None,pool="cpu")  # [src:instruction] closed tip
                    if stroke is not None:
                        if stage and stroke.kind=="translate" and not (uncovering or follow_corner):
                            angled = yield from ctx.call(_push_turn_first.plan, ctx.arms, ctx.q.clone(), shape, turns,
                                                        requested_delta, angle, np.sqrt(radius2), angular_overrun,
                                                        turn_shift_gain, exterior, h, depth, blocked_faces, pool="cpu")
                            if angled is not None:
                                ctx.note("turn before staging slide", angled.amount, *angled.info["landmark_errors"])
                                ctx.note("distal exterior contact", angled.kind, angled.amount, depth, angled.info["edge_margin"], False)
                                return angled
                        if ("support_polygon" in opt and not uncovering and not stage and crossing_side is None
                                and palm_scene.near_route(ctx.arms,c,delta,np.sqrt(radius2))):
                            stroke=yield from ctx.call(_push_crossing.prefix,ctx.arms,ctx.q.clone(),shape,polygon,c+rot(T_tc["theta"])@pressure_body,delta,h,depth,opt,stroke,profile,sites,lead,order,np.sqrt(radius2),palm_scene.clear,pool="cpu")
                            if "crossing_side" in stroke.info:
                                ctx.note("early change of supported face",command,stroke.amount,stroke.info["two_push_gain"])
                                if stroke.info.get("following_pressure_shift"):
                                    ctx.note("nearby following exterior face",stroke.info["following_pressure_shift"])
                        if "three_push_gain" in stroke.info:
                            ctx.note("palm-clear three-edge approach",stroke.amount,stroke.info["following_distance"],
                                     stroke.info["after_crossing_distance"],stroke.info["three_push_gain"])
                        if planned_side and return_side is not None and fraction==1.:
                            stroke.info["crossing_side"]=rot(T_tc["theta"])@return_side
                            stroke.info["following_distance"]=return_limit
                            ctx.note("palm-clear return edge",stroke.amount,return_limit)
                        ctx.note("distal exterior contact",stroke.kind,stroke.amount,depth,profile[int(stroke.info["flip"]),4], "support_polygon" in opt)
                        if weak_slides and stroke.kind=="translate":ctx.note("forward slide comparison",len(weak_slides),float(opt["direction"]@delta))
                        if opt is route:ctx.note("transport rotation",route["amount"],route["route_gain"])
                        if uncovering:ctx.note("shielded uncover",stroke.amount)
                        stroke.info["pair_follow"]=opt.get("pair_follow",False)
                        stroke.info["corner_plan"]=opt is corner
                        stroke.info["pivot"] = opt["centre"].tolist()
                        stroke.info["stage"]=stage and stroke.kind=="translate"
                        return stroke
            return None

        if fixed_goal:
            pad=fixed_goal["raster"]
            selected_pad_frame=fixed_goal["frame"]
            T_tp=yield from ctx.call(PL.register,template,pad,pool="cpu")
            ctx.note("reuse printed footprint",None if T_tp is None else T_tp["iou"])
        else:
            pad,T_tp=yield from match(f_tgt,e_first)
        if not fixed_goal and (T_tp is None or T_tp["iou"] < 0.45):
            T_new, f_tgt2 = yield from uncover()
            if T_new is not None:
                T_tc, strokes, fresh = T_new, 1, False
                if f_tgt2:
                    f_tgt = f_tgt2
                    pad, T_tp = yield from match(f_tgt, None)
        if T_tp is None or T_tp["iou"] < 0.45:
            ctx.result["fail"] = "target not found" if not f_tgt else "target shape not matched"
            return False
        ctx.note("goal", {"dtheta_deg": round(math.degrees(T_tp["theta"]), 1), "t": np.round(T_tp["t"], 4).tolist(), "iou": round(T_tp["iou"], 3), "h": round(h, 4),
                          "area_cm2": round(area * 1e4, 1), "lab": lab})
        def look_partial(arm,predicted,angle):
            views=[(ctx.wrist_cam(arm),ctx.rgb(S.WR[arm]).copy(),lab,S.wrist_self_mask(ctx,arm),1.),
                   (ctx.head,ctx.rgb("cam_head").copy(),head_lab,robot_mask(ctx.head,ctx.arms,ctx.q),.5)]  # [src:model] close view has higher metric resolution
            return (yield from ctx.call(_push_track.locate,views,template,predicted,angle,h,pool="cpu"))

        def measure_outline(centre,flat):
            views=[(ctx.wrist_cam(a),ctx.rgb(S.WR[a]).copy()) for a in (0,1)]
            return (yield from ctx.call(_push_outline.observe,views,centre,0. if flat else h,area,lab,flat,pool="cpu"))

        pad_frame=selected_pad_frame
        if pad_frame is None:pad_frame=yield from measure_outline(T_tp["centre"],True)
        if pad_frame is not None:
            ctx.note("measured pad frame",pad_frame["xy"].tolist(),pad_frame["angle"],pad_frame["iou"])
        if not fixed_goal and (pad_frame is not None or T_tp["iou"]>.72):
            # [src:measured] Retain the complete registered target seen before it is covered.
            fixed_goal.update(raster=pad,frame=pad_frame,head_lab=head_lab,last_c=T_tc["centre"].copy())
        dimension_history=[]
        frame_at=None
        frame=None
        def remaining(cur):
            nonlocal frame_at,frame
            coarse=yield from ctx.call(PL.register, cur, pad, PL.wrap(T_tp["theta"] - T_tc["theta"]), math.radians(12.0), pool="cpu")
            if coarse is None or pad_frame is None:return coarse
            if frame_at is not T_tc:
                frame_at=T_tc
                frame=yield from measure_outline(T_tc["centre"],False)
                frame=yield from ctx.call(_push_rigid.update,frame,dimension_history,pool="cpu")
                if frame is not None and frame.get("rigid"):ctx.note("fixed wrist dimensions",frame["dims"].tolist())
            if np.linalg.norm(coarse["t"])>2*math.sqrt(area):return coarse  # [src:measured] use the entire resolved silhouette near the destination
            if frame is None:return coarse
            fine=_push_outline.remaining(cur,frame,pad_frame,coarse)
            if fine is not None:
                fine["silhouette_error"]=float(np.linalg.norm(coarse["t"])),abs(coarse["theta"])
                ctx.note("measured relative outlines",fine["anchor_distance"],fine["theta"],fine["iou"],float(np.linalg.norm(coarse["t"])),coarse["theta"])
            return fine if fine is not None else coarse

        def push_loop():
            nonlocal search_hint,T_tc, strokes, fresh, lost, linear_overrun, normal_overrun, angular_overrun, pressure_body, turn_shift_gain, staged_turn, follow_corner, crossing_side, crossing_limit, return_side, return_limit
            cur = PL.move_raster(template, T_tc)
            goal = yield from remaining(cur)
            if goal is None:
                lost = True
                return False
            c = cur.centroid()
            delta = goal["centre"] - c
            if "anchor_delta" in goal and abs(goal["theta"])<=ALIGNED_RAD:
                # [src:model] With orientation already matched, translate the same reference point used for the visual check.
                delta=goal["anchor_delta"]
            stroke = yield from edge_stroke(cur, delta, PL.wrap(goal["theta"]))
            if stroke is None:
                ctx.note("no reachable exterior stroke")
                return False
            ctx.note("exterior stroke", stroke.kind, stroke.amount, stroke.start.tolist(), stroke.direction.tolist())
            crossing_side=crossing_limit=return_side=return_limit=None
            interrupted=None
            if stroke.kind=="translate":
                radius=np.sqrt(np.mean(np.sum((cur.points()-c)**2,axis=1)))
                motion=_push_watch.run(ctx,stroke,c,T_tc["theta"],goal["centre"],
                    T_tc["theta"]+goal["theta"],radius,h,look_partial,ALIGNED_M,ALIGNED_RAD)
            else:
                motion=S.run_stroke(ctx,stroke)
            stopped,interrupted=yield from guard_motion(ctx,stroke,motion,h)
            if stopped:
                blocked_faces.append((stroke.start.copy(),stroke.direction.copy()))
                tcp=stroke.info.get("withdrawal_tcp_xy")
                if stroke.kind=="translate" and tcp is not None:
                    # [src:calib] Project the leading exterior surface onto the visible straight path.
                    travel=np.clip((tcp-stroke.start)@stroke.direction+stroke.info["pushing_face"],0.,stroke.amount)
                    if travel>outline_radius:
                        search_hint=T_tc["centre"]+travel*stroke.direction
                        ctx.note("interrupted slide search",float(travel),search_hint.tolist())
                # [src:measured] A guarded withdrawal invalidates the block pose. Reinspect the block with the original target.
                lost=False
                fresh=False
                ctx.note("reinspect after guarded withdrawal")
                return True
            strokes += 1
            ctx.result["strokes"] = strokes
            next_side=stroke.info.get("crossing_side")
            if next_side is not None and interrupted is None:
                crossing_side=rot(-T_tc["theta"])@next_side
                crossing_limit=stroke.info.get("following_distance")
                if "after_crossing_side" in stroke.info:
                    return_side=rot(-T_tc["theta"])@stroke.info["after_crossing_side"]
                    return_limit=stroke.info["after_crossing_distance"]
            follow_corner=stroke.info.get("pair_follow",False)
            staged_turn=stroke.info.get("stage",False)
            if stroke.info.get("corner_plan"):
                ctx.note("paired corner",stroke.amount,follow_corner)
            translating = stroke.kind == "translate"
            predicted = c + stroke.direction * stroke.amount if translating else c
            if not translating:
                pivot = np.asarray(stroke.info["pivot"])
                cs, sn = math.cos(stroke.amount), math.sin(stroke.amount)
                predicted = pivot + np.array([[cs, -sn], [sn, cs]]) @ (c - pivot)
            angle = T_tc["theta"] + (0.0 if translating else stroke.amount)
            arm=stroke.arm
            if interrupted is not None:
                predicted,angle=interrupted["centre"],interrupted["theta"]
            result=yield from look_partial(arm,predicted,angle)
            if result is not None:
                ctx.note("partial silhouette",result["iou"],result["margin"],result["centre"].tolist(),result["theta"])
                if np.linalg.norm(result["centre"]-T_tp["centre"])<2.5*ALIGNED_M and abs(PL.wrap(result["theta"]-T_tp["theta"]))<2.5*ALIGNED_RAD:
                    predicted,angle=result["centre"],result["theta"]  # [src:measured] confirm the final alignment by close inspection
                    result=None
            if result is None:
                result = yield from _locate(ctx, stroke.arm, predicted, angle, stroke.yaw, template, p_obj, h, lab, area)
            lost = result is None
            fresh = not lost
            if fresh:
                if translating:
                    along = float((result["centre"] - c) @ stroke.direction)
                    if result["iou"]>.85 and interrupted is None and along>0.:  # [src:hand-set] require a clear settled forward displacement
                        bias=float(np.clip(along-stroke.amount,-PU.FINGER_W,PU.FINGER_W))
                        linear_overrun=.75*linear_overrun+.25*bias  # [src:hand-set] smooth independent settled wrist estimates
                        if stroke.info.get("fine_normal") and not stroke.info.get("one_normal_finish"):
                            normal_overrun = .75*normal_overrun + .25*bias  # [src:measured] keep the short supported response separate
                    if along > PU.FINGER_W:
                        sideways = np.array([-stroke.direction[1], stroke.direction[0]])
                        moment = np.mean(np.sum((cur.points() - c)**2, axis=1))
                        yaw = PL.wrap(result["theta"] - T_tc["theta"])
                        # [src:model] For plane support the lever is radius of gyration squared times yaw per distance.
                        offset = np.clip(moment * yaw / along, -PU.FINGER_W, PU.FINGER_W)
                        pressure_body += 0.5 * offset * (rot(-T_tc["theta"]) @ sideways)  # [src:hand-set] smooth noisy contacts
                        length = np.linalg.norm(pressure_body)
                        if length > PU.FINGER_W:
                            pressure_body *= PU.FINGER_W / length
                    ctx.note("visual push response", along, linear_overrun, pressure_body.tolist())
                else:
                    observed=PL.wrap(result["theta"]-T_tc["theta"])
                    if result["iou"]>.85 and observed*stroke.amount>0 and abs(stroke.amount)<math.radians(30):  # [src:rl] calibrate small turns from clearly registered corner pushes
                        bias=float(np.clip(abs(observed)-abs(stroke.amount),-ALIGNED_RAD,2*ALIGNED_RAD))
                        angular_overrun=.75*angular_overrun+.25*bias  # [src:hand-set] retain the local small-correction response across changes of push direction
                    expect=predicted-c
                    if np.linalg.norm(expect)>PU.FINGER_W and result["iou"]>.8:  # [src:measured] use a clearly resolved shift for updating the physical response
                        gain=float((result["centre"]-c)@expect/(expect@expect))
                        turn_shift_gain=.5*(turn_shift_gain+float(np.clip(gain,.5,2.)))  # [src:hand-set] smooth and bound individual visual measurements
                        ctx.note("observed turn translation",expect.tolist(),(result["centre"]-c).tolist(),turn_shift_gain)
                T_tc = result
                if fixed_goal:fixed_goal["last_c"]=result["centre"].copy()
            return fresh

        def check_now():
            nonlocal search_hint,T_tc, fresh, lost
            if lost:
                return False, "lost"
            if not fresh:
                c = T_tc["centre"] if search_hint is None else search_hint
                search_hint=None
                result = yield from _locate(ctx, int(c[0] > 0), c, T_tc["theta"], 0.0, template, p_obj, h, lab, area)
                if result is None:
                    lost = True
                    return False, "lost"
                T_tc, fresh = result, True
            cur = PL.move_raster(template, T_tc)
            goal = yield from remaining(cur)
            if goal is None:
                return False, "lost"
            c = cur.centroid()
            dth_g = PL.wrap(goal["theta"])
            cg, sg = math.cos(goal["theta"]), math.sin(goal["theta"])
            p_t = np.array([[cg, -sg], [sg, cg]]) @ (c - goal["c"]) + goal["c"] + goal["t"]
            dist = goal.get("anchor_distance",float(np.linalg.norm(p_t-c)))
            left = dist
            done = dist <= ALIGNED_M and abs(dth_g) <= ALIGNED_RAD
            if "anchor_distance" in goal and goal["iou"]>.96:
                allowance=.5*cur.res  # [src:measured] half a template pixel limits a resolved wrist registration
                within_pixel=dist<=ALIGNED_M+allowance and abs(dth_g)<=ALIGNED_RAD+math.atan2(allowance,outline_radius)
                if within_pixel and not done:ctx.note("wrist cell agreement",dist,dth_g,allowance)
                done=bool(done or within_pixel)
            if not done and "silhouette_error" in goal and goal["iou"]>.92:
                # [src:measured] If both the full raster and fitted exterior agree, allow one resolved footprint pixel.
                pixel=cur.res
                shift,turn=goal["silhouette_error"]
                if max(dist,shift)<=ALIGNED_M+pixel and max(abs(dth_g),turn)<=ALIGNED_RAD+math.atan2(pixel,outline_radius):
                    done=True
                    ctx.note("independent outlines agree",dist,dth_g,shift,turn,pixel)
            if (not done and "anchor_distance" not in goal and T_tc.get("border") and not T_tc.get("full_view_tried")
                    and ALIGNED_M<dist<=ALIGNED_M+cur.res and abs(dth_g)<=ALIGNED_RAD):  # [src:measured] a clipped contour cannot settle sub-pixel translation
                T_tc["full_view_tried"]=True
                ctx.note("uncropped recheck attempt",round(dist*1000,2),round(cur.res*1000,2))
                complete=yield from _push_uncropped.measure(ctx,cur,template,T_tc,p_obj,h,lab,area)
                if complete is not None:
                    T_tc=complete
                    if fixed_goal:fixed_goal["last_c"]=complete["centre"].copy()
                    return (yield from check_now())
            ctx.result["aligned"] = bool(done)
            ctx.note("check", {"left_mm": round(1000 * left, 1), "dist_mm": round(1000 * dist, 1), "left_deg": round(math.degrees(dth_g), 1), "done": bool(done)})
            if ctx.shell.hook:  # development: the true pose beside the estimate
                ctx.shell.hook("pose", ctx, {"c": c, "theta": T_tc["theta"]})
            return done, "left"

        def recover_object():
            nonlocal T_tc,fresh,lost
            yield from S.observe_pose(ctx)
            found=yield from S.see(ctx,p_obj,threshold=.2)
            rgb=ctx.rgb("cam_head")
            choices=[]
            for item in found:
                shade=S.lab_of(rgb,item.mask)
                if shade is None or head_lab is None or S.lab_dist(shade,head_lab)>S.SAME_COLOUR:continue
                points=ctx.head.mask_points_on_plane(item.mask,TZ+.5*h)
                if not len(points):continue
                xy=np.nanmedian(points,axis=0)[:2]
                if np.isfinite(xy).all():choices.append((np.linalg.norm(xy-T_tc["centre"]),xy))
            for _,xy in sorted(choices,key=lambda a:a[0])[:2]:
                pose=yield from _locate(ctx,int(xy[0]>0),xy,T_tc["theta"],0.,template,p_obj,h,lab,area)
                if pose is None or pose["iou"]<.78:continue  # [src:hand-set] reidentify the complete moving footprint
                T_tc,fresh,lost=pose,True,False
                if fixed_goal:fixed_goal["last_c"]=pose["centre"].copy()
                ctx.note("recovered block with fixed target",pose["iou"])
                return True
            return False

        def moved():
            nonlocal fresh
            fresh = False

        outline_radius=float(np.linalg.norm(template.points()-template.centroid(),axis=1).max())

        def clear_to_open():
            return _push_home.clear(ctx.arms,ctx.q,T_tc["centre"],outline_radius,TZ+h)

        def from_home():
            nonlocal T_tc,fresh
            views=[(ctx.head,ctx.rgb("cam_head").copy(),head_lab,robot_mask(ctx.head,ctx.arms,ctx.q),1.)]
            pose=yield from ctx.call(_push_track.locate,views,template,T_tc["centre"],T_tc["theta"],h,pool="cpu")
            if pose is None or pose["iou"]<.88 or pose["margin"]<.1:  # [src:hand-set] approach for a wrist check on ambiguous head images
                return False
            T_tc,fresh=pose,True
            done,_=yield from check_now()
            ctx.note("stationary home recheck",bool(done),pose["iou"],pose["margin"])
            return done

        def home_motion():
            return _push_home.return_motion(ctx,T_tc["centre"],outline_radius,TZ+h)
        live.update(loop=push_loop, recover=recover_object,check=check_now, moved=moved,clear=clear_to_open,from_home=from_home,home_motion=home_motion)
        return True

    def check(ctx):
        if not live:
            return False, "setup"
        if state["home"]:
            if (yield from live["from_home"]()):return True,"stable"
            state["home"]=False
            ctx.tg.zero_()
            while float(ctx.grip.max())>.006:  # [src:calib] close at the cleared home pose before leaving for a wrist look
                yield
            live["moved"]()
        return (yield from live["check"]())

    def repair(ctx, what):
        if what=="lost" and fixed_goal and live and (yield from live["recover"]()):return True
        if what in ("setup", "lost") or not live:  # nothing set up, or the object is not found where it should be: start again
            ok = yield from attempt()
            return ok
        while (yield from live["loop"]()):
            done, what = yield from live["check"]()
            if done or what == "lost":
                return True
        return False

    def home(ctx):
        if live:
            live["moved"]()  # the next check looks again before it judges
        # [src:instruction] The alignment check leaves the hands at their observation poses, clear of the block.
        for event in live["home_motion"]():
            state["home"]=live["clear"]()
            if state["home"]:ctx.tg.fill_(1.)  # [src:instruction] release only after both hands clear the observed footprint
            yield event
        state["home"]=live["clear"]()
        if state["home"]:ctx.tg.fill_(1.)  # [src:measured] use the same clear-space joint speed as the approach

    yield from attempt()
    yield from S.work_until_done(ctx, check, repair, home=home)
