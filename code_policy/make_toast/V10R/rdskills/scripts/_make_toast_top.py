"""Seeing a toaster from straight above with a wrist camera: the outline of its top, the openings in it (the slots), the height of
its top, and the lever on its end.

Inputs: wrist RGB images, the cameras' poses (FK x hand-eye), SAM 3 masks for generic words. No asset, mesh, layout or simulator
quantity. Generic priors, written where they are used: a toaster is a box with one or two long openings in its top that run along
its long side; a two-slice toaster with ONE wide opening has a divider down its middle; its lever is a block that rides in a thin
slit on one of its short ends and goes down along that slit.

Why from straight above: a point of the top that lies r from the point under the camera moves by only r / h x dz when the top's
height is wrong by dz (camera h above it), so a slot 3 cm off the camera's foot point is right to a millimetre with the height a
centimetre off; the head camera and low wrist looks see the top obliquely, where the same height error moves the slot by as much.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from .. import seg as SG
from ..cameras import triangulate

BOX_PROMPTS = ("toaster", "box", "rectangular box", "appliance", "device")
OPENING_PROMPTS = ("opening", "slot", "hole")
LEVER_PROMPTS = ("lever", "handle", "knob", "button", "switch")


def _contour(mask):
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cs:
        return None
    c = max(cs, key=cv2.contourArea)
    return c[:, 0, :].astype(np.float64)


def plane_outline(cam, mask, z):
    """The mask's outer outline on the horizontal plane z: (N, 2) xy, or None."""
    c = _contour(mask)
    if c is None or len(c) < 4:
        return None
    P = cam.to_plane(c[:, 0] + 0.5, c[:, 1] + 0.5, z)
    P = P[np.isfinite(P).all(1)][:, :2]
    return P if len(P) >= 4 else None


def rect_of(P):
    """Smallest rectangle around plane points: (centre xy, heading of the long side (rad, in (-pi/2, pi/2]), long, short)."""
    (cx, cy), (w, h), ang = cv2.minAreaRect((np.asarray(P) * 1000.0).astype(np.float32))
    a = math.radians(ang)
    if w < h:
        w, h = h, w
        a += math.pi / 2
    a = (a + math.pi / 2) % math.pi - math.pi / 2
    return np.array([cx, cy]) / 1000.0, a, w / 1000.0, h / 1000.0


def _iou(a, b):
    u = float((a | b).sum())
    return float((a & b).sum()) / u if u else 0.0


def top_masks_job(cam, rgb, self_mask, near_xy, z0, box_prompts=BOX_PROMPTS, open_prompts=OPENING_PROMPTS):
    """One (nearly) top-down wrist image of the toaster. -> dict(box = its mask or None, opens = [(score, mask, prompt)]: SAM 3's
    candidates for openings that lie inside the box's outline) . near_xy / z0: roughly where the toaster's top is (to pick its mask)."""
    seg = SG.segmenter()
    res = seg.many(rgb, list(box_prompts) + list(open_prompts), 0.08, 200)
    u0, v0, d0 = cam.project(np.array([[near_xy[0], near_xy[1], z0]]))
    u0, v0 = float(u0[0]), float(v0[0])
    candidates = []
    for text in box_prompts:
        sc, ms = res[text]
        for s, m in zip(sc, ms):
            if self_mask is not None:
                m = m & ~self_mask
            a = int(m.sum())
            if a < 6000:
                continue
            ys, xs = np.nonzero(m)
            # the toaster is the big thing under the camera: its mask holds (or nearly holds) the aimed point
            d = math.hypot(xs.mean() - u0, ys.mean() - v0)
            if d > 0.3 * math.sqrt(a) + 40:
                continue
            val = float(s) + 0.3 * min(1.0, a / 60000.0) - 0.002 * d
            candidates.append((val, m, text, float(s)))
    if not candidates:
        return {"box": None, "opens": [], "info": {"top": "no box mask"}}
    first = None
    tried = []
    enclosing = []
    openings = [(float(score), mask if self_mask is None else mask & ~self_mask, text)
                for text in open_prompts for score, mask in zip(*res[text])]
    for candidate in sorted(candidates, key=lambda c: -c[0]):
        # [src:hand-set] Skip the same box mask returned under different words, using
        # the opening detector's existing overlap criterion.
        if any(_iou(candidate[1], previous) >= 0.6 for previous in tried):
            continue
        tried.append(candidate[1])
        top = openings_in_box(candidate, openings)
        if first is None:
            first = top
        # [src:common-sense] An appliance mask containing two separate openings is
        # better evidence of the housing than a mask enclosing only one of its slots.
        if top["opens"] and slots_on_plane(cam, top, z0)[2].get("kind") == "two openings":
            # [src:hand-set] Preserve higher-ranked boxes enclosing this one, with the
            # same 90% containment rule as openings_in_box. Two views decide the housing.
            top["enclosing"] = [outer for outer in enclosing if outer["hull"].sum() > top["hull"].sum()
                                and (outer["hull"] & top["hull"]).sum() >= 0.9 * top["hull"].sum()]
            return top
        if top["opens"]:
            enclosing.append(top)
        if len(tried) >= 3:  # [src:hand-set] Inspect up to three distinct masks around the aimed point.
            break
    return first


def openings_in_box(best, openings):
    box = best[1]
    hull = np.zeros_like(box, dtype=np.uint8)
    c = _contour(box)
    cv2.fillPoly(hull, [cv2.convexHull(c.astype(np.int32))], 1)
    hull = hull.astype(bool)
    area = float(hull.sum())
    opens = []
    for score, mask, text in openings:
        a = float(mask.sum())
        if a < 250 or a > 0.7 * area:
            continue
        if float((mask & hull).sum()) >= 0.9 * a:
            opens.append((score, mask, text))
    opens.sort(key=lambda o: -o[0])
    return {"box": box, "hull": hull, "opens": opens, "info": {"box_prompt": best[2], "box_score": round(best[3], 3), "n_open": len(opens)}}


def _raster(polys, origin, res, n):
    g = np.zeros((n, n), np.uint8)
    for P in polys:
        if P is None or len(P) < 3:
            continue
        q = np.round((P - origin) / res).astype(np.int32)
        cv2.fillPoly(g, [q], 1)
    return g.astype(bool)


def rim_sweep(views, z0, span=0.05, step=0.002, res=0.001, size=0.36):
    """The height of the plane the openings lie in (the toaster's top): where the openings seen from two (or more) wrist views fall
    on top of each other (a plane sweep; at a wrong height each view's openings shift along its own line of sight).
    views: [(cam, [opening masks])]. -> (z, mean IoU there, IoU at z0)."""
    views = [(cam, ms) for cam, ms in views if ms]
    if len(views) < 2:
        return z0, 0.0, 0.0
    n = int(size / res)

    def score(z):
        polys = [[plane_outline(cam, m, z) for m in ms] for cam, ms in views]
        pts = [p for ps in polys for p in ps if p is not None]
        if not pts:
            return 0.0
        origin = np.concatenate(pts).mean(0) - 0.5 * size
        gs = [_raster(ps, origin, res, n) for ps in polys]
        vals = [_iou(gs[0], g) for g in gs[1:]]
        return float(np.mean(vals))

    zs = np.arange(z0 - span, z0 + span + 1e-9, step)
    vals = [score(float(z)) for z in zs]
    k = int(np.argmax(vals))
    zf = np.arange(zs[k] - step, zs[k] + step + 1e-9, 0.0005)
    vf = [score(float(z)) for z in zf]
    j = int(np.argmax(vf))
    return float(zf[j]), float(vf[j]), score(z0)


def housing_overlap(cam_a, first, cam_b, second, height):
    """Projected housing rectangles should coincide at the measured opening height."""
    rectangles = []
    for cam, top in ((cam_a, first), (cam_b, second)):
        outline = plane_outline(cam, top["hull"], height)
        if outline is None:
            return 0.0
        rect = cv2.minAreaRect(outline.astype(np.float32))
        rectangles.append(cv2.boxPoints(rect))
    a, b = rectangles
    overlap = max(0.0, float(cv2.intersectConvexConvex(a, b)[0]))
    union = cv2.contourArea(a) + cv2.contourArea(b) - overlap
    return min(1.0, overlap / union) if union > 0 else 0.0


def stereo_housing(cam_a, first, cam_b, second, z0):
    """Compare slot and housing registration across the two observed camera positions."""
    def compare(a, b, need_housing=True):
        # [src:hand-set] Preserve the deployed rim sweep's six best openings, 9 cm search
        # radius and 3 mm coarse spacing for every proposed housing.
        views = [(cam_a, [o[1] for o in a["opens"][:6]]), (cam_b, [o[1] for o in b["opens"][:6]])]
        z, apertures, _ = rim_sweep(views, z0, 0.09, 0.003)
        housing = housing_overlap(cam_a, a, cam_b, b, z) if need_housing else None
        return z, apertures, housing

    if not first.get("enclosing") and not second.get("enclosing"):
        z, opening_iou, _ = compare(first, second, False)
        return first, z, opening_iou
    z, opening_iou, box_iou = compare(first, second)
    best = min(opening_iou, box_iou)
    answer = first, z, opening_iou
    for a in [first, *first.get("enclosing", ())]:
        for b in [second, *second.get("enclosing", ())]:
            if a is first and b is second:
                continue
            height, openings, boxes = compare(a, b)
            if openings <= opening_iou or boxes <= box_iou or min(openings, boxes) <= best:
                continue
            # An enclosed box and a rim can look similar in one image. Require an actual
            # pair of openings or a shared divided opening in both larger-housing views.
            kinds = [slots_on_plane(cam, top, height)[2].get("kind")
                     for cam, top in ((cam_a, a), (cam_b, b))]
            if all(k in ("two openings", "one wide opening, halves") for k in kinds):
                best = min(openings, boxes)
                answer = a, height, openings
    return answer


def slots_on_plane(cam, top, z):
    """The two slots of a toaster from its top view (top_masks_job) on the plane z of its top.
    -> (slots [dict(c (3,), d (3,) unit, half, wide)], box (centre xy, heading, long, short) or None, info)."""
    if top.get("box") is None:
        return [], None, {"slots": "no box"}
    Pb = plane_outline(cam, top["hull"], z)
    if Pb is None:
        return [], None, {"slots": "no outline"}
    bc, yaw, lo, sh = rect_of(Pb)
    ax = np.array([math.cos(yaw), math.sin(yaw)])
    nr = np.array([-ax[1], ax[0]])
    cands = []
    for s, m, text in top["opens"]:
        P = plane_outline(cam, m, z)
        if P is None:
            continue
        al, ac = (P - bc) @ ax, (P - bc) @ nr
        a0, a1, c0, c1 = float(al.min()), float(al.max()), float(ac.min()), float(ac.max())
        length, width = a1 - a0, c1 - c0
        if length < 0.06 or length > lo + 0.01 or width < 0.008:
            continue
        cands.append(dict(score=s, mask=m, prompt=text, a=0.5 * (a0 + a1), c=0.5 * (c0 + c1), length=length, width=width))
    # one physical opening found under several words: keep the best-scored mask of each
    keep = []
    for cnd in cands:
        if all(_iou(cnd["mask"], k["mask"]) < 0.6 for k in keep):
            keep.append(cnd)
    narrow = [k for k in keep if k["width"] <= 0.05 and k["length"] >= 1.5 * k["width"]]
    wide = [k for k in keep if k["width"] > 0.05]
    info = {"box": [round(float(bc[0]), 4), round(float(bc[1]), 4), round(math.degrees(yaw), 1), round(lo, 4), round(sh, 4)],
            "narrow": [(round(k["score"], 2), round(1000 * k["length"]), round(1000 * k["width"]), round(1000 * k["c"])) for k in narrow[:4]],
            "wide": [(round(k["score"], 2), round(1000 * k["length"]), round(1000 * k["width"]), round(1000 * k["c"])) for k in wide[:2]]}
    chosen = None
    best = None
    for i in range(len(narrow)):
        for j in range(i + 1, len(narrow)):
            p, q = narrow[i], narrow[j]
            if not (0.02 <= abs(p["c"] - q["c"]) <= 0.10) or abs(p["a"] - q["a"]) > 0.03:
                continue
            if abs(p["c"] - q["c"]) < 0.5 * (p["width"] + q["width"]) - 0.003:  # overlapping across: the same opening twice
                continue
            val = p["score"] + q["score"]
            if best is None or val > best[0]:
                best = (val, p, q)
    if best is not None and wide:
        # a pair of narrow masks INSIDE a wide opening that SAM 3 is surer of: the pair are pieces of that one opening (its two halves
        # beside the divider, often cut short), so the wide opening's own outline is the better measurement
        w = wide[0]
        inside = all(abs(k["c"] - w["c"]) < 0.5 * w["width"] for k in best[1:])
        if inside and w["score"] > min(best[1]["score"], best[2]["score"]):
            best = None
    if best is not None:
        chosen = [dict(a=k["a"], c=k["c"], length=k["length"], width=k["width"]) for k in best[1:]]
        info["kind"] = "two openings"
    elif wide:
        w = wide[0]
        # ONE opening as wide as two slots: a two-slice toaster with a divider down its middle; each half is a slot
        chosen = [dict(a=w["a"], c=w["c"] + sgn * 0.25 * w["width"], length=w["length"], width=0.5 * w["width"]) for sgn in (-1.0, 1.0)]
        info["kind"] = "one wide opening, halves"
    elif narrow:
        p = narrow[0]
        chosen = [dict(a=p["a"], c=p["c"], length=p["length"], width=p["width"])]
        if abs(p["c"]) > 0.012:  # a two-slice toaster is symmetric about its middle line: the other slot mirrors the one that was seen
            chosen.append(dict(a=p["a"], c=-p["c"], length=p["length"], width=p["width"]))
            info["kind"] = "one opening, mirrored"
        else:
            info["kind"] = "one opening"
    if not chosen:
        info["kind"] = None
        return [], (bc, yaw, lo, sh), info
    slots = []
    for k in chosen:
        xy = bc + k["a"] * ax + k["c"] * nr
        slots.append(dict(c=np.array([xy[0], xy[1], z]), d=np.array([ax[0], ax[1], 0.0]), half=0.5 * k["length"], wide=k["width"]))
    return slots, (bc, yaw, lo, sh), info


# ---------------------------------------------------------------------- the lever


def _shape(m):
    """(centroid u, v; long, short extents in px; unit long direction) of a mask."""
    ys, xs = np.nonzero(m)
    P = np.stack((xs, ys), 1).astype(np.float64)
    c = P.mean(0)
    if len(P) < 5:
        return c, 1.0, 1.0, np.array([1.0, 0.0])
    w, V = np.linalg.eigh(np.cov((P - c).T))
    d = V[:, 1]
    lo = float(np.ptp((P - c) @ d)) + 1.0
    sh = float(np.ptp((P - c) @ V[:, 0])) + 1.0
    return c, lo, sh, d


def side_housing(cam, rgb, self_mask, region, prompts, dist):
    """Use the visible housing in this side view when the top outline cropped its handle."""
    # [src:hand-set] Side-view segmentation keeps weak housing proposals above .08 and 25 pixels.
    masks = SG.segmenter().many(rgb, list(BOX_PROMPTS) + list(prompts), 0.08, 25)
    best, best_value = None, -1.0
    for word in BOX_PROMPTS:
        scores, candidates = masks[word]
        for score, mask in zip(scores, candidates):
            mask = mask & ~self_mask
            contour = _contour(mask)
            if contour is None:
                continue
            hull = np.zeros(mask.shape, np.uint8)
            cv2.fillConvexPoly(hull, cv2.convexHull(contour.astype(np.int32)), 1)
            hull = hull.astype(bool)
            overlap = (region & hull).sum()
            # [src:common-sense] The body must enclose most of the previously measured inner top.
            if overlap < 0.6 * region.sum() or overlap < 0.12 * hull.sum():
                continue
            value = float(score) + float(overlap / max(region.sum(), 1))
            if value > best_value:
                best, best_value = hull, value
    if best is None:
        return None
    body = _lever_shapes(cam, rgb, self_mask, best, prompts, dist, masks)
    return best, body


def visible_end(box, ax, z, views):
    """Bound the housing at knob height by the two measured side-view silhouettes."""
    bc, _, length, _ = box
    # [src:measured] Search in units of the observed top length out from its centre.
    offsets = np.linspace(0., 2. * length, 161)
    xy = np.asarray(bc) + offsets[:, None] * ax
    points = np.column_stack((xy, np.full(len(xy), z)))
    inside = np.ones(len(points), dtype=bool)
    for cam, mask in views:
        u, v, depth = cam.project(points)
        px, py = np.floor(u).astype(int), np.floor(v).astype(int)
        valid = (depth > 0.) & (px >= 0) & (px < mask.shape[1]) & (py >= 0) & (py < mask.shape[0])
        occupied = np.zeros(len(points), dtype=bool)
        occupied[valid] = mask[py[valid], px[valid]]
        inside &= occupied
    if not inside[0] or inside[-1]:
        return None
    index = int(np.flatnonzero(~inside)[0]) - 1
    return xy[index] if index > 0 else None


def lever_view_job(cam, rgb, self_mask, region, prompts=LEVER_PROMPTS, dist=0.2):
    """A close wrist look at the toaster's end: what there could be the lever's knob. A lever is a block (a knob, a bar) that rides
    in one or two thin slits: of SAM 3's small candidates on the toaster, the long thin ones are the slits; every other candidate
    is kept with its support (the summed scores of the words that found it) and whether it touches a slit (a dial or a button
    elsewhere on the same face does not). Which one it is, is decided in 3-D from two looks (lever_point).
    -> dict(cands = [dict(uv, support, on, first, px)], slit = its two ends in the image or None, info).
    region: mask of where the toaster is in this image (or None); dist: about how far the camera is from the end (m)."""
    seg = SG.segmenter()
    res = seg.many(rgb, list(prompts), 0.08, 25)
    return _lever_shapes(cam, rgb, self_mask, region, prompts, dist, res)


def _lever_shapes(cam, rgb, self_mask, region, prompts, dist, res):
    H, W = rgb.shape[:2]
    near = None
    if region is not None and region.any():
        near = cv2.dilate(region.astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool)
    area_t = float(region.sum()) if region is not None and region.any() else float(H * W) * 0.3
    cands = []
    for text in prompts:
        sc, ms = res[text]
        for s, m in zip(sc, ms):
            if self_mask is not None:
                m = m & ~self_mask
            a = float(m.sum())
            if a < 25 or a > 0.12 * area_t:
                continue
            if near is not None and float((m & near).sum()) < 0.8 * a:
                continue
            c, lo, sh, d = _shape(m)
            cands.append(dict(score=float(s), mask=m, prompt=text, c=c, long=lo, short=sh, d=d, area=a))
    if not cands:
        return {"cands": [], "slit": None, "info": {"lever": "no candidates"}}
    # a slit is long and THIN (a few mm): a bar-shaped knob seen from above is long too, but a centimetre or two across
    slit_px = 0.008 * float(cam.K[0]) / max(dist, 0.05)
    for k in cands:
        k["thin"] = bool(k["long"] >= 4.0 * k["short"] and k["long"] >= 25 and k["short"] <= slit_px)
    thin = [k for k in cands if k["thin"]]
    info = {"n": len(cands), "thin": len(thin)}
    slit, slit_mask, d_slit = None, None, None
    if thin:
        t0 = max(thin, key=lambda k: k["long"] * (0.5 + k["score"]))
        d_slit = t0["d"]
        grp = [k for k in thin if abs(float(k["d"] @ d_slit)) > 0.94]
        slit_mask = np.zeros((H, W), bool)
        for k in grp:
            slit_mask |= k["mask"]
        ys, xs = np.nonzero(slit_mask)
        P = np.stack((xs, ys), 1).astype(np.float64)
        c = P.mean(0)
        t = (P - c) @ d_slit
        slit = (c + float(np.percentile(t, 1)) * d_slit, c + float(np.percentile(t, 99)) * d_slit)
    # what can be the knob: anything that is not itself a slit (compact, or long but lying across the slits)
    blobs = [k for k in cands if k["area"] >= 60 and (not k["thin"] or (d_slit is not None and abs(float(k["d"] @ d_slit)) < 0.5))]
    info["blob"] = len(blobs)
    groups = []  # the same thing found under several words: one group, its support the sum of their scores
    for k in sorted(blobs, key=lambda k: -k["score"]):
        for g in groups:
            if _iou(k["mask"], g["mask"]) > 0.5:
                g["support"] += k["score"]
                g["words"].add(k["prompt"])
                break
        else:
            groups.append(dict(mask=k["mask"], c=k["c"], long=k["long"], short=k["short"], support=k["score"], words={k["prompt"]}))
    if slit_mask is not None and groups:
        fat = cv2.dilate(slit_mask.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
        for g in groups:
            g["on"] = bool((g["mask"] & fat).any())
    out = []
    for g in groups:
        out.append(dict(uv=(float(g["c"][0]) + 0.5, float(g["c"][1]) + 0.5), support=float(g["support"]), on=bool(g.get("on", False)),
                        first=prompts[0] in g["words"], px=(round(float(g["long"])), round(float(g["short"])))))
    out.sort(key=lambda g: -(g["support"] + (1.0 if g["on"] else 0.0)))
    info["on_slit"] = sum(1 for g in out if g["on"])
    out_slit = None if slit is None else ((float(slit[0][0]) + 0.5, float(slit[0][1]) + 0.5), (float(slit[1][0]) + 0.5, float(slit[1][1]) + 0.5))
    return {"cands": out[:12], "slit": out_slit, "info": info}


def lever_point(cam0, v0, cam1, v1, end_xy, ax, side_half, z_top, z_table, max_rms=0.0025):
    """The knob in 3-D from two close looks at the toaster's end (lever_view_job each). A candidate of one look and one of the
    other are the same thing if their rays meet, the meeting point lies on the end face (near the end's plane, between the table
    and the top, within the box's width) and the thing is the same size in both looks; each candidate is matched to one partner
    only (the best supported of those its ray meets). Of these things the knob is one of the well supported (the summed scores of the
    words that found it, half as much again for each look in which it touches a slit), and among those the highest: a lever
    rests at the top of its travel, a dial or a button on the same end sits lower.
    end_xy: the middle of the box's end; ax: unit xy pointing out of that end. -> (point or None, info)."""
    ax = np.asarray(ax, dtype=np.float64)[:2]
    sd = np.array([-ax[1], ax[0]])
    f0, f1 = float(cam0.K[0]), float(cam1.K[0])
    # a lever at rest is up: in the upper two thirds of the end (it has its whole travel below it); feet and dials near the table are not it
    z_lo, z_hi = z_table + 0.35 * (z_top - z_table), z_top - 0.012
    side_max = 0.6 * side_half + 0.005  # and it is not out at a corner of the end (a foot, a dial, a cable are)
    cands = {}
    for i, a in enumerate((v0 or {}).get("cands", [])):
        for k, b in enumerate((v1 or {}).get("cands", [])):
            P, r = triangulate([cam0, cam1], [a["uv"], b["uv"]])
            s0 = a["px"][0] * float(np.linalg.norm(P - cam0.pos)) / f0  # its long side in metres, as each look has it
            s1 = b["px"][0] * float(np.linalg.norm(P - cam1.pos)) / f1
            # a big knob (a bar) shows different faces to the two looks, so the middles of its two masks are not quite the same
            # point: the rays may miss each other by a little of its size
            if r > max(max_rms, 0.08 * min(s0, s1)):
                continue
            d = P[:2] - np.asarray(end_xy)
            if not (-0.05 <= float(d @ ax) <= 0.05 and abs(float(d @ sd)) <= side_max and z_lo <= P[2] <= z_hi):
                continue
            if max(s0, s1) > 1.7 * min(s0, s1):
                continue
            both = int(a["on"]) + int(b["on"])
            cands[(i, k)] = dict(P=P, rms=r, both=both, support=a["support"] + b["support"], val=(a["support"] + b["support"]) * (1.0 + 0.5 * both),
                                 px=(a["px"], b["px"]), size=0.5 * (s0 + s1))
    # one partner each: the best supported of those its ray meets (a poorly supported mask whose ray happens to pass nearer
    # must not take a well supported candidate's place)
    pairs = [c for (i, k), c in cands.items()
             if c["val"] >= max(q["val"] for (i2, k2), q in cands.items() if i2 == i) - 1e-9
             and c["val"] >= max(q["val"] for (i2, k2), q in cands.items() if k2 == k) - 1e-9]
    info = {"pairs": len(pairs)}
    if pairs:
        best = max(p["val"] for p in pairs)
        pool = [p for p in pairs if p["val"] >= 0.5 * best]
        top = max(pool, key=lambda p: p["P"][2])
        info.update(how="two looks", rms_mm=round(1000 * top["rms"], 1), on_slit=top["both"], support=round(top["support"], 2), of=len(pool),
                    size_mm=round(1000 * top["size"]), px=top["px"])
        return top["P"], info
    # one look only (or no pair met): its best candidate's ray where it passes the end's plane, a finger's width outside it
    for cam, v in ((cam0, v0), (cam1, v1)):
        for a in (v or {}).get("cands", [])[:4]:
            o = np.asarray(cam.pos, dtype=np.float64)
            d = np.asarray(cam.rays(*a["uv"]), dtype=np.float64).reshape(3)
            den = float(d[:2] @ ax)
            if abs(den) < 1e-6:
                continue
            t = float((np.asarray(end_xy) + 0.008 * ax - o[:2]) @ ax) / den
            P = o + t * d
            dd = P[:2] - np.asarray(end_xy)
            if t > 0 and abs(float(dd @ sd)) <= side_max and z_lo <= P[2] <= z_hi:
                info.update(how="one look on the end's plane", on_slit=int(a["on"]), support=round(a["support"], 2))
                return P, info
    return None, info


def box_region(cam, box, z_top, z_low, shape):
    """The image region of an upright box (centre xy, heading, long, short) between two heights: the convex outline of its corners."""
    bc, yaw, lo, sh = box
    ax = np.array([math.cos(yaw), math.sin(yaw)])
    nr = np.array([-ax[1], ax[0]])
    C = []
    for z in (z_top, z_low):
        for sa in (-0.5, 0.5):
            for sb in (-0.5, 0.5):
                xy = np.asarray(bc) + sa * lo * ax + sb * sh * nr
                C.append([xy[0], xy[1], z])
    u, v, d = cam.project(np.array(C))
    m = np.zeros(shape, np.uint8)
    if (d > 0.02).all():
        cv2.fillConvexPoly(m, cv2.convexHull(np.round(np.stack((u, v), 1)).astype(np.int32)), 1)
    return m.astype(bool)
