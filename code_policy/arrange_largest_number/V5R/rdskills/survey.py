"""Everything on the table measured at once: one head image plus the wrist images the arms have at that moment (and any closer looks).

survey(): at the observation pose the head camera sees the whole table and each wrist camera looks over its own half from the robot's
side (low, ~25-40 deg down). One GPU job (survey_job): SAM 3 masks for the prompts in all images (_masks: composites over several
things dropped); each head mask is paired with its mask in each wrist image (_pair: projection of the head cone, one-to-one, colour
must agree; closer looks are paired with the first-stage hulls); a visual hull per thing from those views (objects.from_views:
footprint centre, long / short side, yaw); the height from what the untruncated low views each need (_robust_height: the median, so one
wrongly paired view does not lift it); the median colour of the head mask; monocular depth rescaled to the calibrated table gives the
height of what no wrist view bounds. -> [Piece] (piece_of).
grab(): the images the arms see now, to feed survey(shots=...) with more views. side_look_plan / top_look_plan / look_plans: two extra
looks per arm (low side views of given points, then near top-down views over the arm's own things). prompts_for: SAM 3 prompts from
an instruction's object phrase. obstacle_points: the hulls as arm-clearance points.

Merged 2026-11-10 from acct2-build_tower's `_build_tower_see.py`, unchanged, after its held-out validation (20/20; heights of 3-4 cm
blocks to about 1 mm against development truth). The part of that file that names the tower's pieces (roles) stays with the task.
No mesh, no asset size, no layout fact.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import os

import numpy as np

from . import calib, objects as O, seg as SG
from . import skills as S
from .cameras import robot_mask
from .hull import View

TZ = calib.TABLE_Z
MONO = os.environ.get("RDSK_MONO", "da2")
HEAD_THR = float(os.environ.get("RDSK_BT_HEAD_THR", 0.7))  # held-out: every piece 0.94-0.97, table planks / room parts <= 0.62
WRIST_THR = float(os.environ.get("RDSK_BT_WRIST_THR", 0.3))


@dataclass
class Piece:
    xy: np.ndarray  # footprint centre
    yaw: float  # heading of the long side, modulo pi
    long: float
    short: float
    h: float  # top above the table
    h_src: str
    lab: np.ndarray | None
    score: float
    prompt: str
    mask: np.ndarray  # head-image mask
    est: object = None
    nv: int = 0  # wrist views used
    role: str = ""
    name: str = ""
    info: dict = field(default_factory=dict)

    def brief(self):
        return {"name": self.name or self.role, "xy": [round(float(self.xy[0]), 3), round(float(self.xy[1]), 3)], "yaw": round(math.degrees(self.yaw), 1),
                "size": [round(self.long, 3), round(self.short, 3), round(self.h, 3)], "h_src": self.h_src, "nv": self.nv,
                "lab": None if self.lab is None else [int(v) for v in self.lab], "sam": round(self.score, 2), "needs": self.info.get("needs"),
                "pair": self.info.get("pair"), "outline": self.info.get("outline")}


def prompts_for(what):
    """SAM 3 prompts from the instruction's object phrase ('the wooden blocks and wooden boards'): each noun phrase in the singular,
    then its head noun."""
    parts = [p.strip() for p in str(what).replace(",", " and ").split(" and ") if p.strip()]
    out = []
    for p in parts:
        w = [x for x in p.lower().split() if x not in ("the", "a", "an", "some", "all", "of")]
        if not w:
            continue
        w[-1] = w[-1][:-1] if w[-1].endswith("s") and not w[-1].endswith("ss") else w[-1]
        for t in (" ".join(w), w[-1]):
            if t not in out:
                out.append(t)
    return out or ["block"]


# ---------------------------------------------------------------------- job (worker thread)


def _border(m, px=2):
    return bool(m[:px].any() or m[-px:].any() or m[:, :px].any() or m[:, -px:].any())


def _masks(seg, cam, rgb, prompts, exclude, threshold, on_table, min_area=60, max_area=60000):
    """[(score, mask, prompt)] best first: masks for all prompts, minus the excluded pixels; composites (one mask covering two or more
    others that do not overlap each other) are dropped before the overlap de-duplication keeps the best of each object."""
    res = seg.many(rgb, list(prompts), threshold, min_area)
    cands = []
    for text in prompts:
        sc, ms = res[text]
        for s, m in zip(sc, ms):
            if exclude is not None:
                m = m & ~exclude
            a = int(m.sum())
            if a < min_area or a > max_area:
                continue
            if on_table and not SG.on_table(cam, m)[0]:
                continue
            cands.append((float(s), m, text))
    keep = []
    for i, (s, m, t) in enumerate(cands):
        a = m.sum()
        parts = [c[1] for j, c in enumerate(cands) if j != i and c[1].sum() < 0.8 * a and (c[1] & m).sum() > 0.8 * c[1].sum()]
        disjoint = []
        for p in sorted(parts, key=lambda p: -p.sum()):
            if all((p & q).sum() < 0.2 * min(p.sum(), q.sum()) for q in disjoint):
                disjoint.append(p)
        if len(disjoint) >= 2 and sum(int((p & m).sum()) for p in disjoint) > 0.7 * a:
            continue  # a mask over several things
        keep.append((s, m, t))
    keep.sort(key=lambda c: -c[0])
    return SG.dedup(keep, overlap=0.6)


def _mono(cam, rgb, masks, exclude, name):
    if not name:
        return None
    try:
        from . import depth as D

        raw = D.mono(name).raw(rgb, cam)
        tm = D.bare_table_mask(cam, masks, exclude)
        if tm.sum() < 2000:
            return None
        a, b, _ = D.table_fit(raw, cam, tm)
        return a * raw + b
    except Exception as ex:  # coarse heights fall back to the hull / a prior
        print(f"[tower] monocular depth unavailable: {ex!r}", flush=True)
        return None


def _cdist(l1, l2):
    """Colour distance (OpenCV Lab, lightness at a third: shading changes it most)."""
    if l1 is None or l2 is None:
        return 0.0
    return float(np.sqrt(((l1[0] - l2[0]) / 3.0) ** 2 + (l1[1] - l2[1]) ** 2 + (l1[2] - l2[2]) ** 2))


COLOUR_MAX = float(os.environ.get("RDSK_BT_COLOUR_MAX", 30.0))  # a wrist mask of another colour is another thing
# a close look's mask must cover this share of the piece's projected stage-1 outline (dilated, and the stage-1 outline is ~1 cm too big):
# a mask of only a part of a board seen at a look's edge carved the board's hull down to 3 mm (held-out s104)
STAGE2_COVER = float(os.environ.get("RDSK_BT_STAGE2_COVER", 0.4))


def _pair(items, regions, wc, wlabs, cam, shape, self_mask, name, min_cover=0.1):
    """One-to-one pairing of head pieces with masks in one wrist image: the projection of each piece's current shape (`regions`: points)
    against each wrist mask, IoU decides (at least 60 % of the wrist mask inside the projection), and the mask's colour must match the
    piece's colour in the head image (a nearer block in front of a flat piece covers its projection too). -> {item: (View, info)}."""
    pairs = []
    for i, it in enumerate(items):
        region = O.cone_region(cam, regions[i], shape, dilate=3)
        ra = int(region.sum())
        if ra < 20:
            continue
        for j, (s, m, _) in enumerate(wc):
            a = int(m.sum())
            inter = int((m & region).sum())
            if a == 0 or inter < 0.6 * a:
                continue
            dc = _cdist(it["lab"], wlabs[j])
            if dc > COLOUR_MAX or inter < min_cover * ra:  # another colour; or only a part of what should be seen (it would carve the rest away)
                continue
            iou = inter / float(a + ra - inter)
            pairs.append((iou * (0.7 + 0.3 * s) * math.exp(-dc / 40.0), i, j, dc))
    pairs.sort(key=lambda p: -p[0])
    used_i, used_j, out = set(), set(), {}
    for val, i, j, dc in pairs:
        if i in used_i or j in used_j or val < 0.1:
            continue
        used_i.add(i)
        used_j.add(j)
        m = wc[j][1]
        unk = O.occluders(cam, wc, m, self_mask)
        out[i] = (View(cam, m, unk, dilate=2, name=name, unknown_near=0.07, truncated=_border(m)), (round(val, 3), round(dc, 1)))
    return out


def _robust_height(est, views, max_elev=42.0):
    """The hull's height from the low views' own needs (hull.tighten_top takes the largest; one wrongly paired view then lifts it): the
    median of what the untruncated low views (<= max_elev deg down) each need. -> (height or None, {view: need})."""
    from .hull import view_elevation

    tinfo = est.info.get("tighten") or {}
    elev = {v.name: view_elevation(v.cam) for v in views}
    trunc = {v.name: v.truncated for v in views}
    needs = {n: d["need"] for n, d in tinfo.items() if "need" in d}
    low = [h for n, h in needs.items() if elev.get(n, 90.0) <= max_elev and not trunc.get(n, False) and tinfo[n].get("covered", 0) >= 0.95]
    return (float(np.median(low)) if low else None), {n: round(h, 4) for n, h in needs.items()}


RES2 = float(os.environ.get("RDSK_BT_RES2", 0.0015))  # voxel size of the final hulls (heights come in steps of it)


def survey_job(head, rgb_h, excl_h, wrists, prompts, mono_name=MONO, res=0.0025, head_thr=HEAD_THR, wrist_thr=WRIST_THR, res2=RES2):
    """-> list of dicts (one per thing on the table): est (hull Estimate over all views), est1 (head + observation-pose views only), mask
    (head), score, prompt, h_mono, lab, views used, pairing info, robust height."""
    seg = SG.segmenter()
    hc = _masks(seg, head, rgb_h, prompts, excl_h, head_thr, True)
    depth = _mono(head, rgb_h, [c[1] for c in hc], excl_h, mono_name)
    items = []
    for s, m, text in hc:
        h_mono = None
        if depth is not None:
            e = O.from_depth(head, m, depth)
            if e.ok and np.isfinite(e.height):
                h_mono = float(e.height)
        cut = min(0.15, h_mono + 0.01) if h_mono else 0.06
        items.append({"score": s, "mask": m, "prompt": text, "h_mono": h_mono, "coarse": O.from_head(head, m, height=cut, res=0.004),
                      "lab": S.lab_of(rgb_h, m), "views": [View(head, m, None, dilate=1, name="head")], "pair": {}})
    W = []
    for cam, rgb, self_mask, name in wrists:
        wc = _masks(seg, cam, rgb, prompts, self_mask, wrist_thr, False, min_area=40, max_area=150000)
        W.append((cam, rgb, self_mask, name, wc, [S.lab_of(rgb, c[1]) for c in wc]))
    # stage 1: the observation-pose views (the whole table at once), paired with the head cones; stage 2: the closer looks, paired with
    # the stage-1 hulls (much tighter than a head cone)
    for stage in (1, 2):
        regions = []
        for it in items:
            e1 = it.get("est1")
            regions.append(e1.points if (stage == 2 and e1 is not None and e1.ok) else it["coarse"].points)
        for cam, rgb, self_mask, name, wc, wlabs in W:
            if (stage == 1) != name.endswith("_obs"):
                continue
            for i, (v, val) in _pair(items, regions, wc, wlabs, cam, rgb.shape, self_mask, name, min_cover=0.1 if stage == 1 else STAGE2_COVER).items():
                items[i]["views"].append(v)
                items[i]["pair"][name] = val
        if stage == 1:
            for it in items:
                guess = it["h_mono"] if it["h_mono"] else 0.04
                e1 = O.from_views(list(it["views"]), res=res, guess_height=guess)
                it["est1"] = e1 if e1.ok else O.from_head(head, it["mask"], height=guess)
    out = []
    for it in items:
        guess = it["h_mono"] if it["h_mono"] else 0.04
        est = O.from_views(it["views"], res=res2 if len(it["views"]) > 1 else res, guess_height=guess)
        if not est.ok:
            est = it["est1"]
        h_rob, needs = _robust_height(est, it["views"])
        out.append({"est": est, "est1": it["est1"], "mask": it["mask"], "score": it["score"], "prompt": it["prompt"], "h_mono": it["h_mono"],
                    "lab": it["lab"], "nv": len(it["views"]) - 1, "pair": it["pair"], "trunc": [v.truncated for v in it["views"][1:]],
                    "h_rob": h_rob, "needs": needs})
    return out


def piece_of(d):
    e, e1 = d["est"], d.get("est1") or d["est"]
    if d.get("h_rob") is not None:
        h, src = d["h_rob"], "hull"
    elif e.height_seen >= 1.0:
        h, src = e.height, "hull_max"
    elif d["h_mono"] is not None:
        h, src = d["h_mono"], "mono"
    else:
        h, src = e.height, "guess"
    # a long flat thing (a board) reaches out of the close looks and past what occludes it there: its outline from the first stage
    src_e = e1 if (e1.ok and e1.size[0] > 2.5 * max(e1.size[1], 1e-3)) else e
    p = Piece(np.array(src_e.centre, dtype=np.float64), float(src_e.yaw), float(src_e.size[0]), float(src_e.size[1]), float(h), src, d["lab"], d["score"],
              d["prompt"], d["mask"], e, d["nv"])
    p.info = {"pair": d["pair"], "trunc": d["trunc"], "h_hull": round(float(e.height), 4), "h_mono": None if d["h_mono"] is None else round(d["h_mono"], 4),
              "seen": e.height_seen, "needs": d.get("needs"), "outline": "stage1" if src_e is e1 and e1 is not e else "all"}
    return p


@dataclass
class _Used:
    centre: tuple
    height: float


def grab(ctx, arms, tag="obs", head=True):
    """The images the arms see now: {'head': (rgb, robot mask) or None, 'wrists': [(cam, rgb, self mask, name)]}."""
    out = {"head": None, "wrists": []}
    if head:
        out["head"] = (ctx.rgb("cam_head").copy(), robot_mask(ctx.head, ctx.arms, ctx.q))
    for a in arms:
        out["wrists"].append((ctx.wrist_cam(a), ctx.rgb(calib.WRIST_NAMES[a]).copy(), S.wrist_self_mask(ctx, a), f"{calib.WRIST_NAMES[a]}_{tag}"))
    return out


def survey(ctx, prompts, wrist_arms=(0, 1), shots=None):
    """Head + wrist images (taken now, or `shots` from grab(): one head image and any number of wrist images) -> [Piece] of everything
    found. Call where the arms are out of the head camera's view of the table (the observation pose)."""
    shots = shots or grab(ctx, wrist_arms)
    rgb_h, excl = shots["head"]
    wr = shots["wrists"]
    got = yield from ctx.call(survey_job, ctx.head, rgb_h, excl, wr, list(prompts))
    pieces = [piece_of(d) for d in got]
    if ctx.shell.hook:
        ctx.shell.hook("see", ctx, {"rgb": rgb_h, "found": pieces, "prompts": list(prompts)})
        for cam, rgb, _, name in wr:
            ctx.shell.hook("look", ctx, {"rgb": rgb, "cam": cam, "view": None, "kind": name, "arm": 0 if "left" in name else 1})
        for p in pieces:  # development records: what the script uses (outline source, robust height) beside the truth
            ctx.shell.hook("estimate", ctx, {"est": _Used((float(p.xy[0]), float(p.xy[1])), p.h), "found": p})
    return pieces


def side_look_plan(rig, q_now, ends, obstacles):
    """Low side views of the boards' ends: for each arm, its wrist camera ~30 cm out beside the midpoint of the board ends on its side,
    20-35 deg down, looking across them (the end faces in profile bound the boards' thickness; the pillars on that side are seen from a
    second azimuth). ends: {arm: (x, y) target}. -> {arm: joints}."""
    out = {}
    for arm, xy in ends.items():
        target = np.array([xy[0], xy[1], TZ + 0.012])
        plan = rig.plan_look(arm, target, q_now[arm], dists=(0.30, 0.34, 0.26), elevs_deg=(25.0, 30.0, 20.0, 35.0), azims_deg=(90.0, 75.0, 105.0, 60.0),
                             obstacles=obstacles)
        if plan is not None:
            out[arm] = plan["q"]
    return out


def top_look_plan(rig, q_now, groups, obstacles):
    """For each arm a near top-down view over the small pieces on its side: camera above their middle, high enough that the farthest fits
    in the image, looking straight down (outlines from above: footprint, yaw). groups: {arm: [(x, y), ...]} -> {arm: joints}."""
    out = {}
    for arm, pts in groups.items():
        if not len(pts):
            continue
        P = np.asarray(pts, dtype=np.float64)
        c = P.mean(0)
        r = float(np.max(np.linalg.norm(P - c, axis=1))) + 0.04
        h = float(np.clip(r / math.tan(math.radians(27.0)), 0.24, 0.42))
        target = np.array([c[0], c[1], TZ + 0.02])
        plan = rig.plan_top_look(arm, target, q_now[arm], heights=(h, h + 0.04, h - 0.04, h + 0.08),
                                 offsets=((0.0, 0.0), (0.02, -0.02), (-0.02, -0.02), (0.0, -0.04)), obstacles=obstacles)
        if plan is not None:
            out[arm] = plan["q"]
    return out


def look_plans(rig, q_now, ends, groups, obstacles):
    """The two extra looks per arm: low side views of the board ends, then top views of the arm's own pieces (planned from the side
    look's joints). -> {'side': {arm: q}, 'top': {arm: q}}."""
    side = side_look_plan(rig, q_now, ends, obstacles) if ends else {}
    q1 = q_now.clone()
    for a, q in side.items():
        q1[a] = q
    top = top_look_plan(rig, q1, groups, obstacles) if groups else {}
    return {"side": side, "top": top}


def obstacle_points(pieces, step=4):
    pts = [p.est.points[::step] for p in pieces if p.est is not None and getattr(p.est, "ok", False)]
    return np.concatenate(pts) if pts else np.zeros((0, 3))
