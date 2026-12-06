"""Offline accuracy of the object estimators on collected multi-view files (tools/collect_views.py), against simulator truth
(development only): monocular metric depth vs multi-view visual hulls from the calibrated head + wrist cameras.

  bash tools/run_gpu.sh <gpu> tools/eval_perception.py --views outputs/views/general_pickup [--mono da2,depthpro] [--limit N] [--tag x]

For every (file, arm) the object that arm looked at is measured with each method; the reference is the object's true box (centre,
top height, footprint rectangle, yaw). Masks: SAM 3 on each image with the object's name and "object"; the mask used is the one that
matches the projected true box best (so the table measures geometry, given the right mask); the deployable association (the head
estimate's cone projected into the wrist image) is scored next to it.
Writes outputs/perception/<name>.json and .md.
"""

import argparse
import glob
import json
import math
import os
import re
import sys
import time

import cv2
import numpy as np
import torch

SK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, SK)
torch.set_num_threads(4)

from rdskills import calib, objects as O  # noqa: E402
from rdskills.cameras import Cam, head_cam, triangulate  # noqa: E402
from rdskills.dev import truth as T  # noqa: E402
from rdskills.hull import View, carve  # noqa: E402
from rdskills.seg import dedup, mask_centroid, segmenter  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--views", required=True)
ap.add_argument("--mono", default="da2,depthpro")
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--tag", default="")
ap.add_argument("--overlays", type=int, default=6)
ap.add_argument("--res", type=float, default=0.0025)
args = ap.parse_args()

TZ = calib.TABLE_Z
OUT = os.path.join(SK, "outputs", "perception")
os.makedirs(os.path.join(OUT, "overlays"), exist_ok=True)
name = os.path.basename(os.path.normpath(args.views)) + (f"_{args.tag}" if args.tag else "")
files = sorted(glob.glob(os.path.join(args.views, "*.npz")))
if args.limit:
    files = files[: args.limit]
print(f"[eval] {len(files)} files from {args.views}", flush=True)

seg = segmenter()
monos = {}
if args.mono:
    from rdskills import depth as D

    for m in args.mono.split(","):
        try:
            monos[m] = D.mono(m)
        except Exception as ex:  # a model that does not load is reported, not fatal
            print(f"[eval] mono model {m} failed to load: {ex!r}", flush=True)
HEAD = head_cam()


def obj_name(o):
    if o.get("label") == "target" and o.get("_desc"):
        return o["_desc"]
    base = re.sub(r"(_\d+)+$", "", o["inst"])
    return base.replace("_", " ")


def poly_mask(cam, pts, shape):
    u, v, d = cam.project(pts)
    if (d < 0.03).any():
        return None
    hull = cv2.convexHull(np.stack((u, v), 1).astype(np.float32))
    m = np.zeros(shape[:2], np.uint8)
    cv2.fillConvexPoly(m, np.round(hull).astype(np.int32), 1)
    return m.astype(bool)


def best_by_truth(cands, poly, min_iou=0.25):
    best = None
    for k, c in enumerate(cands):
        m = c[1]
        inter = float((m & poly).sum())
        iou = inter / max(1.0, float((m | poly).sum()))
        inside = inter / max(1.0, float(m.sum()))
        if iou >= min_iou and inside >= 0.6 and (best is None or iou > best[1]):
            best = (k, iou)
    return best if best is not None else (None, 0.0)


def candidates(rgb, prompts, exclude=None):
    res = seg.many(rgb, prompts, 0.1, 30)
    cands = []
    for p in prompts:
        sc, ms = res[p]
        for s, m in zip(sc, ms):
            if exclude is not None:
                m = m & ~exclude
            if 30 <= m.sum() <= 150000:
                cands.append((float(s), m, p))
    cands.sort(key=lambda c: -c[0])
    return dedup(cands, overlap=0.8)


def self_masks(files, n_max=80):
    """The robot's own fingers in each wrist image (open hand): pixels that hardly change over many different viewpoints."""
    out = {}
    for cam in calib.WRIST_NAMES:
        stack = []
        for f in files:
            z = np.load(f, allow_pickle=True)
            for k in z.files:
                if k.endswith(f"rgb/{cam}") and not k.startswith(("home/", "clear/")):
                    stack.append(cv2.cvtColor(z[k], cv2.COLOR_RGB2GRAY).astype(np.float32))
            if len(stack) >= n_max:
                break
        if len(stack) < 8:
            out[cam] = np.zeros(calib.IMAGE_SHAPE, bool)
            continue
        S = np.stack(stack)
        sd, mu = S.std(0), S.mean(0)
        m = ((sd < 14) & (mu < 90)).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        m = cv2.dilate(m, np.ones((9, 9), np.uint8)).astype(bool)
        out[cam] = m
        print(f"[eval] self mask {cam}: {m.mean() * 100:.1f}% of the image from {len(stack)} frames", flush=True)
    np.savez_compressed(os.path.join(OUT, f"self_mask_{name}.npz"), **out)
    return out


def metrics(e, ft):
    if e is None or not e.ok:
        return None
    r = {"xy": 1000 * math.hypot(e.centre[0] - ft["cx"], e.centre[1] - ft["cy"]), "h": 1000 * (e.height - ft["height"]),
         "long": 1000 * (e.size[0] - ft["long"]), "short": 1000 * (e.size[1] - ft["short"]), "dx": 1000 * (e.centre[0] - ft["cx"]), "dy": 1000 * (e.centre[1] - ft["cy"])}
    if ft["long"] / max(ft["short"], 1e-6) > 1.25:
        r["yaw"] = math.degrees(O.yaw_error(e.yaw, ft["yaw"]))
    return r


def overlay(path, rgb, cam, masks, pts, box):
    img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR).copy()
    cols = [(0, 255, 0), (0, 200, 255), (255, 0, 255)]
    for k, m in enumerate(masks):
        if m is None:
            continue
        cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(img, cs, -1, cols[k % 3], 1)
    if pts is not None and len(pts):
        u, v, d = cam.project(pts[:: max(1, len(pts) // 3000)])
        ok = (d > 0.02) & (u >= 0) & (u < img.shape[1]) & (v >= 0) & (v < img.shape[0])
        img[v[ok].astype(int), u[ok].astype(int)] = (0.5 * img[v[ok].astype(int), u[ok].astype(int)] + 0.5 * np.array([255, 255, 0])).astype(np.uint8)
    if box is not None:
        u, v, d = cam.project(box)
        if (d > 0.03).all():
            hull = cv2.convexHull(np.stack((u, v), 1).astype(np.float32))
            cv2.polylines(img, [np.round(hull).astype(np.int32)], True, (0, 0, 255), 1)
    cv2.imwrite(path, img)


SELF = self_masks(files)
rows, timing, mono_px, steps_per_look = [], {}, {}, []
n_over = 0


def tick(key, t0):
    timing.setdefault(key, []).append(time.time() - t0)


for fi, f in enumerate(files):
    z = np.load(f, allow_pickle=True)
    meta = json.loads(str(z["meta"]))
    views = meta["views"]
    look = meta.get("obj_look")
    if not look or "clear" not in views:
        continue
    m = re.search(r"pick up the (.+?) by \d+ ?cm", str(meta.get("instruction")), flags=re.I)
    truth = meta["truth"]
    for o in truth:
        o["_desc"] = m.group(1) if m else None
    idx = {o["inst"]: k for k, o in enumerate(truth)}
    rgb_h = z["clear/rgb/cam_head"]
    st = [int(z[f"{v}/step"]) for v in views]
    for a, b, v in zip(st[:-1], st[1:], views[1:]):
        steps_per_look.append((v, b - a))
    # head-image scene: SAM "object" masks for the bare-table fit of the monocular depth
    t0 = time.time()
    scene_c = candidates(rgb_h, ["object"])
    tick("sam_head_1prompt", t0)
    depth_h = {}
    if monos:
        tmask = D.bare_table_mask(HEAD, [c[1] for c in scene_c])
        dtrue = z["clear/depth/cam_head"].squeeze().astype(np.float64) if "clear/depth/cam_head" in z.files else None
        for mn, model in monos.items():
            t0 = time.time()
            raw = model.raw(rgb_h, HEAD)
            tick(f"mono_{mn}", t0)
            a_, b_, inl = D.table_fit(raw, HEAD, tmask)
            s_, _, _ = D.table_scale_only(raw, HEAD, tmask)
            depth_h[mn] = {"raw": raw, "fit": a_ * raw + b_, "scale": s_ * raw}
            if dtrue is not None:
                ok = np.isfinite(dtrue) & (dtrue > 0.1) & (dtrue < 3.0)
                ok[:120] = False
                for kind, dm in depth_h[mn].items():
                    mono_px.setdefault(f"{mn}_{kind}_table", []).append(float(np.median(np.abs(dm[ok & tmask] - dtrue[ok & tmask]))))
    for arm in (0, 1):
        inst = look["inst"][arm]
        if inst is None or inst not in idx:
            continue
        o = dict(truth[idx[inst]])
        wcam_name = calib.WRIST_NAMES[arm]
        tp = z["clear/truth_pose"][idx[inst]] if "clear/truth_pose" in z.files else None
        if tp is not None and np.isfinite(tp).all():
            o["pos"], o["quat"] = tp[:3].tolist(), tp[3:].tolist()
        ft = T.footprint_truth(o)
        box = T.box_in_env(o)
        if ft is None:
            continue
        row = {"file": os.path.basename(f), "arm": arm, "inst": inst, "truth": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in ft.items()}, "m": {}}
        prompts = [obj_name(o), "object"]
        t0 = time.time()
        hc = candidates(rgb_h, prompts)
        tick("sam_head_2prompts", t0)
        poly = poly_mask(HEAD, box, rgb_h.shape)
        k, iou = best_by_truth(hc, poly) if poly is not None else (None, 0.0)
        row["head_iou"] = round(iou, 3)
        if k is None:
            row["skip"] = "no head mask"
            rows.append(row)
            continue
        mh = hc[k][1]
        row["head_prompt"], row["head_score"] = hc[k][2], round(hc[k][0], 3)
        hv = View(HEAD, mh, None, dilate=1, name="head")
        # ---- one view: plane + height prior, monocular depth, true depth
        t0 = time.time()
        e = O.from_head(HEAD, mh, height=0.05)
        tick("carve_head", t0)
        row["m"]["head, height prior 5 cm"] = metrics(e, ft)
        coarse = O.from_head(HEAD, mh, height=0.25, res=0.004)  # the full cone: what the wrist association projects
        coarse_mono = None
        for mn in depth_h:
            for kind, label in (("raw", "raw"), ("fit", "table-fit")):
                e = O.from_depth(HEAD, mh, depth_h[mn][kind])
                row["m"][f"head + {mn} ({label})"] = metrics(e, ft)
                if kind == "fit" and coarse_mono is None and e.ok:  # the coarse first look: the cone cut 3 cm above the monocular height
                    coarse_mono = O.from_head(HEAD, mh, height=e.height + 0.03, res=0.004)
            if "clear/depth/cam_head" in z.files:
                vs, us = np.nonzero(mh)
                dt = z["clear/depth/cam_head"].squeeze()[vs, us].astype(np.float64)
                for kind in ("raw", "fit"):
                    mono_px.setdefault(f"{mn}_{kind}_object", []).append(float(np.median(np.abs(depth_h[mn][kind][vs, us] - dt))))
        if "clear/depth/cam_head" in z.files:
            e = O.from_depth(HEAD, mh, z["clear/depth/cam_head"].squeeze().astype(np.float64), pct=99.0)
            row["m"]["head + true depth (upper bound)"] = metrics(e, ft)
        # ---- wrist views of this arm
        wv, assoc = {}, {}
        for vn in ("obj", "objtop", "obj2", "wide"):
            if vn not in views or f"{vn}/rgb/{wcam_name}" not in z.files:
                continue
            if f"{vn}/truth_pose" in z.files and tp is not None:
                moved = float(np.linalg.norm(z[f"{vn}/truth_pose"][idx[inst]][:3] - tp[:3]))
                if moved > 0.002:
                    row.setdefault("moved", {})[vn] = round(moved * 1000, 1)
                    continue
            if vn != "wide" and f"{vn}/goal_err" in z.files and not (float(z[f"{vn}/goal_err"][arm]) < 0.05):
                row.setdefault("not_reached", []).append(vn)
                continue
            rgb_w = z[f"{vn}/rgb/{wcam_name}"]
            cw = Cam(calib.WRIST_K, z[f"{vn}/E_fk/{wcam_name}"], name=wcam_name)
            t0 = time.time()
            wc = candidates(rgb_w, prompts, exclude=SELF[wcam_name])
            tick("sam_wrist_2prompts", t0)
            pw = poly_mask(cw, box, rgb_w.shape)
            if pw is None or pw.sum() < 50:
                continue
            kw, iw = best_by_truth(wc, pw)
            if kw is None:
                assoc[vn] = "no mask"
                continue
            for tag_, crs in (("", coarse), ("+mono", coarse_mono)):
                if crs is None or not crs.ok:
                    continue
                ka, inside = O.associate(wc, O.cone_region(cw, crs.points, rgb_w.shape))
                assoc[vn + tag_] = bool(ka is not None and (ka == kw or (wc[ka][1] & wc[kw][1]).sum() > 0.7 * wc[kw][1].sum()))
            unk = O.occluders(cw, wc, wc[kw][1], SELF[wcam_name])
            wv[vn] = (View(cw, wc[kw][1], unk, dilate=2, name=vn, unknown_near=0.07), rgb_w, round(iw, 3))
        row["wrist_iou"] = {vn: v[2] for vn, v in wv.items()}
        row["assoc"] = assoc
        combos = {"head + wrist low look": ("obj",), "head + wrist top look": ("objtop",), "head + wrist 2nd look": ("obj2",),
                  "head + wide wrist view (no extra move)": ("wide",),
                  "head + low + top looks": ("obj", "objtop"), "head + low + 2nd looks": ("obj", "obj2"), "head + low + top + 2nd looks": ("obj", "objtop", "obj2")}
        ests = {}
        for label, vns in combos.items():
            if not all(v in wv for v in vns):
                continue
            t0 = time.time()
            e = O.from_views([hv] + [wv[v][0] for v in vns], res=args.res)
            tick(f"carve_{len(vns) + 1}views", t0)
            row["m"][label] = metrics(e, ft)
            if e.ok:
                row["m"][label]["seen_top"] = round(e.height_seen, 2)
                if label in ("head + wrist low look", "head + low + top looks"):
                    eu = O.from_views([hv] + [wv[v][0] for v in vns], res=args.res, tighten=False, mode="prism")
                    row["m"][label + " [no top tightening]"] = metrics(eu, ft)
                    for md in ("prism", "shadow", "top"):
                        if md != e.info.get("footprint"):
                            row["m"][label + f" [{md} outline]"] = metrics(O.summarise(e.points, e.res, mode=md), ft)
            ests[label] = e
        if "obj" in wv and "obj2" in wv:  # wrist cameras only (no head): the first view bounds the grid
            e = O.from_views([wv["obj"][0], wv["obj2"][0]] + ([wv["objtop"][0]] if "objtop" in wv else []), res=args.res)
            row["m"]["wrist looks only (no head)"] = metrics(e, ft)
            # triangulated mask centroids (a point estimate; no shape)
            cams = [HEAD, wv["obj"][0].cam, wv["obj2"][0].cam]
            px = [mask_centroid(mh), mask_centroid(wv["obj"][0].mask), mask_centroid(wv["obj2"][0].mask)]
            Ptri, rms = triangulate(cams, px)
            row["m"]["triangulated mask centroids (head + 2 wrist)"] = {"xy": 1000 * math.hypot(Ptri[0] - ft["cx"], Ptri[1] - ft["cy"]),
                                                                         "h": float("nan"), "long": float("nan"), "short": float("nan"), "rms_mm": 1000 * rms}
        # wrist monocular depth (close-up, focal known, table-fit with the FK pose)
        if monos and "obj" in wv and f"obj/depth/{wcam_name}" in z.files:
            v0, rgb_w, _ = wv["obj"]
            dt = z[f"obj/depth/{wcam_name}"].squeeze().astype(np.float64)
            vs, us = np.nonzero(v0.mask)
            for mn, model in monos.items():
                raw = model.raw(rgb_w, v0.cam)
                tm = D.bare_table_mask(v0.cam, [v0.mask, v0.unknown])
                if tm.sum() > 500:
                    a_, b_, _ = D.table_fit(raw, v0.cam, tm)
                    mono_px.setdefault(f"{mn}_fit_wristobject", []).append(float(np.median(np.abs(a_ * raw[vs, us] + b_ - dt[vs, us]))))
                mono_px.setdefault(f"{mn}_raw_wristobject", []).append(float(np.median(np.abs(raw[vs, us] - dt[vs, us]))))
        rows.append(row)
        if n_over < args.overlays:
            best = ests.get("head + low + top + 2nd looks") or ests.get("head + low + top looks") or ests.get("head + wrist low look")
            pts = best.points if best is not None and best.ok else None
            base = os.path.join(OUT, "overlays", f"{name}_{os.path.basename(f)[:-4]}_a{arm}")
            overlay(base + "_head.jpg", rgb_h, HEAD, [mh], pts, box)
            for vn, (v, rgb_w, _) in wv.items():
                overlay(base + f"_{vn}.jpg", rgb_w, v.cam, [v.mask, v.unknown], pts, box)
            n_over += 1
    print(f"[eval] {fi + 1}/{len(files)} {os.path.basename(f)} rows {len(rows)}", flush=True)

# ------------------------------------------------------------------ summary
labels = []
for r in rows:
    for k in r["m"]:
        if k not in labels:
            labels.append(k)


def stat(vals, fn=np.median):
    vals = [v for v in vals if v is not None and np.isfinite(v)]
    return (float(fn(vals)), len(vals)) if vals else (float("nan"), 0)


lines = [f"### {name}: {len(rows)} object samples ({sum(1 for r in rows if 'skip' in r)} without a head mask) from {len(files)} layouts", "",
         "| method | n | centre xy mm (median / mean / p90) | height mm (median abs / mean signed) | long side mm (med abs) | short side mm (med abs) | yaw deg (med, n) |",
         "|---|---|---|---|---|---|---|"]
summary = {}
for lab in labels:
    ms = [r["m"][lab] for r in rows if r["m"].get(lab)]
    if not ms:
        continue
    xy = [m["xy"] for m in ms]
    h = [m["h"] for m in ms]
    med_xy, n = stat(xy)
    mean_xy, _ = stat(xy, np.mean)
    p90, _ = stat(xy, lambda v: np.percentile(v, 90))
    med_h, _ = stat([abs(v) for v in h])
    mean_h, _ = stat(h, np.mean)
    lo, _ = stat([abs(m["long"]) for m in ms])
    sh, _ = stat([abs(m["short"]) for m in ms])
    yw, ny = stat([m.get("yaw") for m in ms])
    summary[lab] = {"n": n, "xy_med": med_xy, "xy_mean": mean_xy, "xy_p90": p90, "h_medabs": med_h, "h_mean": mean_h, "long_medabs": lo, "short_medabs": sh, "yaw_med": yw, "yaw_n": ny}
    lines.append(f"| {lab} | {n} | {med_xy:.1f} / {mean_xy:.1f} / {p90:.1f} | {med_h:.1f} / {mean_h:+.1f} | {lo:.1f} | {sh:.1f} | {yw:.1f} ({ny}) |")
lines += ["", "Deployable wrist association (head cone projected into the wrist image picks the same mask as the truth match): "
          + ", ".join(f"{vn} {sum(1 for r in rows if r.get('assoc', {}).get(vn) is True)}/{sum(1 for r in rows if isinstance(r.get('assoc', {}).get(vn), bool))}"
                      for vn in ("obj", "objtop", "obj2", "wide", "obj+mono", "objtop+mono", "obj2+mono", "wide+mono"))
          + " (+mono: the cone cut 3 cm above the monocular-depth height)"]
lines += ["", "Monocular depth, median absolute error per image region (mm): "
          + "; ".join(f"{k} {1000 * np.median(v):.0f} (n={len(v)})" for k, v in sorted(mono_px.items()))]
lines += ["", "Time per call (s, median): " + ", ".join(f"{k} {np.median(v):.2f}" for k, v in sorted(timing.items()))]
by_view = {}
for v, n in steps_per_look:
    by_view.setdefault(v, []).append(n)
lines += ["", "Steps per look move (median): " + ", ".join(f"{v} {int(np.median(n))}" for v, n in by_view.items())]
not_reached = sum(len(r.get("not_reached", [])) for r in rows)
moved = sum(len(r.get("moved", {})) for r in rows)
lines += ["", f"Wrist looks dropped: arm did not reach the planned pose {not_reached}, object had moved {moved}."]
text = "\n".join(lines)
print(text, flush=True)
json.dump({"name": name, "summary": summary, "rows": rows, "timing": {k: float(np.median(v)) for k, v in timing.items()},
           "mono_px": {k: float(np.median(v)) for k, v in mono_px.items()}}, open(os.path.join(OUT, name + ".json"), "w"), indent=1, default=str)
open(os.path.join(OUT, name + ".md"), "w").write(text + "\n")
print(f"[eval] wrote {os.path.join(OUT, name)}.json/.md", flush=True)
