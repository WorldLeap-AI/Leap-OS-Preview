"""SAM 3 text-prompted instance segmentation (the generic pretrained segmenter; weights in shared/weights/sam3), with cached text
features so that many prompts on one image cost one image encoding, mask de-duplication, and table-plane filters.

Harvested from ablation/meshfree/mfskills/seg.py and imitate_sorting's sam3.py (shared vision embeddings).
"""

from __future__ import annotations

import os
import threading
from types import SimpleNamespace

import cv2
import numpy as np
import torch

from . import calib

_PKG_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SAM3 = os.environ.get("RDSK_SAM3", os.path.join(_PKG_ROOT, "weights", "sam3"))
DEV = "cuda" if torch.cuda.is_available() else "cpu"


class Segmenter:
    """seg(rgb, text) -> scores (n,), masks (n, H, W) bool, best first. seg.many(rgb, [texts]) encodes the image once."""

    def __init__(self, path=SAM3, device=DEV):
        from transformers import Sam3Model, Sam3Processor

        self.dev = device
        self.proc = Sam3Processor.from_pretrained(path, local_files_only=True)
        self.model = Sam3Model.from_pretrained(path, local_files_only=True).to(device).eval()
        self.lock = threading.Lock()
        self._text = {}

    @torch.no_grad()
    def __call__(self, rgb, text, threshold=0.1, min_area=30):
        with self.lock:
            inputs = self.proc(images=rgb, text=text, return_tensors="pt").to(self.dev)
            out = self.model(**inputs)
            r = self.proc.post_process_instance_segmentation(out, threshold=threshold, mask_threshold=0.5, target_sizes=[rgb.shape[:2]])[0]
            sc, ms = r["scores"].float().cpu().numpy(), r["masks"].cpu().numpy().astype(bool)
        return _order(sc, ms, min_area)

    @torch.no_grad()
    def text_features(self, text):
        if text not in self._text:
            t = self.proc(text=text, return_tensors="pt").to(self.dev)
            self._text[text] = self.model.get_text_features(input_ids=t["input_ids"], attention_mask=t.get("attention_mask"))
        return self._text[text]

    @torch.no_grad()
    def many(self, rgb, texts, threshold=0.1, min_area=30):
        """{text: (scores, masks)} with one vision encoding. Falls back to one call per prompt if the shared path is unavailable."""
        out = {}
        try:
            with self.lock:
                inputs = self.proc(images=rgb, return_tensors="pt").to(self.dev)
                vis = self.model.get_vision_features(pixel_values=inputs["pixel_values"])
                for text in texts:
                    tf = self.text_features(text)
                    t = self.proc(text=text, return_tensors="pt").to(self.dev)
                    o = self.model(vision_embeds=vis, text_embeds=SimpleNamespace(pooler_output=tf) if not hasattr(tf, "pooler_output") else tf,
                                   attention_mask=t.get("attention_mask"))
                    r = self.proc.post_process_instance_segmentation(o, threshold=threshold, mask_threshold=0.5, target_sizes=[rgb.shape[:2]])[0]
                    out[text] = _order(r["scores"].float().cpu().numpy(), r["masks"].cpu().numpy().astype(bool), min_area)
            return out
        except Exception:
            return {t: self(rgb, t, threshold, min_area) for t in texts}


def _order(sc, ms, min_area):
    keep = ms.reshape(len(ms), -1).sum(1) >= min_area if len(ms) else np.zeros(0, bool)
    sc, ms = sc[keep], ms[keep]
    o = np.argsort(-sc)
    return sc[o], ms[o]


_SEG = None


def segmenter():
    global _SEG
    if _SEG is None:
        _SEG = Segmenter()
    return _SEG


def dedup(cands, overlap=0.7):
    """[(score, mask, ...)] best first -> without masks that mostly overlap a better one."""
    out = []
    for c in cands:
        m = c[1]
        a = m.sum()
        if any((m & o[1]).sum() > overlap * min(a, o[1].sum()) for o in out):
            continue
        out.append(c)
    return out


def iou(a, b):
    return float((a & b).sum()) / max(1, int((a | b).sum()))


def mask_centroid(m):
    vs, us = np.nonzero(m)
    return float(us.mean()) + 0.5, float(vs.mean()) + 0.5


def on_table(cam, m, z=calib.TABLE_Z + 0.02, xy=calib.TABLE_XY):
    """Whether the mask's centroid ray lands on the table top (and where)."""
    u, v = mask_centroid(m)
    p = cam.to_plane(np.array([u]), np.array([v]), z)[0]
    (x0, x1), (y0, y1) = xy
    return bool(np.isfinite(p).all() and x0 < p[0] < x1 and y0 < p[1] < y1), p


def candidates(seg, cam, rgb, prompts, threshold=0.1, min_area=40, max_area=60000, weights=None, exclude=None, stop_score=None):
    """Masks for several prompts on one image, filtered to the table, scored, de-duplicated. -> [(score, mask, prompt, xy_on_table)].
    weights: per-prompt multipliers (e.g. a generic noun counts 0.6); exclude: a mask of pixels to ignore (the robot's own fingers);
    stop_score: stop after the first prompt whose best candidate beats it."""
    res = seg.many(rgb, list(prompts), threshold, min_area)
    cands = []
    for pi, text in enumerate(prompts):
        sc, ms = res[text]
        w = 1.0 if weights is None else weights[pi]
        for s, m in zip(sc, ms):
            if exclude is not None:
                m = m & ~exclude
            a = int(m.sum())
            if a < min_area or a > max_area:
                continue
            ok, p = on_table(cam, m)
            if not ok:
                continue
            cands.append((float(s) * w, m, text, p))
        if stop_score is not None and cands and max(c[0] for c in cands) > stop_score:
            break
    cands.sort(key=lambda c: -c[0])
    return dedup(cands)


def consensus(seg, cam, rgb, prompts, threshold=0.08, min_area=40, max_area=60000, exclude=None, same_iou=0.6, weights=None):
    """Objects found by several prompts for the same thing (a full description and its noun): masks of the same object (IoU > same_iou)
    are merged and the object's score is the sum of its scores over the prompts, so a look-alike that matches only one of the prompts
    loses to the object that matches all (general_pickup: a golden trophy for "golden hand bell"). -> [(score, mask, prompt, xy)]."""
    res = seg.many(rgb, list(prompts), threshold, min_area)
    objs = []  # [score_sum, mask, best prompt, xy, prompts seen]
    for pi, text in enumerate(prompts):
        sc, ms = res[text]
        w = 1.0 if weights is None else weights[pi]
        for s, m in zip(sc, ms):
            if exclude is not None:
                m = m & ~exclude
            a = int(m.sum())
            if a < min_area or a > max_area:
                continue
            ok, p = on_table(cam, m)
            if not ok:
                continue
            hit = next((o for o in objs if iou(m, o[1]) > same_iou), None)
            if hit is None:
                objs.append([float(s) * w, m, text, p, {text}])
            elif text not in hit[4]:
                hit[0] += float(s) * w
                hit[4].add(text)
    objs.sort(key=lambda o: -o[0])
    return [(o[0], o[1], o[2], o[3]) for o in objs]


def refine_mask(m, open_px=0, close_px=0, keep_largest=True):
    m = m.astype(np.uint8)
    if open_px:
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2 * open_px + 1, 2 * open_px + 1), np.uint8))
    if close_px:
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((2 * close_px + 1, 2 * close_px + 1), np.uint8))
    if keep_largest:
        n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
        if n > 2:
            k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
            m = (lab == k).astype(np.uint8)
    return m.astype(bool)


def median_hsv(rgb, m):
    """Median hue (0-180), saturation and value of the masked pixels: a colour descriptor for grounding and tracking."""
    hsv = cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2HSV)
    px = hsv[m]
    if len(px) == 0:
        return None
    return tuple(float(v) for v in np.median(px, 0))


COLOUR_HUES = {"red": (0, 8), "orange": (9, 20), "yellow": (21, 35), "green": (36, 85), "cyan": (86, 100), "blue": (101, 130), "purple": (131, 155), "pink": (156, 172), "magenta": (156, 172)}


def colour_name(hsv):
    """Rough colour word for a median HSV (OpenCV ranges): grey/white/black by saturation and value, else by hue."""
    if hsv is None:
        return None
    h, s, v = hsv
    if v < 50:
        return "black"
    if s < 40:
        return "white" if v > 170 else "grey"
    for name, (lo, hi) in COLOUR_HUES.items():
        if lo <= h <= hi:
            return name
    return "red" if h > 172 else None
