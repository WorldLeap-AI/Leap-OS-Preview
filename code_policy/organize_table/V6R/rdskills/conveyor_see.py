"""Seeing what rides on a conveyor, and matching a pictured product to the real thing by appearance.

  belt_region(seg, rgb), belt_items(seg, cam, rgb, ...) -> [Item]       the belt's region in the head image and the loose things on it.
  colour_hist(rgb, mask), dino_embed(rgb, mask), describe(rgb, mask), similarity(a, b)
        an appearance descriptor measured at run time: a colour histogram (hue weighted by saturation, saturation, value) plus features of
        a generic pretrained encoder (the DINOv2 encoder that comes inside Depth Anything V2: nothing extra to download; the crop is
        squared and greyed outside the mask; class token and the mean of the patch tokens inside the mask).
  find_photo(...), product_mask(...)      the task's own display board with a product photo (kept here because the file is merged whole).
Evidence: on held-out probe frames (20 layouts, 4 things each) photo -> thing on the belt: colour alone 13/20, colour + encoder
features 18/20 (the two errors are between white things); online about 15/20; the acceptance threshold 0.64 comes from held-out scores.
Licence note: the encoder's weights are those of Depth Anything V2 Large (non-commercial); see RELEASE.md section 4.

Merged 2026-11-11 from acct2-pick_from_conveyor_by_image (_pick_from_conveyor_by_image_see.py, the whole file; identical to its frozen V2R). It was the first of the
two conveyor ports to validate this on held-out layouts, so its names stand; the other port's variants are merged next to it later.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import threading

import cv2
import numpy as np
import torch

from . import calib

TZ = calib.TABLE_Z  # the belt top is the work surface (calibrated like a table top)
BOARD_PROMPTS = ("picture", "image", "board", "picture frame", "sign", "object")  # the instruction says "the image on the board"
ITEM_PROMPTS = ("object", "item")


@dataclass
class Photo:
    crop: np.ndarray  # the picture, upsampled RGB
    product: np.ndarray  # mask of the product inside `crop`
    board_mask: np.ndarray  # the board in the head image (to keep it out of the belt items)
    rect: tuple  # picture rectangle in the head image (u0, v0, u1, v1)
    desc: dict
    info: dict = field(default_factory=dict)


@dataclass
class Item:
    score: float
    mask: np.ndarray
    prompt: str
    uv: tuple  # mask centroid (pixels)
    xy: np.ndarray  # centroid ray on the belt plane 2 cm up (coarse)
    info: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------------------------------------------- belt and board


def belt_region(seg, rgb, res=None):
    """The belt in the head image: SAM 3's largest confident 'conveyor belt' mask with its holes filled (the things riding it), or None.
    Holes only: a notch where something off the belt cuts into its outline (the board, the grippers) stays outside."""
    sc, ms = (res or seg.many(rgb, ["conveyor belt"], 0.3, 2000))["conveyor belt"]
    if len(sc) == 0:
        return None
    m = ms[int(np.argmax([mm.sum() * (s > 0.5) for s, mm in zip(sc, ms)]))].astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    H, W = m.shape
    pad = np.zeros((H + 2, W + 2), np.uint8)
    pad[1:-1, 1:-1] = m
    outside = pad.copy()
    cv2.floodFill(outside, None, (0, 0), 2)
    filled = (outside[1:-1, 1:-1] != 2)
    return filled


def _white(rgb):
    hsv = cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2HSV)
    return (hsv[..., 1] < 40) & (hsv[..., 2] > 185)


def find_photo(seg, cam, rgb, exclude=None, belt=None, up=6):
    """The board's picture: SAM 3 candidates for a board that are off the belt and hold a bright near-white rectangle (picture-shaped:
    not a thin strip); the bounding box of that white region is the picture. The product in it: SAM 3 on the upsampled picture, else
    what differs from the picture's background colour. -> Photo or None."""
    res = seg.many(rgb, list(BOARD_PROMPTS) + ["conveyor belt"], 0.1, 300)
    if belt is None:
        belt = belt_region(seg, rgb, res)
    white = _white(rgb)
    best = None
    tried = []
    for p in BOARD_PROMPTS:
        sc, ms = res[p]
        for s, m in zip(sc, ms):
            a = int(m.sum())
            if a < 800 or a > 40000:
                continue
            if exclude is not None and (m & exclude).sum() > 0.3 * a:
                continue
            if belt is not None and (m & belt).sum() > 0.5 * a:
                continue  # on the belt: a thing riding it, not the board
            vs, us = np.nonzero(m)
            v0, v1, u0, u1 = vs.min(), vs.max() + 1, us.min(), us.max() + 1
            w = white[v0:v1, u0:u1] & m[v0:v1, u0:u1]
            n, lab, st, _ = cv2.connectedComponentsWithStats(w.astype(np.uint8), 8)
            if n < 2:
                continue
            k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
            x, y, ww, hh, area = st[k]
            fill = area / max(1, ww * hh)
            tried.append((p, round(float(s), 2), int(ww), int(hh), round(float(fill), 2)))
            if area < 150 or ww < 14 or hh < 14 or not 0.4 <= hh / ww <= 3.0:
                continue
            score = float(s) * min(1.0, area / 600.0) * (0.5 + 0.5 * min(1.0, fill / 0.5))
            if best is None or score > best[0]:
                best = (score, m, (u0 + x, v0 + y, u0 + x + ww, v0 + y + hh), p, float(s), float(fill))
    if best is None:
        return None
    score, m, (u0, v0, u1, v1), p, s, fill = best
    # the picture: shrink by a pixel against the board's frame, upsample
    u0, v0, u1, v1 = u0 + 1, v0 + 1, u1 - 1, v1 - 1
    crop = cv2.resize(rgb[v0:v1, u0:u1], ((u1 - u0) * up, (v1 - v0) * up), interpolation=cv2.INTER_CUBIC)
    prod, how = product_mask(seg, crop, up)
    if prod is None or prod.sum() < 30:
        return None
    desc = describe(crop, prod)
    info = {"prompt": p, "sam": round(s, 2), "rect": [int(u0), int(v0), int(u1), int(v1)], "fill": round(fill, 2), "product_px": int(prod.sum()),
            "product_share": round(float(prod.mean()), 3), "product_by": how}
    return Photo(crop, prod, m, (u0, v0, u1, v1), desc, info)


def product_mask(seg, crop, up):
    """The product shown in a picture: SAM 3 ('object', 'product') on the upsampled picture, a mask that covers a sensible share of it
    and does not run along its border; else the pixels whose colour differs from the picture's background (its border's median)."""
    H, W = crop.shape[:2]
    res = seg.many(crop, ["object", "product"], 0.2, 100)
    best = None
    for p in ("object", "product"):
        sc, ms = res[p]
        for s_, m in zip(sc, ms):
            share = m.mean()
            if not 0.03 <= share <= 0.85:
                continue
            edge = np.concatenate((m[:3].ravel(), m[-3:].ravel(), m[:, :3].ravel(), m[:, -3:].ravel())).mean()
            if edge > 0.25:
                continue
            if best is None or s_ > best[0]:
                best = (float(s_), m, p)
    if best is not None and best[0] > 0.3:
        return best[1], f"sam:{best[2]}:{best[0]:.2f}"
    lab = cv2.cvtColor(crop, cv2.COLOR_RGB2LAB).astype(np.float32)
    b = 2 * up
    border = np.concatenate((lab[:b].reshape(-1, 3), lab[-b:].reshape(-1, 3), lab[:, :b].reshape(-1, 3), lab[:, -b:].reshape(-1, 3)))
    bg = np.median(border, 0)
    prod = np.linalg.norm(lab - bg, axis=-1) > 18.0
    prod[:b], prod[-b:], prod[:, :b], prod[:, -b:] = False, False, False, False
    prod = cv2.morphologyEx(prod.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    prod = cv2.morphologyEx(prod, cv2.MORPH_CLOSE, np.ones((2 * up + 1, 2 * up + 1), np.uint8)).astype(bool)
    n, labs, st, _ = cv2.connectedComponentsWithStats(prod.astype(np.uint8), 8)
    if n > 2:  # the product: the components that are not specks
        keep = [k for k in range(1, n) if st[k, cv2.CC_STAT_AREA] >= 0.08 * st[1:, cv2.CC_STAT_AREA].max()]
        prod = np.isin(labs, keep)
    return (prod if prod.sum() >= 30 else None), "colour"


# ---------------------------------------------------------------------------------------------------------------- belt items


def belt_items(seg, cam, rgb, exclude=None, belt=None, basket=None, min_area=60, max_area=12000, res=None):
    """Things riding the belt: SAM 3 generic prompts, de-duplicated, centroid inside the belt's outline, not mostly on `exclude`
    (robot, board) or on the basket. -> [Item] best first."""
    res = res or seg.many(rgb, list(ITEM_PROMPTS) + ["conveyor belt"], 0.25, 30)
    if belt is None:
        belt = belt_region(seg, rgb, res)
    out = []
    for p in ITEM_PROMPTS:
        sc, ms = res[p]
        for s, m in zip(sc, ms):
            a = int(m.sum())
            if a < min_area or a > max_area:
                continue
            if exclude is not None and (m & exclude).sum() > 0.3 * a:
                continue
            if basket is not None and (m & basket).sum() > 0.4 * a:
                continue
            vs, us = np.nonzero(m)
            u, v = float(us.mean()) + 0.5, float(vs.mean()) + 0.5
            if belt is not None and not belt[min(belt.shape[0] - 1, int(v)), min(belt.shape[1] - 1, int(u))]:
                continue
            if any((m & o.mask).sum() > 0.6 * min(a, o.mask.sum()) for o in out):
                continue
            xy = cam.to_plane(np.array([u]), np.array([v]), TZ + 0.02)[0][:2]
            out.append(Item(float(s), m, p, (u, v), xy))
    out.sort(key=lambda it: -it.score)
    return out


# ---------------------------------------------------------------------------------------------------------------- appearance

_DINO = {"lock": threading.Lock()}
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def _dino():
    """The DINOv2 encoder inside the Depth Anything V2 model (rdskills.depth): generic pretrained features."""
    if "m" not in _DINO:
        from . import depth as D

        md = D.mono("da2")
        _DINO["m"], _DINO["lock"] = md.model.backbone, md.lock
        _DINO["dtype"] = next(md.model.parameters()).dtype
        _DINO["dev"] = next(md.model.parameters()).device
    return _DINO["m"]


def colour_hist(rgb, mask):
    hsv = cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2HSV)
    p = hsv[mask].astype(np.float32)
    n = max(len(p), 1)
    h, s, v = p[:, 0] / 180.0, p[:, 1] / 255.0, p[:, 2] / 255.0
    col = (s > 0.2) & (v > 0.15)
    hh = np.histogram(h[col], bins=18, range=(0, 1), weights=s[col])[0] / n
    sh = np.histogram(s, bins=6, range=(0, 1))[0] / n
    vh = np.histogram(v, bins=8, range=(0, 1))[0] / n
    return np.concatenate((2.0 * hh, sh, vh)).astype(np.float32)


@torch.no_grad()
def dino_embed(rgb, mask, size=224, pad=0.15):
    """DINOv2 features of the masked thing: a square crop around the mask (padded), resized to `size`, the last feature map pooled over
    the mask (and over the whole crop); L2-normalised."""
    vs, us = np.nonzero(mask)
    if len(vs) == 0:
        return None
    cu, cv_ = 0.5 * (us.min() + us.max()), 0.5 * (vs.min() + vs.max())
    half = 0.5 * max(us.max() - us.min(), vs.max() - vs.min()) * (1 + 2 * pad) + 2
    u0, u1, v0, v1 = int(cu - half), int(cu + half) + 1, int(cv_ - half), int(cv_ + half) + 1
    H, W = mask.shape
    P = np.zeros((v1 - v0, u1 - u0, 3), np.uint8)
    M = np.zeros((v1 - v0, u1 - u0), np.float32)
    a0, a1, b0, b1 = max(0, v0), min(H, v1), max(0, u0), min(W, u1)
    P[a0 - v0:a1 - v0, b0 - u0:b1 - u0] = rgb[a0:a1, b0:b1]
    M[a0 - v0:a1 - v0, b0 - u0:b1 - u0] = mask[a0:a1, b0:b1]
    # the background outside the mask is greyed out so that the belt or the white picture does not dominate the crop
    bg = np.full_like(P, 128)
    Mb = cv2.dilate(M, np.ones((3, 3), np.uint8))[..., None]
    P = (P * Mb + bg * (1 - Mb)).astype(np.uint8)
    x = cv2.resize(P, (size, size), interpolation=cv2.INTER_CUBIC).astype(np.float32) / 255.0
    x = (x - MEAN) / STD
    m = _dino()
    t = torch.from_numpy(x.transpose(2, 0, 1)[None]).to(_DINO["dev"], _DINO["dtype"])
    with _DINO["lock"]:
        out = m(pixel_values=t)
    tok = out.feature_maps[-1][0].float()  # (1 + h * w, C): the class token, then the patch tokens
    if tok.dim() == 3:  # (C, h, w) feature map
        f, cls = tok, tok.mean((1, 2))
    else:
        g = int(round(math.sqrt(tok.shape[0] - 1)))
        cls, f = tok[0], tok[1:].reshape(g, g, -1).permute(2, 0, 1)
    C, h, w = f.shape
    mm = torch.from_numpy(cv2.resize(M, (w, h), interpolation=cv2.INTER_AREA)).to(f.device)
    if float(mm.sum()) < 1e-3:
        mm = torch.ones_like(mm)
    pooled = (f * mm).sum((1, 2)) / mm.sum()
    nz = torch.nn.functional.normalize
    return {"mask": nz(pooled, dim=0).cpu().numpy(), "crop": nz(cls, dim=0).cpu().numpy()}


def describe(rgb, mask):
    d = {"hist": colour_hist(rgb, mask), "area": int(mask.sum())}
    try:
        d.update(dino_embed(rgb, mask) or {})
    except Exception as ex:  # appearance falls back to colour only
        d["dino_error"] = repr(ex)
    return d


def similarity(a, b):
    """Components and a total in [0, 1]-ish: colour histogram intersection, DINOv2 cosine (mask-pooled and crop)."""
    out = {"hist": float(np.minimum(a["hist"], b["hist"]).sum() / max(1e-6, min(a["hist"].sum(), b["hist"].sum())))}
    for k in ("mask", "crop"):
        if k in a and k in b:
            out[k] = float(np.dot(a[k], b[k]))
    # weights from held-out probe frames (seeds 101 / 103, 20 layouts): 18/20 targets ranked first over a plateau of weightings around
    # these (colour alone 13/20 there; the DINOv2 class token carries most of the shape and print, colour separates look-alike shapes)
    if "crop" in out:
        out["total"] = 0.35 * out["hist"] + 0.2 * out.get("mask", out["crop"]) + 0.45 * out["crop"]
    else:
        out["total"] = out["hist"]
    return out
