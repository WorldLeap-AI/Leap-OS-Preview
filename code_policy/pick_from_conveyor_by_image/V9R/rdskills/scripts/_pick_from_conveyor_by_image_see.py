"""Perception for the conveyor script (head and wrist camera RGB; generic pretrained models only).

- The board's picture: SAM 3 with the instruction's own words ("image", "board") and plain synonyms finds things that hold a bright,
  near-white, picture-shaped rectangle; a candidate must be off the belt, not the basket, and stand still from one look to a later
  one (everything on the belt moves). The product shown is what is not the picture's background colour.
- Things on the belt: rdskills.belt_see detections (one SAM 3 encoding per look shared with the basket and the picture), minus the
  basket; a mask cut by an arm or by the held basket is flagged like one cut by the image edge.
- Appearance: a colour make-up (hue weighted by saturation, saturation and value histograms) and a DINOv2 embedding (the encoder of the
  Depth Anything V2 model already used for coarse depth) pooled over the mask. similarity() compares the photo's product with a thing.
No asset, mesh, layout or instance data is used anywhere here.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import threading

import cv2
import numpy as np
import torch

from .. import belt_see as BS
from .. import calib
from .. import seg as SG

TZ = calib.TABLE_Z  # the belt top is the work surface (calibrated like a table top)
PICTURE_SYNONYMS = ("image", "picture", "photo")
BOARD_SYNONYMS = ("board", "sign", "picture frame")
GENERIC = ("object",)  # SAM 3 sometimes has no mask for a board under any of the words above (held-out s103: 2 of 20 layouts) but segments it as an object


def photo_prompts(picture_word="image", board_word="board"):
    """SAM 3 prompts for the picture and what carries it: the instruction's words first, then plain synonyms, then the generic
    'object' (what makes a candidate the picture is not the word but that it holds a bright picture-shaped rectangle, is not the basket,
    does not ride the belt and stands still)."""
    out = [str(picture_word).lower(), str(board_word).lower()]
    for w in PICTURE_SYNONYMS + BOARD_SYNONYMS + GENERIC:
        if w not in out:
            out.append(w)
    return out


@dataclass
class Photo:
    crop: np.ndarray  # the picture, upsampled RGB
    product: np.ndarray  # mask of the product inside `crop`
    board_mask: np.ndarray  # the board in the head image (to keep it out of the belt items)
    rect: tuple  # picture rectangle in the head image (u0, v0, u1, v1)
    desc: dict
    info: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------------------------------------------- belt and board


def belt_region(res):
    """The belt in the head image: SAM 3's largest confident 'conveyor belt' mask with its holes filled (the things riding it), or None.
    Holes only: a notch where something off the belt cuts into its outline (the board, the grippers) stays outside."""
    sc, ms = res["conveyor belt"]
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


_HULL = {}


def belt_hull(belt):
    """The belt's outline for the question 'does this detection ride the belt': the convex hull of its mask. The mask comes from
    the first look and keeps a notch wherever something stood in front of the belt and reached its edge in the image then (the
    basket at its starting place, an arm): a thing that rides through such a notch later had no detections there (held-out, one
    frame replayed: a thing in plain view dropped for 80 steps, kept with the hull). A straight belt is convex in the image.
    The mask itself (with its notches) still says where bare belt is for the board's picture and for the depth scale."""
    if belt is None:
        return None
    got = _HULL.get(id(belt))
    if got is None or got[0] is not belt:  # (one hull per belt mask; the mask object is kept so that its id stays its own)
        cnt = cv2.findContours(belt.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        hull = np.zeros(belt.shape, np.uint8)
        if cnt:
            cv2.fillConvexPoly(hull, cv2.convexHull(np.concatenate(cnt)), 1)
        if len(_HULL) > 64:
            _HULL.clear()
        got = _HULL[id(belt)] = (belt, hull.astype(bool) | belt)
    return got[1]


def _white(rgb):
    hsv = cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2HSV)
    return (hsv[..., 1] < 40) & (hsv[..., 2] > 185)


def photo_candidates(res, rgb, prompts, exclude=None, belt=None, basket=None):
    """Picture candidates in one head image: for every SAM 3 mask of `prompts` that is not the robot, not the basket and not riding the
    belt, the largest bright near-white rectangle inside it, if picture-shaped (not a thin strip, mostly filled).
    -> [dict(rect (u0, v0, u1, v1), mask, prompt, sam, fill, score)] best first; masks that hold the same rectangle are merged (their
    number is `votes`)."""
    white = _white(rgb)
    rows = []
    for p in prompts:
        if p not in res:
            continue
        sc, ms = res[p]
        for s, m in zip(sc, ms):
            a = int(m.sum())
            if a < 800 or a > 40000:
                continue
            if exclude is not None and (m & exclude).sum() > 0.3 * a:
                continue
            if basket is not None and (m & basket).sum() > 0.3 * a:
                continue  # the basket (it may be pale too) is not the board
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
            if area < 150 or ww < 14 or hh < 14 or not 0.4 <= hh / ww <= 3.0 or fill < 0.3:
                continue
            score = float(s) * min(1.0, area / 600.0) * (0.5 + 0.5 * min(1.0, fill / 0.5))
            rows.append({"rect": (int(u0 + x), int(v0 + y), int(u0 + x + ww), int(v0 + y + hh)), "mask": m, "prompt": p, "sam": float(s),
                         "fill": float(fill), "score": score, "votes": 1})
    rows.sort(key=lambda r: -r["score"])
    out = []
    for r in rows:
        twin = next((o for o in out if same_place(o["rect"], r["rect"])), None)
        if twin is None:
            out.append(r)
        else:
            twin["votes"] += 1
    out.sort(key=lambda r: -(r["score"] + 0.1 * (r["votes"] - 1)))
    return out


def same_place(a, b, px=3.0):
    """Two picture rectangles at the same place in the image (centres within px pixels, sizes within a fifth)."""
    ca = (0.5 * (a[0] + a[2]), 0.5 * (a[1] + a[3]))
    cb = (0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3]))
    wa, ha, wb, hb = a[2] - a[0], a[3] - a[1], b[2] - b[0], b[3] - b[1]
    return (abs(ca[0] - cb[0]) <= px and abs(ca[1] - cb[1]) <= px and abs(wa - wb) <= 0.2 * max(wa, wb) + 2 and abs(ha - hb) <= 0.2 * max(ha, hb) + 2)


def confirm_photo(history, min_gap=6):
    """history: [(t, candidates)] of the looks so far. A board stands still while everything on the belt rides along: the best candidate
    of the latest look that was at the same place in a look at least min_gap steps earlier. -> candidate or None."""
    if len(history) < 2:
        return None
    t_now, now = history[-1]
    for c in now:
        for t_old, old in history[:-1]:
            if t_now - t_old >= min_gap and any(same_place(o["rect"], c["rect"]) for o in old):
                return c
    return None


def make_photo(seg, rgb, cand, up=6):
    """The Photo of a confirmed candidate: the picture shrunk by a pixel against the board's frame and upsampled, the product in it
    (SAM 3 on the upsampled picture, else what differs from the picture's background colour) and its appearance. -> Photo or None."""
    u0, v0, u1, v1 = cand["rect"]
    u0, v0, u1, v1 = u0 + 1, v0 + 1, u1 - 1, v1 - 1
    crop = cv2.resize(rgb[v0:v1, u0:u1], ((u1 - u0) * up, (v1 - v0) * up), interpolation=cv2.INTER_CUBIC)
    prod, how = product_mask(seg, crop, up)
    if prod is None or prod.sum() < 30:
        return None
    if how == "colour":
        from ._pick_from_conveyor_by_image_paper import recover, corroborated
        revised, rebuilt = recover(crop, prod, up)
        if rebuilt and corroborated(seg, crop, prod, revised):
            prod = revised
            how = "row background confirmed by photo segmentation"
    desc = describe(crop, prod)
    info = {"prompt": cand["prompt"], "sam": round(cand["sam"], 2), "rect": [int(u0), int(v0), int(u1), int(v1)], "fill": round(cand["fill"], 2),
            "votes": cand.get("votes", 1), "product_px": int(prod.sum()), "product_share": round(float(prod.mean()), 3), "product_by": how}
    return Photo(crop, prod, cand["mask"], (u0, v0, u1, v1), desc, info)


PRODUCT_LAB = 18.0  # [src:rl] CIELAB distance from the picture's background (its border's median) from which a pixel is the
# product's, when SAM 3 finds no product mask in the board's picture (the colour rule). Chosen by task outcome: dose runs on 40 development layouts, whole episodes (rule written before the runs): 18 -> 29, 8 -> 25, 5 -> 29 successes of 40; a tie goes to the counted version's 18.


def product_mask(seg, crop, up):
    """The product shown in a picture: SAM 3 ('object', 'product') on the upsampled picture, a mask that covers a sensible share of it
    and does not run along its border; else the pixels whose colour differs from the picture's background (its border's median)."""
    H, W = crop.shape[:2]
    best = None
    if seg is not None:
        res = seg.many(crop, ["object", "product"], 0.2, 100)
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
    prod = np.linalg.norm(lab - bg, axis=-1) > PRODUCT_LAB
    prod[:b], prod[-b:], prod[:, :b], prod[:, -b:] = False, False, False, False
    prod = cv2.morphologyEx(prod.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    prod = cv2.morphologyEx(prod, cv2.MORPH_CLOSE, np.ones((2 * up + 1, 2 * up + 1), np.uint8)).astype(bool)
    n, labs, st, _ = cv2.connectedComponentsWithStats(prod.astype(np.uint8), 8)
    if n > 2:  # the product: the components that are not specks
        keep = [k for k in range(1, n) if st[k, cv2.CC_STAT_AREA] >= 0.08 * st[1:, cv2.CC_STAT_AREA].max()]
        prod = np.isin(labs, keep)
    return (prod if prod.sum() >= 30 else None), "colour"


# ---------------------------------------------------------------------------------------------------------------- belt items


def touches(mask, other, px=4):
    """Whether `mask` borders on `other` (within px pixels): the thing is partly hidden behind it (an arm, the held basket), so its
    outline is not its own."""
    if other is None:
        return False
    k = np.ones((2 * px + 1, 2 * px + 1), np.uint8)
    near = cv2.dilate(other.astype(np.uint8), k).astype(bool)
    return bool((mask & near).any())


def dets_from(res, grid, cam, rgb, prompts, t, rmask=None, basket=None, robot=None, belt=None):
    """belt_see detections from one SAM 3 result that is shared with other prompts of the same look (belt_see.detect_job runs its own
    encoding): the same filters, plus: a mask mostly on the basket is the basket, and a mask that borders on the robot's body or on
    the basket is flagged `border` (cut, like at the image edge), so that it feeds neither the belt's speed nor a shape.
    rmask: pixels never part of a thing (robot body, the board); robot: the robot's body alone; belt: the belt's outline in the image
    (a thing rides the belt: its lowest pixels lie inside the outline; held-out s101: a patch of the arm that the robot model did not
    cover became a 'thing' beside the belt and was taken for the target)."""
    near_belt = None
    if belt is not None:
        near_belt = cv2.dilate(belt.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    cands = []
    for text in prompts:
        sc, ms = res[text]
        for k, (s, m) in enumerate(zip(sc, ms)):
            if float(s) < BS.MIN_SCORE:
                continue
            if rmask is not None:
                a0 = int(m.sum())
                m = m & ~rmask
                if m.sum() < (1.0 - BS.MAX_SELF) * a0:
                    continue
            a = int(m.sum())
            if a < BS.MIN_AREA or a > BS.MAX_AREA:
                continue
            if basket is not None and (m & basket).sum() > 0.4 * a:
                continue
            m = SG.refine_mask(m, open_px=1)
            if m.sum() < BS.MIN_AREA:
                continue
            ok, p = SG.on_table(cam, m, z=TZ + 0.02, xy=BS.SURFACE_XY)
            if not ok:
                continue
            if near_belt is not None:
                vs, us = np.nonzero(m)
                low = vs >= vs.max() - 3
                if not near_belt[vs[low], us[low]].any():
                    continue
            cands.append((float(s), m, text, p, k))
    cands.sort(key=lambda c: -c[0])
    out = []
    for s, m, text, p, k in SG.dedup(cands, overlap=0.6):
        vs, us = np.nonzero(m)
        v0, v1, u0, u1 = int(vs.min()), int(vs.max()) + 1, int(us.min()), int(us.max()) + 1
        border = bool(v0 <= 1 or u0 <= 1 or v1 >= m.shape[0] - 1 or u1 >= m.shape[1] - 1)
        cut = touches(m, robot) or touches(m, basket, 3)
        d = BS.Det(t, s, (v0, v1, u0, u1), m[v0:v1, u0:u1].copy(), np.asarray(p[:2]), BS._base_point(cam, m), int(m.sum()), border or cut, prompt=text)
        d.lab = BS.lab_hist(rgb, m) if rgb is not None else None
        d.feat = BS.pooled(grid, m) if grid is not None else None
        d.desc = None
        d.src = (text, k)  # which SAM 3 mask it came from (development tools look up stored descriptors by it)
        out.append(d)
    return out


# ---------------------------------------------------------------------------------------------------------------- appearance

_DINO = {"lock": threading.Lock()}
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def _dino():
    """The DINOv2 encoder inside the Depth Anything V2 model (rdskills.depth): generic pretrained features."""
    if "m" not in _DINO:
        from .. import depth as D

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
