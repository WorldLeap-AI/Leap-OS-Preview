"""Private helper of scripts/imitate_sorting_sequence.py: watch another agent work on the table and remember which things it took away,
in which order, and what each of them looked like. Head-camera RGB only (plus the robot model for the self-mask). Nothing here knows how
many things there are, where they lie, what they are, or where the other agent puts them.

Inventory: SAM 3 "object" masks that rest on the table (their centre ray meets the table top), are not mostly inside a container mask
and not mostly on a robot (our own arms from the robot model; another robot by its "robot arm" mask). A new mask joins the inventory
once it has stayed put for a few samples (a thing carried past never does). Each thing keeps a reference appearance: the pixels of its
mask when it was found (refreshed while it is plainly visible).
Every sample each thing is compared with its reference (the share of its pixels that still look the same): seen / not seen. A thing that
was taken stays unseen; one hidden for a while (an arm passing in front of it, a shadow) is seen again later. So
  - the things still unseen at the end were taken away;
  - sorting them by when they were LAST seen gives the order they were taken in: each was last seen just before the hand that took it
    covered it, and that hand had finished with the one before.
SAM 3 runs again every few samples: things hidden at the start (behind the other agent's hand) join when they show; a thing that no
longer matches its reference but is found again at almost the same place with the same colours was nudged or shaded, not taken
(re-anchored).
The demonstration is over when something was taken, the image has been still for a while, and it differs from the first frame only
where things were taken and inside the containers (the other agent is back where it started).
"""

from __future__ import annotations

import math

import cv2
import numpy as np

SEEN = 0.6  # share of a thing's reference pixels that must look the same for it to count as seen
PIX_TOL = 30  # largest per-channel difference (0-255) that still counts as the same pixel
GONE_RUN = 4  # samples unseen in a row before a thing counts as taken
EMPTY_D, EMPTY_RUN, SAMPLE_STEP = 0.35, 2, 2  # its place counts as empty when it looks like the table around it this close, 2 samples in a row
TAKE_SAME = 25  # steps: two things taken this close together were one take (the other agent takes one thing per ~85 steps)
MIN_HITS, MIN_SEEN, LONG_SEEN = 2, 8, 12  # a taken thing was found by SAM 3 at its place at least twice and seen for 8+ samples, or
# seen unchanged for 12+ samples (24 steps): it was lying there, not a hand or a carried thing that paused
CONFIRM = 3  # samples in a row a new mask must stay put to join the inventory
MIN_AREA, MAX_AREA = 25, 9000  # pixels: a hand-sized thing on the table seen from the head camera (containers are larger)
STILL_E = 0.6  # mean absolute grey change between two samples (0-255) below which the image is still
STILL_N = 8  # samples in a row (16 steps: longer than the other agent's pauses while it closes its hand, ~10 steps)
HOME_CELLS = 420  # changed cells (of 160 x 120) outside the taken things and the containers: the scene is back as it started
# (held-out demonstrations: 190-300 once the other agent is home, >= 547 while it works)
STILL_ALONE_N = 30  # still this many samples in a row with something taken: over even if the scene does not look like the start
SMALL = (160, 120)


def lab_hist(rgb, mask):
    """Colour descriptor of the masked pixels: a joint (a*, b*) histogram and a lightness histogram (OpenCV 8-bit Lab), each normalised."""
    lab = cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2LAB)
    px = lab[mask].astype(np.float32)
    if len(px) == 0:
        return np.zeros(80)
    ab = np.histogram2d(px[:, 1], px[:, 2], bins=8, range=[[0, 256], [0, 256]])[0].ravel()
    li = np.histogram(px[:, 0], bins=16, range=(0, 256))[0].astype(np.float64)
    return np.concatenate((ab / max(1.0, ab.sum()), li / max(1.0, li.sum())))


def lab_hist_px(px):
    """lab_hist of pixels already in Lab (N, 3)."""
    px = np.asarray(px, dtype=np.float32)
    if len(px) == 0:
        return np.zeros(80)
    ab = np.histogram2d(px[:, 1], px[:, 2], bins=8, range=[[0, 256], [0, 256]])[0].ravel()
    li = np.histogram(px[:, 0], bins=16, range=(0, 256))[0].astype(np.float64)
    return np.concatenate((ab / max(1.0, ab.sum()), li / max(1.0, li.sum())))


def hist_dist(a, b):
    """1 - Bhattacharyya coefficient, colour part (a*, b*) weighted 2:1 over lightness."""
    ca = 1.0 - float(np.sum(np.sqrt(a[:64] * b[:64])))
    cl = 1.0 - float(np.sum(np.sqrt(a[64:] * b[64:])))
    return (2.0 * ca + cl) / 3.0


def plane_size(cam, mask, z):
    """The mask's outline projected on the horizontal plane z: (area m^2, long side m, short side m), or None."""
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs:
        return None
    c = max(cs, key=cv2.contourArea).reshape(-1, 2).astype(np.float64) + 0.5
    P = cam.to_plane(c[:, 0], c[:, 1], z)
    P = P[np.isfinite(P).all(1)][:, :2]
    if len(P) < 4:
        return None
    x, y = P[:, 0], P[:, 1]
    area = 0.5 * abs(float(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))))
    (_, _), (w, h), _ = cv2.minAreaRect(P.astype(np.float32))
    return area, float(max(w, h)), float(min(w, h))


def solidity(mask):
    """Mask area / its convex hull's area (a ring or a strap with a hole is low, a box is ~1)."""
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cs:
        return None
    hull = cv2.convexHull(np.concatenate(cs))
    ha = float(cv2.contourArea(hull))
    return float(mask.sum()) / ha if ha > 4 else None


def mono_height(cam, mask, depth, table_z, pct=97.0):
    """Height of a thing's top above the table from a metric depth map (monocular, rescaled to the calibrated table): coarse, ~1 cm."""
    if depth is None:
        return None
    vs, us = np.nonzero(mask)
    if len(vs) < 8:
        return None
    P = cam.backproject(depth[vs, us], us + 0.5, vs + 0.5)
    z = P[:, 2][np.isfinite(P[:, 2])]
    return float(np.clip(np.percentile(z, pct) - table_z, 0.0, 0.3)) if len(z) else None


def describe(rgb, mask, cam, table_z, h=None):
    """What a thing looks like, comparable between two places on the table: colours, its size on the table plane, the solidity of
    its outline and (if given) its monocular height."""
    sz = plane_size(cam, mask, table_z + 0.01)
    return {"hist": lab_hist(rgb, mask), "size": sz, "px": int(mask.sum()), "sol": solidity(mask), "h": h}


W_SIZE, W_H, W_SOL = 0.5, 0.6, 0.8


def desc_parts(a, b):
    """The terms of desc_cost: colour, size (log ratio of the footprint scale), height (log ratio, 1 cm floor), solidity."""
    out = {"col": hist_dist(a["hist"], b["hist"]), "size": 0.0, "h": 0.0, "sol": 0.0}
    if a.get("size") and b.get("size") and a["size"][0] > 0 and b["size"][0] > 0:
        out["size"] = W_SIZE * abs(math.log(math.sqrt(a["size"][0] / b["size"][0])))
    if a.get("h") is not None and b.get("h") is not None:
        out["h"] = W_H * abs(math.log((a["h"] + 0.01) / (b["h"] + 0.01)))
    if a.get("sol") is not None and b.get("sol") is not None:
        out["sol"] = W_SOL * abs(a["sol"] - b["sol"])
    return out


W_EMB = 4.0


def desc_cost(a, b):
    """How unlike two things look (0 = the same): 4 x (1 - cosine) of their SAM 3 image features when both have them (held-out:
    94/94 twins paired right, colour/size/height/solidity 89/93 - black watches and black action cameras got swapped), else the
    hand-made terms."""
    if a.get("emb") is not None and b.get("emb") is not None:
        return W_EMB * (1.0 - float(np.dot(a["emb"], b["emb"])))
    return float(sum(desc_parts(a, b).values()))


def embed_job(items, margin=0.6):
    """SAM 3 image features of things: for each (rgb, mask), the vision encoder on a square crop around the mask (the thing fills
    the encoder's input), its last-layer tokens averaged under the mask, unit length. A generic pretrained descriptor of what the
    thing looks like, comparable across distances and turns on the table. -> [np.ndarray or None]."""
    import torch

    from .. import seg as SG

    S = SG.segmenter()
    out = []
    for rgb, mask in items:
        try:
            vs, us = np.nonzero(mask)
            if len(vs) < 10:
                out.append(None)
                continue
            cy, cx = 0.5 * (vs.min() + vs.max()), 0.5 * (us.min() + us.max())
            half = max(24.0, (1.0 + margin) * 0.5 * max(vs.max() - vs.min(), us.max() - us.min()))
            v0, v1, u0, u1 = int(cy - half), int(cy + half), int(cx - half), int(cx + half)
            pad = int(half) + 2
            big = np.pad(rgb, ((pad, pad), (pad, pad), (0, 0)))
            bm = np.pad(mask, ((pad, pad), (pad, pad)))
            crop = np.ascontiguousarray(big[v0 + pad:v1 + pad, u0 + pad:u1 + pad])
            cm = bm[v0 + pad:v1 + pad, u0 + pad:u1 + pad].astype(np.float32)
            with S.lock, torch.no_grad():
                inputs = S.proc(images=crop, return_tensors="pt").to(S.dev)
                lh = S.model.get_vision_features(pixel_values=inputs["pixel_values"]).last_hidden_state[0]
                n = int(round(math.sqrt(lh.shape[0])))
                g = lh.view(n, n, -1).permute(2, 0, 1)
                m = torch.tensor(cv2.resize(cm, (n, n), interpolation=cv2.INTER_AREA), device=g.device)
                v = (g * m).sum((1, 2)) / m.sum().clamp(min=1e-3)
                out.append(torch.nn.functional.normalize(v.float(), dim=0).cpu().numpy())
        except Exception as ex:  # the descriptor is optional: the hand-made terms are used without it
            print(f"[iss] embedding failed: {ex!r}", flush=True)
            out.append(None)
    return out


def desc_brief(d):
    return {"size": None if not d.get("size") else [round(1e4 * d["size"][0], 1), round(100 * d["size"][1], 1), round(100 * d["size"][2], 1)],
            "h": None if d.get("h") is None else round(100 * d["h"], 1), "sol": None if d.get("sol") is None else round(d["sol"], 2),
            "hist": np.round(d["hist"], 3).tolist()}


def overlap(a, b):
    inter = float((a & b).sum())
    return inter / max(1.0, float(min(a.sum(), b.sum())))


class Thing:
    def __init__(self, k, t, rgb, mask, xy, score, cam, table_z, h=None, exclude=None):
        self.k, self.first, self.last_seen = k, t, t
        self.exclude = exclude  # pixels that are not table (our own arms)
        self.seen_run, self.unseen_run, self.n_seen = 1, 0, 1
        self.hits = 1
        self.confirmed = False
        self.trace = []
        self.hs = [] if h is None else [h]
        self.cam, self.table_z = cam, table_z
        self.empty_run, self.empty_at = 0, None
        self.t_take = None
        self.set_ref(t, rgb, mask, xy, score)

    def height(self):
        return float(np.median(self.hs)) if self.hs else None

    def add_height(self, h):
        if h is not None:
            self.hs.append(h)
            self.desc["h"] = self.height()

    def set_ref(self, t, rgb, mask, xy, score):
        er = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) if mask.sum() > 80 else mask
        self.mask, self.idx = mask, np.nonzero(er)
        self.ref = rgb[self.idx].astype(np.int16)
        self.xy = np.asarray(xy[:2], dtype=np.float64)
        self.area, self.score, self.t_ref = int(mask.sum()), float(score), t
        self.desc = describe(rgb, mask, self.cam, self.table_z, self.height())
        vs, us = self.idx if len(self.idx[0]) else np.nonzero(mask)
        v0, v1 = max(0, int(vs.min()) - 20), min(rgb.shape[0], int(vs.max()) + 21)
        u0, u1 = max(0, int(us.min()) - 20), min(rgb.shape[1], int(us.max()) + 21)
        self.crop = (v0, u0, rgb[v0:v1, u0:u1].copy())  # the reference view (for development pictures)
        # what the table around it looks like: a ring just outside its mask (for "its place is empty now")
        ring = cv2.dilate(mask.astype(np.uint8), np.ones((11, 11), np.uint8)).astype(bool) & ~cv2.dilate(mask.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        if self.exclude is not None:
            ring &= ~self.exclude
        self.ring_hist = lab_hist(rgb, ring) if ring.sum() >= 20 else None

    def ref_image(self):
        v0, u0, c = self.crop
        img = np.zeros(self.mask.shape + (3,), np.uint8)
        img[v0:v0 + c.shape[0], u0:u0 + c.shape[1]] = c
        return img

    def empty_test(self, lab):
        """Does its place look like the table around it (taken away), rather than like it or like something else in front of it
        (an arm passing, which is not table-coloured)? lab: the frame in OpenCV Lab."""
        if self.ring_hist is None or len(self.idx[0]) < 10:
            return False
        h = lab_hist_px(lab[self.idx])
        d_table, d_obj = hist_dist(h, self.ring_hist), hist_dist(h, self.desc["hist"])
        return d_table < EMPTY_D and d_table + 0.05 < d_obj

    def match(self, rgb):
        cur = rgb[self.idx].astype(np.int16)
        return float((np.abs(cur - self.ref).max(1) < PIX_TOL).mean()) if len(cur) else 0.0

    def brief(self):
        return {"k": self.k, "xy": np.round(self.xy, 3).tolist(), "first": self.first, "last": self.last_seen, "unseen": self.unseen_run,
                "px": self.area, "sam": round(self.score, 2), "hits": self.hits, "n_seen": self.n_seen,
                "h": None if self.height() is None else round(100 * self.height(), 1), "sol": None if self.desc["sol"] is None else round(self.desc["sol"], 2),
                "empty": self.empty_at, "take": self.t_take}


class Watcher:
    def __init__(self, cam, table_z):
        self.cam, self.table_z = cam, table_z
        self.things, self.pending = [], []
        self.containers = []  # [(mask, first-frame pixels)]
        self.first = self.first_small = self.prev_small = None
        self.energy = []
        self.still_run = 0
        self.ended_at, self.end_why = None, None
        self.n_made = 0
        self.rec = None  # index of the container the other agent filled (set by receiving())
        self.log = []

    # ------------------------------------------------------------------ every sample (cheap)
    def sample(self, t, rgb, self_mask):
        g = cv2.resize(cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2GRAY), SMALL, interpolation=cv2.INTER_AREA).astype(np.float32)
        keep = ~cv2.resize(self_mask.astype(np.uint8), SMALL, interpolation=cv2.INTER_NEAREST).astype(bool)
        if self.first is None:
            self.first, self.first_small = rgb.copy(), g
        e = float(np.abs(g - self.prev_small)[keep].mean()) if self.prev_small is not None else 99.0
        self.prev_small = g
        self.energy.append((t, round(e, 2)))
        self.still_run = self.still_run + 1 if e < STILL_E else 0
        lab = None
        for th in self.things + self.pending:
            f = th.match(rgb)
            th.trace.append((t, round(f, 2)))
            if f >= SEEN:
                th.last_seen, th.n_seen = t, th.n_seen + 1
                th.seen_run, th.unseen_run = th.seen_run + 1, 0
                th.empty_run, th.empty_at = 0, None  # it is there after all
            else:
                th.seen_run, th.unseen_run = 0, th.unseen_run + 1
                if th.confirmed and th.empty_at is None:
                    if lab is None:
                        lab = cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2LAB)
                    if th.empty_test(lab):
                        th.empty_run += 1
                        if th.empty_run >= EMPTY_RUN:
                            th.empty_at = t - SAMPLE_STEP * (EMPTY_RUN - 1)
                    else:
                        th.empty_run = 0
        for p in list(self.pending):
            if p.seen_run >= CONFIRM:
                p.confirmed = True
                self.pending.remove(p)
                self.things.append(p)
                self.log.append((t, "thing", p.brief()))
            elif p.unseen_run >= 1:
                self.pending.remove(p)
        if self.ended_at is None:
            why = self._ended(t, rgb, self_mask)
            if why:
                self.ended_at, self.end_why = t, why
                self.log.append((t, "demo over", why))
        return e

    def gone(self):
        return [th for th in self.things if th.unseen_run >= GONE_RUN and ((th.hits >= MIN_HITS and th.n_seen >= MIN_SEEN) or th.n_seen >= LONG_SEEN)]

    def _ended(self, t, rgb, self_mask):
        gone = self.gone()
        if not gone or self.still_run < STILL_N:
            return None
        cells = self.changed_cells(rgb, self_mask, gone)
        if cells <= HOME_CELLS:
            return {"still": self.still_run, "cells": cells, "gone": len(gone)}
        if self.still_run >= STILL_ALONE_N:
            return {"still": self.still_run, "cells": cells, "gone": len(gone), "fallback": True}
        return None

    def changed_cells(self, rgb, self_mask, gone):
        """Cells (of SMALL) that differ from the first frame, outside our own arms, the taken things and the containers."""
        d = np.abs(rgb.astype(np.int16) - self.first.astype(np.int16)).max(2) > 40
        ex = self_mask.copy()
        for th in gone:
            ex |= th.mask
        for m, _ in self.containers:
            ex |= m
        ex = cv2.dilate(ex.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
        d &= ~ex
        small = cv2.resize(d.astype(np.uint8), SMALL, interpolation=cv2.INTER_AREA)
        return int((small > 0).sum())

    # ------------------------------------------------------------------ every few samples (SAM 3 results)
    def refresh(self, t, rgb, dets, containers, robots, self_mask):
        """dets: [(score, mask, xy, monocular height or None)] "object" masks on the table, best first; containers / robots: [mask]."""
        for m in containers:
            hit = next((k for k, (c, _) in enumerate(self.containers) if overlap(c, m) > 0.5), None)
            if hit is None:
                self.containers.append((m, self.first[m] if self.first is not None else rgb[m]))
            elif m.sum() > 1.1 * self.containers[hit][0].sum():
                self.containers[hit] = (m, self.first[m] if self.first is not None else rgb[m])
        used = []
        for score, m, xy, h in dets:
            a = int(m.sum())
            if not (MIN_AREA <= a <= MAX_AREA):
                continue
            if (m & self_mask).sum() > 0.3 * a:
                continue
            if any((m & c).sum() > 0.5 * a for c, _ in self.containers):
                continue
            if any((m & r).sum() > 0.4 * a for r in robots):
                continue
            if any(overlap(m, u) > 0.5 for u in used):
                continue
            used.append(m)
            known = None
            for th in self.things + self.pending:
                if overlap(m, th.mask) > 0.5 and float(np.linalg.norm(np.asarray(xy[:2]) - th.xy)) < 0.04:
                    known = th
                    break
            if known is not None:
                known.hits += 1
                known.add_height(h)
                if known.unseen_run == 0:
                    if a > 1.15 * known.area:  # a fuller view of it (it was partly hidden when found)
                        known.set_ref(t, rgb, m, xy, score)
                else:  # SAM finds it where it was but its pixels changed: nudged or shaded if it still has its colours (or the
                    # same outline): a reference taken while something stood in front of it is replaced this way too
                    d = describe(rgb, m, self.cam, self.table_z, known.height())
                    same = (m & known.mask).sum() / max(1.0, float((m | known.mask).sum()))
                    if hist_dist(d["hist"], known.desc["hist"]) < 0.3 or same > 0.6:
                        known.set_ref(t, rgb, m, xy, score)
                        known.last_seen, known.unseen_run, known.seen_run = t, 0, 1
                        self.log.append((t, "re-anchored", known.k))
                continue
            self.n_made += 1
            self.pending.append(Thing(self.n_made, t, rgb, m, xy, score, self.cam, self.table_z, h, exclude=self_mask))

    # ------------------------------------------------------------------ results
    def order(self):
        """Things taken away, in the order they were taken. When a thing was taken = when its place turned table-coloured (empty_at);
        'last seen' alone is early for a thing the other agent's arm covered while it took the one before (seen in official runs as two
        last-seen times 10-20 steps apart, far less than one take cycle, and the order swapped). Without an empty time: last seen plus
        the typical delay between the two. Two taken 'things' that went in the same take (within TAKE_SAME steps, 12 cm) are parts of one
        object (SAM 3 cut a figurine in two): only the larger counts."""
        gone = self.gone()
        lags = [th.empty_at - th.last_seen for th in gone if th.empty_at is not None]
        lag = float(np.median(lags)) if lags else 0.0
        for th in gone:
            th.t_take = float(th.empty_at) if th.empty_at is not None else th.last_seen + lag
        gone = sorted(gone, key=lambda th: -th.area)
        keep = []
        k3 = np.ones((9, 9), np.uint8)
        for th in gone:
            part_of = None
            for big in keep:
                d = float(np.linalg.norm(th.xy - big.xy))
                same_take = d < 0.12 and abs(th.t_take - big.t_take) <= TAKE_SAME
                touch = (cv2.dilate(th.mask.astype(np.uint8), k3).astype(bool) & big.mask).any()
                part = d < 0.05 and abs(th.last_seen - big.last_seen) <= 30 and (touch or th.area < 0.6 * big.area)
                if same_take or part:
                    part_of = big
                    break
            if part_of is None:
                keep.append(th)
            else:
                self.log.append((th.last_seen, "part of", th.k, part_of.k))
        return sorted(keep, key=lambda th: th.t_take)

    def remaining(self):
        return [th for th in self.things if th.unseen_run < GONE_RUN]

    def in_container(self, mask, grow=15):
        """Whether a mask lies in a container: mostly inside its mask, or, for the container the other agent filled (receiving()),
        touching its mask grown by `grow` px (things piled in it stick out of its outline). Things lying beside an empty container
        are not in it."""
        a = max(1, int(mask.sum()))
        k = np.ones((2 * grow + 1, 2 * grow + 1), np.uint8)
        for i, (m, _) in enumerate(self.containers):
            if (mask & m).sum() > 0.5 * a:
                return True
            if i == self.rec and (mask & cv2.dilate(m.astype(np.uint8), k).astype(bool)).sum() > 0.3 * a:
                return True
        return False

    def receiving(self, rgb, self_mask=None):
        """Index of the container whose inside changed most since the start (where the taken things went), and every change share
        (pixels on our own arms do not count)."""
        shares = []
        for m, ref in self.containers:
            ch = np.abs(rgb[m].astype(np.int16) - ref.astype(np.int16)).max(1) > 40
            if self_mask is not None:
                ch = ch[~self_mask[m]]
            shares.append(float(ch.mean()) if len(ch) else 0.0)
        self.rec = None if not shares or max(shares) < 0.03 else int(np.argmax(shares))
        return self.rec, shares


def match(order_descs, cand_descs, max_cost=1.6):
    """One-to-one assignment of the remembered things (in order) to the candidates by appearance (Hungarian on desc_cost).
    -> (for each remembered thing the candidate index or None, cost matrix)."""
    from scipy.optimize import linear_sum_assignment

    if not order_descs or not cand_descs:
        return [None] * len(order_descs), np.zeros((len(order_descs), len(cand_descs)))
    C = np.array([[desc_cost(a, b) for b in cand_descs] for a in order_descs])
    r, c = linear_sum_assignment(C)
    out = [None] * len(order_descs)
    for i, j in zip(r, c):
        if C[i, j] <= max_cost:
            out[int(i)] = int(j)
    return out, C


def near_rig(xy, margin=0.05):
    """Whether a table point is on or next to the robot's own fixed structure (the head camera's stand: robot model)."""
    from .. import calib

    for lo, hi in calib.STAND_BOXES:
        if lo[0] - margin <= xy[0] <= hi[0] + margin and lo[1] - margin <= xy[1] <= hi[1] + margin:
            return True
    return False


def table_things(w, dets, robs, rgb, cam, table_z, min_score=0.5, min_area=8e-4):
    """The loose things on the table worth handling: SAM 3 "object" masks of fair score, at least ~3 x 3 cm on the table, wholly in
    view, not in or on a container, not a robot, not part of the robot's own rig. dets: [(score, mask, xy, height or None)].
    -> [(score, mask, xy)], [desc]."""
    out, descs = [], []
    for sc, m, xy, h in dets:
        a = int(m.sum())
        if sc < min_score or not (MIN_AREA <= a <= MAX_AREA) or w.in_container(m) or near_rig(xy):
            continue
        if m[:3].any() or m[-3:].any() or m[:, :3].any() or m[:, -3:].any():  # cut by the image border: not wholly in view (a robot link)
            continue
        if any((m & r).sum() > 0.4 * a for r in robs) or any(overlap(m, o[1]) > 0.5 for o in out):
            continue
        d = describe(rgb, m, cam, table_z, h)
        if d["size"] is None or d["size"][0] < min_area:
            continue
        out.append((sc, m, xy))
        descs.append(d)
    return out, descs


def missing_slot(times, t0=0):
    """Where in the remembered order a take that was never seen belongs (its twin was hidden from the start behind the other agent's
    hand). The other agent works at a steady pace (one take every `cycle` steps); the remembered things were last seen when its hand
    covered them, so a beat with nothing remembered is the unseen take: the first remembered thing last seen late (more than 0.6 of a
    cycle after the start: normally the hand covers the first one within a fraction of a cycle) puts it first; else the longest gap
    between two remembered things, if longer than 1.5 cycles. No such beat: nothing was missed (the extra thing on the table is not a
    twin: it is left alone). -> index to insert at, or None."""
    if len(times) < 3:
        return None
    gaps = np.diff(np.asarray(times, dtype=np.float64))
    cycle = float(np.median(gaps))
    if times[0] - t0 > 0.6 * cycle:
        return 0
    k = int(np.argmax(gaps))
    return k + 1 if gaps[k] > 1.5 * cycle else None


def sequence(order, things, descs, t0=0):
    """Which table thing goes when: each remembered thing (in its order) gets the table thing that looks the same (one-to-one).
    A remembered thing with no look-alike (a spurious memory) is left out.
    A table thing that matches nothing remembered while there are more table things than remembered ones: its twin was never seen on
    the table (hidden behind the other agent's hand from the start); it goes where the other agent's rhythm has a missing beat
    (missing_slot), one at most. -> (indices into things, info)."""
    pairs, C = match([th.desc for th in order], descs)
    seq = [j for j in pairs if j is not None]  # a remembered thing with no look-alike is skipped (the rest can still be done)
    extra = [j for j in range(len(things)) if j not in pairs]
    first, slot = None, None
    if extra and len(things) > len(order):
        slot = missing_slot([th.t_take if th.t_take is not None else th.last_seen for th in order], t0)
        if slot is not None:
            first = max(extra, key=lambda j: things[j][0])
            slot = min(slot, len(seq))
            seq = seq[:slot] + [first] + seq[slot:]
    info = {"pairs": pairs, "unseen": first, "unseen_at": slot, "cost": np.round(C, 2).tolist(), "n_things": len(things), "n_remembered": len(order),
            "last_seen": [th.last_seen for th in order], "take": [None if th.t_take is None else round(th.t_take) for th in order]}
    return seq, info
