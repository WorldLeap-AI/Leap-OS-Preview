"""Which end of a thing is its FRONT (for 'with their front sides facing <side>' and other instructions about which way things point).

Common sense per kind of thing, read off the measured shape (objects.Estimate from skills.inspect; the top wrist look if there is one):
  'low'      the end whose top is lower (footwear: the toe)        'wide'    the wider end (a hammer's head, a spoon's bowl)
  'narrow'   the narrower end (a toothbrush's head, a knife's tip) 'vehicle' where the windshield / hood is (SAM 3 part prompts), else 'low'
FRONT_RULES maps generic kind words to these rules (None = the kind has no front); PARTS gives the SAM 3 part prompts of a kind and
which end they are at.

  front_of(ctx, est, rule, extra, kind=None)   a generator (`yield from`). est: the thing's Estimate; rule: FRONT_RULES[kind];
                                               extra: {"top": (rgb, cam, hull.View)} of its top wrist look, or {} (then the shape alone
                                               decides); kind: the generic word, for PARTS. -> (heading of the front in rad or None, info)
  _profile(est, top_view)                      along the long axis: top heights of the two end thirds, widths of the two ends
  _parts_job(rgb, cam, own_mask, centre, yaw, z, parts)   the parts' vote for the +u end (runs in the GPU worker)

Merged 2026-11-11 from acct2-pack_objects_into_box's `_pack_objects_into_box_lib.py` (these definitions only, unchanged), after held-out runs
in simulation checked against development truth (std / rnd s100): shoe 40/40, hammer 39/39, standard-mode cars 24/24 (incl. a pickup,
by its parts). Not yet re-checked in simulation: random-mode cars after the change to equal part votes, toothbrush by part prompts
(offline: head 15/15 and 10/12, bristles 12/12 and 10/12). The rest of that helper (the box height map, pick-and-place into a box)
is not merged: it has only CPU evidence so far.
"""

from __future__ import annotations

import math

import numpy as np

from . import objects as O, seg as SG


# A generic vocabulary for naming the things on a table (SAM 3 prompts), and what the FRONT of each kind of thing is (common sense):
#   "low"     the end whose top is lower (footwear: the toe; the heel has the high collar)
#   "wide"    the wider end (a hammer's or mallet's head, a spoon's bowl)
#   "narrow"  the narrower end (a toothbrush's brush head: the handle that holds the motor and the grip is thicker; a knife's or a
#             screwdriver's tip)
#   "vehicle" where the windshield is (a car's nose: the windshield sits in the front half of every car, truck and van); else "low"
#             (the hood is lower than the roof and the boot of most cars)
#   None      no front (the long axis is still laid along the container)
FRONT_RULES = {
    "shoe": "low", "sneaker": "low", "boot": "low", "slipper": "low",
    "hammer": "wide", "mallet": "wide", "spoon": "wide",
    "toothbrush": "narrow", "electric toothbrush": "narrow", "knife": "narrow", "screwdriver": "narrow", "pen": "narrow",
    "toy car": "vehicle", "car": "vehicle", "toy truck": "vehicle",
    "cup": None, "mug": None, "bottle": None, "can": None, "bowl": None, "book": None, "phone": None, "remote control": None,
    "ball": None, "teddy bear": None, "wrench": None, "scissors": None, "banana": None,
}
GENERIC = ("object", "toy")  # anything the vocabulary misses is still a thing on the table
# parts of a vehicle seen from above and which end they are at (+1 front): the hood is always in front of the cabin, the windshield
# just behind the hood. Held-out top looks (std s100, 20 images; masks inside the car's own mask): hood 19/20 on the front half,
# windshield 15/19; the wrong ones scored < 0.3, so only masks scoring >= 0.3 vote (none: the "low end" rule decides)
CAR_PARTS = (("car hood", 1.0), ("windshield", 1.0))
# a brush's head (and its bristles) is its front, the handle its back. Held-out top looks: "toothbrush head" std 15/15, random 10/12;
# "toothbrush bristles" 12/12, 10/12; "handle" on the back half 20/24 (std). The width rule alone got 10/16 on real masks.
BRUSH_PARTS = (("toothbrush head", 1.0), ("toothbrush bristles", 1.0), ("handle", -0.5))
PARTS = {"toothbrush": BRUSH_PARTS, "electric toothbrush": BRUSH_PARTS, "toy car": CAR_PARTS, "car": CAR_PARTS, "toy truck": CAR_PARTS}
# random-mode cars (5 more top looks): windshield 4/5, hood 3/5, never both wrong. Parts vote equally; the "low end" (hood lower than
# the roof and the boot on most cars) adds a half vote, which the parts outweigh on a pickup (cab in front, bed behind)
PART_MIN_SCORE = 0.3


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def axes(yaw):
    return np.array([math.cos(yaw), math.sin(yaw)]), np.array([-math.sin(yaw), math.cos(yaw)])


def _profile(est: O.Estimate, top_view=None):
    """Along the long axis (u from the footprint centre along est.yaw): the top heights and the widths of the two end thirds.
    Widths come from the top look's mask projected onto the thing's upper half when there is one (finer than the voxels)."""
    eu, ev = axes(est.yaw)
    P = est.points
    d = P[:, :2] - np.asarray(est.centre)
    u, h = d @ eu, P[:, 2] - est.table_z
    lo_u, hi_u = np.percentile(u, 2), np.percentile(u, 98)
    L = hi_u - lo_u
    a_end, b_end = u < lo_u + L / 3, u > hi_u - L / 3
    out = {"L": float(L)}
    out["h"] = [float(np.percentile(h[a_end], 95)) if a_end.sum() > 3 else float("nan"), float(np.percentile(h[b_end], 95)) if b_end.sum() > 3 else float("nan")]
    W = None
    if top_view is not None:
        cam, mask = top_view.cam, top_view.mask
        Q = cam.mask_points_on_plane(mask, est.table_z + 0.6 * est.height)
        Q = Q[np.isfinite(Q).all(1)]
        if len(Q) > 50:
            dq = Q[:, :2] - np.asarray(est.centre)
            W = (dq @ eu, dq @ ev)
    if W is None:
        xy = O.footprint(P, est.res, est.table_z, "shadow")
        dq = xy - np.asarray(est.centre)
        W = (dq @ eu, dq @ ev)
    uu, vv = W
    lo2, hi2 = np.percentile(uu, 1), np.percentile(uu, 99)
    L2 = hi2 - lo2
    ws = []
    # the very ends (18 % of the length): a brush head is narrow at the tip but its neck can widen behind it
    for sel in (uu < lo2 + 0.18 * L2, uu > hi2 - 0.18 * L2):
        ws.append(float(np.percentile(vv[sel], 92) - np.percentile(vv[sel], 8)) if sel.sum() > 5 else float("nan"))
    out["w"] = ws
    return out


def _parts_job(rgb, cam, own_mask, centre, yaw, z, parts):
    """Car parts in a (top) wrist image: votes for which end of the long axis is the front. -> (vote, details)."""
    seg = SG.segmenter()
    res = seg.many(rgb, [p for p, _ in parts], 0.2, 20)
    eu, _ = axes(yaw)
    own = own_mask if own_mask is not None else None
    vote, det = 0.0, []
    for text, pol in parts:
        sc, ms = res[text]
        for s, m in zip(sc[:3], ms[:3]):
            if s < PART_MIN_SCORE:
                continue
            if own is not None:
                inside = float((m & own).sum()) / max(1, int(m.sum()))
                if inside < 0.6:
                    continue
            Q = cam.mask_points_on_plane(m, z)
            Q = Q[np.isfinite(Q).all(1)]
            if len(Q) < 5:
                continue
            uc = float((Q[:, :2].mean(0) - centre) @ eu)
            vote += pol * float(s) * float(np.tanh(uc / 0.015))
            det.append((text, round(float(s), 2), round(uc, 4)))
    return vote, det


def front_of(ctx, est: O.Estimate, rule, extra, kind=None):
    """Heading (rad) of the thing's front, or None when nothing tells. Votes for the +u end (u: the footprint's long axis): SAM 3 parts
    of the kind in the top look (PARTS: where they lie along the axis), plus half a vote from the shape rule (low / wide / narrow end;
    a full vote when the kind has no parts). -> (yaw or None, info)."""
    if rule is None or not est.ok:
        return None, {"rule": rule}
    top = extra.get("top")
    pr = _profile(est, top[2] if top else None)
    info = {"rule": rule, "h": [round(x, 4) for x in pr["h"]], "w": [round(x, 4) for x in pr["w"]], "L": round(pr["L"], 3)}
    h0, h1 = pr["h"]
    w0, w1 = pr["w"]
    g = 0.0  # > 0: the shape says the front is the +u end
    if rule in ("low", "vehicle") and np.isfinite(h0) and np.isfinite(h1):
        g = float(np.clip((h0 - h1) / 0.005, -1.0, 1.0))
    elif rule in ("wide", "narrow") and np.isfinite(w0) and np.isfinite(w1):
        g = float(np.clip((w1 - w0) / 0.003, -1.0, 1.0)) * (1.0 if rule == "wide" else -1.0)
    parts = PARTS.get(kind)
    vote, by = g, "height" if rule in ("low", "vehicle") else "width"
    if parts and top is not None:
        rgb, cam, v = top
        z = est.table_z + (0.7 if rule == "vehicle" else 0.6) * est.height
        pv, det = yield from ctx.call(_parts_job, rgb, cam, v.mask, np.asarray(est.centre), est.yaw, z, parts)
        info.update(parts=det, pvote=round(pv, 3))
        vote = pv + 0.5 * g
        by = "parts" if abs(pv) > 0.5 * abs(g) else by + "+parts"
    info.update(g=round(g, 3), vote=round(vote, 3))
    if abs(vote) <= 0.05:
        return None, info
    info["by"] = by
    yaw = est.yaw + (0.0 if vote > 0 else math.pi)
    info["front_deg"] = round(math.degrees(wrap(yaw)), 1)
    return wrap(yaw), info
