"""Flat upright things on the table (a block, a tile, a letter shape) handled by their outline: where to look from, how to measure,
how to lay one outline on another, how to grasp and carry so that the thing ends where a planar motion says.

  look_options / plan_looks      top-down wrist looks for one or both arms (batched IK over heights x rolls; the pair of poses whose arm
                                 bodies stay apart), arms_gap / gap_to_many / line_samples for the clearance checks
  measure_job                    one top-down wrist image -> footprint raster + height (the height whose prism explains the head and the
                                 wrist silhouettes best: prism_silhouette); lab_of, head_mask_for
  register                       planar.register refined on blurred outlines (theta to ~0.02 deg, t to ~0.05 mm); compose / inverse
  estimate_from, grasps_aligned  a prism Estimate from a raster; grasp candidates closing square to the outline's principal axis (axis_yaw)
  plan_move, to_pickplan         pick the thing and put it down moved by a planar motion T: grasp, lift, place and approach on one IK branch
  hold_spot, line_ok             where the first arm waits with its thing; whether a Cartesian line can be followed
  turn_lines, carry_turn         a carry while the hand turns about the vertical, also by more than half a turn (segments in a motion.Chain)
  singular                       'T-shaped blocks' -> 'T-shaped block'

Merged 2026-11-10 from acct2-swap_T's `_swap_T_geo.py`, unchanged, after its held-out validation (swap_T s100 + s102: 70/70 with these
functions; placement error <= 3.0 mm / 0.4 deg against development truth). Inputs: RGB images, joints, the robot model and the camera
calibration; no object model.
"""

from __future__ import annotations

from dataclasses import replace
import math

import cv2
import numpy as np
import torch

from . import calib, grasp as G, objects as O, planar as PL, seg as SG
from .cameras import look_rotation
from .kin import hand_rot

TZ = calib.TABLE_Z


# ---------------------------------------------------------------------------------------------------------------- words


def singular(phrase):
    """'T-shaped blocks' -> 'T-shaped block' (the last word only; plain English plurals)."""
    w = str(phrase).strip().split()
    if not w:
        return str(phrase)
    last, low = w[-1], w[-1].lower()
    if low.endswith("ies") and len(low) > 4:
        last = last[:-3] + "y"
    elif low.endswith(("ches", "shes", "xes", "sses")):
        last = last[:-2]
    elif low.endswith("s") and not low.endswith("ss"):
        last = last[:-1]
    return " ".join(w[:-1] + [last])


# ---------------------------------------------------------------------------------------------------------------- small geometry


def rot2(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s], [s, c]])


def rotz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def compose(T1, T2):
    """The registration T2 after T1 (both planar.register dicts) as one {theta, t, c, centre} (c = T1's c)."""
    th = wrap(T1["theta"] + T2["theta"])
    c = np.asarray(T1["c"], dtype=np.float64)
    t = PL.apply(T2, PL.apply(T1, c[None]))[0] - c
    return {"theta": th, "t": t, "c": c, "centre": c + t, "iou": min(T1.get("iou", 1.0), T2.get("iou", 1.0))}


def inverse(T):
    """The inverse motion of a registration (maps dst back onto src)."""
    c2 = np.asarray(T["centre"], dtype=np.float64)
    th = -T["theta"]
    c = np.asarray(T["c"], dtype=np.float64)
    # x = R(-th)(x' - c - t) + c  ->  with pivot c2 = c + t:  x = R(-th)(x' - c2) + c2 + (c - c2)
    return {"theta": th, "t": c - c2, "c": c2, "centre": c, "iou": T.get("iou", 1.0)}


def axis_yaw(r: PL.Raster):
    """Heading of the outline's principal axis (second moments of the footprint), (-pi/2, pi/2]."""
    P = r.points()
    if len(P) < 10:
        return 0.0
    C = np.cov((P - P.mean(0)).T)
    w, V = np.linalg.eigh(C)
    v = V[:, int(np.argmax(w))]
    a = math.atan2(v[1], v[0])
    if a <= -math.pi / 2:
        a += math.pi
    elif a > math.pi / 2:
        a -= math.pi
    return a


# ---------------------------------------------------------------------------------------------------------------- two arms


def arms_gap(arms, q0, q1):
    """Smallest distance between the two arms' body models (hand, wrist camera, links from the elbow; radii subtracted), metres."""
    P0, r0 = arms.body(0, torch.as_tensor(q0, dtype=torch.float32)[None])
    P1, r1 = arms.body(1, torch.as_tensor(q1, dtype=torch.float32)[None])
    d = torch.cdist(P0[0], P1[0]) - r0[:, None] - r1[None, :]
    return float(d.min())


def gap_to_many(arms, arm, q, others):
    """Smallest arms_gap between `arm` at q and the other arm at each joint vector in `others`."""
    g = 9.0
    for qo in others:
        g = min(g, arms_gap(arms, q, qo) if arm == 0 else arms_gap(arms, qo, q))
    return g


def line_samples(q0, q1, n=6):
    q0, q1 = torch.as_tensor(q0, dtype=torch.float32), torch.as_tensor(q1, dtype=torch.float32)
    return [q0 + (q1 - q0) * (k / n) for k in range(n + 1)]


# ---------------------------------------------------------------------------------------------------------------- looks


def look_options(arms, rig, arm, tgt, q_near, heights, rolls, seeds=16, iters=50):
    """Joint solutions putting `arm`'s wrist camera straight above tgt at each height x roll about the view axis (one batched IK, body
    clear of the table). -> [(cost, dict(q, E, h, roll))] cheapest first (cost = joint motion + a little for the height)."""
    tgt = np.asarray(tgt, dtype=np.float64)
    specs, poses = [], []
    for h in heights:
        pos = tgt + np.array([0.0, 0.0, h])
        for r in rolls:
            E = np.eye(4)
            E[:3, :3] = look_rotation(pos, tgt + np.array([0.0, 1e-4, 0.0]), r)
            E[:3, 3] = pos
            Tt = rig.tcp_for_camera(arm, E)
            specs.append((h, r, E))
            poses.append((torch.tensor(Tt[:3, 3], dtype=torch.float32), torch.tensor(Tt[:3, :3], dtype=torch.float32)))
    accept = lambda Q: arms.clear(arm, Q, table_margin=0.012, obstacle_margin=0.025)  # noqa: E731
    sol = arms.solve_many(arm, poses, q_near, seeds=seeds, iters=iters, accept=accept)
    qn = torch.as_tensor(q_near, dtype=torch.float32)
    out = []
    for (h, r, E), (q, ok) in zip(specs, sol):
        if ok:
            out.append((float((q - qn).abs().max()) + 0.5 * abs(h - heights[0]), {"q": q, "E": E, "h": h, "roll": r}))
    out.sort(key=lambda o: o[0])
    return out


def plan_looks(arms, rig, q_now, targets, heights=(0.20, 0.235, 0.17, 0.27), rolls=tuple(np.linspace(-math.pi, math.pi, 13)[:-1]), min_gap=0.04,
               keep=16):
    """Top-down wrist looks for both arms at once. targets {arm: (x, y, z)}: each arm's camera straight above its target; the pair whose
    arm bodies stay min_gap apart (the hands are 17 cm wide; two looks at things 9 cm apart can clash) with the least joint motion.
    -> {arm: dict(q, E, h, roll, gap)}; {"seq": True, ...} when no pair is clear (look one after the other); an arm without any
    solution is missing."""
    opts = {a: look_options(arms, rig, a, tgt, q_now[a], heights, rolls)[:keep] for a, tgt in targets.items()}
    arms_ = list(targets)
    if len(arms_) == 1 or any(not opts[a] for a in arms_):
        return {a: opts[a][0][1] for a in arms_ if opts[a]}
    best = None
    for c0, o0 in opts[0]:
        for c1, o1 in opts[1]:
            if best is not None and c0 + c1 >= best[0]:
                continue
            g = arms_gap(arms, o0["q"], o1["q"])
            if g >= min_gap:
                best = (c0 + c1, o0, o1, g)
    if best is None:  # no pair clear: one after the other
        return {"seq": True, 0: opts[0][0][1], 1: opts[1][0][1]}
    o0, o1 = dict(best[1]), dict(best[2])
    o0["gap"] = o1["gap"] = round(best[3], 3)
    return {0: o0, 1: o1}


# ---------------------------------------------------------------------------------------------------------------- measuring


def prism_silhouette(cam, xy, h, layers=5, close=3):
    """Image mask of an upright prism (footprint points xy (N, 2) on the table, height h) seen by cam."""
    P = np.concatenate([np.column_stack((xy, np.full(len(xy), TZ + h * k / (layers - 1)))) for k in range(layers)])
    m = cam.silhouette(P, dilate=1).astype(np.uint8)
    if close:
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((close, close), np.uint8))
    return m.astype(bool)


def _iou(a, b):
    u = float((a | b).sum())
    return float((a & b).sum()) / u if u > 0 else 0.0


def _pick_mask(cam, rgb, res_, prompts, self_mask, near_xy, z_mid, lab_ref, max_d=0.06):
    """The mask (of any prompt) whose table projection lies nearest near_xy, colour nearest lab_ref (chroma), not cut by the border."""
    best = None
    for text in prompts:
        sc, ms = res_[text]
        for s, m in zip(sc, ms):
            if self_mask is not None:
                m = m & ~self_mask
            a = int(m.sum())
            if a < 150 or a > 150000:
                continue
            P = cam.mask_points_on_plane(m, z_mid)
            P = P[np.isfinite(P).all(1)]
            if len(P) < 20:
                continue
            c = np.median(P, 0)[:2]
            d = float(np.linalg.norm(c - near_xy))
            if d > max_d:
                continue
            border = bool(m[:2].any() or m[-2:].any() or m[:, :2].any() or m[:, -2:].any())
            de = 0.0
            lab = lab_of(rgb, m)
            if lab_ref is not None and lab is not None:
                de = float(math.hypot(lab[1] - lab_ref[1], lab[2] - lab_ref[2]))
            val = d + 0.0015 * de - 0.02 * float(s) + (0.05 if border else 0.0)
            if best is None or val < best[0]:
                best = (val, m, float(s), text, c, border, de, lab)
    return best


def lab_of(rgb, mask):
    if mask is None or mask.sum() < 20:
        return None
    return np.median(cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2LAB)[mask].astype(np.float32), 0)


def measure_job(cam, rgb, prompts, self_mask, near_xy, lab_ref, head, head_mask, h_fixed=None, h_range=(0.006, 0.045), span=0.16, res=0.0005):
    """One top-down wrist image of a flat upright thing -> its footprint raster and height.
    The thing's mask: SAM 3 for the prompts, the candidate nearest near_xy (and nearest the colour lab_ref). The footprint is the set of
    table points whose column (table to height h) the mask covers (planar.footprint, side walls cut away); h is the height whose prism
    best explains the head camera's mask and this mask together (silhouette IoU), unless h_fixed is given.
    -> dict(raster, h, mask, lab, info) or None."""
    seg = SG.segmenter()
    texts = list(prompts) + (["object"] if "object" not in prompts else [])
    res_ = seg.many(rgb, texts, 0.1, 60)
    z_mid = TZ + 0.5 * (h_fixed or 0.02)
    near_xy = np.asarray(near_xy, dtype=np.float64)
    best = _pick_mask(cam, rgb, res_, list(prompts), self_mask, near_xy, z_mid, lab_ref)
    if best is None:
        best = _pick_mask(cam, rgb, res_, ["object"], self_mask, near_xy, z_mid, lab_ref, max_d=0.04)
    if best is None:
        return None
    _, m, s, text, c, border, de, lab = best
    m = SG.refine_mask(m, keep_largest=True)  # no closing: it would round the inner corners
    views = [(cam, m, self_mask)]
    info = {"sam": round(s, 3), "prompt": text, "border": border, "dlab": round(de, 1), "area_px": int(m.sum())}
    if h_fixed is not None:
        hs = [float(h_fixed)]
    else:
        hs = list(np.arange(h_range[0], h_range[1] + 1e-9, 0.002))
    fits = []
    for h in hs:
        F = PL.footprint(views, h, c, span=span, res=res)
        if F.img.sum() < 200:
            continue
        if len(hs) == 1:
            fits.append((0.0, h, F, 0.0, 0.0))
            break
        P = F.points()
        P = P[:: max(1, len(P) // 2500)]
        s_w = _iou(prism_silhouette(cam, P, h), m)
        s_h = _iou(prism_silhouette(head, P, h, close=2), head_mask) if head_mask is not None else 0.0
        fits.append((s_w + s_h, h, F, s_w, s_h))
    if not fits:
        return None
    sc, h, F, s_w, s_h = max(fits, key=lambda f: f[0])
    if len(hs) > 1:  # parabolic refinement of h around the best (scores are smooth in h)
        k = [f[1] for f in fits].index(h)
        if 0 < k < len(fits) - 1:
            y0, y1, y2 = fits[k - 1][0], fits[k][0], fits[k + 1][0]
            den = y0 - 2 * y1 + y2
            if den < -1e-9:
                dh = 0.5 * (y0 - y2) / den * (fits[k + 1][1] - fits[k][1])
                h2 = h + float(np.clip(dh, -0.002, 0.002))
                F = PL.footprint(views, h2, c, span=span, res=res)
                h = h2
    info.update(h=round(h, 4), iou_wrist=round(s_w, 3), iou_head=round(s_h, 3), area_cm2=round(F.area * 1e4, 2))
    return {"raster": F, "h": h, "mask": m, "lab": None if lab is None else [float(x) for x in lab], "info": info}


def head_mask_for(found):
    return found.mask if found is not None else None


# ---------------------------------------------------------------------------------------------------------------- registration


def _soft(r: PL.Raster, centre, span, res, sigma):
    R = r.resample(centre, span, res)
    img = cv2.GaussianBlur(R.img.astype(np.float32), (0, 0), sigma)
    val = None if R.valid is None else cv2.erode(R.valid.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(np.float32)
    return R, img, val


def register(src: PL.Raster, dst: PL.Raster, yaw0=0.0, yaw_span=math.pi, res=0.0005, sigma=1.5):
    """planar.register (coarse-to-fine IoU, 0.25 deg / 0.5 mm) refined on blurred outlines at 0.5 mm: theta to 0.02 deg, t to 0.05 mm.
    Same result convention as planar.register (x' = R(theta)(x - c) + c + t, c = src centroid)."""
    T = PL.register(src, dst, yaw0, yaw_span)
    if T is None:
        return None
    span = max(src.span, dst.span)
    c_s, c_d = src.centroid(), dst.centroid()
    _, S, _ = _soft(src, c_s, span, res, sigma)
    _, D, V = _soft(dst, c_d, span, res, sigma)
    n = D.shape[0]
    mid = np.array([(n - 1) / 2.0, (n - 1) / 2.0])
    W = V if V is not None else np.ones_like(D)
    Dw = D * W
    dn = float(np.sqrt((Dw * D).sum())) + 1e-9

    def score(th, sh):
        cs, sn = math.cos(th), math.sin(th)
        M = np.array([[cs, -sn, mid[0] - cs * mid[0] + sn * mid[1] + sh[0]], [sn, cs, mid[1] - sn * mid[0] - cs * mid[1] + sh[1]]])
        w = cv2.warpAffine(S, M, (n, n), flags=cv2.INTER_LINEAR)
        return float((w * Dw).sum()) / (float(np.sqrt((w * w * W).sum())) * dn + 1e-9)

    th = T["theta"]
    sh = (np.asarray(T["t"]) - (c_d - c_s)) / res
    best = score(th, sh)
    for step_th, step_px in ((math.radians(0.2), 0.5), (math.radians(0.08), 0.25), (math.radians(0.03), 0.1)):
        moved = True
        it = 0
        while moved and it < 12:
            moved, it = False, it + 1
            for dth, dx, dy in ((step_th, 0, 0), (-step_th, 0, 0), (0, step_px, 0), (0, -step_px, 0), (0, 0, step_px), (0, 0, -step_px)):
                s2 = score(th + dth, sh + np.array([dx, dy]))
                if s2 > best + 1e-7:
                    best, th, sh, moved = s2, th + dth, sh + np.array([dx, dy]), True
    t = (c_d - c_s) + sh * res
    th = wrap(th)
    return {"theta": float(th), "t": t, "c": c_s, "iou": T["iou"], "corr": best, "centre": c_s + t, "theta0": T["theta"]}


# ---------------------------------------------------------------------------------------------------------------- grasping


def estimate_from(r: PL.Raster, h, grid=0.002):
    """An objects.Estimate (prism voxels) from a footprint raster and a height: what the grasp search works on."""
    step = max(1, int(round(grid / r.res)))
    sub = r.img[::step, ::step]
    rr, cc = np.nonzero(sub)
    xy = r.to_world(cc * step + 0.5 * (step - 1), rr * step + 0.5 * (step - 1))
    zs = np.arange(TZ + 0.5 * grid, TZ + h, grid)
    if len(zs) == 0:
        zs = np.array([TZ + 0.5 * h])
    P = np.concatenate([np.column_stack((xy, np.full(len(xy), z))) for z in zs])
    return O.summarise(P, grid, source="footprint", seen=1.0, mode="prism")


def grasps_aligned(est: O.Estimate, yaw, n=10):
    """grasp.candidates in the frame of the outline's principal axis (its 10-degree grid of closing directions then contains the
    directions square to the outline's long sides: closing on two parallel faces does not turn the thing in the fingers)."""
    c = np.array([est.centre[0], est.centre[1]], dtype=np.float64)
    P = est.points.copy()
    P[:, :2] = (P[:, :2] - c) @ rot2(-yaw).T + c
    e2 = replace(est, points=P)
    out = G.candidates(e2, n=max(n, 20), side=False)  # all the search keeps (40): the re-ranking below reaches further down
    R = rot2(yaw)
    for g in out:
        g.pos = g.pos.copy()
        g.pos[:2] = R @ (g.pos[:2] - c) + c
        g.ang = wrap(g.ang + yaw)
        # fingers that must open wide to come down around another part of the thing (the search puts the closing line through the centre
        # of mass even when that leaves 3 mm between a finger and the next part) catch that part with a few mm of hand error: on held-out
        # s101 the right hand closed on the T's crossbar ends 4 times in 10 (reading 0.53 instead of 0.16, placed 2-3 deg off). Prefer a
        # small opening (fingers down in free space) over the last centimetre towards the centre of mass.
        g.cost += OPEN_W * max(0.0, g.half - (0.5 * g.cw + 0.009))
        if g.half - 0.5 * g.cw < 0.006:  # fingers coming down within a few mm of the material (e.g. across the whole 8 cm of a T, 4 mm a side)
            g.cost += 0.3
    # closing square to the outline's axes only (on two parallel faces): an oblique closing line turns the thing as the fingers meet it
    square = [g for g in out if abs(wrap(2.0 * (g.ang - yaw)) % math.pi) < math.radians(1.0) or abs(abs(wrap(2.0 * (g.ang - yaw))) - math.pi) < math.radians(1.0)]
    out = square or out
    out.sort(key=lambda g: g.cost)
    return out


OPEN_W = 8.0


def plan_move(arms, q_arm, arm, est, yaw, T, release_gap=0.003, lift=0.06, carry_dz=0.06, pre_d=0.07, n=8, tilts_deg=(0.0, 15.0, -15.0),
              table_clear=0.002, cands=None):
    """Pick the thing of `est` with `arm` and put it down moved by the planar motion T (planar.register dict): grasp candidates square to
    the outline's axis x hand leans x hand flips; the grasp, pre-grasp, lift, the place (the hand turned by T's angle about the vertical)
    and the approach above it must all solve on one IK branch. -> list of options (best first): dict(g, R, Rp, pos, pre, up, ppos, pabove,
    q, q_pre, q_up, q_place, q_above, tilt, flip, cost).
    cands: grasp candidates to use instead of grasps_aligned(est, yaw) (the first n of them; e.g. only those closing along one
    direction); added 2026-11-11 for arrange_largest_number, the default is unchanged. No candidates -> []."""
    cands = grasps_aligned(est, yaw, n=2 * n)[:n] if cands is None else list(cands)[:n]
    if len(tilts_deg) > 1:  # the hand straight down first; leaning only if nothing reachable that way
        out = plan_move(arms, q_arm, arm, est, yaw, T, release_gap, lift, carry_dz, pre_d, n, tilts_deg[:1], table_clear, cands)
        return out if out else plan_move(arms, q_arm, arm, est, yaw, T, release_gap, lift, carry_dz, pre_d, n, tilts_deg[1:], table_clear, cands)
    th = float(T["theta"])
    Rz = torch.tensor(rotz(th), dtype=torch.float32)
    combos, poses = [], []
    for ci, g in enumerate(cands):
        for td in tilts_deg:
            tilt = math.radians(td)
            for flip in (0.0, math.pi):
                R = hand_rot(g.ang + flip, tilt)
                a = R[:, 0].numpy().astype(np.float64)
                pos = g.pos.copy()
                low = pos[2] + a[2] * G.TIP - 0.011 * abs(math.sin(tilt))
                need = TZ + min(table_clear, g.zt)
                if low < need:
                    pos[2] += need - low
                pre = pos - a * pre_d
                up = pos + np.array([0.0, 0.0, lift])
                pxy = PL.apply(T, pos[None, :2])[0]
                ppos = np.array([pxy[0], pxy[1], pos[2] + release_gap])
                pabove = ppos + np.array([0.0, 0.0, carry_dz])
                Rp = Rz @ R
                combos.append((ci, g, td, flip, R, Rp, pos, pre, up, ppos, pabove, len(poses)))
                poses += [(pos, R), (pre, R), (up, R), (ppos, Rp), (pabove, Rp)]
    if not poses:
        return []
    sol = arms.solve_many(arm, poses, q_arm)
    out = []
    qa = torch.as_tensor(q_arm, dtype=torch.float32)
    for ci, g, td, flip, R, Rp, pos, pre, up, ppos, pabove, k in combos:
        (q, ok), (qp, okp), (qu, oku), (qpl, okpl), (qab, okab) = sol[k : k + 5]
        if not (ok and okp and oku and okpl and okab):
            continue
        if float((qp - q).abs().max()) > 1.2 or float((qu - q).abs().max()) > 1.2 or float((qab - qpl).abs().max()) > 1.2:
            continue
        move = float((qp - qa).abs().max())
        roll = abs(float(qab[5] - qu[5]))  # the wrist turn the carry needs (the block turns with it)
        cost = g.cost + 0.003 * abs(td) + 0.01 * move + 0.02 * max(0.0, roll - abs(th) - 0.3)
        out.append({"g": g, "ci": ci, "R": R, "Rp": Rp, "pos": pos, "pre": pre, "up": up, "ppos": ppos, "pabove": pabove, "q": q, "q_pre": qp,
                    "q_up": qu, "q_place": qpl, "q_above": qab, "tilt": math.radians(td), "flip": flip, "cost": cost, "arm": arm, "turn": th})
    out.sort(key=lambda o: o["cost"])
    return out


def to_pickplan(o, est):
    """A grasp.PickPlan for an option of plan_move (so skills.Held / tcp_for work with it)."""
    return G.PickPlan(o["arm"], o["g"], o["R"], o["pos"], o["pre"], o["up"], o["q"], o["q_pre"], o["q_up"], o["tilt"], o["cost"])


def hold_spot(arms, arm, q_up, R, others, xs=(0.20, 0.24, 0.28, 0.32, 0.36, 0.40), ys=(-0.22, -0.27, -0.17), z=0.11, min_gap=0.06):
    """Where the arm that picked first waits with its thing, out of the other arm's way: the first spot (nearest the middle, at the arm's
    own side) whose arm pose stays min_gap from every pose of the other arm in `others`; else the one with the largest gap.
    -> (pos, q, gap) or None."""
    sx = -1.0 if arm == 0 else 1.0
    poses = [(np.array([sx * x, y, TZ + z]), R) for x in xs for y in ys]
    sol = arms.solve_many(arm, poses, q_up)
    for (p, _), (q, ok) in zip(poses, sol):  # nearest the middle first, lazily (the caller stops at the first that suits it)
        if not ok:
            continue
        g = gap_to_many(arms, arm, q, others)
        if g >= min_gap:
            yield p, q, g


def line_ok(arms, arm, q0, p0, p1, R0, R1=None, v=0.025, lim=0.10):
    """Whether the Cartesian line p0 -> p1 (turning R0 -> R1) can be followed by the IK from q0 (checked a little coarser than it is run)."""
    from .motion import Line

    return Line(arms, arm, q0, p0, p1, R0, 0.0, v=v, R1=R1, lim=lim, eased=True).ok


def turn_lines(arms, arm, q0, p0, p1, R0, turn, grip=0.0, v=0.016, lim=0.10, max_seg=math.radians(100.0), what="carry"):
    """A Cartesian move p0 -> p1 while the hand turns by `turn` (signed; may be more than half a turn, which a single slerped line
    cannot do) about the vertical: segments of at most max_seg, each a Line from the previous one's end. -> (motion.Chain, ok)."""
    from .motion import Chain, Line

    R0 = np.asarray(R0.cpu().numpy() if hasattr(R0, "cpu") else R0, dtype=np.float64)
    p0, p1 = np.asarray(p0, dtype=np.float64), np.asarray(p1, dtype=np.float64)
    n = max(1, int(math.ceil(abs(turn) / max_seg - 1e-9)))
    q, ok, parts = torch.as_tensor(q0, dtype=torch.float32), True, []
    for k in range(1, n + 1):
        Ra, Rb = rotz(turn * (k - 1) / n) @ R0, rotz(turn * k / n) @ R0
        m = Line(arms, arm, q, p0 + (p1 - p0) * (k - 1) / n, p0 + (p1 - p0) * k / n, Ra, grip, v=v, R1=Rb if abs(turn) > 1e-4 else None, lim=lim,
                 eased=n == 1, cap=200, what=what)
        ok &= m.ok
        parts.append(m)
        q = m.goal_q
    return Chain(parts, what=what), ok


def carry_turn(arms, arm, q0, p0, p1, R0, theta, v=0.025):
    """The turn (theta or the other way round, theta -+ 2 pi) whose segmented carry the IK can follow, shorter first. -> turn or None."""
    for turn in sorted((theta, theta - math.copysign(2 * math.pi, theta)), key=abs):
        if abs(turn) > math.radians(300.0):
            continue
        _, ok = turn_lines(arms, arm, q0, p0, p1, R0, turn, v=v)
        if ok:
            return turn
    return None
