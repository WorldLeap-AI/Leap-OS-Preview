"""Choices of scripts/put_bottles_into_dustbin.py that were learned from restarts in the simulator (put_bottles_rl): for every planned
grasp, which of the reachable grasps to take given the route the hand has to go to its pre-grasp, how the route over the top is
flown, and how often a level grasp is tried before a new look. PARAMS all None / 0 / 2 is version 3's behaviour exactly.

Inputs are the script's own quantities only (the planned grasps, the arm's joints, the obstacle points from its own estimates)."""

# route_pen: cost added to a grasp option for the kind of route to its pre-grasp ("direct", "line", "via", "high_safe", "high",
#            "high_noik"); None: routes are not looked at when choosing (version 3).
# slack:     options up to this much worse than the best one (grasp.plan_pick cost units) are compared by route.
# safe_high: 1: the route over the top comes down behind the pre-grasp and goes in level (when such a route is clear).
# side_tries: grasps of one level-hand plan sequence before the thing is looked at again (version 3: 2).
# arc:       1: before the detours, try going round the thing on an arc to the pre-grasp's side (IK followed, clearance checked).
# mask_check: 1: a close measurement far from the coarse centre is kept when its footprint reaches the place where the thing's head mask touches the table.
# strict_view: 1: a shape that fell back to the head view alone is not taken as a close measurement.
# upright_h: 1: the coarse shape of a thing taken as standing is the head mask's cone cut at the height its own mask gives
#            (upright_height), not at the monocular height; the side look is planned for that height.
# foot_h_tol: (edit set c3) the foot centre is used only when the height the head mask gives is within this of the close look's height.
# relook_on_miss: 1: after a close look that did not find the thing, the head looks again before the next try (edit set c2).
# foot_check: > 0 (metres): a close look's centre of an upright thing that is further than this from the foot centre its head mask gives
#            is moved onto that foot centre (edit set c2).
# foot_k:    [src:rl] upright_height: the axis lies foot_k radii behind where the mask's lowest pixels meet the table (along the view);
# top_dz:    [src:rl] upright_height: the top lies top_dz above the height the mask's highest pixels give (a narrow cap shows little).
#            Both from development runs with one (foot_k, top_dz) per episode, foot_k 0.15-0.90 at top_dz 0.02 and top_dz 0-0.04 at
#            foot_k 0.45 (layout seeds 130-131 of put_bottles_rl's spare set): the whole-episode outcomes showed no dependence on either
#            over these ranges (fix_o2 STATUS, put_bottles), so each is the middle of its explored range
PARAMS = {'route_pen': {'direct': 0.0, 'line': 0.0, 'arc': 0.0, 'via': 0.0, 'high_safe': 0.15, 'high': 0.3, 'high_noik': 1.0}, 'slack': 0.08, 'max_routes': 10, 'safe_high': 1, 'arc': 1, 'side_tries': 1, 'mask_check': 1, 'strict_view': 1, 'upright_h': 1, 'foot_check': 0.02, 'foot_h_tol': 0.015, 'relook_on_miss': 1,
          'foot_k': 0.525, 'top_dz': 0.02}
# [src:hand-set] the height from the thing's own mask is taken when it is of the same order as the monocular one: between these
# multiples of it (outside: the mask has run into something behind the thing, or lost its top)
MONO_RATIO = (0.5, 2.0)


def params(ctx=None):
    p = dict(PARAMS)
    if ctx is not None:
        over = ctx.mem.get("corr")  # development (exploration runs set it); absent in deployment
        if over:
            p.update(over)
    return p


def plausible_height(h, h_mono):
    """Whether the height from the thing's own mask is taken instead of the monocular one (which runs short for tall things): it is
    positive and of the same order as the monocular height (no monocular height: taken)."""
    if h is None or h <= 0.0:
        return False
    if h_mono is None or h_mono <= 0.0:
        return True
    return MONO_RATIO[0] * h_mono <= h <= MONO_RATIO[1] * h_mono


def upright_height(cam, mask, table_z, pct=3.0, k=None, dz=None):
    """Height of an upright thing from its mask in a camera that looks down on the table from the front. The mask's lowest pixels
    are where the thing stands: their rays meet the table plane at its foot, on the camera's side. The mask's width just above
    them, across the viewing direction, is the foot's width, which gives the foot's centre and its far side. The rays of the mask's
    highest pixels pass the vertical through the far side at the height of the top. Two constants (PARAMS foot_k, top_dz; chosen by
    exploration runs on the task's outcomes): how many radii behind the lowest pixels' table point the axis lies, and how far above
    the highest pixels' height the top is. (The monocular height runs short for tall things; the head mask's cone cut at that height
    then has its footprint too long.)
    -> (height above the table, foot centre xy) or None."""
    import numpy as np

    vs, us = np.nonzero(mask)
    if len(vs) < 30:
        return None
    lo = vs >= np.percentile(vs, 100.0 - pct)
    Pb = cam.to_plane(us[lo] + 0.5, vs[lo] + 0.5, table_z)
    Pb = Pb[np.isfinite(Pb[:, 0])]
    if len(Pb) < 3:
        return None
    base = np.median(Pb[:, :2], 0)
    u = base - np.asarray(cam.pos)[:2]
    dist = float(np.linalg.norm(u))
    if dist < 0.05:
        return None
    u = u / dist
    perp = np.array([-u[1], u[0]])
    low5 = vs >= np.percentile(vs, 80.0)
    Q = cam.to_plane(us[low5] + 0.5, vs[low5] + 0.5, table_z)
    Q = Q[np.isfinite(Q[:, 0])]
    if len(Q) < 5:
        return None
    k = PARAMS["foot_k"] if k is None else k
    dz = PARAMS["top_dz"] if dz is None else dz
    lat = Q[:, :2] @ perp
    w = float(np.ptp(lat))  # the foot's width, as measured
    if w <= 0.0:
        return None
    # along the view: k radii behind where the lowest 3 % of the mask meets the table; across it: the middle of the mask's lowest
    # fifth (the lowest pixels of a thing off the image's middle are not under its axis)
    centre = (float(base @ u) + k * 0.5 * w) * u + 0.5 * float(lat.min() + lat.max()) * perp
    far = centre + 0.5 * w * u
    hi = vs <= np.percentile(vs, pct)
    d = cam.rays(us[hi] + 0.5, vs[hi] + 0.5)
    dxy = d[:, :2]
    den = (dxy ** 2).sum(1)
    ok = den > 1e-9
    if not ok.any():
        return None
    t = ((far - np.asarray(cam.pos)[:2]) @ dxy[ok].T) / den[ok]
    z = np.asarray(cam.pos)[2] + t * d[ok, 2]
    return float(np.median(z) - table_z) + dz, centre  # (the mask's highest 3 % lies under the top: caps are narrow)


def top_margin(b, default=0.07):
    """How much higher than its estimated top an upright thing not yet measured from close by may reach."""
    return 0.01 if str(getattr(getattr(b, "est", None), "source", "")) == "head+upright" else default


def route_arg(ctx, arm, body, obst):
    """What plan_pinch needs to compare grasp options by route, or None (version 3)."""
    p = params(ctx)
    if not p.get("route_pen") and not p.get("pick"):
        return None
    P = body.est.points
    return {"pen": p.get("route_pen") or {}, "slack": float(p.get("slack", 0.0)), "max": int(p.get("max_routes", 10)), "safe_high": int(p.get("safe_high", 0)),
            "arc": int(p.get("arc", 0)), "obst": obst, "target": P[:: max(1, len(P) // 300)], "q_wide": ctx.shell.q_wide[arm].clone(), "pick": p.get("pick")}
