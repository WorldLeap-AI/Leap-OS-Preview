"""One correction per carry for store_tools_in_toolbox.

Each time a thing is taken and put into its place, the script's own choices (where along the thing the hand closes, how deep, where
and how turned the thing is let go, how high, how fast it is carried) get one small correction `a` (a vector in [-LIMIT, LIMIT]^NA,
a = 0: the script's own choice). The correction is a function of what the script itself measured (the thing's outline: how long, how
wide): `features` -> `actor`. It was learned from exploration in simulation (one random correction per carry; reward: the thing
counted in its place; simulator truth was used for the reward and for the analysis only) and is stored below as a small table over
the measured outline (a radial-basis lookup: a thing unlike every entry gets no correction). Nothing here reads anything but the
script's own estimates.
"""

import math

import numpy as np

# the correction's parts and their size at a = 1
NAMES = ("ds", "dzt", "px", "py", "pyaw", "dzr", "spd", "lift", "sq")
UNIT = {
    "ds": 0.012,  # closing line moved along the thing's long axis, towards its wider end (m)
    "dzt": 0.004,  # fingertips higher (m)
    "px": 0.008,  # the place moved along the thing's long axis as it will lie, towards its wider end (m)
    "py": 0.008,  # the place moved across that axis (m)
    "pyaw": math.radians(8.0),  # the thing turned more about the vertical when put down (rad)
    "dzr": 0.008,  # let go higher (m)
    "spd": 0.5,  # carry speed x exp(spd)
    "lift": 0.02,  # lifted higher before it is carried (m)
    "sq": 1.0,  # >= 0.5: the closing directions tried are square to the part of the thing the hand closes on (its local axis)
}
NA = len(NAMES)
LIMIT = 3.0
SQ_COST = 0.6  # with `sq`: per rad the closing axis is off square to the part (10 deg = 0.1: more than a 30 deg lean of the hand costs)
NPROF = 9

# the learned table: (measured long side, short side of the outline in m) -> correction. SCALE: how unlike an entry a thing may be
# (per axis; beyond GATE of these from every entry: no correction)
SCALE = (0.012, 0.008)
GATE = 4.0
TABLE = (
    ((0.235, 0.079), {"ds": -1.4, "sq": 1.0, "py": 0.33}),
    ((0.168, 0.043), {"ds": 0.5}),
    ((0.155, 0.0625), {"ds": -0.35, "dzr": -1.0}),
    ((0.065, 0.0625), {"sq": 1.0}),
)


def wide_end(est):
    """+1 / -1: the end of the thing's long axis (+u / -u, u = heading est.yaw) at which its outline is wider; when the two ends
    are much alike, the end its centroid lies nearer to. Also returns both votes (width, centroid) for the records."""
    u = np.array([math.cos(est.yaw), math.sin(est.yaw)])
    v = np.array([-u[1], u[0]])
    d = est.points[:, :2] - est.points[:, :2].mean(0)
    s, t = d @ u, d @ v
    lo, hi = float(s.min()), float(s.max())
    third = (hi - lo) / 3.0
    a, b = t[s < lo + third], t[s > hi - third]
    wa = float(a.max() - a.min()) if len(a) >= 3 else 0.0
    wb = float(b.max() - b.min()) if len(b) >= 3 else 0.0
    e_w = 1.0 if wb >= wa else -1.0
    e_c = 1.0 if 0.5 * (hi + lo) <= 0 else -1.0
    e = e_w if abs(wb - wa) > 0.25 * max(wa, wb, 1e-6) else e_c
    return e, e_w, e_c


def local_axis(est, xy, radius=0.03, ratio=1.8):
    """Heading (rad) of the part of the thing round the point xy: the principal axis of the estimate's points within `radius` of it,
    when that neighbourhood is at least `ratio` times longer than wide (a handle, a bar); else the whole outline's heading."""
    P = np.asarray(est.points, dtype=np.float64)[:, :2]
    near = P[np.hypot(P[:, 0] - xy[0], P[:, 1] - xy[1]) <= radius]
    if len(near) >= 12:
        w, V = np.linalg.eigh(np.cov((near - near.mean(0)).T))
        if w[1] > 1e-10 and math.sqrt(w[1]) >= ratio * math.sqrt(max(w[0], 1e-12)):
            return float(math.atan2(V[1, 1], V[0, 1])), True
    return float(est.yaw), False


def outline_axis(est):
    """Heading (rad) of the principal axis of the whole thing seen from above (for a long thing without a straight part where the
    hand closes: two splayed handles). The estimate's own heading (its rectangle's long side) when the points say nothing."""
    P = np.asarray(est.points, dtype=np.float64)[:, :2]
    if len(P) < 12:
        return float(est.yaw)
    w, V = np.linalg.eigh(np.cov((P - P.mean(0)).T))
    if w[1] > 1e-10 and math.sqrt(w[1]) >= 1.2 * math.sqrt(max(w[0], 1e-12)):
        return float(math.atan2(V[1, 1], V[0, 1]))
    return float(est.yaw)


def features(est, place, hm, in_case=False, arm=0):
    """What the script measured, as a vector: the thing's size, its width along its long axis (from the narrow end), its place's fit."""
    e, e_w, e_c = wide_end(est)
    u = np.array([math.cos(est.yaw), math.sin(est.yaw)]) * e
    v = np.array([-u[1], u[0]])
    d = est.points[:, :2] - est.points[:, :2].mean(0)
    s, t = d @ u, d @ v
    edges = np.linspace(float(s.min()), float(s.max()) + 1e-9, NPROF + 1)
    prof = np.zeros(NPROF)
    for i in range(NPROF):
        m = (s >= edges[i]) & (s < edges[i + 1])
        if m.sum() >= 3:
            prof[i] = float(t[m].max() - t[m].min())
    parts = place.get("parts", {}) if place is not None else {}
    floor = (place["floor"] - est.table_z) if place is not None else 0.0
    f = [est.size[0], est.size[1], est.height, float(s.max()), float(-s.min()), *prof.tolist(),
         float(parts.get("low", 0.0)), float(parts.get("snug", 0.0)), floor, hm["top"] - est.table_z, float(bool(in_case)), float(arm), e_w, e_c]
    return np.asarray(f, dtype=np.float64), e


def unpack(a):
    a = np.clip(np.asarray(a, dtype=np.float64).reshape(-1), -LIMIT, LIMIT)
    return {n: float(a[i]) * UNIT[n] for i, n in enumerate(NAMES)}


def nearest(obs):
    """(index of the table entry most like the thing, how unlike it is in SCALE units)."""
    x = np.asarray(obs[:2], dtype=np.float64)
    d2 = [((x[0] - c[0]) / SCALE[0]) ** 2 + ((x[1] - c[1]) / SCALE[1]) ** 2 for c, _ in TABLE]
    k = int(np.argmin(d2))
    return k, math.sqrt(d2[k])


def actor(obs):
    """The learned correction for a thing with this measured outline (zero for a thing unlike every table entry)."""
    x = np.asarray(obs[:2], dtype=np.float64)
    d2 = np.array([((x[0] - c[0]) / SCALE[0]) ** 2 + ((x[1] - c[1]) / SCALE[1]) ** 2 for c, _ in TABLE])
    if float(d2.min()) > GATE ** 2:
        return np.zeros(NA)
    w = np.exp(-0.5 * (d2 - d2.min()))
    w /= w.sum()
    A = np.array([[row.get(n, 0.0) for n in NAMES] for _, row in TABLE])
    return w @ A


def decide(ctx, obs, info):
    """The correction for this carry."""
    return np.clip(actor(obs), -LIMIT, LIMIT)
