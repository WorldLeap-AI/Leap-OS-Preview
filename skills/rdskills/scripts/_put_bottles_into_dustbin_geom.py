"""Helpers of scripts/put_bottles_into_dustbin.py (only that script uses them): measured round bodies (bottles, cans) standing or lying on
the table, two-finger pinch candidates on them, the opening of a container seen from the head camera plus one top look of a wrist camera,
and hand poses that hold a carried thing over that opening.

Everything comes from the images (SAM 3 masks, visual hulls built by skills.inspect / estimate_all), the joints and the robot / camera /
table calibration. Category common sense used (written where it is used): a bottle is a round body, upright or lying on its side; a lying
one's height equals its width; the opening of a container is a flat outline, its inside darker than its surroundings is not assumed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np
import torch

from .. import calib, grasp as G, objects as O, vessels as V
from ..kin import hand_rot, side_rot

TZ = calib.TABLE_Z
TIP = calib.TIP
HALF_OPEN = 0.5 * calib.OPEN_GAP  # fingertip half gap, hand fully open
MAX_W = 0.072  # widest body the open fingers take with a few mm to spare on each side (gap 8.9 cm)
# Widest upright body, as measured, that a level hand takes around it. The hull of the head view and one side look runs wide (held-out,
# against truth: a 7.0 cm bottle measured 8.3-8.8 cm, an 8.0 cm one 8.2-8.9 cm), so a limit near the hand's opening (8.9 cm) sent the
# hand to the neck or high up the body, where a touch tips the bottle over. Category common sense instead: a bottle is made to be held
# by a hand; the cost below still prefers the narrower places.
SIDE_W = 0.095
STAND_H = 0.12  # a round body this tall or taller stands upright (lying bottles are 5-8 cm high, standing ones 17-25 cm)


def rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def as_np(R):
    return np.asarray(R.cpu().numpy() if hasattr(R, "cpu") else R, dtype=np.float64)


def as_t(R):
    return torch.as_tensor(np.asarray(R, dtype=np.float64), dtype=torch.float32)


# ---------------------------------------------------------------------------------------------------------------- measured bottles


@dataclass
class Body:
    """One round body on the table, from its visual hull. Lying: axis (unit xy), s along it from `centre`, profile of widths along s;
    standing: profile of widths along the height."""

    key: int
    found: object  # skills.Found (head mask)
    est: object  # objects.Estimate
    standing: bool
    centre: np.ndarray  # xy
    axis: np.ndarray  # unit xy (lying: along the body; standing: (1, 0))
    length: float  # lying: end to end; standing: height
    width: float  # body width (median of the profile)
    top: float  # z of the highest point
    prof: list = field(default_factory=list)  # [(s, width, perpendicular offset of the middle)] (lying) / [(z, width, cx, cy)] (standing)
    arm: int | None = None
    state: str = "table"  # table / held / bin / failed
    tries: int = 0
    measured: bool = False
    neck: int = 0  # lying: +1 the narrower end (a bottle's neck) is towards +axis, -1 towards -axis, 0 the ends look alike
    circ: tuple | None = None  # standing, measured: (cx, cy, r) of the circle inscribed in the hull's section of the body

    @property
    def xy(self):
        return self.centre

    def width_at(self, s, half=0.012):
        w = [p[1] for p in self.prof if abs(p[0] - s) <= half]
        return max(w) if w else self.width

    def width_up(self, z, half=0.012):
        """Standing: the body's width at height z (env). The hull of a round body seen from two or three sides is a polygon around it;
        its narrowest extent is scaled so that the body's own section has the width of the circle inscribed in it (vessels.body_circle)."""
        band = [p[1] for p in self.prof if abs(p[0] - z) <= half]
        w = max(band) if band else self.width
        if self.circ is not None and self.width > 1e-6:
            w *= min(1.0, 2.0 * self.circ[2] / self.width)
        return w

    def point(self, s):
        """Lying: the axis point at s (its height = half the local width: a round body on its side)."""
        perp = np.array([-self.axis[1], self.axis[0]])
        off = [p[2] for p in self.prof if abs(p[0] - s) <= 0.006]
        m = float(np.mean(off)) if off else 0.0
        xy = self.centre + s * self.axis + m * perp
        return np.array([xy[0], xy[1], TZ + 0.5 * self.width_at(s)])

    def sample_points(self):
        """Points on the surface (N, 3) in the env frame: what the hands and the opening must accommodate."""
        out = []
        if self.standing:
            r = 0.5 * self.width
            for z in np.linspace(TZ + 0.005, self.top - 0.005, 6):
                w = [p for p in self.prof if abs(p[0] - z) <= 0.01]
                rr = 0.5 * max(p[1] for p in w) if w else r
                for k in range(8):
                    a = k * math.pi / 4
                    out.append((self.centre[0] + rr * math.cos(a), self.centre[1] + rr * math.sin(a), z))
            out.append((self.centre[0], self.centre[1], self.top))
        else:
            perp = np.array([-self.axis[1], self.axis[0], 0.0])
            ax3 = np.array([self.axis[0], self.axis[1], 0.0])
            for s in np.linspace(-0.5 * self.length + 0.004, 0.5 * self.length - 0.004, 7):
                c = self.point(s)
                rr = 0.5 * self.width_at(s, 0.01)
                for k in range(8):
                    a = k * math.pi / 4
                    out.append(c + rr * (math.cos(a) * perp + math.sin(a) * np.array([0.0, 0.0, 1.0])))
            for s in (-0.5 * self.length, 0.5 * self.length):
                out.append(self.point(s) + 0.0 * ax3)
        return np.asarray(out, dtype=np.float64)

    def surface_points(self, step=0.005, n_ring=24):
        """Dense points on the measured round body's surface (N, 3): the model a silhouette is fitted with."""
        out = []
        ang = np.linspace(0.0, 2 * math.pi, n_ring, endpoint=False)
        if self.standing:
            for z in np.arange(TZ + 0.003, self.top, step):
                w = [p for p in self.prof if abs(p[0] - z) <= 0.006]
                rr = 0.5 * (max(p[1] for p in w) if w else self.width)
                out.append(np.stack((self.centre[0] + rr * np.cos(ang), self.centre[1] + rr * np.sin(ang), np.full(n_ring, z)), 1))
        else:
            perp = np.array([-self.axis[1], self.axis[0], 0.0])
            up = np.array([0.0, 0.0, 1.0])
            for s in np.arange(-0.5 * self.length + 0.003, 0.5 * self.length - 0.002, step):
                c = self.point(s)
                rr = 0.5 * self.width_at(s, 0.006)
                out.append(c + rr * (np.cos(ang)[:, None] * perp + np.sin(ang)[:, None] * up))
        return np.concatenate(out) if out else self.sample_points()

    def summary(self):
        return {"key": self.key, "standing": self.standing, "xy": np.round(self.centre, 3).tolist(), "len": round(self.length, 3),
                "w": round(self.width, 3), "top": round(self.top - TZ, 3), "yaw": round(math.degrees(math.atan2(self.axis[1], self.axis[0])), 1),
                "src": getattr(self.est, "source", "")}


def body_from(key, found, est, standing=None):
    """A Body from a hull estimate. standing None: decided from the measured height (common sense: lying bottles are no taller than
    they are wide, standing ones several times taller)."""
    P = est.points
    if standing is None:
        standing = est.height >= STAND_H or (est.height >= 0.09 and est.aspect < 1.6 and est.height > 1.6 * est.size[1])
    if standing:
        xy = O.footprint(P, est.res, est.table_z, "prism")
        c = xy.mean(0) if len(xy) else np.array(est.centre)
        prof = []
        for z in np.arange(TZ + 0.01, est.top + 1e-9, 0.005):
            sl = P[np.abs(P[:, 2] - z) <= 0.003]
            if len(sl) < 3:
                continue
            ext = [float(np.ptp(sl[:, :2] @ np.array([math.cos(t), math.sin(t)]))) + est.res for t in np.radians(np.arange(0, 180, 15))]
            prof.append((float(z), min(ext), float(sl[:, 0].mean()), float(sl[:, 1].mean())))
        ws = [p[1] for p in prof if TZ + 0.2 * est.height <= p[0] <= TZ + 0.6 * est.height] or [est.size[1]]
        circ = None
        if int(est.info.get("n_views", 0) or 0) >= 2:  # a hull of the head view and a side look: the body is the circle inside its section
            try:
                bc = V.body_circle(est)
            except Exception:  # noqa: BLE001  (a degenerate section: the hull's own extent is used)
                bc = None
            if bc is not None and 0.015 < bc[1] < 0.06:
                circ = (float(bc[0][0]), float(bc[0][1]), float(bc[1]))
        return Body(key, found, est, True, np.asarray(c, dtype=np.float64), np.array([1.0, 0.0]), float(est.height), float(np.median(ws)), float(est.top), prof,
                    circ=circ)
    xy = O.footprint(P, est.res, est.table_z, "seen" if est.info.get("footprint") == "seen" else "prism")
    if len(xy) < 6:
        xy = P[:, :2]
    m = xy.mean(0)
    C = np.cov((xy - m).T)
    w, V = np.linalg.eigh(C)
    ax = V[:, int(np.argmax(w))]
    ax = ax / np.linalg.norm(ax)
    if ax[0] < 0:
        ax = -ax
    perp = np.array([-ax[1], ax[0]])
    s = (xy - m) @ ax
    t = (xy - m) @ perp
    lo, hi = float(s.min()), float(s.max())
    c = m + 0.5 * (lo + hi) * ax
    s = s - 0.5 * (lo + hi)
    L = hi - lo + est.res
    prof = []
    for sc in np.arange(-0.5 * L + 0.005, 0.5 * L - 0.004, 0.005):
        sel = np.abs(s - sc) <= 0.004
        if sel.sum() < 2:
            continue
        prof.append((float(sc), float(np.ptp(t[sel])) + est.res, float(0.5 * (t[sel].max() + t[sel].min()))))
    ws = [p[1] for p in prof if abs(p[0]) <= 0.3 * L] or [est.size[1]]
    width = float(np.median(ws))
    # which end is the neck: the outer third that is clearly narrower (category common sense: a bottle narrows towards its mouth)
    lo_w = [p[1] for p in prof if p[0] < -0.2 * L]
    hi_w = [p[1] for p in prof if p[0] > 0.2 * L]
    neck = 0
    if lo_w and hi_w:
        d = float(np.mean(hi_w) - np.mean(lo_w))
        neck = 1 if d < -0.006 else (-1 if d > 0.006 else 0)
    return Body(key, found, est, False, c, ax, float(L), width, float(TZ + max(width, est.height if est.height_seen >= 1 else width)), prof, neck=neck)


# ---------------------------------------------------------------------------------------------------------------- pinch candidates


TILTS_DEG = (0.0, 25.0, -25.0, 40.0, -40.0, 55.0, -55.0)


def pinch_cands(b: Body, prefer_s=None, keep_out=None, max_w=MAX_W, s_lim=None):
    """Top pinches (grasp.Grasp, for grasp.plan_pick) on a measured body.
    Upright: the TCP on the axis 2-5 cm under the top (neck / shoulder; where the profile does not widen downward inside the finger pads:
    a cone there is squeezed down and out by the closing fingers), any closing direction, the hand leaning up to 55 deg.
    Lying: across the body (closing axis level, perpendicular to the body axis), the TCP at the local axis height, the hand leaning along
    the body axis. prefer_s: the place along a lying body to grasp (default its middle); keep_out: (s_lo, s_hi) not to be used."""
    out = []
    tilts = tuple(math.radians(t) for t in TILTS_DEG)
    if b.standing:
        best = []
        for d in np.arange(0.02, 0.0651, 0.005):
            z = b.top - d
            band = [p for p in b.prof if z - 0.0135 <= p[0] <= z + 0.0125]
            if not band:
                continue
            wmax = max(p[1] for p in band)
            if wmax > MAX_W:
                continue
            lower = [p[1] for p in band if p[0] < z - 0.004]
            upper = [p[1] for p in band if p[0] > z + 0.004]
            widen = (max(lower) - min(upper)) if lower and upper else 0.0
            cost = 0.4 * abs(d - 0.035) + (0.0 if widen <= 0.004 else 2.0 * (widen - 0.004))
            cx = float(np.mean([p[2] for p in band]))
            cy = float(np.mean([p[3] for p in band]))
            best.append((cost, z, wmax, cx, cy))
        best.sort(key=lambda r: r[0])
        if not best:  # nothing narrow enough near the top (a profile from too few views): the default depth
            best = [(0.0, b.top - 0.035, b.width, b.centre[0], b.centre[1])]
        for cost, z, wmax, cx, cy in best[:3]:
            for k in range(6):
                ang = k * math.pi / 6
                g = G.Grasp(np.array([cx, cy, z]), ang, HALF_OPEN, float(wmax), float(cost), float(z - TIP - TZ), False, "neck", tilts)
                g.info.update(depth=round(b.top - z, 4))
                out.append(g)
        return out
    ang = math.atan2(b.axis[1], b.axis[0]) + 0.5 * math.pi
    s_pref = 0.0 if prefer_s is None else float(prefer_s)
    lim = 0.5 * b.length - 0.025
    ss = [s for s in np.arange(-lim, lim + 1e-9, 0.01)] or [0.0]
    ss.sort(key=lambda s: abs(s - s_pref))
    for s in ss:
        if keep_out is not None and keep_out[0] <= s <= keep_out[1]:
            continue
        if s_lim is not None and not (s_lim[0] <= s <= s_lim[1]):
            continue
        w = b.width_at(s)
        if w > max_w:
            continue
        p = b.point(s)
        zt = max(0.004, 0.5 * w - 0.004 - TIP)  # TCP a little under the axis: the V-shaped tips close under the widest part
        p[2] = TZ + zt + TIP
        g = G.Grasp(p, ang, HALF_OPEN, float(w), 0.3 * abs(s - s_pref), float(zt), False, "across", tilts)
        g.info.update(s=round(float(s), 4))
        out.append(g)
        if len(out) >= 8:
            break
    return out


SIDE_PITCH_DEG = (0.0, 12.0, 24.0)


def side_cands(b: Body, fracs=(0.38, 0.30, 0.46, 0.55), max_w=SIDE_W, z_lim=None, base_xy=None, cost0=0.0, min_h=0.06, top_room=0.03):
    """Level-hand grasps around an upright round body (the way people take a standing bottle, and what the benchmark's human demos
    do): the pads at a height where the body is narrow enough for the open hand and does not narrow upward inside the pads (fingers
    closing on a shoulder push the bottle down and out), the closing axis level; approach headings every 30 deg around the direction
    from the arm's base (base_xy), the hand pointing down by up to 24 deg.
    Heights: the given fractions of the body's height first (not lower than min_h above the table: the hand's cross beam; top_room
    under the top), then every centimetre in between, so that a body too wide at those fractions is still taken where it is
    narrower (a waist). The cost grows with the distance from the first fraction, with the width (less room for the fingers either
    side) and with a shoulder inside the pads. z_lim: (lo, hi) allowed pad heights (env z). -> [Grasp]."""
    if not b.standing:
        return []
    h = b.top - TZ
    out = []
    to = math.atan2(b.centre[1] - base_xy[1], b.centre[0] - base_xy[0]) if base_xy is not None else math.pi / 2
    lo, hi = min_h, max(min_h, min(h - top_room, 0.70 * h))  # (above ~70 % a bottle is shoulder and neck: a level grasp there slides off)
    zs = [min(max(lo, f * h), hi) for f in fracs]
    zs += [float(z) for z in np.arange(lo, hi + 1e-9, 0.01) if all(abs(z - q) > 0.007 for q in zs)]
    pref = zs[0]
    # The axis of an upright body is vertical: its place at every height is the centre of its footprint (held-out against truth:
    # 1-4 mm). Not the hull's section at the grasp height (the hull of two views leans away from the cameras higher up: at 60 % of a
    # 24 cm bottle the section was 2.4 cm off, and the hand knocked the bottle over), and not the centre of the circle inscribed in
    # a section either (in the long quadrilateral two views leave, the largest circle can sit anywhere along it: 1.9 cm off once).
    cx, cy = float(b.centre[0]), float(b.centre[1])
    w_body = b.width_up(TZ + 0.35 * h)
    rows = []
    for i, zr in enumerate(zs):
        zc = TZ + zr
        if z_lim is not None and not (z_lim[0] <= zc <= z_lim[1]):
            continue
        if not [p for p in b.prof if abs(p[0] - zc) <= 0.012]:
            continue
        w = b.width_up(zc)
        if w > max_w or w < 0.75 * w_body:  # (much narrower than the body: the neck)
            continue
        shoulder = max(0.0, b.width_up(zc - 0.012, 0.005) - b.width_up(zc + 0.012, 0.005) - 0.005)  # narrowing upward inside the pads
        rows.append((cost0 + (0.01 * i if i < len(fracs) else 0.03 + 0.3 * abs(zr - pref)) + 2.0 * max(0.0, w - MAX_W) + 2.0 * shoulder, zc, w, zr))
    rows.sort(key=lambda r: r[0])
    for c, zc, w, zr in rows[:5]:
        for k in (0, 1, -1, 2, -2, 3, -3):
            psi = to + k * math.radians(30.0)
            g = G.Grasp(np.array([cx, cy, zc]), psi, HALF_OPEN, float(w), c + 0.004 * abs(k), float(zc - TZ), True, "side",
                        tuple(math.radians(p) for p in SIDE_PITCH_DEG))
            g.info.update(frac=round(zr / max(h, 1e-6), 2), w=round(float(w), 4))
            out.append(g)
    return out


# ---------------------------------------------------------------------------------------------------------------- the thing in the hand


@dataclass
class InHand:
    """A held body: its surface points relative to the TCP (env axes, at the moment it was grasped), its centre and lowest point.
    shift: how the body is taken to sit in the hand relative to where it was measured (env axes, at the grasp)."""

    arm: int
    R: np.ndarray  # hand rotation at the grasp
    tcp: np.ndarray  # TCP at the grasp
    rel: np.ndarray  # (N, 3) points - tcp
    c_rel: np.ndarray  # centre - tcp
    body: Body
    standing: bool
    s: float = 0.0  # lying: where along the body the hand is
    width: float = 0.06  # width between the fingers
    dense: np.ndarray = None  # (M, 3) dense surface points - tcp (silhouette fits)
    shift: np.ndarray = None
    kind: str = "top"  # how the hand holds it: "neck" / "across" (pinched from above) or "side" (level hand around it)

    def placed(self, tcp, psi):
        """Points of the thing for a TCP at `tcp` with the hand turned by psi about the vertical from the grasp rotation."""
        return np.asarray(tcp) + self.rel @ rot_z(psi).T


SAG = 0.015  # a round body pinched across from above settles this far down into the V-shaped fingertips once lifted (held-out: 1.1-2.3 cm)


def in_hand(arm, R, tcp, body: Body, s=0.0, width=0.06, centre_on=None, sag=None, kind="top"):
    """The thing as the hand holds it after closing. Closing fingers centre a round body between them: along the closing axis the body's
    axis ends up at the TCP (centre_on: the axis point at the grasp height, as measured); a lying body pinched from above then sinks
    `sag` along the approach into the fingertips' V."""
    P = body.sample_points()
    D = body.surface_points()
    c = np.array([body.centre[0], body.centre[1], 0.5 * (TZ + body.top)])
    tcp = np.asarray(tcp, dtype=np.float64)
    Rn = as_np(R)
    shift = np.zeros(3)
    if centre_on is not None:
        u = np.array([Rn[0, 1], Rn[1, 1], 0.0])
        if np.linalg.norm(u) > 1e-6:
            u /= np.linalg.norm(u)
            shift -= float((np.asarray(centre_on, dtype=np.float64) - tcp) @ u) * u
    if sag is None:
        sag = 0.0 if body.standing else SAG
    if sag:
        a = Rn[:, 0]
        if a[2] < -0.5:  # from above
            shift += sag * a
    return InHand(arm, Rn, tcp, P + shift - tcp, c + shift - tcp, body, body.standing, s, width, D + shift - tcp, shift, kind)


# ---------------------------------------------------------------------------------------------------------------- the opening


@dataclass
class Opening:
    centre: np.ndarray  # xy
    z: float  # height of the opening's plane (rim)
    half: tuple  # half sizes along its own axes
    yaw: float  # heading of its first axis
    source: str = ""
    info: dict = field(default_factory=dict)

    def inside(self, xy, margin=0.0):
        d = np.asarray(xy, dtype=np.float64)[..., :2] - self.centre
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        a = d @ np.array([c, s])
        b = d @ np.array([-s, c])
        return (np.abs(a) <= self.half[0] - margin) & (np.abs(b) <= self.half[1] - margin)


V_DARK = 40  # HSV value below which a pixel is "dark" (the inside of an open container seen from above)


def dark_regions(rgb, exclude=None, min_area=2500, open_px=5):
    """Large dark connected regions of an image, holes filled (the bottom of a container shows lighter inside its dark opening).
    Common sense used: the inside of an open container seen from above is in shadow, darker than the floor and the table.
    -> [mask] largest first."""
    hsv = cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2HSV)
    dark = (hsv[:, :, 2] < V_DARK).astype(np.uint8)
    if exclude is not None:
        dark[exclude] = 0
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((open_px, open_px), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(dark, 8)
    out = []
    for k in np.argsort(-st[1:, cv2.CC_STAT_AREA]) + 1:
        if st[k, cv2.CC_STAT_AREA] < min_area:
            break
        m = (lab == k).astype(np.uint8)
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        filled = np.zeros_like(m)
        cv2.drawContours(filled, cs, -1, 1, -1)
        if exclude is not None:
            filled[exclude] = 0
        out.append(filled.astype(bool))
    return out


def head_opening_job(cam, rgb, prompts, robot_m, min_area=2500):
    """The container named in the instruction, in the head image: SAM 3 masks for its prompts (the robot's own body removed), the best
    large one that is mostly dark inside (its opening); if SAM 3 names none, the largest dark region. -> (mask, score, source) or None."""
    from .. import seg as SG

    seg = SG.segmenter()
    res = seg.many(rgb, list(prompts), 0.12, min_area)
    hsv = cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2HSV)
    dark = hsv[:, :, 2] < V_DARK
    best = None
    for text in prompts:
        sc, ms = res[text]
        for s, m in zip(sc, ms):
            m = m & ~robot_m
            a = int(m.sum())
            if a < min_area or float(dark[m].mean()) < 0.5:
                continue
            val = float(s) + 0.05 * (text == prompts[0])
            if best is None or val > best[0]:
                best = (val, m, float(s), text)
    if best is not None:
        return best[1], best[2], best[3]
    regs = dark_regions(rgb, exclude=robot_m, min_area=min_area)
    if not regs:
        return None
    return regs[0], 0.0, "dark"


def wrist_opening_job(cam, rgb, prompts, self_m, head_cam, head_mask, z_lo, z_hi, min_area=1500):
    """Top look at the container: its mask in the wrist image (SAM 3, the candidate that best overlaps the head mask's cone), then the
    plane sweep: the height z at which the head mask and the wrist mask, both projected on the plane z, agree best is the height of the
    opening's outline (a flat outline seen from two places projects to the same region only on its own plane). -> (Opening, info)."""
    from .. import seg as SG

    seg = SG.segmenter()
    res = seg.many(rgb, list(prompts), 0.1, min_area)
    hsv = cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2HSV)
    dark = hsv[:, :, 2] < V_DARK
    cands = []
    for text in prompts:
        sc, ms = res[text]
        for s, m in zip(sc, ms):
            if self_m is not None:
                m = m & ~self_m
            if m.sum() >= min_area and float(dark[m].mean()) >= 0.5:
                cands.append((float(s), m, text))
    for m in dark_regions(rgb, exclude=self_m, min_area=min_area)[:2]:  # the dark opening itself (SAM 3 often names its bottom instead)
        cands.append((0.0, m, "dark"))
    info = {"n_cands": len(cands)}
    # grid on candidate planes around where the head sees the opening
    vs, us = np.nonzero(head_mask)
    mid = head_cam.to_plane(np.array([us.mean() + 0.5]), np.array([vs.mean() + 0.5]), 0.5 * (z_lo + z_hi))[0]
    gx, gy = np.meshgrid(np.arange(mid[0] - 0.45, mid[0] + 0.451, 0.01), np.arange(mid[1] - 0.45, mid[1] + 0.451, 0.01), indexing="xy")
    gxy = np.stack((gx.ravel(), gy.ravel()), 1)

    def inside(c, m, P):
        u, v, d = c.project(P)
        ok = (d > 0.02) & (u >= 0) & (u < m.shape[1]) & (v >= 0) & (v < m.shape[0])
        hit = np.zeros(len(P), bool)
        hit[ok] = m[v[ok].astype(int), u[ok].astype(int)]
        return hit, ok

    best = None
    for s, m, text in cands:
        for z in np.arange(z_lo, z_hi + 1e-9, 0.005):
            P = np.concatenate((gxy, np.full((len(gxy), 1), z)), 1)
            a, oka = inside(head_cam, head_mask, P)
            b, okb = inside(cam, m, P)
            both = oka & okb
            inter = float((a & b & both).sum())
            uni = float(((a | b) & both).sum())
            if uni < 50:
                continue
            iou = inter / uni
            val = iou + 0.02 * s
            if best is None or val > best[0]:
                best = (val, z, iou, m, s, text)
    if best is None:
        return None, info
    _, z, iou, m, s, text = best
    P = np.concatenate((gxy, np.full((len(gxy), 1), z)), 1)
    b, okb = inside(cam, m, P)
    border = bool(m[0].any() or m[-1].any() or m[:, 0].any() or m[:, -1].any())  # (then the outline is the part the top look saw)
    pts = gxy[b].astype(np.float32)
    info.update(z=round(float(z), 4), iou=round(float(iou), 3), sam=round(s, 3), prompt=text, border=border, n=int(len(pts)))
    if len(pts) < 30:
        return None, info
    (cx, cy), (w, h), ang = cv2.minAreaRect(pts)
    op = Opening(np.array([cx, cy]), float(z), (0.5 * w, 0.5 * h), math.radians(ang), "head+top")
    op.info.update(info)
    return op, info


def head_only_opening(head_cam, head_mask, z):
    """Fallback: the head mask on an assumed plane (the opening is below the table's edge, which hides part of it from the head)."""
    P = head_cam.mask_points_on_plane(head_mask, z)
    P = P[np.isfinite(P[:, 0])]
    if len(P) < 30:
        return None
    (cx, cy), (w, h), ang = cv2.minAreaRect(P[:, :2].astype(np.float32))
    return Opening(np.array([cx, cy]), float(z), (0.5 * w, 0.5 * h), math.radians(ang), "head")


def look_target(head_cam, head_mask, z):
    vs, us = np.nonzero(head_mask)
    return head_cam.to_plane(np.array([np.median(us) + 0.5]), np.array([np.median(vs) + 0.5]), z)[0]


# ---------------------------------------------------------------------------------------------------------------- over the opening


DROP_PSI = (0.0, 0.5, -0.5, 1.0, -1.0, 1.57, -1.57, 2.1, -2.1, 3.14)


def plan_drop(arms, arm, held: InHand, op: Opening, q_near, clear=0.04, margin=0.03):
    """A hand pose that holds the thing over the opening: its centre over a point of the opening (the middle first, then towards the
    arm), all of it inside the outline less `margin`, its lowest point `clear` above the table (the opening's plane is lower than the
    table here; the higher of the two counts), the hand turned only about the vertical. -> dict(tcp, R, q, psi) or None."""
    base = np.asarray(calib.ARM_BASE_POS[arm][:2])
    to_arm = base - op.centre
    to_arm = to_arm / max(1e-9, np.linalg.norm(to_arm))
    side = np.array([-to_arm[1], to_arm[0]])
    lowest = max(TZ, op.z) + clear
    R0 = as_np(held.R)
    # a little towards the arm first (a shorter reach; the human demos let go just past the table's edge), then the middle and around
    for k, j in ((0.05, 0.0), (0.0, 0.0), (0.09, 0.0), (0.05, 0.04), (0.05, -0.04), (-0.04, 0.0), (0.0, 0.06), (0.0, -0.06)):
        target = op.centre + k * to_arm + j * side
        for psi in DROP_PSI:
            Rz = rot_z(psi)
            rel = held.rel @ Rz.T
            c = Rz @ held.c_rel
            tcp = np.array([target[0] - c[0], target[1] - c[1], lowest - rel[:, 2].min()])
            pts = tcp + rel
            if not op.inside(pts, margin).all():
                continue
            R = Rz @ R0
            q, ok = arms.solve(arm, tuple(tcp), as_t(R), q_near, seeds=16, iters=50)
            if ok:
                return {"tcp": tcp, "R": R, "q": q, "psi": psi, "target": target}
    return None


def droppers(arms, op: Opening, q_now):
    """Which arms can hold something over the opening (hand straight down over its middle, any heading)."""
    out = []
    for a in (0, 1):
        for h in (0.18, 0.25, 0.32):
            p = np.array([op.centre[0], op.centre[1], max(TZ, op.z) + h])
            if any(arms.solve(a, tuple(p), hand_rot(ang, t), q_now[a], seeds=12, iters=40)[1] for ang in (0.0, 1.57) for t in (0.0, 0.4, -0.4)):
                out.append(a)
                break
    return out


def hand_clear(arms, qa, qb, margin=0.015):
    """The two arms' body models (hands, wrists, forearms) keep `margin` apart at joints qa (left), qb (right)."""
    Pa, ra = arms.body(0, qa)
    Pb, rb = arms.body(1, qb)
    d = torch.cdist(Pa[0], Pb[0]) - ra[:, None] - rb[None, :]
    return float(d.min()) > margin, float(d.min())


def body_clear_of(arms, arm, q, pts, margin=0.0):
    """The arm's body keeps `margin` from points (N, 3), leaving out the open fingers (they are meant to be at the thing) and the
    cross beam's middle sphere (2 cm radius 7 cm behind the TCP: on a body 8 cm wide its model touches what the real beam clears by 2.8 cm;
    the beam's four corner points stay in the check)."""
    P, r = arms.body(arm, q)
    keep = [k for k in range(P.shape[1]) if k >= 4 and k != 8]
    P, r = P[0][keep], r[keep]
    d = torch.cdist(P, torch.as_tensor(np.asarray(pts), dtype=torch.float32)) - r[:, None]
    return float(d.min()) > margin


def side_frames(heading_deg, pitch_deg):
    """Level (or slightly down-pointing) hand frames approaching at `heading`; both flips."""
    return [side_rot(math.radians(heading_deg), math.radians(pitch_deg), f) for f in (False, True)]
