"""A look up the belt with the left wrist camera before the first thing has to be taken or left, and the choice that follows from it.

The head camera sees the belt only from x ~ -0.7 on: a thing comes into its view some 35 steps before the hand must set off for it,
while the things behind it are still out of sight. Choosing by a fixed score as each thing arrives took another thing for the one in
the photo, or none, in about one episode in five (simulator truth, 1100 held-out episodes), while the same scores rank the right thing
first among all the things of an episode in 93 of 100. Everything that will ride past is on the belt from the start, so:
- the left wrist camera first looks up the belt from a pose a short joint move away from the start pose (robot model: the belt from
  x ~ -0.7 to beyond -1.6 is in the image, a 10 cm thing 40-70 pixels across, about what the head camera gives);
- the things found there are described like the head camera's detections (colour make-up + DINOv2) and kept by their place on the
  belt (the belt carries them on at the speed fitted to the head camera's tracks);
- a thing that rides into the head camera's view is linked to the thing the look up the belt found at that place;
- the target is the best match among everything still to come or in reach - not the first thing over a threshold.
Inputs: the left wrist RGB image, joints (camera pose by the robot model and hand-eye calibration), SAM 3, the DINOv2 encoder already in
use. Nothing from assets or layouts; how many things ride the belt is not assumed.
"""
from __future__ import annotations


import numpy as np

from .. import belt_see as BS
from .. import calib
from .. import seg as SG
from . import _pick_from_conveyor_by_image_see as V

TZ = calib.TABLE_Z
LEFT = 0
# where the camera is held and what it looks at (the first that the arm reaches)
VIEWS = (((-0.50, -0.30, 1.20), (-1.15, 0.03, TZ + 0.03)), ((-0.50, -0.20, 1.20), (-1.15, 0.03, TZ + 0.03)), ((-0.40, -0.30, 1.20), (-1.15, 0.03, TZ + 0.03)),
         ((-0.60, -0.30, 1.20), (-1.15, 0.03, TZ + 0.03)), ((-0.50, -0.30, 1.10), (-1.15, 0.03, TZ + 0.03)))
N_LOOKS = 2
ACROSS = (-0.32, 0.40)  # m: how far across (y) something may lie and still be on the belt (the arms' workspace; the belt is narrower)
X_NEAR = -0.45  # nothing nearer than this along the belt is taken from this view (the head camera has it)
SAME = 0.05  # m: detections of two looks this close (after the belt's travel) are one thing
LINK = (0.12, 0.12)  # m along / across the belt: a head track this close to where an upstream thing should be now can be that thing ...
ALIKE = 0.70  # ... if the two cameras' views of it look alike (same descriptors, wrist view against head view; held-out probe, simulator
# truth beside 387 pairs: the same thing 0.88 (98% over 0.70), two different things 0.56 (9% over 0.70))
UNLIKE = 0.60  # a link made by place alone is dropped when the views turn out less alike than this
LINK_PLACE = 0.07  # m: a head track seen only cut so far (no appearance yet) is linked by place alone within this ...
LINK_CLEAR = 0.03  # m: ... if no other upstream thing is nearly as close
X_SEEN = -0.50  # an upstream thing that should be this far into the head camera's view and has no head track is not counted any more
FLOOR = 0.56  # the best match is taken from this score on (things other than the one in the photo: median 0.53)
WAIT = 0.02  # a thing still coming (one camera's score) is waited for only if it leads the best thing in
# the head camera's view (two cameras' scores) by more than this: one view's score is the noisier of the two (the same thing's two
# scores differ by 0.05 sd), and waiting for a near-tie lets the thing at hand ride out of reach. Held-out development runs, the
# rule replayed on the recorded scores: 0.01-0.03 is a plateau (0 and 0.04 or more are worse); a calibration against simulator
# truth - on another robot or belt check that the two cameras' scores of one thing still agree to within ~0.05.


def pose(rig, q_near):
    """Joints for the look up the belt (nearest to q_near), or None."""
    for cam, aim in VIEWS:
        got = rig.solve_view(LEFT, np.array(cam), np.array(aim), q_near, rolls=(0.0, 0.5, -0.5, 1.0, -1.0, 1.57, -1.57, 3.14))
        if got is not None:
            return got[0]
    return None


def preview_job(wcam, wrgb, wself, prompts, t):
    """Things on the belt in one wrist image taken looking up the belt. -> [dict(t, sam, prompt, box, mask (cropped), foot, mid, area,
    border, desc)]: foot = where the mask's lowest pixels meet the belt plane (its end nearest the camera), mid = where its middle's
    ray meets the plane 2 cm up."""
    seg = SG.segmenter()
    res = seg.many(wrgb, list(prompts), 0.1, 60)
    H, W = wrgb.shape[:2]
    cands = []
    for p in prompts:
        sc, ms = res[p]
        for s_, m in zip(sc, ms):
            if wself is not None:
                m = m & ~wself
            a = int(m.sum())
            if s_ < 0.3 or a < 120 or a > 0.15 * H * W:
                continue
            vs, us = np.nonzero(m)
            low = vs >= vs.max() - 2
            foot = wcam.to_plane(np.array([us[low].mean() + 0.5]), np.array([vs.max() + 0.5]), TZ)[0]
            mid = wcam.to_plane(np.array([us.mean() + 0.5]), np.array([vs.mean() + 0.5]), TZ + 0.02)[0]
            if not (np.isfinite(foot).all() and np.isfinite(mid).all()):
                continue
            if not (ACROSS[0] <= foot[1] <= ACROSS[1]) or foot[0] > X_NEAR:
                continue
            cands.append((float(s_), m, p, foot[:2].copy(), mid[:2].copy()))
    cands.sort(key=lambda c: -c[0])
    out = []
    for s_, m, p, foot, mid in SG.dedup(cands, overlap=0.6):
        vs, us = np.nonzero(m)
        box = (int(vs.min()), int(vs.max()) + 1, int(us.min()), int(us.max()) + 1)
        border = bool(box[0] <= 1 or box[2] <= 1 or box[1] >= H - 1 or box[3] >= W - 1)
        out.append({"t": int(t), "sam": s_, "prompt": p, "box": box, "mask": m[box[0]:box[1], box[2]:box[3]].copy(), "foot": foot, "mid": mid, "area": int(m.sum()),
                    "border": border, "desc": V.describe(wrgb, m)})
    return out


class Upstream:
    """The things the looks up the belt found: each kept by where it was at the step of its image."""

    def __init__(self):
        self.things = []  # dict(id, obs [(step, place (2,), detection)], track (head track id or None), gone)
        self.looks = 0

    def add(self, t, dets, v=None):
        """The detections of one look (step t). v: the belt's velocity per step if known (else two looks a few steps apart are
        matched as they lie: the belt moves a few mm a step). -> the thing id of each detection."""
        ids = []
        for d in dets:
            p = 0.5 * (np.asarray(d["foot"], dtype=np.float64) + np.asarray(d["mid"], dtype=np.float64))
            best = None
            for th in self.things:
                t0, p0, _ = th["obs"][-1]
                if t0 == t:
                    continue
                pred = p0 + (np.asarray(v[:2], dtype=np.float64) * (t - t0) if v is not None else 0.0)
                dist = float(np.hypot(*(p - pred)))
                if dist < SAME and (best is None or dist < best[0]):
                    best = (dist, th)
            if best is not None:
                best[1]["obs"].append((int(t), p, d))
                ids.append(best[1]["id"])
            else:
                self.things.append({"id": len(self.things), "obs": [(int(t), p, d)], "track": None, "gone": False})
                ids.append(self.things[-1]["id"])
        self.looks += 1
        return ids

    def place(self, th, t, v):
        """Where the thing is at step t (its latest sighting carried on by the belt)."""
        t0, p0, _ = th["obs"][-1]
        return p0 + np.asarray(v[:2], dtype=np.float64) * (t - t0)

    def score(self, th, photo_desc):
        """Mean similarity of the thing's sightings to the photo's product (whole sightings if there are any), or None."""
        s = []
        whole = [o for o in th["obs"] if not o[2]["border"]] or th["obs"]
        for _, _, d in whole:
            if "sim" not in d and photo_desc is not None and "crop" in d["desc"]:
                d["sim"] = V.similarity(photo_desc, d["desc"])["total"]
            if "sim" in d:
                s.append(d["sim"])
        return float(np.mean(s)) if s else None

    def of_track(self, tid):
        return next((th for th in self.things if th["track"] == tid), None)

    def desc(self, th):
        """The appearance of the thing's latest whole sighting (any sighting if none is whole), or None."""
        whole = [o for o in th["obs"] if not o[2]["border"]] or th["obs"]
        d = whole[-1][2]["desc"]
        return d if "crop" in d else None

    def link(self, tracks, t, v):
        """Link head tracks to the upstream things that should be where they are now: near the thing's place and looking like it
        (a track seen only cut so far: by place alone when one upstream thing is clearly the nearest; checked again once it has been
        seen whole). -> [(track id, thing id, m, likeness or None)] new links."""
        new = []
        by_id = {tr.id: tr for tr in tracks}
        for th in self.things:  # links made by place alone: the appearance once there is one
            tr = by_id.get(th["track"]) if th["track"] is not None else None
            if tr is not None and th.get("alike") is None:
                a = self._alike(th, tr)
                if a is not None:
                    th["alike"] = a
                    if a < UNLIKE:
                        th["track"] = None
        free = [th for th in self.things if th["track"] is None and not th["gone"]]
        taken = {th["track"] for th in self.things if th["track"] is not None}
        for tr in tracks:
            if tr.id in taken or not free:
                continue
            p = 0.5 * (np.asarray(tr.pos_at(t, v, key="base"), dtype=np.float64)[:2] + np.asarray(tr.pos_at(t, v, key="xy"), dtype=np.float64)[:2])
            near = []
            for th in free:
                off = np.abs(self.place(th, t, v) - p)
                if off[0] <= LINK[0] and off[1] <= LINK[1]:
                    near.append((float(np.hypot(*off)), th))
            if not near:
                continue
            near.sort(key=lambda r: r[0])
            alike = [(self._alike(th, tr), d, th) for d, th in near]
            if alike[0][0] is not None:
                a, d0, th = max(alike, key=lambda r: r[0])
                if a < ALIKE:
                    continue
            else:
                d0, th = near[0]
                a = None
                if len(tr.dets) < 3 or d0 > LINK_PLACE or (len(near) > 1 and near[1][0] - d0 < LINK_CLEAR):
                    continue
            th["track"], th["alike"] = tr.id, a
            free.remove(th)
            taken.add(tr.id)
            new.append((tr.id, th["id"], round(d0, 3), None if a is None else round(a, 3)))
        for th in free:  # should be well inside the head camera's view by now and no track took it: not a thing riding the belt
            if float(self.place(th, t, v)[0]) > X_SEEN:
                th["gone"] = True
        return new

    def _alike(self, th, tr):
        """How alike the upstream thing and a head track look (mean over the track's latest whole views), or None."""
        ud = self.desc(th)
        hs = [d.desc for d in tr.good()[-3:] if getattr(d, "desc", None) is not None and "crop" in d.desc]
        if ud is None or not hs:
            return None
        return float(np.mean([V.similarity(ud, h)["total"] for h in hs]))


def ordinary_choice(B, t, x_gone=-0.08):
    """The target among everything known on the belt: head tracks (appearance from the head views, and from the look up the belt
    when linked) and upstream things not yet in the head camera's view. The best match of all that can still be caught is taken as
    soon as it rides in the head camera's view; while a better match is still coming, nothing else is. -> (track or None, why).
    Leaves the table it chose from in B.up.table (for the log)."""
    up = B.up
    v = B.items.v if B.items.v is not None else B.v
    photo = B.photo.desc if B.photo is not None else None
    if v is not None:
        seen = [tr for tr in B.items.tracks if not tr.passed and len(tr.dets) >= 2 and BS.moving(tr)]
        for tid, k, d, a in up.link(seen, t, v):
            B.confirmed.add(tid)  # found where the look up the belt put it: a thing riding the belt
            up.linked = getattr(up, "linked", []) + [(int(t), tid, k, d, a)]
    sure = {tr.id for tr in B.riders(sure=True)}
    rows = []
    for tr in B.riders(sure=True):
        if tr.id in B.wrong or tr.id in B.passed or B.x_now(tr, t) > x_gone:
            continue  # (taken in vain, given up, or past the hand's reach: the best of the rest is what can still be done)
        s_head = B.score(tr)
        th = up.of_track(tr.id)
        s_up = up.score(th, photo) if th is not None else None
        got = [s for s in (s_head, s_up) if s is not None]
        if not got:
            continue
        rows.append({"s": float(np.mean(got)), "track": tr.id, "up": None if th is None else th["id"], "head": s_head, "pre": s_up, "x": round(B.x_now(tr, t), 3)})
    if v is not None:
        for th in up.things:
            if th["gone"]:
                continue
            tid = th["track"]
            if tid is not None:  # in the head camera's view: counted above once its track is a sure rider; until then it is still coming
                tr = B.track(tid)
                if tid in sure or tid in B.wrong or tid in B.passed or tr is None or tr.passed or B.x_now(tr, t) > x_gone:
                    continue
            x = float(up.place(th, t, v)[0])
            if tid is None and x > x_gone:
                continue
            s_up = up.score(th, photo)
            if s_up is not None:
                rows.append({"s": s_up, "track": None, "up": th["id"], "head": None, "pre": s_up, "x": round(x, 3)})
    rows.sort(key=lambda r: -r["s"])
    up.eligible_rows=rows
    up.table = [{k: (round(x, 3) if isinstance(x, float) else x) for k, x in r.items()} for r in rows]
    if not rows:
        return None, "nothing scored yet"
    best = rows[0]
    if best["track"] is None:
        here = next((r for r in rows if r["track"] is not None), None)
        if here is None or best["s"] > here["s"] + WAIT:
            return None, f"best match {best['s']:.3f} (upstream thing {best['up']}) is still coming"
        best = here  # nothing still coming is clearly better than the best thing in view
    gap = best["s"] - max([r["s"] for r in rows if r is not best] or [best["s"] - 1.0])
    tr = B.track(best["track"])
    if best["s"] < FLOOR:
        return None, f"best {tr.id} {best['s']:.3f} matches too little"
    return tr, f"best of {len(rows)} on the belt: {best['s']:.3f}, lead {gap:.3f}"



def choose(B,t,x_gone=-.08):
    from . import _pick_from_conveyor_by_image_local_identity as identity
    B.up.eligible_rows=[]
    B.up.new_local_decision=None
    native,why=ordinary_choice(B,t,x_gone)
    match=getattr(B.up,'local_match',None)
    row=identity.within(B.up.eligible_rows,match,WAIT)
    if row is None or row['s']<FLOOR:return native,why
    tid=row['track'];native_id=None if native is None else native.id
    if tid==native_id:return native,why
    B.up.new_local_decision=(tid,native_id,match)
    if tid is None:
        B.target=None
        return None,'照片多块纹理两次对应，等此物进入头部视野'
    return B.track(tid),f'照片多块纹理两次对应上游轨迹 {match}，头部已确认'
