"""'Complete the equation by selecting the correct missing number or operator and placing it on the pad, then reset the robot arm.'

Everything comes from the cameras, the joints and the robot model (no assets, no layout):
  1. survey: both arms hold their wrist cameras straight down ~30 cm over the two halves of the table in front of the robot (about
     0.8 mm per pixel); with the arms up the head camera sees the whole table too;
  2. the scene from these three images (_solve_equation_scene): the row of pads (round coasters of one size on a line, read left to
     right as the robot sees them), what lies on each pad, the loose pieces; numerals read against a generic vector font, symbols on
     the symbol tokens read from their marks (_solve_equation_read);
  3. the arithmetic: the most probable reading of the row that has an answer for the one empty pad; while that reading is unsure, its
     least sure numerals are looked at from straight above and read again (glyphs_flat), then the loose piece most likely to be the
     answer is chosen;
  4. a numeral candidate gets a close top-down look and is read again there (glyphs_flat, as the arrange_largest_number port reads the
     same pieces); when it is not the answer, the next candidate is taken (with what the look read). A symbol token is read surely
     from the survey. The empty pad's height and the piece's outline and height are measured (flat.measure_job);
  5. pick and place (_solve_equation_move): fingers squarely on two edges of the outline, pinched 3 mm above the table (flat_grips),
     turned upright to the row on the way (a numeral by the reading, a symbol by the least turn its symmetry allows), the centre of its
     upright box on the empty pad's centre; a piece one hand cannot take all the way is put down between the hands and the other one
     takes it on; a miss is looked at again and tried once more, a drop on the way starts over from the survey;
  6. the end (skills.work_until_done): the head camera (from where the hands are when it sees the pad, else from the observation pose)
     checks that a piece lies on the pad that was empty; if so both arms go back to where they started ("then reset the robot arm"),
     otherwise the script surveys and tries again. No step budget; the thin pieces' heights are measured in every scene (no fixed ones).

V2R (2026-11-11) against V1R: the symbol prompt is a generic object word; close-look reading of the chosen numeral (and of unsure row
numerals) with glyphs_flat; grasps from flat_grips pinched low, hand-off between the hands, drop detection (V1R lost 19 of 40 official
failures in the grasp, 16 to readings).
"""

import math

import numpy as np

from .. import calib, flat
from .. import skills as S
from ..cameras import robot_mask
from ..ground import script
from . import _solve_equation_move as MV
from . import _solve_equation_scene as SC

TZ = calib.TABLE_Z
WR = calib.WRIST_NAMES
SURVEY_XY = ((-0.20, -0.08), (0.20, -0.08))  # each arm's camera over its half of the table in front of the robot (robot geometry)
SURVEY_H = (0.33, 0.31, 0.35, 0.29)
SURVEY_ROLLS = (0.0, math.pi / 12, -math.pi / 12)
CLOSE_H = (0.20, 0.235, 0.17, 0.27)  # a close top-down look at one piece (camera height above it)
HR_ANY = (0.002, SC.ZK_MAX)  # [src:hand-set] search range of a flat piece's height when its kind's height was not measured in the scene
MIN_P = 0.12  # after a first piece was rejected, one less likely than this to be the answer is not looked at
MIN_READ = 0.62  # a close reading that fits no numeral better than this is no reading (glyphs_flat's scale)
ACCEPT_SLACK = 0.02  # the answer's own score this close to the best reading is accepted (a near tie in a centred look)
PAD_LOOK_P = 0.95  # below this the row's best reading gets a close look at its least sure numerals before choosing
MAX_LOOKS = 3  # close looks at loose candidates per episode
# o2_solve c1: a piece only the head saw is taken as a last resort only for an answer the row itself makes likely: at least this share
# of the row's readings (seed 500 layout 32: the answer piece was never detected, and a piece that answers a reading of the row with
# probability 0.001 was put on the pad)
ROW_P_MIN = 0.05  # [src:hand-set]
ROW_RELOOK = True  # [src:hand-set] p_tools s2: a row with no answer gets close looks at its numerals (STATUS 11-11 "next step" 1)
ROW_RELOOK_MAX = 4  # [src:hand-set] at most this many of the row's numerals, least sure first (a close look costs ~20-30 steps)


def _hr(ctx, kind, lo=0.5, hi=2.0, pad=0.006):
    """Search range of a flat piece's (or the pad's) height in a close measurement: around the height the scene measured for its kind
    ([src:measured]; [src:hand-set] half of it to twice it + 6 mm), else HR_ANY."""
    z = (ctx.mem.get("se_zk") or {}).get(kind)
    return (max(0.001, lo * z), hi * z + pad) if z else HR_ANY


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def _views(ctx):
    v = [(ctx.wrist_cam(a), ctx.rgb(WR[a]).copy(), S.wrist_self_mask(ctx, a)) for a in (0, 1)]
    v.append((ctx.head, ctx.rgb("cam_head").copy(), robot_mask(ctx.head, ctx.arms, ctx.q)))
    return v


def _dump(ctx, views, tag):
    if ctx.shell.hook:
        for k, (cam, rgb, sm) in enumerate(views):
            ctx.shell.hook("look", ctx, {"rgb": rgb, "cam": cam, "view": None, "kind": f"{tag}_{k}", "arm": -1,
                                         "extra": {} if sm is None else {"self": sm}})


def _survey(ctx):
    """Both wrist cameras straight down over the table (one move). -> views, or None if no pose."""
    targets = {a: (SURVEY_XY[a][0], SURVEY_XY[a][1], TZ) for a in (0, 1)}
    looks = yield from ctx.call(flat.plan_looks, ctx.arms, ctx.rig, ctx.q.clone(), targets, SURVEY_H, SURVEY_ROLLS, pool="cpu")
    if 0 not in looks or 1 not in looks or looks.get("seq"):
        ctx.note("survey: no pose pair", {a: a in looks for a in (0, 1)}, looks.get("seq"))
        return None
    ctx.note("survey plan", {a: (round(looks[a]["h"], 3), round(math.degrees(looks[a]["roll"]))) for a in (0, 1)})
    yield from MV.go(ctx, {0: looks[0]["q"], 1: looks[1]["q"]}, "survey")
    yield from ctx.steps(1)
    return _views(ctx)


def _head_obs(t, head_index):
    for vi, m, s, cut, a in t.obs:
        if vi == head_index:
            return m
    return None


def _measure(ctx, t, views, prompts, h_range, head_mask=None, n_wrist=2):
    """Outline (footprint raster) and height of a thing from its best whole wrist view in `views` (views[:n_wrist] are wrist views)
    and its head mask."""
    wrist = [o for o in t.obs if o[0] < n_wrist and not o[3]]
    if not wrist:
        return None
    vi, m, s, cut, a = max(wrist, key=lambda o: o[4])
    cam, rgb, sm = views[vi]
    hm = head_mask if head_mask is not None else _head_obs(t, 2)
    meas = yield from ctx.call(flat.measure_job, cam, rgb, list(prompts), sm, np.asarray(t.xy, dtype=np.float64), None, ctx.head, hm, None, h_range)
    if meas is not None:
        meas["view"] = vi
        meas["cut"] = cut
    return meas


def _top_look(ctx, arm, xy):
    """This arm's wrist camera straight above xy (the other hand to the observation pose, out of the way). -> bool."""
    looks = yield from ctx.call(flat.plan_looks, ctx.arms, ctx.rig, ctx.q.clone(), {arm: np.array([xy[0], xy[1], TZ + 0.01])}, CLOSE_H, pool="cpu")
    if arm not in looks:
        return False
    yield from MV.go(ctx, {arm: looks[arm]["q"], 1 - arm: ctx.shell.q_wide[1 - arm]}, "close_look")
    return True


def _inspect(ctx, arm, t, head_mask=None):
    """From the top-down look this arm has now: the piece's mask, height and outline, and for a numeral its glyphs_flat reading.
    -> dict(raster, h, rd, info) or None."""
    rgb = ctx.rgb(WR[arm]).copy()
    cam = ctx.wrist_cam(arm)
    sm = S.wrist_self_mask(ctx, arm)
    prompts = SC.PROMPTS["num"] if t.kind == "num" else SC.PROMPTS["disc"]
    hr = _hr(ctx, t.kind)
    m = yield from ctx.call(flat.measure_job, cam, rgb, list(prompts), sm, np.asarray(t.xy, dtype=np.float64), None, ctx.head, head_mask, None, hr)
    _dump(ctx, [(cam, rgb, sm)], "close")
    if m is None:
        ctx.note("close look: no mask", arm, t.summary())
        return None
    h = float(np.clip(m["h"], *hr))
    if t.kind == "num":
        r, rd = yield from ctx.call(SC.close_read_job, cam, rgb, m["mask"], h, t.xy, pool="cpu")
    else:
        r, rd = m["raster"], None
    if r.img.sum() < 100:
        return None
    ctx.note("close look", arm, {"h": round(h, 4), "read": None if rd is None else (rd["value"], round(rd["score"], 3), round(rd["margin"], 3),
                                                                               round(rd["up_deg"], 1), rd.get("centred")), "meas": m["info"]})
    return {"raster": r, "h": h, "rd": rd, "info": m["info"]}


def _side(xy):
    return (0, 1) if xy[0] < 0.0 else (1, 0)


def _look_and_read(ctx, t, head_mask=None):
    """A close top-down look at a piece with the hand on its side (else the other) and its reading. -> (arm, inspection) or (None, None)."""
    for arm in _side(t.xy):
        if (yield from _top_look(ctx, arm, t.xy)):
            ins = yield from _inspect(ctx, arm, t, head_mask)
            return arm, ins
    return None, None


def _accept(rd, sym, prior):
    """Is the close reading the answer? Its best value; or, when the survey already read the piece as the answer (prior >= 0.5), the
    answer's own score (with the reader-facing prior) within a hair of the best (6 and 8 can tie within 0.01 in a centred look).
    -> heading of the numeral's up (deg) or None."""
    if rd is None or rd["score"] < MIN_READ:
        return None
    if rd["value"] == sym:
        return rd["up_deg"]
    if prior >= 0.5 and rd["scores"][sym] >= rd["score"] - ACCEPT_SLACK:
        return rd["ups"][sym]
    return None


def _head_only(t):
    """Seen whole only by the head camera (its survey reading is little better than a guess)."""
    return not any(o[0] < 2 and not o[3] for o in t.obs)


def _others(scene, t):
    """Centres of the other pieces (the fingers must not come down on them)."""
    things = [x for x in scene["pieces"] + [y for y in scene["row"] if y is not None] if x is not t]
    return [np.asarray(x.xy, dtype=np.float64) for x in things]


def _move_piece(ctx, scene, t, ins, up_deg, pad, release_gap, row_ang, res):
    """Pick the piece and put it upright on the pad: one hand if one can do both ends (the hand on the piece's side first), else down
    between the hands and the other hand from there; after a miss, look again and try once more. -> True when it was put down on the pad."""
    others = _others(scene, t)
    raster, h = ins["raster"], ins["h"]
    for tilts in (MV.TILTS, None, MV.STEEP):
        if tilts is None:  # hand-off: the hand on the piece's side puts it upright between the hands, the other takes it on
            ok = yield from _hand_off(ctx, scene, t, raster, h, up_deg, pad, release_gap, row_ang, others, res)
            if ok is not None:
                return ok
            continue
        for arm in _side(raster.centroid()):
            opts, T = yield from ctx.call(MV.plan, ctx.arms, ctx.q.clone()[arm], arm, raster, h, up_deg, pad.xy, row_ang, release_gap, others, tilts, pool="cpu")
            if not opts:
                continue
            o = opts[0]
            ctx.note("plan", {"arm": arm, "tilt": round(math.degrees(o["tilt"])), "turn": round(math.degrees(o["turn"]), 1), "cw": round(o["g"].cw, 4)})
            res.update(arm=arm, turn_deg=round(math.degrees(o["turn"]), 1), tilt=round(math.degrees(o["tilt"])))
            got = yield from MV.do(ctx, arm, o)
            if got == "placed":
                return True
            res["fail"] = got
            if got == "missed":  # look again where it lies now and try once more with whichever hand
                res.pop("fail")
                return (yield from _retry(ctx, scene, t, up_deg, pad, release_gap, row_ang, res))
            return False
    res["fail"] = "no plan"
    return False


def _retry(ctx, scene, t, up_deg, pad, release_gap, row_ang, res):
    arm, ins = yield from _look_and_read(ctx, t)
    if ins is None:
        res["fail"] = "missed, not seen again"
        return False
    if t.kind == "num" and ins["rd"] is not None and ins["rd"]["scores"][res["symv"]] >= ins["rd"]["score"] - ACCEPT_SLACK:
        up_deg = ins["rd"]["ups"][res["symv"]]
    t.xy = ins["raster"].centroid()
    for a in _side(t.xy):
        opts, _ = yield from ctx.call(MV.plan, ctx.arms, ctx.q.clone()[a], a, ins["raster"], ins["h"], up_deg, pad.xy, row_ang, release_gap, _others(scene, t),
                                      MV.TILTS + MV.STEEP, pool="cpu")
        if opts:
            got = yield from MV.do(ctx, a, opts[0])
            res["retry"] = got
            if got != "placed":
                res["fail"] = got
            return got == "placed"
    res["fail"] = "missed, no plan"
    return False


def _hand_off(ctx, scene, t, raster, h, up_deg, pad, release_gap, row_ang, others, res):
    """-> True / False when a hand-off was tried, None when no hand-off spot can be reached."""
    a = _side(raster.centroid())[0]
    taken = list(others) + [np.asarray(p.xy) for p in scene["pads"]]
    for spot in MV.free_spots(taken):
        opts, T = yield from ctx.call(MV.plan, ctx.arms, ctx.q.clone()[a], a, raster, h, up_deg, spot, row_ang, 0.003, others, MV.TILTS, pool="cpu")
        if not opts:
            continue
        ctx.note("hand-off via", np.round(spot, 3).tolist(), "arm", a)
        res["hand_off"] = True
        got = yield from MV.do(ctx, a, opts[0])
        if got != "placed":
            res["fail"] = "hand-off " + got
            return False
        r2 = MV.moved(raster, T)
        up2 = math.degrees(MV.wrap(math.radians(up_deg) + T["theta"]))
        t.xy = r2.centroid()
        b = 1 - a
        yield from MV.go(ctx, {a: ctx.shell.q_wide[a]}, "clear")
        if (yield from _top_look(ctx, b, t.xy)):
            ins = yield from _inspect(ctx, b, t)
            if ins is not None:
                r2, h = ins["raster"], ins["h"]
                if t.kind == "num" and ins["rd"] is not None and ins["rd"]["scores"][res["symv"]] >= ins["rd"]["score"] - ACCEPT_SLACK:
                    up2 = ins["rd"]["ups"][res["symv"]]
        opts, _ = yield from ctx.call(MV.plan, ctx.arms, ctx.q.clone()[b], b, r2, h, up2, pad.xy, row_ang, release_gap, _others(scene, t),
                                      MV.TILTS + MV.STEEP, pool="cpu")
        if not opts:
            res["fail"] = "hand-off: second hand has no plan"
            return False
        got = yield from MV.do(ctx, b, opts[0])
        if got != "placed":
            res["fail"] = "hand-off: second hand " + got
        return got == "placed"
    return None


def _pad_looks(ctx, scene, res, n=2):
    """While the row is read unsurely (best reading < PAD_LOOK_P), look straight down at its least sure numeral and read it with
    glyphs_flat (the reader-facing prior holds for the row); at most n looks."""
    cands, info = SC.choose(scene)
    looked = []
    while info.get("rows") and info["rows"][0][0] < PAD_LOOK_P and len(looked) < n:
        unsure = [t for t in scene["row"] if t is not None and t.kind == "num" and t.probs and all(t is not x for x in looked)]
        if not unsure:
            break
        t = min(unsure, key=lambda t: max(t.probs.values()))
        looked.append(t)
        arm, ins = yield from _look_and_read(ctx, t)
        if ins is None or ins["rd"] is None or ins["rd"]["score"] < MIN_READ:
            continue
        t.probs = SC.probs_of_scores(ins["rd"]["scores"])
        res.setdefault("pad_looks", []).append((ins["rd"]["value"], round(ins["rd"]["score"], 3), round(ins["rd"]["margin"], 3)))
        cands, info = SC.choose(scene)
        ctx.note("solve again", info, [(round(p, 3), str(sym), x.summary()) for p, x, sym, _ in cands[:3]])


def _check_row(ctx, scene, info, v, checked, res):
    """A close look found a piece that is a v. Where another reading of the row (among the solver's best few) has v as its answer,
    look closely at the row's numerals that this reading reads differently (at most two, each once) and read them again."""
    rows = info.get("rows") or []
    if not rows:
        return
    top = rows[0][1]
    for p, tokens, ans in rows[1:]:
        if str(v) not in ans:
            continue
        diff = [k for k, (a, b) in enumerate(zip(top, tokens)) if a != b]
        for k in diff[:2]:
            t = scene["row"][k]
            if t is None or t.kind != "num" or any(t is x for x in checked):
                continue
            checked.append(t)
            arm, ins = yield from _look_and_read(ctx, t)
            if ins is None or ins["rd"] is None or ins["rd"]["score"] < MIN_READ:
                continue
            t.probs = SC.probs_of_scores(ins["rd"]["scores"])
            res.setdefault("row_checks", []).append((k, ins["rd"]["value"], round(ins["rd"]["score"], 3)))
        return


def _row_relook(ctx, scene, res):
    """p_tools s2: the row reads as no equation with an answer: look straight down at its numerals, least sure first (at most
    ROW_RELOOK_MAX), read each again closely and solve again after each. -> True when the row now has an answer."""
    nums = [t for t in scene["row"] if t is not None and t.kind == "num" and t.probs]
    nums.sort(key=lambda t: max(t.probs.values()))
    for t in nums[:ROW_RELOOK_MAX]:
        arm, ins = yield from _look_and_read(ctx, t)
        if ins is None or ins["rd"] is None or ins["rd"]["score"] < MIN_READ:
            continue
        t.probs = SC.probs_of_scores(ins["rd"]["scores"])
        res.setdefault("row_relooks", []).append((ins["rd"]["value"], round(ins["rd"]["score"], 3)))
        cands, info = SC.choose(scene)
        ctx.note("solve after a row look", info, [(round(p, 3), str(sym), x.summary()) for p, x, sym, _ in cands[:3]])
        if cands:
            return True
    return False


def _needs_more(scene):
    """The parse probably missed something: the row has no reading with an answer (a piece on a pad not seen: two empty pads), or no
    loose piece is a likely answer (the answer piece not seen)."""
    cands, info = SC.choose(dict(scene))
    return not cands or cands[0][0] < MIN_P


def _row_p(info, sym):
    """The share of the solver's best readings of the row (their probabilities) that have `sym` as an answer."""
    return sum(p for p, tokens, ans in (info.get("rows") or []) if str(sym) in ans)


def _attempt(ctx, scene, views, res):
    """Choose the piece, look at it closely (a numeral is read again there; another one is taken if it is not the answer), measure it
    and the pad, pick, turn, place. -> True (placed) / False."""
    cands, info = SC.choose(scene)
    ctx.note("solve", info, [(round(p, 3), str(sym), t.summary()) for p, t, sym, _ in cands[:3]])
    if not cands and ROW_RELOOK:  # p_tools s2: misread numerals make a row with no answer: read the row's numerals again closely
        found = yield from _row_relook(ctx, scene, res)
        if found:
            cands, info = SC.choose(scene)
    if not cands:
        res["fail"] = "no answer"
        return False
    pad = scene["pads"][info["miss"]]
    ctx.mem["se_pad"] = pad
    pm = yield from _measure(ctx, pad, views, SC.PROMPTS["pad"], _hr(ctx, "pad", 0.5, 2.0, 0.004))
    pad_h = float(pm["h"]) if pm is not None else scene["zk"].get("pad")  # [src:measured] the close measurement, else the scene's
    if pad_h is None:  # no height measured for the pad: no default height (the script looks again)
        res["fail"] = "pad height not measured"
        return False
    res["pad_h"] = round(pad_h, 4)
    release_gap = pad_h + 0.004
    yield from _pad_looks(ctx, scene, res)
    row_ang = math.atan2(scene["row_dir"][1], scene["row_dir"][0])
    failed, closed, looks, checked = [], {}, 0, []
    while True:
        cands, info = SC.choose(scene, skip=failed)
        if not cands:
            res["fail"] = "no answer" if not (failed or closed) else "no piece reads as the answer"
            return False
        if failed or closed:  # after a rejected piece: a likely one, else one the survey could not read closely (only the head saw it)
            cands = [c for c in cands if c[0] >= MIN_P] or [c for c in cands if c[1].kind == "num" and _head_only(c[1]) and id(c[1]) not in closed
                                                            and _row_p(info, c[2]) >= ROW_P_MIN]
            if not cands:
                res["fail"] = "no likely piece left"
                return False
        pr, t, sym, _ = cands[0]
        res.update(sym=str(sym), p=round(pr, 3))
        if t.kind == "num":
            if id(t) in closed:  # looked at closely before: its close reading decides, no second look
                ins = closed[id(t)]
                up = ins["rd"]["up_deg"] if ins["rd"]["value"] == sym else None
                if up is None:
                    failed.append(t)
                    continue
            else:
                if looks >= MAX_LOOKS:
                    res["fail"] = "out of looks"
                    return False
                looks += 1
                arm, ins = yield from _look_and_read(ctx, t, _head_obs(t, 2))
                if ins is None or ins["rd"] is None or ins["rd"]["score"] < MIN_READ:
                    failed.append(t)
                    continue
                up = _accept(ins["rd"], sym, t.probs.get(sym, 0.0))
                if up is None:
                    v = ins["rd"]["value"]
                    t.probs = SC.probs_of_scores(ins["rd"]["scores"])
                    closed[id(t)] = ins
                    ctx.note("close look: not the answer", str(sym), v)
                    # the piece is a v: if v answers another reading of the row, look at the row's numerals that reading changes
                    yield from _check_row(ctx, scene, info, v, checked, res)
                    continue
            t.xy = ins["raster"].centroid()
        else:  # symbol tokens read surely from the survey; a close look only for the outline when no survey view shows it whole
            up = t.angle
            hr = _hr(ctx, "disc")
            meas = yield from _measure(ctx, t, views, SC.PROMPTS["disc"], hr)
            if meas is not None:
                ins = {"raster": meas["raster"], "h": float(np.clip(meas["h"], *hr)), "rd": None, "info": meas["info"]}
            else:
                arm, ins = yield from _look_and_read(ctx, t, _head_obs(t, 2))
                if ins is None:
                    failed.append(t)
                    continue
        res["symv"] = sym
        res["looks"] = looks
        if ctx.shell.hook:
            ctx.shell.hook("pose", ctx, {"c": ins["raster"].centroid(), "theta": math.radians(up)})
        ctx.note("piece", {"sym": str(sym), "p": round(pr, 3), "up": round(float(up), 1), "h": round(ins["h"], 4), "xy": np.round(ins["raster"].centroid(), 4).tolist(),
                           "pad": np.round(pad.xy, 4).tolist(), "looks": looks})
        ok = yield from _move_piece(ctx, scene, t, ins, float(up), pad, release_gap, row_ang, res)
        if ok:
            res["placed"] = str(sym)
            res.pop("fail", None)
        return ok


def _on_pad(ctx, pad, zk):
    """The check: does a piece lie on the pad that was empty? A detection (numeral or token) whose mask, cast onto the plane of a piece's
    top on the pad, lands within 0.6 pad radii of the pad's centre ([src:hand-set], as the scene's own 'on a pad'). The head camera
    from where the hands are when it sees the pad, else from the observation pose. -> (bool, info)."""
    c = np.asarray(pad.xy, dtype=np.float64)
    r = float(pad.r or 0.0)
    pts = [np.r_[c + 0.5 * r * np.array([math.cos(a), math.sin(a)]), TZ + 0.005] for a in np.linspace(0, 2 * math.pi, 6, endpoint=False)] + [np.r_[c, TZ + 0.005]]
    if not S.head_sees(ctx, pts)[0]:
        yield from S.observe_pose(ctx)
    view = (ctx.head, ctx.rgb("cam_head").copy(), robot_mask(ctx.head, ctx.arms, ctx.q))
    dets = yield from ctx.call(SC.detect_job, [view])
    pad_h = zk.get("pad") or 0.0
    near = []
    for kind, vi, m, s_, xy, cut, a in dets:
        if kind not in ("num", "disc"):
            continue
        Q = ctx.head.mask_points_on_plane(m, TZ + pad_h + (zk.get(kind) or 0.0))
        Q = Q[np.isfinite(Q).all(1)]
        if len(Q) < 20:
            continue
        d = float(np.linalg.norm(np.median(Q, 0)[:2] - c))
        near.append((kind, round(d, 4), round(s_, 2)))
    on = any(d < 0.6 * r for _, d, _ in near) if r > 0 else False
    return on, {"near": sorted(near, key=lambda x: x[1])[:3], "r": round(r, 4)}


@script(r"complete the equation by selecting the correct missing (?:number|digit) or (?:operator|symbol)")
def complete_equation(ctx):
    res = ctx.result
    if ctx.shell.hook:
        ctx.shell.hook("all", ctx, {"tag": "start"})
    W = {"rounds": 0}

    def attempt(ctx):
        """Survey, parse, choose, pick and place. -> True when a piece was put on the pad."""
        views = yield from _survey(ctx)
        if views is None:
            yield from S.observe_pose(ctx)
            views = _views(ctx)
        _dump(ctx, views, f"survey{W['rounds']}")
        W["rounds"] += 1
        dets = yield from ctx.call(SC.detect_job, views)  # SAM 3 on the GPU worker; the rest on a CPU worker
        scene = yield from ctx.call(SC.scene_job, views, dets, pool="cpu")
        if _needs_more(scene):  # o2_solve c1: something was probably missed: a finer SAM 3 pass over the same images (no steps)
            more = yield from ctx.call(SC.detect_more_job, views, dets)
            ctx.note("finer detection", {"new": [(d[0], d[1], round(float(d[3]), 2), np.round(d[4], 3).tolist()) for d in more]})
            res["finer"] = res.get("finer", 0) + 1
            if more:
                dets = dets + more
                scene = yield from ctx.call(SC.scene_job, views, dets, pool="cpu")
        ctx.mem["se_zk"] = scene["zk"]
        ctx.note("scene", scene["info"], [None if t is None else t.summary() for t in scene["row"]], [t.summary() for t in scene["pieces"]])
        res["t_scene"] = ctx.t
        if res.get("fail"):
            res.setdefault("fails", []).append(res.pop("fail"))
        old = ctx.mem.get("se_pad")
        if old is not None:  # a pad was chosen before: if the survey now sees a piece on it, nothing is to be moved
            for k, p in enumerate(scene["pads"]):
                if np.linalg.norm(np.asarray(p.xy) - np.asarray(old.xy)) < 0.6 * float(old.r or p.r or 0.0) and scene["row"][k] is not None:
                    ctx.note("survey: the pad holds a piece now")
                    ctx.mem["se_on"] = True
                    return True
        ok = yield from _attempt(ctx, scene, views, res)
        res["t_done"] = ctx.t
        return ok

    def check(ctx):
        pad = ctx.mem.get("se_pad")
        if pad is None:  # no empty pad chosen yet: nothing placed
            return False, None
        on, info = yield from _on_pad(ctx, pad, ctx.mem.get("se_zk") or {})
        on = on or bool(ctx.mem.pop("se_on", False))  # or the last survey saw a piece on it
        ctx.note("check: piece on the pad", on, info)
        if ctx.shell.hook:  # development: where everything really is when the check decides
            ctx.shell.hook("all", ctx, {"tag": "check " + ("done" if on else "not done")})
        return on, None

    def repair(ctx, what):
        ok = yield from attempt(ctx)
        return ok

    yield from attempt(ctx)
    yield from S.work_until_done(ctx, check, repair)
