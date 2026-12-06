"""'Observe the object placement order, remember it, then place the corresponding objects into the basket in the same order.'

Observe, remember, repeat - from the cameras and the robot model only:
1. Observe (both arms stay at their start pose: another agent is working on the table and the instruction says to watch first). The
   head image is checked every 2 steps against an inventory of the things on the table (_imitate_sorting_sequence_watch.Watcher):
   the things that are taken away, in the order they were last seen, and what each looked like, are remembered. The watch ends when
   the other agent is done (the image is still and looks as it did at the start, apart from what was moved).
2. Survey (hands up and back): the things still on the table and the containers (the instruction's noun, or a generic container word).
   "The basket" is the container the other agent did not fill (the one whose inside did not change); each remembered thing is paired
   with the thing on the table that looks the same (colours and size, one-to-one).
3. Repeat (_imitate_sorting_sequence_place): in the remembered order each corresponding thing is measured with wrist looks, grasped
   from its perceived shape and let go over the basket by the arm that reaches the basket; things that arm cannot reach are first
   brought by the other arm: straight into the basket with a leaning hand when it can turn to that from its grasp, else to a free spot
   both reach. Each drop waits until the previous one is finished and both hands have been open; meanwhile the other arm measures its
   next thing and waits above it.
4. Both hands go back to where they started, open.
"""

import numpy as np

from .. import calib, seg as SG, skills as S
from ..cameras import robot_mask
from ..ground import script
from . import _imitate_sorting_sequence_place as P
from . import _imitate_sorting_sequence_watch as W

TZ = calib.TABLE_Z
CONTAINER_WORDS = ("container", "box")  # generic container nouns besides the instruction's own (SAM 3 finds plastic bins by these)
ROBOT_WORDS = ("robot arm",)
SAMPLE, EVERY = 2, 16  # appearance test every 2 steps, SAM 3 inventory refresh every 16
MONO = "da2"  # monocular depth model (rdskills.depth) for the height cue
MAX_WATCH = 800  # steps: stop waiting for the other agent (it never took this long on held-out demonstrations)


class _Pic:
    """A mask for the development hook's picture dumps (no effect on behaviour)."""

    def __init__(self, mask):
        self.mask, self.unknown = mask, None


def _depth(cam, rgb, masks, self_mask):
    """Monocular metric depth rescaled to the calibrated table (coarse: only for things' heights as an appearance cue)."""
    try:
        from .. import depth as DP

        raw = DP.mono(MONO).raw(rgb, cam)
        tm = DP.bare_table_mask(cam, masks, self_mask)
        if tm.sum() < 2000:
            return None
        a, b, _ = DP.table_fit(raw, cam, tm)
        return a * raw + b
    except Exception as ex:  # the height cue is optional
        print(f"[iss] monocular depth unavailable: {ex!r}", flush=True)
        return None


def _refresh_job(cam, rgb, self_mask, cont_prompts):
    """SAM 3 on one head image (one vision encoding for all prompts): things on the table (with a monocular height), containers, robots."""
    seg = SG.segmenter()
    res = seg.many(rgb, ["object"] + list(cont_prompts) + list(ROBOT_WORDS), 0.1, 20)
    dets = []
    for s, m in zip(*res["object"]):
        if s < 0.3:
            continue
        m = m & ~self_mask
        if m.sum() < W.MIN_AREA:
            continue
        ok, xy = SG.on_table(cam, m)
        if ok:
            dets.append((float(s), m, np.asarray(xy, dtype=np.float64)))
    depth = _depth(cam, rgb, [d[1] for d in dets], self_mask) if dets else None
    dets = [(s, m, xy, W.mono_height(cam, m, depth, TZ)) for s, m, xy in dets]
    conts = []
    for p in cont_prompts:
        for s, m in zip(*res[p]):
            if s >= 0.5 and m.sum() >= 2000 and (m & self_mask).sum() < 0.3 * m.sum() and not any(W.overlap(m, c) > 0.5 for c in conts):
                conts.append(m)
    robs = [m for p in ROBOT_WORDS for s, m in zip(*res[p]) if s >= 0.35]
    return dets, conts, robs


def watch(ctx, cont_prompts):
    """Stay still and watch until the other agent is done. -> (Watcher, the last head image)."""
    w = W.Watcher(ctx.head, TZ)
    sm = robot_mask(ctx.head, ctx.arms, ctx.q)  # the arms do not move while watching
    rgb = None
    while True:
        t = ctx.t
        rgb = ctx.rgb("cam_head").copy()
        if t <= 1 or (t + 3 * ctx.i) % EVERY == 0:  # the envs' refreshes are spread over the steps
            d, c, r = yield from ctx.call(_refresh_job, ctx.head, rgb, sm, cont_prompts)
            w.refresh(t, rgb, d, c, r, sm)
        if t <= 1 or t % SAMPLE == 0:
            w.sample(t, rgb, sm)
        if t % 100 == 0:
            ctx.note("watching", {"things": len(w.things), "gone": len(w.gone()), "still": w.still_run})
        if w.ended_at is not None or t >= MAX_WATCH:
            break
        yield
    rec, shares = w.receiving(rgb, sm)
    if ctx.shell.hook:  # development pictures: each remembered thing as it was seen (eval_inproc --dump saves 'look' events)
        for th in w.order():
            ctx.shell.hook("look", ctx, {"rgb": th.ref_image(), "cam": ctx.head, "view": _Pic(th.mask), "kind": f"ref{th.k}", "arm": -1})
    ctx.note("watched", {"end": w.ended_at, "why": w.end_why, "things": [th.brief() for th in w.things], "order": [th.k for th in w.order()],
                         "containers": len(w.containers), "receiving": rec, "shares": np.round(shares, 3).tolist()})
    ctx.mem["receiving"] = rec
    return w, rgb


def _container(ctx, w, conts_now):
    """The container to fill: one the other agent did not put things into; nearest to the arms when there are several. -> mask or None."""
    masks = [m for m, _ in w.containers]
    for m in conts_now:
        if not any(W.overlap(m, c) > 0.5 for c in masks):
            masks.append(m)
    rec = ctx.mem.get("receiving")
    free = [m for k, m in enumerate(masks) if k != rec] or masks
    if not free:
        return None, masks
    bases = np.array([calib.ARM_BASE_POS[0][:2], calib.ARM_BASE_POS[1][:2]])

    def dist(m):
        xy = np.nanmedian(ctx.head.mask_points_on_plane(m, TZ + 0.02), 0)[:2]
        return float(np.min(np.hypot(bases[:, 0] - xy[0], bases[:, 1] - xy[1])))

    return min(free, key=dist), masks


@script(r"observe the (?:object )?placement order.*?place the corresponding objects into the (?P<container>[a-z]+) in the same order")
def imitate_placement_order(ctx, container):
    cont_prompts = [container] + [c for c in CONTAINER_WORDS if c != container]
    w, rgb_end = yield from watch(ctx, cont_prompts)
    order = w.order()
    ctx.result["remembered"] = [th.k for th in order]
    embs = yield from ctx.call(W.embed_job, [(th.ref_image(), th.mask) for th in order])
    for th, e in zip(order, embs):
        th.desc["emb"] = e

    # survey: hands up and back, everything on the table and the containers
    yield from S.observe_pose(ctx)
    rgb = ctx.rgb("cam_head").copy()
    sm = robot_mask(ctx.head, ctx.arms, ctx.q)
    dets, conts, robs = yield from ctx.call(_refresh_job, ctx.head, rgb, sm, cont_prompts)
    yield from S.scene(ctx)  # coarse depth: look planning, obstacle points
    cmask, all_conts = _container(ctx, w, conts)
    if cmask is None:
        ctx.result["fail"] = "no container"
        yield from S.hold(ctx)
    things, descs = W.table_things(w, dets, robs, rgb, ctx.head, TZ)
    if len(things) < len(order):  # fewer things on the table than were taken: add those that lay there all through the watch (the
        # camera does not move and they were not touched, so their masks from then still hold) and are not among the ones seen now
        late = [(th.score, th.mask, th.xy, th.height()) for th in w.remaining() if not any(W.overlap(th.mask, t_[1]) > 0.3 for t_ in things)]
        more, mdescs = W.table_things(w, late, robs, rgb, ctx.head, TZ)
        ctx.note("from the watch inventory", [np.round(t_[2][:2], 3).tolist() for t_ in more])
        things, descs = things + more, descs + mdescs
    embs = yield from ctx.call(W.embed_job, [(rgb, t_[1]) for t_ in things])
    for d, e in zip(descs, embs):
        d["emb"] = e
    idx, sinfo = W.sequence(order, things, descs)
    ctx.note("match", {"order": [th.k for th in order], "things": [np.round(t_[2][:2], 3).tolist() for t_ in things], **sinfo})
    ctx.note("descs", {"remembered": [W.desc_brief(th.desc) for th in order], "things": [W.desc_brief(d) for d in descs]})
    if ctx.shell.hook:
        for j, t_ in enumerate(things):
            ctx.shell.hook("look", ctx, {"rgb": rgb, "cam": ctx.head, "view": _Pic(t_[1]), "kind": f"thing{j}", "arm": -1})
    seq = [(S.Found(things[j][0], things[j][1], "object", things[j][2]), descs[j]) for j in idx]
    if not seq:
        ctx.result["fail"] = "nothing to place"
        yield from S.go_home(ctx)
        yield from S.hold(ctx)
    ctx.mem["watcher"] = w

    # the container: coarse shape from the head mask and the monocular height (enough to aim a drop inside it)
    cf = S.Found(1.0, cmask, container, np.nanmedian(ctx.head.mask_points_on_plane(cmask, TZ + 0.02), 0))
    (cest,) = yield from S.estimate_all(ctx, [cf])
    top = TZ + float(np.clip(cest.height, 0.03, 0.25))
    cont = {"centre": np.array(cest.centre, dtype=np.float64), "yaw": float(cest.yaw), "size": tuple(float(v) for v in cest.size), "top": top, "masks": all_conts}
    ctx.note("container", {"centre": np.round(cont["centre"], 3).tolist(), "size": np.round(cont["size"], 3).tolist(), "top": round(top - TZ, 3)})

    # who does what: the arm that reaches the container drops; things it cannot take to the container go by the other arm via a spot
    items = [P.Item(k, f, d) for k, (f, d) in enumerate(seq)]
    pts = np.array([it.xy for it in items])
    g, gd, dr = yield from ctx.call(P.reach_job, ctx.arms, ctx.q.clone(), pts, TZ + 0.03, cont["centre"], top + 0.12, P.UPRIGHT, pool="cpu")
    g2, gd2, dr2 = yield from ctx.call(P.reach_job, ctx.arms, ctx.q.clone(), pts, TZ + 0.03, cont["centre"], top + 0.12, P.LEANING, pool="cpu")
    if not dr2.any():
        ctx.result["fail"] = "container out of reach"
        yield from S.go_home(ctx)
        yield from S.hold(ctx)
    D = max((a for a in (0, 1) if dr2[a]), key=lambda a: (int(gd[a].sum()), int(gd2[a].sum()), -float(np.hypot(*(np.array(calib.ARM_BASE_POS[a][:2]) - cont["centre"])))))
    avoid = [it.xy for it in items]
    # the other arm puts straight in what the dropper cannot reach upright, if it can grasp it upright and reach over the container's
    # near side with a leaning hand (else relay)
    far = [i for i in range(len(items)) if not gd[D, i] and g[1 - D, i]]
    drops = []
    if far:  # the carrier's leaning drop poses over the container (once), and a first sorting by stand-in grasps; the grasp and the
        # drop of each such thing are planned together later, from its measured shape (P.direct_plan_job)
        drops = yield from ctx.call(P.drops_job, ctx.arms, ctx.q.clone(), 1 - D, cont, ctx.shell.q_wide[D], pool="cpu")
        opts = yield from ctx.call(P.direct_ok_job, ctx.arms, ctx.q.clone(), 1 - D, pts[far], TZ + 0.03, drops, pool="cpu")
        for i, o in zip(far, opts):
            items[i].direct = True if o else None
    for i, it in enumerate(items):
        # direct when the dropper reaches it with an upright hand (or nobody reaches it upright and the dropper does leaning)
        if gd[D, i] or it.direct is not None or not (g[1 - D, i] or (g2[1 - D, i] and not gd2[D, i])):
            continue
        spot = yield from ctx.call(P.spot_job, ctx.arms, ctx.q.clone(), 1 - D, D, avoid, cont["centre"], top + 0.12, 0.5 * cont["size"][0], TZ + 0.03, it.xy, pool="cpu")
        if spot is not None:
            it.relay, it.spot = True, spot
            avoid.append(spot)
    ctx.note("plan", {"dropper": D, "items": [it.brief() for it in items]})
    st = P.State(items, D, cont, w, drops)
    yield from P.run(ctx, st)
    ctx.result["n_in"] = st.n_in
    ctx.result["drops_at"] = st.drop_t
    yield from S.go_home(ctx)
    yield from S.hold(ctx)
