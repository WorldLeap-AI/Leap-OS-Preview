"""Finding containers and loose things in the head image, and sorting the things into k groups by kind when no kind is named.

How 'by kind' is decided without being told the kinds: a generic vocabulary of common tabletop things (stationery, electronics, toys,
kitchen, food, tools, personal items; not any task's category list) is run through SAM 3 on the head image (one image encoding, one
mask decoding per word). Each thing gets a vector: how strongly each word claims it. Things of one kind are claimed by the same words
(a black and a white pen both by 'pen', 'marker', 'pencil'), so the k groups are the partition with the most similar vectors inside
each group (the k-means objective, solved exactly over every partition: 6-9 things into 3 groups are a few thousand partitions).

  containers(cam, res, nouns, n)        the n most likely containers in one image's SAM 3 results {prompt: (scores, masks)}: the
                                        instruction's noun(s) + CONTAINER_WORDS, merged across prompts, the n best that do not overlap,
                                        left to right. -> [(score, mask, prompt, xy_on_table)]
  filled(mask), in_container(m, cmask)  a container's opening as a filled mask; whether a thing's foot lies inside one
  proposals(cam, res, conts, exclude)   every separate thing on the table that is not a container and not in one. -> [(score, mask, prompt, xy)]
  signatures(res, masks, vocab=VOCAB)   (N things, V words): how strongly each word claims each thing
  partition(F, k)                       exact k-means over every partition into k non-empty groups. -> (labels, dict(obj, gap))
  look_job(cam, rgb, exclude, nouns, k) one head image -> dict(containers, objects, sig, groups, info, tops) (runs in the GPU worker)
  nearest_group(F_new, F_old, groups)   a later thing's group; match(F_new, F_old): one-to-one match of things seen again

Merged 2026-11-11 from acct2-classify_objects's `_classify_objects_group.py`, unchanged (only this header and the import depth differ), after its held-out
validation in simulation: about 110 in-process held-out episodes (s100, s101,
s102, s120): the grouping was right in every one (every thing found, no false things); offline 6/6 images, 39/39 things.
"""

from __future__ import annotations

import numpy as np

from . import seg as S

GENERIC = ["object", "toy", "item"]
CONTAINER_WORDS = ["plastic basket", "crate", "storage bin", "container", "tray", "open box"]

VOCAB = [
    # stationery
    "pen", "pencil", "marker", "ruler", "scissors", "stapler", "eraser", "notebook", "book", "tape", "glue stick",
    # electronics and devices
    "camera", "phone", "remote control", "watch", "clock", "headphones", "computer mouse", "battery", "charger", "speaker",
    "game controller", "calculator",
    # toys
    "toy car", "toy truck", "bus", "toy vehicle", "figurine", "doll", "stuffed animal", "teddy bear", "plush toy", "ball", "toy block",
    "robot toy", "action figure",
    # kitchen
    "cup", "mug", "bottle", "can", "bowl", "plate", "spoon", "fork", "knife", "jar",
    # food
    "apple", "banana", "orange", "bell pepper", "chocolate bar", "cookie", "bread", "carrot",
    # tools
    "screwdriver", "wrench", "hammer", "pliers", "brush",
    # personal and misc
    "glasses", "wallet", "key", "bracelet", "shoe", "sponge", "toothbrush", "comb", "lipstick", "dice", "box", "card", "candle",
]


def _bbox(m):
    ys, xs = np.nonzero(m.any(1))[0], np.nonzero(m.any(0))[0]
    if len(ys) == 0:
        return (0, 0, 0, 0)
    return (int(ys[0]), int(ys[-1]) + 1, int(xs[0]), int(xs[-1]) + 1)


def _iou_crop(a, ba, b, bb):
    y0, y1, x0, x1 = min(ba[0], bb[0]), max(ba[1], bb[1]), min(ba[2], bb[2]), max(ba[3], bb[3])
    if ba[1] <= bb[0] or bb[1] <= ba[0] or ba[3] <= bb[2] or bb[3] <= ba[2]:
        return 0.0, 0
    A, B = a[y0:y1, x0:x1], b[y0:y1, x0:x1]
    inter = int((A & B).sum())
    return inter / max(1, int((A | B).sum())), inter


def containers(cam, res, nouns, n, exclude=None, min_area=1200, same_iou=0.5):
    """The n most likely containers in one image's SAM 3 results res {prompt: (scores, masks)} for the instruction's container noun(s)
    and generic container words: masks on the table, merged across prompts (same thing: IoU > same_iou), scored by the sum of their
    prompt scores; the n best that do not overlap, ordered left to right in the image. -> [(score, mask, prompt, xy_on_table)]."""
    words = [w for w in list(nouns) + CONTAINER_WORDS if w in res]
    objs = []
    for w in words:
        sc, ms = res[w]
        for s, m in zip(sc, ms):
            if exclude is not None:
                m = m & ~exclude
            if m.sum() < min_area:
                continue
            ok, p = S.on_table(cam, m)
            if not ok:
                continue
            hit = next((o for o in objs if S.iou(m, o[1]) > same_iou), None)
            if hit is None:
                objs.append([float(s), m, w, p, {w}])
            elif w not in hit[4]:
                hit[0] += float(s)
                hit[4].add(w)
    objs.sort(key=lambda o: -o[0])
    out = []
    for o in objs:
        if any((o[1] & c[1]).sum() > 0.2 * min(o[1].sum(), c[1].sum()) for c in out):
            continue
        out.append(o)
        if len(out) == n:
            break
    out.sort(key=lambda o: S.mask_centroid(o[1])[0])
    return [(o[0], o[1], o[2], o[3]) for o in out]


def filled(m):
    """A mask with its convex hull filled in (the opening of a container and whatever lies in it)."""
    import cv2

    vs, us = np.nonzero(m)
    if len(vs) < 3:
        return m.copy()
    hull = cv2.convexHull(np.stack((us, vs), 1).astype(np.int32))
    out = np.zeros(m.shape, np.uint8)
    cv2.fillConvexPoly(out, hull, 1)
    return out.astype(bool) | m


def in_container(m, cmask, share=0.5, foot=0.2):
    """Whether the thing of mask m lies in a container (cmask: filled container masks): its lowest visible part (the bottom `foot` of
    its rows, where it meets what it stands on) is mostly inside. A thing standing in front of a container can cover the container's
    front in the image, but its foot is below the container's outline."""
    vs, us = np.nonzero(m)
    if len(vs) == 0:
        return False
    lo = vs.max() - foot * max(1, vs.max() - vs.min())
    sel = vs >= lo
    return float(cmask[vs[sel], us[sel]].mean()) > share


def _touches(m, other, px=3):
    """Share of the ring just outside mask m (px wide) that lies in `other`."""
    import cv2

    ring = cv2.dilate(m.astype(np.uint8), np.ones((2 * px + 1, 2 * px + 1), np.uint8)).astype(bool) & ~m
    return float((ring & other).sum()) / max(1, int(ring.sum()))


def proposals(cam, res, conts, exclude=None, threshold=0.15, min_area=40, word_threshold=0.5, inside=0.3, robot_touch=0.25):
    """Every separate thing on the table that is not a container and not inside one: masks of the generic prompts (score >= threshold),
    then any vocabulary word's confident mask (>= word_threshold) that no proposal covers yet (things the generic words missed),
    de-duplicated, smaller than half the smallest container. Masks cut by the image border (not wholly seen) and fragments that border
    on the robot's own body (exclude = the robot mask: pieces of an arm the model mask does not quite cover) are dropped.
    -> [(score, mask, prompt, xy_on_table)] best first."""
    shape = (480, 640)
    for sc_, ms_ in res.values():
        if len(ms_):
            shape = ms_.shape[1:]
            break
    cmask = np.zeros(shape, bool)
    for c in conts:
        cmask |= filled(c[1])  # what lies in a container is surrounded by its mask, not covered by it
    max_area = 0.5 * min([int(c[1].sum()) for c in conts]) if conts else 20000
    cands = []
    for w in GENERIC + [v for v in VOCAB if v in res]:
        sc, ms = res.get(w, ([], []))
        thr = threshold if w in GENERIC else word_threshold
        for s, m in zip(sc, ms):
            if s < thr:
                continue
            if exclude is not None:
                m = m & ~exclude
            a = int(m.sum())
            if a < min_area or a > max_area:
                continue
            if in_container(m, cmask, inside):
                continue
            if m[0].any() or m[-1].any() or m[:, 0].any() or m[:, -1].any():
                continue
            if exclude is not None and _touches(m, exclude) > robot_touch:
                continue
            ok, p = S.on_table(cam, m)
            if not ok:
                continue
            cands.append((float(s) if w in GENERIC else 0.5 * float(s), m, w, p))
    cands.sort(key=lambda c: -c[0])
    return S.dedup(cands, overlap=0.5)


def signatures(res, masks, vocab=VOCAB, min_iou=0.3):
    """(N objects, V words): how strongly each word claims each object = max over the word's masks of score x IoU with the object's
    mask (IoU below min_iou counts 0)."""
    boxes = [_bbox(m) for m in masks]
    F = np.zeros((len(masks), len(vocab)), np.float32)
    for j, w in enumerate(vocab):
        if w not in res:
            continue
        sc, ms = res[w]
        for s, m in zip(sc, ms):
            bm = _bbox(m)
            for i, (o, bo) in enumerate(zip(masks, boxes)):
                iou, _ = _iou_crop(m, bm, o, bo)
                if iou >= min_iou:
                    F[i, j] = max(F[i, j], float(s) * iou)
    return F


_RGS = {}


def _assignments(n, k):
    """Every partition of n items into exactly k non-empty groups, as label rows (restricted growth strings): (M, n) int8."""
    key = (n, k)
    if key in _RGS:
        return _RGS[key]
    rows = []

    def rec(prefix, m):
        i = len(prefix)
        if i == n:
            if m == k:
                rows.append(list(prefix))
            return
        if k - m > n - i:  # not enough items left to open the missing groups
            return
        for g in range(min(m + 1, k)):
            prefix.append(g)
            rec(prefix, max(m, g + 1))
            prefix.pop()

    rec([], 0)
    A = np.array(rows, np.int8).reshape(-1, n)
    _RGS[key] = A
    return A


def normalise(F, eps=1e-6):
    return F / np.maximum(np.linalg.norm(F, axis=1, keepdims=True), eps)


def partition(F, k, max_exact=12):
    """Exact k-means on the rows of F (N, D) over every partition into k non-empty groups (N <= max_exact; else k-means with restarts).
    -> (labels (N,), info dict(obj=objective, gap=objective gap to the second best partition))."""
    N = len(F)
    if N == 0:
        return np.zeros(0, int), {}
    if N <= k:
        return np.arange(N), {"obj": 0.0, "gap": None}
    F = np.asarray(F, np.float64)
    if N <= max_exact:
        A = _assignments(N, k)
        best_obj, second, best = None, None, None
        sq = float((F ** 2).sum())
        for c0 in range(0, len(A), 20000):
            Ab = A[c0 : c0 + 20000].astype(np.int64)
            O = np.zeros((len(Ab), N, k))
            np.put_along_axis(O, Ab[:, :, None], 1.0, axis=2)
            cnt = O.sum(1)  # (M, k)
            sums = np.einsum("mnk,nd->mkd", O, F)
            obj = sq - ((sums ** 2).sum(2) / np.maximum(cnt, 1)).sum(1)
            o = np.argsort(obj)[:2]
            for idx in o:
                v = float(obj[idx])
                if best_obj is None or v < best_obj:
                    second, best_obj, best = best_obj, v, Ab[idx].copy()
                elif second is None or v < second:
                    second = v
        return best.astype(int), {"obj": round(best_obj, 4), "gap": None if second is None else round(second - best_obj, 4)}
    rng = np.random.default_rng(0)
    best = None
    for _ in range(50):
        C = F[rng.choice(N, k, replace=False)]
        for _ in range(30):
            lab = np.argmin(((F[:, None] - C[None]) ** 2).sum(2), 1)
            C = np.stack([F[lab == g].mean(0) if (lab == g).any() else F[rng.integers(N)] for g in range(k)])
        obj = float(((F - C[lab]) ** 2).sum())
        if len(set(lab.tolist())) == k and (best is None or obj < best[0]):
            best = (obj, lab)
    return (best[1] if best else np.arange(N) % k), {"obj": None if best is None else round(best[0], 4), "gap": None}


def look_job(cam, rgb, exclude, nouns, k, threshold=0.05, min_word=0.25):
    """One head image -> the containers (k most likely, left to right), the objects on the table outside them, each object's vocabulary
    vector, and the objects' partition into k groups. Runs in the GPU worker (one SAM 3 image encoding, one decoding per prompt).
    Objects that no vocabulary word claims (best < min_word: shadows, pieces of the robot) are left out."""
    seg = S.segmenter()
    texts = list(dict.fromkeys(GENERIC + list(nouns) + CONTAINER_WORDS + VOCAB))
    res = seg.many(rgb, texts, threshold, 30)
    conts = containers(cam, res, nouns, k, exclude=exclude)
    objs = proposals(cam, res, conts, exclude=exclude)
    F = signatures(res, [o[1] for o in objs])
    keep = F.max(1) >= min_word if len(F) else np.zeros(0, bool)
    objs = [o for o, kk in zip(objs, keep) if kk]
    F = F[keep]
    if len(objs):
        labels, info = partition(normalise(F), min(k, len(objs)))
    else:
        labels, info = np.zeros(0, int), {}
    tops = [[VOCAB[j] for j in np.argsort(-f)[:3]] for f in F]
    return {"containers": conts, "objects": objs, "sig": F, "groups": labels, "info": info, "tops": tops}


def nearest_group(F_new, F_old, groups_old):
    """Each new vector's group: the old group whose mean (normalised) vector it is most similar to (cosine). -> (labels, similarities)."""
    if len(F_new) == 0 or len(F_old) == 0:
        return np.zeros(len(F_new), int), np.zeros(len(F_new))
    A, B = normalise(np.asarray(F_new, np.float64)), normalise(np.asarray(F_old, np.float64))
    gs = sorted(set(int(g) for g in groups_old))
    C = normalise(np.stack([B[np.asarray(groups_old) == g].mean(0) for g in gs]))
    sim = A @ C.T
    j = np.argmax(sim, 1)
    return np.array([gs[i] for i in j]), sim[np.arange(len(A)), j]


def match(F_new, F_old, min_sim=0.2):
    """One-to-one match of new vectors to old ones by cosine similarity (best pairs first). -> [(new index, old index)]."""
    if len(F_new) == 0 or len(F_old) == 0:
        return []
    S_ = normalise(np.asarray(F_new, np.float64)) @ normalise(np.asarray(F_old, np.float64)).T
    out, used_a, used_b = [], set(), set()
    for flat in np.argsort(-S_, axis=None):
        j, k = np.unravel_index(flat, S_.shape)
        if j in used_a or k in used_b or S_[j, k] < min_sim:
            continue
        out.append((int(j), int(k)))
        used_a.add(j)
        used_b.add(k)
    return out
