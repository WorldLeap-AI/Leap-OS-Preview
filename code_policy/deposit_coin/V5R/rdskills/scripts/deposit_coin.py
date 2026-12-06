"""'Pick up the <coin> from the <holder> and insert it precisely into the <coin bank>.' (task deposit_coin)

A thin disc stands upright in a holder; a container with a narrow slot in its top stands elsewhere on the table.
1. Observation pose; head image: SAM 3 finds the disc and the container, the head also shows the slot as a dark line on the
   container (colours, coarse places; monocular depth only for coarse heights).
2. The arm on the container's side takes the disc itself if it reaches both the disc and the slot (case A); otherwise the other arm
   takes the disc and hands it over in the air (case B), while the container-side arm looks at the slot.
3. Taking the disc: two wrist looks from above (the second along the disc's plane), a thin-disc model fitted to the head and wrist
   masks gives its centre, heading, top and the height where the holder hides it; hand straight down, fingertips just above that
   height, close across the disc, squeeze, slow pull; the wrist image shows whether the disc came along (one more try if not).
4. Handover (B): both hands level, pointing at each other; the taking hand closes on the free half of the disc, the giving hand
   opens wide, waits and backs away.
5. Insertion: the hand turns the disc's plane along the slot over the slot; two looks on the way down measure the slot's line against
   the plane the disc hangs in (the wrist camera lies in that plane), the hand corrects, lowers the disc's edge into the slot, lets go.
6. The end (skills.work_until_done): this attempt let the disc go over the slot, the hand that let go is empty, and the head camera
   sees nothing new outside the container that has the colour of the disc it first saw (not on the robot, not where the disc stood);
   then both hands go home and the script keeps looking. Otherwise the
   insertion again (the disc still in the hand) or everything again from the head look.
Everything comes from the instruction, the images, the joints and the robot's calibration."""

import math

import numpy as np

from .. import calib, skills as S
from ..cameras import robot_mask
from ..ground import phrase_prompts, script
from . import _deposit_coin_plan as P
from . import _deposit_coin_steps as T
from . import _deposit_coin_vision as V

TZ = calib.TABLE_Z
# generic shape / size words beside the instruction noun (no material or colour words: those describe one asset; SAM 3 scores choose
# among the prompts at run time, and see(consensus=True) ranks things several prompts agree on first)
DISC_WORDS = ("small object", "small disc")
# "coin bank" is commonly a piggy bank (a synonym, not a fact of this scene)
BANK_WORDS = ("piggy bank",)
RELOOK = 10  # [src:hand-set] control steps before a head look that found nothing (or no depth map) is done again
COLOUR_TOL = 25.0  # [src:hand-set] Lab distance within which a mask has the colour of the disc first seen (the end check)
SITE_R = 2.0  # [src:hand-set] the end check: a mask within this many of the disc's measured radii of where it first stood is its holder
ON_SHARE = 0.3  # [src:hand-set] the end check: a mask with this share of its pixels on the container / on the robot is part of it


def _fail(ctx, why):
    """A step that cannot go on: noted; the end check decides what happens next."""
    ctx.result["fail"] = why
    ctx.note("fail", why)
    return
    yield


@script(r"pick up the (?P<obj>.+?) from the (?P<src>.+?) and insert it(?: precisely)? into the (?P<dst>.+?)\.?$")
def take_and_insert(ctx, obj, src, dst):
    st = {"coin_prompts": list(dict.fromkeys(phrase_prompts(obj) + list(DISC_WORDS))),
          "bank_prompts": list(dict.fromkeys(phrase_prompts(dst) + list(BANK_WORDS)))}
    yield from attempt(ctx, st)

    # the end: the inserting hand is empty and no disc like the first one is seen outside the container -> both hands home
    def check(c):
        k = st.get("k")
        if st.get("uncertain_carry") and k is not None and st.get("held") is not None:
            # Present the closed hand while exposing the original source to the head camera.
            yield from T.to_pose(c, k, c.shell.q_wide[k], 0., what="present_closed_hand", held=True)
            held = st["held"]
            present = yield from T.recheck_carried(c, k, held, st)
            if present:
                st["uncertain_carry"] = False
                return False, {"holding": True}
            occupied = V.source_occupied(st["head_rgb0"], c.rgb("cam_head"), st["coin_head_mask"],
                                         robot_mask(c.head, c.arms, c.q, grow=1.0))
            if occupied is True:
                st["uncertain_carry"] = False
                return False, {"restart_source": True}
            # Keep holding a questionable thin object while checking where else the visible disc can be.
            outside = yield from S.see(c, st["coin_prompts"], consensus=True, threshold=0.08, min_area=6, max_area=4000)  # [src:hand-set] original scene detector.
            hand_mask = robot_mask(c.head, c.arms, c.q, grow=1.0)
            refs = [v for v in (st.get("rim_colour"), None if st.get("coin_lab") is None else st["coin_lab"][1:]) if v is not None]
            for obj in outside:
                free = obj.mask & ~hand_mask & ~st["bank_mask"]
                if free.sum() < 0.7*obj.mask.sum():  # [src:hand-set] inspect only separate, visible material.
                    continue
                changed, _ = V.coin_moved(st["head_rgb0"], c.rgb("cam_head"), free, hand_mask)
                if changed and refs:
                    colour = np.median(V.lab_image(c.rgb("cam_head"))[free,1:], axis=0)
                    if min(np.linalg.norm(colour-ref) for ref in refs) < COLOUR_TOL:
                        st["uncertain_carry"] = False
                        return False, {"restart_source": True}
            return False, {"inspect_closed": True}
        if st.get("pending_insert") and k is not None and st.get("held") is not None:
            held = st["held"]
            seen = yield from T.measure_in_hand(c, k, st, held["c_hand"], held["r"], "insertion_retry")
            retained, _ = V.edge_retained(st["giver_edge"], c.rgb(T.WR[k]))
            if seen is not None or retained is True:
                return False, {"holding": True}
            st["pending_insert"] = False
        if k is not None and float(c.tg[k]) < 0.5 and float(c.grip[k]) > EMPTY:  # fingers shut on something: the disc is still held
            return False, {"holding": True}
        left = yield from coin_left(c, st)
        return (not left), {"holding": False, "left": len(left)}

    def repair(c, what):
        if what.get("inspect_closed"):
            return False
        if st.get("surface_patch") is not None:
            return (yield from T.recover_visible_rim(c, st))
        if what.get("holding") and st.get("held") is not None:  # still in the hand: the insertion again
            ok = yield from T.insert(c, st["k"], st["held"], st)
            st["released"] = bool(ok)
            c.result["inserted"] = bool(ok)
            return True
        yield from attempt(c, st)  # else everything again from the head look
        return True

    yield from S.work_until_done(ctx, check, repair)


def coin_left(ctx, st):
    """The end check's head look. Nothing is left to do when this attempt let the disc go over the slot and the head camera sees no
    new thing outside the container that has the colour of the disc it first saw: a thing counts only if it is off the container's
    mask, off the robot's own pixels, not where the disc first stood (its holder), and new there (the head image at the start had
    another colour on its pixels). -> what is left ([] = nothing)."""
    if not st.get("released"):
        return ["not let go over the slot"]
    if st.get("clear_for_check", True):
        yield from T.clear_inspection_view(ctx, st)
        st["clear_for_check"] = False
    if not S.head_sees(ctx, np.array([[st["coin_xy"][0], st["coin_xy"][1], st["coin_top0"]]]))[0]:
        yield from S.observe_pose(ctx)
    found = yield from S.see(ctx, st["coin_prompts"], consensus=True, threshold=0.08, min_area=6, max_area=4000)
    rgb = ctx.rgb("cam_head").copy()
    rm = robot_mask(ctx.head, ctx.arms, ctx.q, grow=1.0)
    st.pop("surface_patch", None)
    refs = [c for c in (st.get("rim_colour"), None if st.get("coin_lab") is None else st["coin_lab"][1:]) if c is not None]
    def surface(image, robot):
        return V.exposed_on_bank(ctx.head, st["head_rgb0"], image, st["bank_mask"], robot,
                                 st["slot"]["c"], st["disc"]["r"], refs, st.get("bare_bank", ()))
    first = surface(rgb, rm)
    if first is not None:
        yield from S.observe_pose(ctx)
        yield from ctx.steps(2)  # [src:hand-set] compare two clear views of the same physical spot.
        rgb = ctx.rgb("cam_head").copy()
        rm = robot_mask(ctx.head, ctx.arms, ctx.q, grow=1.0)
        second = surface(rgb, rm)
        if second is not None and (first[0] & second[0]).sum() >= 0.5 * min(first[0].sum(), second[0].sum()):
            st["surface_patch"] = second
            ctx.note("visible on shell", int(second[0].sum()))
            return ["visible on shell"]
    out = []
    site = np.asarray(st["coin_xy"], dtype=np.float64)
    occupied = V.source_occupied(st["head_rgb0"], rgb, st["coin_head_mask"], rm)
    ctx.note("source after release", occupied)
    if occupied is True:
        return ["disc on holder"]
    if occupied is None:
        yield from S.observe_pose(ctx)
        occupied = V.source_occupied(st["head_rgb0"], ctx.rgb("cam_head"), st["coin_head_mask"],
                                     robot_mask(ctx.head, ctx.arms, ctx.q, grow=1.0))
        if occupied is not False:
            return ["recheck source"]
    for f in found:
        if (f.mask & st["bank_mask"]).sum() >= ON_SHARE * f.mask.sum():
            continue
        if (f.mask & rm).sum() >= ON_SHARE * f.mask.sum():
            continue  # a part of the robot
        if float(np.linalg.norm(np.asarray(f.xy[:2], dtype=np.float64) - site)) < SITE_R * float(st["coin_r0"]):
            continue
        lab = S.lab_of(rgb, f.mask)
        if lab is None or st.get("coin_lab") is None:
            continue
        d = float(np.sqrt(((lab[0] - st["coin_lab"][0]) / 2.0) ** 2 + (lab[1] - st["coin_lab"][1]) ** 2 + (lab[2] - st["coin_lab"][2]) ** 2))
        if d >= COLOUR_TOL:
            continue
        new, med = V.coin_moved(st["head_rgb0"], rgb, f.mask, rm)
        if new:  # its pixels had another colour at the start: it came there since
            out.append(f)
    ctx.note("end check: discs outside the container", [(round(f.score, 2), np.round(f.xy[:2], 3).tolist()) for f in out])
    return out


EMPTY = 0.006  # [src:calib] gripper reading below this with the fingers shut = empty (skills README: empty hand < 0.006)


def attempt(ctx, st):
    """The whole procedure once: head look, who does what, take, (hand over,) insert. Its record is in st."""
    ctx.mem["flags"] = set()
    st.pop("largest_observed_radius", None)
    while True:
        yield from S.observe_pose(ctx)
        banks = yield from S.see(ctx, st["bank_prompts"], threshold=0.15, min_area=600, max_area=90000)
        coins = yield from S.see(ctx, st["coin_prompts"], consensus=True, threshold=0.08, min_area=6, max_area=4000)
        yield from S.scene(ctx)
        bank = banks[0] if banks else None
        coins = [f for f in coins if bank is None or (f.mask & bank.mask).sum() < 0.3 * f.mask.sum()]
        depth = ctx.mem.get("depth_head")
        if coins and bank is not None and depth is not None:
            break
        ctx.note("looking again", "disc" if not coins else "container" if bank is None else "depth")
        yield from ctx.steps(RELOOK)
    coin = coins[0]
    rgb0 = ctx.rgb("cam_head").copy()
    # coarse heights (monocular depth, coarse by design; the wrist looks measure them): the disc's top, its middle half way down
    us, vs = V.pixels(coin.mask)
    Q = ctx.head.backproject(depth[vs.astype(int), us.astype(int)], us, vs)
    top0 = float(np.percentile(Q[:, 2], 90))
    head = yield from ctx.call(V.head_analysis, ctx.head, rgb0, coin.mask, bank.mask, depth, 0.5 * (TZ + top0), pool="cpu")
    bank_top = float(head["bank_top_z"])
    R0 = 0.5 * float(head["coin_len"])  # the disc's coarse radius: half its head mask's extent along its plane
    st.update(coin_xy=head["coin_xy"], coin_psi=head["coin_psi"], coin_top0=top0, coin_head_mask=coin.mask, head_rgb0=rgb0,
              bank_top=bank_top, bank_xy=head.get("bank_xy"), coin_r0=R0, bank_mask=bank.mask, k=None, held=None, released=False, clear_for_check=True)
    if st.get("coin_lab") is None:
        st["coin_lab"] = S.lab_of(rgb0, coin.mask)
    # the slot: the head's dark line on the container if one passed the shape test, else the container's middle and long axis
    if "slot_uv" in head:
        c, d, half, _ = V.slot_on_plane(ctx.head, head["slot_uv"], bank_top)
        st["slot"] = dict(c=np.array([c[0], c[1], bank_top]), sigma=V.wrap_half(V.heading(d)), half=half, seen=False)
        st["slot_views"] = [(ctx.head, head["slot_uv"], "head")]
    else:
        bxy = head["bank_xy"]
        st["slot"] = dict(c=np.array([bxy[0], bxy[1], bank_top]), sigma=head["bank_axis"], half=None, seen=False)  # until a look finds it
        st["slot_views"] = []
    ctx.note("head", {"coin": np.round(st["coin_xy"], 3).tolist(), "psi": round(math.degrees(st["coin_psi"]), 1), "top0": round(top0, 3),
                      "slot": np.round(st["slot"]["c"], 3).tolist(), "sigma": round(math.degrees(st["slot"]["sigma"]), 1),
                      "bank_top": round(bank_top, 3), "slot_seen": "slot_uv" in head, "slot_len": head.get("slot_len")})

    # who does what
    k = 1 if st["slot"]["c"][0] > 0 else 0  # the arm on the container's side inserts
    st["k"] = k
    disc0 = dict(c=st["coin_xy"], psi=st["coin_psi"], z_top=top0, z_low=top0 - 0.012)
    case = "B"
    gA = yield from ctx.call(P.plan_grasp, ctx.arms, k, ctx.shell.q_wide[k], disc0, pool="cpu")
    if gA is not None:
        c_hand0 = gA["R"].T @ (np.array([disc0["c"][0], disc0["c"][1], top0 - R0]) - gA["pos"])
        insA = yield from ctx.call(P.plan_insert, ctx.arms, k, gA["q"], c_hand0, R0, st["slot"], 0.0, 0.06, pool="cpu")
        if insA is not None:
            case = "A"
    case = st.pop("source_retry", case)
    ctx.result["case"] = case
    ctx.note("case", case, "inserting arm", k)

    if case == "A":
        yield from T.look_at_slot(ctx, k, st)  # first, while the hand is empty (fast moves are fine)
        disc = yield from T.measure_disc(ctx, k, st)
        if disc is None:
            yield from _fail(ctx, "disc not measured")
            return
        st["disc"] = disc
        ctx.result["disc_iou"] = round(disc["iou"], 3)
        held = yield from T.take_disc(ctx, k, disc, st)
        if held is None:
            st["source_retry"] = "B"
            yield from _fail(ctx, "not taken")
            return
        st["held"] = held
        ok = yield from T.insert(ctx, k, held, st)
        st["released"] = bool(ok)
        ctx.result["inserted"] = bool(ok)
    else:
        c = 1 - k

        def giver():
            disc = yield from T.measure_disc(ctx, c, st)
            if disc is None:
                T.flag(ctx, "abort")
                ctx.result["fail"] = "disc not measured"
                return False
            st["disc"] = disc
            ctx.result["disc_iou"] = round(disc["iou"], 3)
            held = yield from T.take_disc(ctx, c, disc, st)
            if held is None:
                T.flag(ctx, "abort")
                st["source_retry"] = "A"
                ctx.result["fail"] = "not taken"
                return False
            hand = yield from ctx.call(P.plan_handover, ctx.arms, c, held["c_hand"], ctx.q[c], ctx.q[k], pool="cpu")
            if hand is None:
                T.flag(ctx, "abort")
                ctx.result["fail"] = "no handover pose"
                return False
            st["hand"] = hand
            T.flag(ctx, "coin_up")
            ok = yield from T.give(ctx, c, held, st)
            if not ok:
                yield from T.restore_source(ctx, c, held)
            yield from S.go_home(ctx, arms=(c,))
            return ok

        def taker():
            yield from T.look_at_slot(ctx, k, st)
            held = yield from T.take(ctx, k, st)
            if held is None:
                if "fail" not in ctx.result:
                    ctx.result["fail"] = "handover"
                return False
            st["held"] = held
            ok = yield from T.insert(ctx, k, held, st)
            st["released"] = bool(ok)
            ctx.result["inserted"] = bool(ok)
            return ok

        yield from ctx.parallel(giver(), taker())
