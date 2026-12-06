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
6. Both hands home (the task counts only with both hands at their start pose).
Everything comes from the instruction, the images, the joints and the robot's calibration."""

import math

import numpy as np

from .. import calib, skills as S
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
R0 = 0.015  # a coin is 1.5-3.5 cm across: radius for the reachability check before it is measured


def _fail(ctx, why):
    ctx.result["fail"] = why
    ctx.note("fail", why)
    yield from S.go_home(ctx)
    yield from S.hold(ctx)


@script(r"pick up the (?P<obj>.+?) from the (?P<src>.+?) and insert it(?: precisely)? into the (?P<dst>.+?)\.?$")
def take_and_insert(ctx, obj, src, dst):
    st = {"coin_prompts": list(dict.fromkeys(phrase_prompts(obj) + list(DISC_WORDS))),
          "bank_prompts": list(dict.fromkeys(phrase_prompts(dst) + list(BANK_WORDS)))}
    yield from S.observe_pose(ctx)
    banks = yield from S.see(ctx, st["bank_prompts"], threshold=0.15, min_area=600, max_area=90000)
    coins = yield from S.see(ctx, st["coin_prompts"], consensus=True, threshold=0.08, min_area=6, max_area=4000)
    yield from S.scene(ctx)
    bank = banks[0] if banks else None
    coins = [f for f in coins if bank is None or (f.mask & bank.mask).sum() < 0.3 * f.mask.sum()]
    if not coins or bank is None:
        yield from _fail(ctx, "not found: " + ("disc" if not coins else "container"))
        return
    coin = coins[0]
    depth = ctx.mem.get("depth_head")
    rgb0 = ctx.rgb("cam_head").copy()
    head = yield from ctx.call(V.head_analysis, ctx.head, rgb0, coin.mask, bank.mask, depth, pool="cpu")
    # coarse heights (monocular depth, coarse by design; the wrist looks measure them)
    top0 = TZ + 0.03
    if depth is not None:
        us, vs = V.pixels(coin.mask)
        Q = ctx.head.backproject(depth[vs.astype(int), us.astype(int)], us, vs)
        top0 = float(np.clip(np.percentile(Q[:, 2], 90), TZ + 0.01, TZ + 0.08))
    bank_top = float(head.get("bank_top_z", TZ + 0.10))
    st.update(coin_xy=head["coin_xy"], coin_psi=head["coin_psi"], coin_top0=top0, coin_head_mask=coin.mask, head_rgb0=rgb0,
              bank_top=bank_top, bank_xy=head.get("bank_xy"))
    # the slot: the head's dark line on the container if one passed the shape test, else the container's middle and long axis
    if "slot_uv" in head:
        c, d, half, _ = V.slot_on_plane(ctx.head, head["slot_uv"], bank_top)
        st["slot"] = dict(c=np.array([c[0], c[1], bank_top]), sigma=V.wrap_half(V.heading(d)), half=half, seen=False)
        st["slot_views"] = [(ctx.head, head["slot_uv"], "head")]
    else:
        bxy = head["bank_xy"]
        st["slot"] = dict(c=np.array([bxy[0], bxy[1], bank_top]), sigma=head["bank_axis"], half=0.015, seen=False)
        st["slot_views"] = []
    ctx.note("head", {"coin": np.round(st["coin_xy"], 3).tolist(), "psi": round(math.degrees(st["coin_psi"]), 1), "top0": round(top0, 3),
                      "slot": np.round(st["slot"]["c"], 3).tolist(), "sigma": round(math.degrees(st["slot"]["sigma"]), 1),
                      "bank_top": round(bank_top, 3), "slot_seen": "slot_uv" in head, "slot_len": head.get("slot_len")})

    # who does what
    k = 1 if st["slot"]["c"][0] > 0 else 0  # the arm on the container's side inserts
    disc0 = dict(c=st["coin_xy"], psi=st["coin_psi"], z_top=top0, z_low=top0 - 0.012)
    case = "B"
    gA = yield from ctx.call(P.plan_grasp, ctx.arms, k, ctx.shell.q_wide[k], disc0, pool="cpu")
    if gA is not None:
        c_hand0 = gA["R"].T @ (np.array([disc0["c"][0], disc0["c"][1], top0 - R0]) - gA["pos"])
        insA = yield from ctx.call(P.plan_insert, ctx.arms, k, gA["q"], c_hand0, R0, st["slot"], 0.0, 0.06, pool="cpu")
        if insA is not None:
            case = "A"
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
            yield from _fail(ctx, "not taken")
            return
        ok = yield from T.insert(ctx, k, held, st)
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
            yield from S.go_home(ctx, arms=(c,))
            return ok

        def taker():
            yield from T.look_at_slot(ctx, k, st)
            held = yield from T.take(ctx, k, st)
            if held is None:
                if "fail" not in ctx.result:
                    ctx.result["fail"] = "handover"
                return False
            ok = yield from T.insert(ctx, k, held, st)
            ctx.result["inserted"] = bool(ok)
            return ok

        yield from ctx.parallel(giver(), taker())
    yield from S.go_home(ctx)
    T.trace(ctx, 0, "home")
    yield from S.hold(ctx)
