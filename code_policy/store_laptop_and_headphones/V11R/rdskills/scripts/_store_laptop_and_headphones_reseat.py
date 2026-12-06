"""Unload a sideways-deflected pushing hand, then re-seat its pad farther onto the observed lid."""
import numpy as np
import torch
from .. import calib
from . import _store_laptop_and_headphones_act as act


def tip(arms, arm, q):
    p, r = act.fk(arms, arm, q)
    return p + calib.TIP * r[:, 0]


def outward(ctx, arm, axis):
    actual = tip(ctx.arms, arm, ctx.q[arm])
    commanded = tip(ctx.arms, arm, ctx.tq[arm])
    return float((actual - commanded) @ axis)


def monitor(ctx, arm, axis, path, base):
    repeats = 0
    def until():
        nonlocal repeats
        blocked = base()
        if blocked:
            return blocked
        # [src:calib] Check for sideways deflection exceeding a finger thickness, towards the free side of the lid.
        # [src:hand-set] Require three consecutive readings after the sweep has already advanced.
        if path.i >= 6 and outward(ctx, arm, axis) > calib.FINGER_THICK:
            repeats += 1
        else:
            repeats = 0
        return "outwards at the screen edge" if repeats >= 3 else None
    return until


def reseat(arms, arm, q, other, other_half, lid, original, idx, obstacles):
    # [src:common-sense] Finish on the original path. Apply a transverse correction only while pushing on the screen.
    if idx < 2 or idx + 2 >= len(original):
        return None
    measured, rotation = act.fk(arms, arm, q)
    qs = torch.stack(list(original))
    ps, rs, _ = arms.fk_batch(arm, qs)
    ps, rs = ps.numpy(), rs.numpy()
    ex = np.r_[lid["ex"], 0.] * (1. if arm == 1 else -1.)
    sweep_tips = ps + calib.TIP * rs[:, :, 0]
    travel = sweep_tips[idx] - sweep_tips[idx-2]
    travel -= (travel @ ex) * ex
    length = np.linalg.norm(travel)
    if length < 1e-6:
        return None
    # [src:calib] Retreat by a finger thickness across the sweep direction before moving the contact inward.
    back = -calib.FINGER_THICK * travel / length
    # The beam has to stay clear of the observed side while the pads push.
    # [src:calib] Keep at least one finger thickness between the measured side and the beam.
    remaining = slice(idx, None)
    progress = np.linalg.norm(sweep_tips[remaining]-sweep_tips[idx],axis=1)
    if progress[-1] <= calib.FINGER_THICK:
        return None
    weights = np.clip(1. - progress / progress[-1], 0., 1.)
    # [src:calib] Retain the same beam-to-screen clearance for a full or half-pad correction.
    raw_beam = sweep_tips[remaining] - calib.FINGER_LEN * rs[remaining, :, 0]
    available = (raw_beam - lid["hinge"]) @ ex - lid["half_w"] - calib.FINGER_THICK
    offset = None
    for distance in (calib.FINGER_THICK, .5 * calib.FINGER_THICK):
        if np.all(available >= weights * distance):
            offset = -distance * ex
            break
    if offset is None:
        return None
    # Move sideways only on the released side of the screen. Use the measured axial deflection
    # to avoid moving forward while the new purchase is being established.
    start = ps[idx] + offset
    lateral = start + back + travel/length * min(0.,float((measured-ps[idx])@travel/length))
    backout = measured + back
    poses = [(measured,rotation),(backout,rotation),(lateral,rs[idx]),(start,rs[idx])]
    # [src:calib] Approach in quarter-finger increments. Preserve the original angular path afterwards.
    entry, ok, _ = act.cart_traj(arms, arm, q, poses, ds=calib.FINGER_THICK/4)
    if not ok:return None
    continuation = [(p+f*offset,r) for p,r,f in zip(ps[remaining],rs[remaining],weights)]
    swept, ok, _ = act.cart_traj(arms, arm, entry[-1], continuation, ds=calib.FINGER_THICK/3)
    if not ok:return None
    # Verify the solved hand positions along the new pushing arc as well as the target positions.
    solved_pos, solved_rot, _ = arms.fk_batch(arm, torch.stack([entry[-1], *swept]))
    beam = solved_pos.numpy() + (calib.TIP-calib.FINGER_LEN) * solved_rot.numpy()[:, :, 0]
    if np.any((beam-lid["hinge"]) @ ex < lid["half_w"]+calib.FINGER_THICK):
        return None
    check = torch.stack(entry+swept)
    # [src:calib] Keep the other arm and observed scene beyond the finger envelope.
    margin = calib.FINGER_THICK/4
    if not arms.clear(arm,check,half=0.,obstacles=obstacles,obstacle_margin=margin,table_margin=margin).all():
        return None
    paired=other.expand(len(check),-1)
    gaps=(arms.gap(paired,check,(other_half,0.)) if arm==1 else arms.gap(check,paired,(0.,other_half)))
    if gaps.min() <= margin:return None
    return entry,swept
