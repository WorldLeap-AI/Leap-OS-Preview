"""把已举起的篮子递到左手可轻转手腕的放置点。只用实测篮口、物形及关节运动学。"""

import math
import numpy as np
import torch
from ..kin import hand_rot
from ..motion import Line, JointMove

LEFT, RIGHT = 0, 1
FRACTIONS = (
    0.0,
    0.25,
    0.5,
    0.75,
)  # [src:hand-set] 两个起点间的交接位置，从不用移动篮子的点试起
INSET = (0.0, 0.5, 1.0)  # [src:hand-set] 向机器人一侧平移，单位为实测篮子半开口
TURNS = (
    0.0,
    25.0,
    -25.0,
    50.0,
    -50.0,
    75.0,
    -75.0,
)  # [src:hand-set] 逐渐加大手腕可转过的小角度
CLEAR = 0.025  # [src:hand-set] 物体最低点越过篮沿时的垂直余量，米
PAD = 0.01  # [src:hand-set] 指面和篮体在路线上的留空，米
VELOCITY = 0.008  # [src:hand-set] 平移中搬持物体和悬篮的速度，米/步
ROT_TOL = 0.12  # [src:hand-set] 放置前允许的旋转矩阵误差范数
SAMPLES = 11  # [src:hand-set] 粗检关节轨迹的取样数（含首尾）


def _sample_path(seq):
    indices = np.linspace(0, len(seq) - 1, min(SAMPLES, len(seq))).astype(int)
    return seq[np.unique(indices)]


def make_plan(arms, q, c, est, bu, fingers):
    p0, R0 = (a.numpy().astype(float) for a in arms.fk(LEFT, q[LEFT]))
    pr, Rr = (a.numpy().astype(float) for a in arms.fk(RIGHT, q[RIGHT]))
    local = (est.points - np.asarray(c.tcp_ref)) @ np.asarray(c.R)
    # 最低点容许绕两个指面间的轴下垂；径向夹持时只绕合爪轴转动。
    swing = np.hypot(local[:, 0], local[:, 2])
    pin = float(
        np.percentile(swing, 98)
    )  # [src:measured] 从实测物形取接触线外的悬垂长度，滤去轮廓毛刺
    free = np.asarray(bu["free"])
    axis = np.asarray(bu["d"])[:2]
    axis = axis / np.linalg.norm(axis)
    perp = np.array([-axis[1], axis[0]])
    room = np.asarray(bu["room"])
    h = float(bu["half"])
    along = free - p0[:2] - (local @ R0.T).mean(0)[:2]
    ang = math.atan2(R0[1, 1], R0[0, 1])
    lean = math.atan2(
        float(R0[:, 0] @ np.array([-math.sin(ang), math.cos(ang), 0.0])), -R0[2, 0]
    )
    rotations = [(0.0, R0)]
    for da in TURNS:
        for dl in TURNS:
            if not da and not dl:
                continue
            rot = (
                hand_rot(ang + math.radians(da), lean + math.radians(dl))
                .numpy()
                .astype(float)
            )
            delta = math.acos(float(np.clip((np.trace(R0.T @ rot) - 1) / 2, -1, 1)))
            rotations.append((delta, rot))
    rotations.sort(key=lambda x: x[0])
    # [src:measured] 两端各裁去 2% 轮廓点，与原放置函数的篮口覆盖率口径相同。
    shapes = []
    for delta, rot in rotations:
        cloud = local @ rot.T
        ctr = (
            np.percentile(cloud[:, :2], 2, axis=0)
            + np.percentile(cloud[:, :2], 98, axis=0)
        ) / 2
        span = np.percentile(
            abs((cloud[:, :2] - ctr) @ np.stack([axis, perp], 1)), 98, axis=0
        )
        if not np.any(span > room + PAD):
            shapes.append(
                (
                    delta,
                    rot,
                    ctr,
                    bu["rim_z"] + CLEAR + max(pin, -float(cloud[:, 2].min())),
                )
            )
    options = []
    r_moves = {}
    for frac in FRACTIONS:
        for inset in INSET:
            shift = -along * frac + np.array([0.0, -inset * h])
            rmove = Line(
                arms, RIGHT, q[RIGHT], pr, pr + np.r_[shift, 0.0], Rr, 0.0, v=VELOCITY
            )
            if not rmove.ok:
                continue
            r_moves[frac, inset] = rmove
            for delta, rot, ctr, z in shapes:
                goal = np.r_[free + shift - ctr, z]
                cost = (
                    delta + np.linalg.norm(shift) / max(h, 1e-6) * 0.15
                )  # [src:hand-set] 小幅移动篮子优先于大角度转腕
                options.append((cost, frac, inset, delta, rot, goal, shift))
    if not options:
        return None
    options.sort(key=lambda x: x[0])
    poss = [(o[5], torch.as_tensor(o[4], dtype=torch.float32)) for o in options]
    solves = arms.solve_many(
        LEFT, poss, q[LEFT], seeds=8, iters=45
    )  # [src:calib] 使用放置规划相同的机器人模型求解精度
    for (_, frac, inset, delta, rot, goal, shift), (qgoal, ok) in zip(options, solves):
        if not ok:
            continue
        # 先试连续直线，再试机器人能跟随的关节路径；两者都检查携物全程。
        direct = Line(arms, LEFT, q[LEFT], p0, goal, R0, 0.0, v=VELOCITY, R1=rot)
        rmove = r_moves[frac, inset]
        if direct.ok:
            refs = torch.stack([q[LEFT]] + direct.traj)
        else:
            joint_v = 0.042  # [src:hand-set] 拿着物体时留缓速，弧度/步
            direct = JointMove(
                qgoal, 0.0, v=joint_v, tol=0.012, what="present_object"
            )  # [src:hand-set] 弧度，关节移动到位容差
            refs = (
                q[LEFT] + (qgoal - q[LEFT]) * torch.linspace(0.0, 1.0, SAMPLES)[:, None]
            )
        L, R = _sample_path(refs), _sample_path(torch.stack([q[RIGHT]] + rmove.traj))
        # 两臂保持相同方向递篮；在左右先后都可能的所有位置组合上检查间距。
        gaps = arms.gap(
            L.repeat_interleave(len(R), 0), R.repeat((len(L), 1)), half=fingers
        )
        if float(gaps.min()) < PAD:
            continue
        ph, rotations, _ = arms.fk_batch(LEFT, L)
        ph, rotations = ph.numpy(), rotations.numpy()
        # 指尖握紧时的实测物形沿机器人模型轨迹扫过外缘；用外包框角点包住物形。
        lo, hi = local.min(0), local.max(0)
        corners = np.array(np.meshgrid(*zip(lo, hi))).reshape(3, -1).T
        world = corners[None] @ rotations.transpose(0, 2, 1) + ph[:, None, :]
        xy = world[:, :, :2] @ np.stack([axis, perp], 1)
        low_xy, high_xy = xy.min(1), xy.max(1)
        body = (
            np.asarray(bu["H"])[:2] + np.linspace(0.0, 1.0, SAMPLES)[:, None] * shift
        ) @ np.stack([axis, perp], 1)
        outer = np.array(
            [2.5 * h, room[1] + 0.025]
        )  # [src:measured] 半长按选取放点时的长度比例换回，半宽含留出的墙边余量
        overlaps = (
            (high_xy[:, None] >= body - outer - PAD)
            & (low_xy[:, None] <= body + outer + PAD)
        ).all(2)
        # 允许先把左手举起来，再横移篮子。若两臂谁先到都安全，可同步移。
        clears = world[:, :, 2].min(1) > bu["rim_z"] + PAD
        safe = ~overlaps | clears[:, None]
        if not safe[:, 0].all() or not safe[-1, :].all():
            continue
        return (
            direct,
            rmove,
            goal,
            rot,
            dict(
                shift=shift.tolist(),
                turn=round(math.degrees(delta), 1),
                clearance=pin,
                gap=float(gaps.min()),
                both=bool(safe.all()),
            ),
        )
    return None
