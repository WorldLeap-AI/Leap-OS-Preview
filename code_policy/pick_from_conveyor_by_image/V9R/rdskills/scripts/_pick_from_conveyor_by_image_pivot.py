"""合拢时让指面平贴带面，进出高位时转动手腕，使腕心留在机器人一侧。"""
import math

import numpy as np
import torch

from .. import belt_move as BM
from .. import calib

CONTACT_DEGREES = (0., 12., 20.)  # [src:hand-set] 接触时从竖直到轻斜尝试，避免矮物只被指尖边缘夹住
AIR_ANGLE = math.radians(45.)  # [src:calib] 使用常规顶抓已经能到远道高处的斜腕姿态
LIFT_TICKS = BM.N_LIFT + BM.N_PRE  # [src:hand-set] 带物转腕比直线抬起多留一段接近轨迹的时间
DRAW = .65  # [src:hand-set] 离带后水平向基座收回的距离，相对于垂直升程

def plan(arms, original, est, v, t_ref, t_now, q, min_t, meets, pool):
    arm = original.arm
    base = np.asarray(arms.base[arm])[:2]
    rank = sorted(pool, key=lambda g: BM.grasp_cost(g, v) + BM.CENTRE_W *
                  max(0., np.linalg.norm(g.pos[:2] - est.centre[:2]) - .01))  # [src:calib] 沿用库里的顶抓中心与闭合方向评分
    # 在每个合爪倾角内先搜索所有能在下游按时抵达的交会点，再尝试更斜的姿态。
    for deg in CONTACT_DEGREES:
        if math.radians(deg) >= abs(original.tilt):
            break
        for x in meets:
            candidates, poses = [], []
            for g in rank[:6]:  # [src:hand-set] 同库中常规抓取每类的候选数
                for flip in (0., math.pi):
                    heading = g.ang + flip
                    normal = np.array([-math.sin(heading), math.cos(heading)])
                    away = np.array([x, est.centre[1]]) - base
                    sign = 1. if np.dot(away, normal) >= 0. else -1.
                    for c in BM._catches(g, arm, est, v, t_ref, x, (sign * math.radians(deg),), (flip,)):
                        if abs(c.tilt) > math.radians(deg) + 1e-6 or c.t_pre < t_now + BM.SLACK + 8 or (min_t is not None and c.t_g < min_t):
                            continue
                        c.pivot_heading = heading
                        c.pivot_air = sign * AIR_ANGLE
                        c.pivot_duration = LIFT_TICKS
                        direction = base - c.grasp_at(c.t_close)[:2]
                        c.pivot_draw = DRAW * direction / max(np.linalg.norm(direction), 1e-9)
                        c.lift = BM.LIFTS[-1]
                        candidates.append(c)
                        for t in (c.t_pre, c.t_hover, c.t_g, c.t_close, c.t_end):
                            pos, R = c.pivot_pose(t)
                            poses.append((pos, torch.as_tensor(R, dtype=torch.float32)))
            if not candidates:
                continue
            sol = arms.solve_many(arm, poses, q[arm], seeds=10, iters=40)  # [src:calib] 库中关键姿态的IK配置
            for i, c in enumerate(candidates):
                nodes = sol[5*i:5*i+5]
                if not all(ok for _, ok in nodes):
                    continue
                c.q_start = nodes[0][0]
                travel = BM.move_steps(q[arm], c.q_start)
                if t_now + travel + BM.SLACK > c.t_pre:
                    continue
                c.t_start = c.t_pre
                BM.build_path(arms, c)
                if c.ok and c.info['ik_bad'] == 0:
                    c.info.update(stage='tilt above the belt', arm=arm, kind=c.g.kind, x_meet=x, t_g=c.t_g, t_pre=c.t_pre,
                                  tilt_deg=round(math.degrees(c.tilt), 1), air_deg=round(math.degrees(c.pivot_air), 1),
                                  prev_deg=round(math.degrees(original.tilt), 1), move=travel)
                    return c
    return original
