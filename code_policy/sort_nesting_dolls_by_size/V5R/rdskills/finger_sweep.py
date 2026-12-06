"""按各高度的实拍外轮廓，检查指尖至指根在取放过程中走过的空间。"""
import numpy as np


def finger_gap(start, end, rotation, shapes, half0, half1, tip, length, thickness, res):
    if not shapes:
        return None
    # [src:model] 与 kin.hand_rad 的指根球相同，含手指横向宽度；按一格实拍体素沿指身采样。
    radius = .012
    intervals = max(1, int(np.ceil(length / res)))
    axial = np.linspace(tip - length, tip, intervals + 1)[:, None] * rotation[:, 0]
    side = rotation[:, 1]
    all_gaps = []
    for xy, zs, rs, voxel in shapes:
        # [src:model] 两端、两侧和整个指身到轴线的最大可能跨度，用于排除足够远的邻物。
        extent = length + max(half0, half1) + thickness + radius + rs.max() + voxel
        if np.linalg.norm(xy-start[:2]) > np.linalg.norm(end[:2]-start[:2]) + extent:
            continue
        for sign in (-1, 1):
            origin = start + axial + sign * (half0 + thickness/2) * side
            velocity = end - start + sign * (half1 - half0) * side
            # 每根采样线限定在当前邻件高度层内。在这段内求 XY 到实测中轴的最近点。
            dz = velocity[2]
            z0 = zs[:, None] - origin[:, 2]
            shell = radius + (voxel + length / intervals)/2
            if abs(dz) > 1e-8:
                a, b = (z0 - shell)/dz, (z0 + shell)/dz
                lo = np.maximum(np.minimum(a,b),0.)
                hi = np.minimum(np.maximum(a,b),1.)
            else:
                lo = np.zeros_like(z0)
                hi = np.where(np.abs(z0) <= shell,1.,-1.)
            valid = lo <= hi
            if not np.any(valid):
                continue
            offset = origin[:, :2] - xy
            v = velocity[:2]
            t = np.clip(-(offset @ v)/max(float(v @ v),1e-16),lo,hi)
            distance = np.linalg.norm(offset + t[:,:,None]*v,axis=2)
            gaps = distance - rs[:,None] - radius - length/(2*intervals)
            all_gaps.append(float(gaps[valid].min()))
    return min(all_gaps) if all_gaps else None
