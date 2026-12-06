"""从当前指端姿态进入已重测的屏幕后面，沿铰链扫动；先检验小段推弧。"""
import numpy as np
import torch
from .. import calib
from . import _store_laptop_and_headphones_act as act


def direction(ey, theta):
    vertical = np.array([0., 0., 1.])
    return -ey * np.cos(theta) + vertical * np.sin(theta), ey * np.sin(theta) + vertical * np.cos(theta)


def screen_distance(body, radii, hinge, side, along, half_width, length):
    relative = body - hinge
    lateral = relative @ side
    depth = relative @ along
    normal = relative @ np.cross(side, along)
    # [src:calib] Allow a quarter finger thickness on either side of the visually measured plane.
    outside = np.stack((abs(lateral)-half_width, np.maximum(-depth, depth-length),
                        abs(normal)-calib.FINGER_THICK/4), axis=-1)
    return np.linalg.norm(np.maximum(outside, 0.), axis=-1)-radii


def plan(arms, q, other, other_half, lid, obstacles):
    hinge, upper = lid['hinge'], lid['top']
    side = np.r_[lid['ex'], 0.]
    ey = np.r_[-side[1], side[0], 0.]
    length = np.linalg.norm(upper-hinge)
    theta = lid['angle']
    thickness = calib.FINGER_THICK
    radius = length - 2*thickness
    # [src:calib] Reserve the bulge of the finger shaft and half a finger at the exposed side.
    inset = calib.FINGER_LEN/2 - float(arms.hand_rad[2]) - thickness/2
    lateral = lid['half_w'] - inset
    end = np.arctan2(thickness, length)
    if lateral <= 0 or radius <= 0 or theta <= end + 2*thickness/radius:
        return
    current, rotation = act.fk(arms, 1, q)

    def position(angle, approach=False):
        along, normal = direction(ey, angle)
        # [src:calib] Contact with the closed pads accounts for their radius and lateral separation.
        spacing = 3*thickness if approach else float(arms.hand_rad[0]) + thickness*(.25+.5*abs(normal @ rotation[:,1]))
        return hinge + lateral*side + radius*along + spacing*normal - calib.TIP*rotation[:,0]

    # [src:hand-set] Three to four millimetres per IK target, also along the near-flat end of the push.
    pre, touch = position(theta, True), position(theta)
    first, ok, _ = act.cart_traj(arms, 1, q, [(current, rotation), (pre, rotation)], ds=.004)
    if not ok or not first:
        return
    entry = [q, *first]
    approach, ok, _ = act.cart_traj(arms, 1, entry[-1], [(pre, rotation), (touch, rotation)], ds=.003)
    if not ok or not approach:
        return
    angles = np.linspace(theta, end, int(np.ceil((theta-end)*radius/.003))+1)
    arc, samples = [], []
    previous = approach[-1]
    for a, b in zip(angles, angles[1:]):
        part, ok, _ = act.cart_traj(arms, 1, previous, [(position(a), rotation), (position(b), rotation)], ds=.004)
        if not ok or not part:
            return
        arc.extend(part)
        samples.extend(np.linspace(a, b, len(part)+1)[1:])
        previous = part[-1]

    for phase, seq, phases in ((0,entry,np.repeat(theta,len(entry))), (1,approach,np.repeat(theta,len(approach))),
                               (2,arc,samples)):
        joints = torch.stack(seq)
        gap = arms.gap(other.expand(len(seq),-1), joints, (other_half,0.))
        clear = arms.clear(1, joints, half=0., obstacles=obstacles, obstacle_margin=thickness/2, table_margin=thickness/2)
        if float(gap.min()) <= thickness/2 or not bool(clear.all()):
            return
        cloud, radii = arms.body(1,joints,half=0.)
        distances = np.stack([screen_distance(points, radii.numpy(), hinge, side, direction(ey,t)[0], lid['half_w'], length)
                              for points,t in zip(cloud.numpy(),phases)])
        # [src:calib] Only the two end pads may meet the screen. A small geometric tolerance covers IK residual at tangency.
        if not np.isfinite(distances).all() or distances[:,2:].min() <= thickness/4:
            return
        if distances[:,:2].min() < (0. if phase == 0 else -thickness/4):
            return
    # [src:calib] Check the observed response after two finger thicknesses of commanded travel.
    index = int(np.flatnonzero((theta-np.asarray(samples))*radius >= 2*thickness)[0])
    if index+1 >= len(arc):
        return
    expected = hinge + length*direction(ey, samples[index])[0]
    return entry+approach, arc[:index+1], arc[index+1:], expected


def progressed(before, after, expected):
    displacement = expected-before['top']
    motion = after['top']-before['top']
    # [src:calib] The base must stay put and the free edge must follow both the direction and distance of the short push.
    return (np.linalg.norm(after['hinge']-before['hinge']) < calib.FINGER_THICK
            and np.linalg.norm(after['top']-expected) < calib.FINGER_THICK
            and motion @ displacement/max(np.linalg.norm(displacement),1.e-9) > calib.FINGER_THICK/2)

