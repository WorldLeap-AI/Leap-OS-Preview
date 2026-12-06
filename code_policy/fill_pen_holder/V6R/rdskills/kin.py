"""Kinematics of the two ARX X5 arms from the URDF: batched FK, damped-least-squares IK, batched solves, hand frames.

Harvested from shared/robodojo_rl (kinematics.py), number.expert.Arms and general_pickup's solve_many; nothing task-specific.
"""

from __future__ import annotations

import math
import os
import xml.etree.ElementTree as ET

import numpy as np
import torch

from . import calib
from . import holding


_DEBUG_URDF_NOTIFIED = False
_DEBUG_X5A_URDF = """<robot name="X5A">
  <link name="base_link" />
  <link name="link1" />
  <joint name="joint1" type="revolute">
    <origin xyz="0 0 0.0605" rpy="0 0 0" />
    <parent link="base_link" />
    <child link="link1" />
    <axis xyz="0 0 1" />
  </joint>
  <link name="link2" />
  <joint name="joint2" type="revolute">
    <origin xyz="0.02 0 0.04" rpy="0 0 0" />
    <parent link="link1" />
    <child link="link2" />
    <axis xyz="0 1 0" />
  </joint>
  <link name="link3" />
  <joint name="joint3" type="revolute">
    <origin xyz="-0.264 0 0" rpy="3.1416 0 0" />
    <parent link="link2" />
    <child link="link3" />
    <axis xyz="0 1 0" />
  </joint>
  <link name="link4" />
  <joint name="joint4" type="revolute">
    <origin xyz="0.245 0 -0.056" rpy="0 0 0" />
    <parent link="link3" />
    <child link="link4" />
    <axis xyz="0 1 0" />
  </joint>
  <link name="link5" />
  <joint name="joint5" type="revolute">
    <origin xyz="0.06775 0.0005 -0.0865" rpy="0 0 0" />
    <parent link="link4" />
    <child link="link5" />
    <axis xyz="0 0 1" />
  </joint>
  <link name="link6" />
  <joint name="joint6" type="revolute">
    <origin xyz="0.02895 0 0.0865" rpy="-3.1416 0 0" />
    <parent link="link5" />
    <child link="link6" />
    <axis xyz="1 0 0" />
  </joint>
</robot>"""


def _rpy_matrix(rpy):
    r, p, y = rpy
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return torch.tensor(
        [[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr], [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr], [-sp, cp * sr, cp * cr]],
        dtype=torch.float64,
    )


def _transform(xyz, rpy):
    t = torch.eye(4, dtype=torch.float64)
    t[:3, :3] = _rpy_matrix(rpy)
    t[:3, 3] = torch.tensor(xyz, dtype=torch.float64)
    return t


def _axis_angle_matrix(axis, angle):
    """Rodrigues; axis (3,), angle (B,) -> (B, 3, 3)."""
    k = torch.zeros(3, 3, dtype=axis.dtype, device=axis.device)
    k[0, 1], k[0, 2], k[1, 0], k[1, 2], k[2, 0], k[2, 1] = -axis[2], axis[1], axis[2], -axis[0], -axis[1], axis[0]
    s, c = torch.sin(angle)[:, None, None], torch.cos(angle)[:, None, None]
    eye = torch.eye(3, dtype=axis.dtype, device=axis.device)
    return eye + s * k + (1 - c) * (k @ k)


def rotvec_from_matrix(m: torch.Tensor) -> torch.Tensor:
    """(B, 3, 3) -> (B, 3) rotation vectors."""
    cos = ((m[:, 0, 0] + m[:, 1, 1] + m[:, 2, 2] - 1) / 2).clamp(-1, 1)
    ang = torch.acos(cos)
    axis = torch.stack((m[:, 2, 1] - m[:, 1, 2], m[:, 0, 2] - m[:, 2, 0], m[:, 1, 0] - m[:, 0, 1]), -1)
    s = torch.sin(ang)
    scale = torch.where(s.abs() > 1e-6, ang / (2 * s.clamp(min=1e-9)), torch.full_like(ang, 0.5))
    return axis * scale[:, None]


def quat_to_matrix(q):
    w, x, y, z = q
    return torch.tensor(
        [[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
         [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
         [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]], dtype=torch.float32)


class ArmKinematics:
    """Serial chain base_link -> tip_link (+ a fixed tool offset in the tip frame)."""

    def __init__(self, urdf_path, base_link="base_link", tip_link="link6", tool_offset=(0.0, 0.0, 0.0), device="cpu"):
        global _DEBUG_URDF_NOTIFIED
        if os.path.exists(urdf_path):
            root = ET.parse(urdf_path).getroot()
        elif os.environ.get("EVAL_ENV_TYPE") == "debug" and not os.environ.get("RDSK_X5_URDF"):
            if not _DEBUG_URDF_NOTIFIED:
                print(f"[rdskills.kin] URDF not found at {urdf_path!r}; using built-in debug X5A URDF (EVAL_ENV_TYPE=debug)", flush=True)
                _DEBUG_URDF_NOTIFIED = True
            root = ET.fromstring(_DEBUG_X5A_URDF)
        else:
            root = ET.parse(urdf_path).getroot()
        joints_by_child = {}
        for j in root.findall("joint"):
            origin, axis = j.find("origin"), j.find("axis")
            joints_by_child[j.find("child").get("link")] = {
                "name": j.get("name"), "type": j.get("type"), "parent": j.find("parent").get("link"),
                "xyz": [float(v) for v in (origin.get("xyz", "0 0 0") if origin is not None else "0 0 0").split()],
                "rpy": [float(v) for v in (origin.get("rpy", "0 0 0") if origin is not None else "0 0 0").split()],
                "axis": [float(v) for v in (axis.get("xyz") if axis is not None else "1 0 0").split()],
            }
        chain, link = [], tip_link
        while link != base_link:
            chain.append(joints_by_child[link])
            link = chain[-1]["parent"]
        chain.reverse()
        origins, axes, names = [], [], []
        pending = torch.eye(4, dtype=torch.float64)
        for j in chain:
            pending = pending @ _transform(j["xyz"], j["rpy"])
            if j["type"] in ("revolute", "continuous"):
                origins.append(pending)
                axes.append(torch.tensor(j["axis"], dtype=torch.float64))
                names.append(j["name"])
                pending = torch.eye(4, dtype=torch.float64)
            elif j["type"] != "fixed":
                raise ValueError(f"unsupported joint type {j['type']} in chain")
        tool = torch.eye(4, dtype=torch.float64)
        tool[:3, 3] = torch.tensor(tool_offset, dtype=torch.float64)
        self.device = torch.device(device)
        self.joint_names, self.num_joints = names, len(names)
        self._origins = torch.stack(origins).float().to(self.device)
        self._axes = torch.stack(axes).float().to(self.device)
        self._tip = (pending @ tool).float().to(self.device)

    def fk(self, q):
        """q (B, n) -> tip transform (B, 4, 4), joint origins (B, n, 3) and joint axes (B, n, 3) in the base frame."""
        t = torch.eye(4, device=q.device).expand(q.shape[0], 4, 4)
        jp, ja = [], []
        for i in range(self.num_joints):
            t = t @ self._origins[i]
            jp.append(t[:, :3, 3])
            ja.append(t[:, :3, :3] @ self._axes[i])
            rot = torch.eye(4, device=q.device).repeat(q.shape[0], 1, 1)
            rot[:, :3, :3] = _axis_angle_matrix(self._axes[i], q[:, i])
            t = t @ rot
        return t @ self._tip, torch.stack(jp, 1), torch.stack(ja, 1)

    def ik(self, q0, target_pos, target_rot, q_lo, q_hi, iters=80, rot_weight=1.0, damping=0.05, max_step=0.25):
        """DLS IK in the base frame. Returns (q, position error [m], rotation error [rad])."""
        q = q0.clone()
        use_rot = target_rot is not None and rot_weight > 0
        rows = 6 if use_rot else 3
        eye = torch.eye(rows, device=q.device) * damping**2
        for _ in range(iters):
            tip, jp, ja = self.fk(q)
            err = target_pos - tip[:, :3, 3]
            jac = torch.cross(ja, tip[:, None, :3, 3] - jp, dim=-1)
            if use_rot:
                rot_err = rotvec_from_matrix(target_rot @ tip[:, :3, :3].transpose(1, 2))
                err = torch.cat((err, rot_weight * rot_err), -1)
                jac = torch.cat((jac, rot_weight * ja), -1)
            jac = jac.transpose(1, 2)
            dq = (jac.transpose(1, 2) @ torch.linalg.solve(jac @ jac.transpose(1, 2) + eye, err[..., None]))[..., 0]
            scale = (max_step / dq.abs().amax(-1, keepdim=True).clamp(min=1e-9)).clamp(max=1.0)
            q = torch.max(torch.min(q + dq * scale, q_hi), q_lo)
        tip, _, _ = self.fk(q)
        pos_err = (target_pos - tip[:, :3, 3]).norm(dim=-1)
        rot_err = torch.zeros_like(pos_err) if target_rot is None else rotvec_from_matrix(target_rot @ tip[:, :3, :3].transpose(1, 2)).norm(dim=-1)
        return q, pos_err, rot_err


# ------------------------------------------------------------------ hand frames (columns: approach = link6 x, closing axis = link6 y, link6 z)


def hand_rot(ang, tilt=0.0):
    """Hand straight down, closing axis at heading `ang` in the table plane; `tilt` leans the approach about the closing axis."""
    u = np.array([math.cos(ang), math.sin(ang), 0.0])
    w = np.array([-math.sin(ang), math.cos(ang), 0.0])
    a = np.array([0.0, 0.0, -1.0]) * math.cos(tilt) + w * math.sin(tilt)
    return torch.tensor(np.stack((a, u, np.cross(a, u)), 1), dtype=torch.float32)


def side_rot(ang, pitch=0.0, flip=False):
    """Hand level (pitch 0) or pointing down by `pitch`: approach at heading ang, closing axis horizontal across it."""
    a = np.array([math.cos(ang) * math.cos(pitch), math.sin(ang) * math.cos(pitch), -math.sin(pitch)])
    u = np.array([-math.sin(ang), math.cos(ang), 0.0]) * (-1.0 if flip else 1.0)
    return torch.tensor(np.stack((a, u, np.cross(a, u)), 1), dtype=torch.float32)


def frame_from_axes(approach, closing):
    """Rotation whose columns are the (unit) approach, the closing axis made orthogonal to it, and their cross product."""
    a = np.asarray(approach, dtype=np.float64)
    a = a / np.linalg.norm(a)
    u = np.asarray(closing, dtype=np.float64)
    u = u - a * (u @ a)
    u = u / np.linalg.norm(u)
    return torch.tensor(np.stack((a, u, np.cross(a, u)), 1), dtype=torch.float32)


def _gen(t):
    """A random generator seeded by the targets: the same request gives the same IK starts (plans are repeatable, also across threads)."""
    g = torch.Generator()
    g.manual_seed(int(abs(float(t.sum())) * 1e6) % (2 ** 31 - 1))
    return g


class Arms:
    """Both arms. Positions are in the env frame; q is (6,) per arm, torch float32."""

    def __init__(self, device="cpu"):
        self.device = device
        self.kin = ArmKinematics(calib.X5_URDF, tip_link=calib.EE_LINK, tool_offset=holding.tcp_offset(calib.TCP_OFFSET), device=device)  # the calibrated offset unless RDSK_HOLD has `lead`
        self.base = torch.tensor(calib.ARM_BASE_POS, dtype=torch.float32, device=device)
        self.BR = quat_to_matrix(calib.ARM_BASE_QUAT).to(device)
        self.q_lo = torch.tensor(calib.Q_LO, dtype=torch.float32, device=device)
        self.q_hi = torch.tensor(calib.Q_HI, dtype=torch.float32, device=device)
        self.q_home = torch.tensor(calib.Q_HOME, dtype=torch.float32, device=device)
        self.q_clear = torch.tensor(calib.Q_CLEAR, dtype=torch.float32, device=device)
        # wrist camera in the TCP frame (hand-eye), and sample points of the hand in the TCP frame for clearance checks:
        # (x = approach, y = closing axis, z = link6 z): fingertips (open), finger roots / cross beam ends, palm, camera body
        self.cam_in_tcp = [np.linalg.inv(self.fk_T(a, torch.zeros(6))) @ calib.E_HOME[a] for a in (0, 1)]
        c = self.cam_in_tcp[0][:3, 3]
        g, fl, bu, bv = 0.5 * calib.OPEN_GAP, calib.FINGER_LEN, calib.BEAM_HALF[0], calib.BEAM_HALF[1]
        pts = [(calib.TIP, g, 0), (calib.TIP, -g, 0), (calib.TIP - 0.5 * fl, g, 0), (calib.TIP - 0.5 * fl, -g, 0),
               (calib.TIP - fl, bu, bv), (calib.TIP - fl, -bu, bv), (calib.TIP - fl, bu, -bv), (calib.TIP - fl, -bu, -bv), (calib.TIP - fl, 0, 0),
               (-calib.TCP_OFFSET[0], 0, 0), (c[0], c[1], c[2]), (c[0], c[1] + 0.03, c[2]), (c[0], c[1] - 0.03, c[2]), (c[0] - 0.03, c[1], c[2] + 0.02)]
        self.hand_pts = torch.tensor(pts, dtype=torch.float32, device=device)
        self.static = torch.tensor(calib.static_obstacles(), dtype=torch.float32, device=device)  # the rig's own structure
        self.hand_rad = torch.tensor([0.008, 0.008, 0.012, 0.012, 0.012, 0.012, 0.012, 0.012, 0.02, 0.035, 0.02, 0.02, 0.02, 0.02], dtype=torch.float32, device=device)

    def rot_down(self, a):
        """Hand straight down, closing axis at heading a (link6 x down, y along the closing axis)."""
        return hand_rot(a, 0.0).to(self.device)

    def fk(self, arm, q):
        """q (6,) -> TCP position (3,), rotation (3, 3) in the env frame."""
        tip, _, _ = self.kin.fk(torch.as_tensor(q, dtype=torch.float32, device=self.device)[None])
        return self.base[arm] + self.BR @ tip[0, :3, 3], self.BR @ tip[0, :3, :3]

    def fk_T(self, arm, q):
        p, r = self.fk(arm, q)
        t = np.eye(4)
        t[:3, :3], t[:3, 3] = r.cpu().numpy(), p.cpu().numpy()
        return t

    def fk_batch(self, arm, Q):
        """Q (B, 6) -> positions (B, 3), rotations (B, 3, 3), joint origins (B, n, 3) in the env frame."""
        tip, jp, _ = self.kin.fk(torch.as_tensor(Q, dtype=torch.float32, device=self.device))
        return self.base[arm] + tip[:, :3, 3] @ self.BR.T, self.BR @ tip[:, :3, :3], self.base[arm] + jp @ self.BR.T

    def joint_points(self, arm, q):
        """Joint origins and the TCP (n + 1, 3) in the env frame: a coarse skeleton for clearance checks."""
        p, _, jp = self.fk_batch(arm, torch.as_tensor(q, dtype=torch.float32)[None])
        return torch.cat((jp[0], p), 0)

    def body(self, arm, Q, half=None):
        """Q (B, 6) -> sample points of the arm's body (B, K, 3) in the env frame and their radii (K,): the hand (fingers, cross beam, palm,
        wrist camera) and the links from the elbow on (joint origins and midpoints). A coarse model for clearance checks.
        half: the fingers' actual half opening (m); default: fully open (the widest the hand can be)."""
        Q = torch.as_tensor(Q, dtype=torch.float32, device=self.device)
        if Q.dim() == 1:
            Q = Q[None]
        p, R, jp = self.fk_batch(arm, Q)
        hp = self.hand_pts
        if half is not None:  # the four finger points (tips and mid-fingers) at the given opening
            hp = hp.clone()
            hp[:4, 1] = torch.sign(hp[:4, 1]) * (float(half) + 0.5 * calib.FINGER_THICK)
        hand = p[:, None, :] + hp @ R.transpose(1, 2)
        j = jp[:, 2:, :]  # joints 3..6 (the upper arm stays above the base)
        mid = 0.5 * (j[:, :-1] + j[:, 1:])
        link6 = hand[:, 9:10]
        mid2 = 0.5 * (j[:, -1:] + link6)
        links = torch.cat((j, mid, mid2), 1)
        rad = torch.cat((self.hand_rad, torch.full((links.shape[1],), 0.04, device=self.device)))
        return torch.cat((hand, links), 1), rad

    def clear(self, arm, Q, table_margin=0.01, obstacles=None, obstacle_margin=0.02, static=True, half=None):
        """(B,) bool: the body is above the table (each point by its radius + margin), away from the rig's fixed structure (the head
        camera's stand) and away from obstacle points (N, 3). half: the fingers' actual half opening (default: fully open)."""
        P, rad = self.body(arm, Q, half)
        ok = (P[..., 2] - rad > calib.TABLE_Z + table_margin).all(-1)
        obs = []
        if static:
            obs.append(self.static)
        if obstacles is not None and len(obstacles):
            obs.append(torch.as_tensor(np.asarray(obstacles), dtype=torch.float32, device=self.device))
        if obs:
            O = torch.cat(obs)
            for k in range(0, P.shape[0], 256):  # chunks: (B, K, N) distances
                d = torch.cdist(P[k : k + 256], O[None].expand(min(256, P.shape[0] - k), -1, -1))
                ok[k : k + 256] &= ((d - rad[None, :, None]) > obstacle_margin).all(-1).all(-1)
        return ok

    def gap(self, q_left, q_right, half=(None, None)):
        """Smallest distance (m) between the two arms' body models (hands, wrist cameras, links from the elbow on; radii subtracted) at
        joints q_left (6,) and q_right (6,) or batches (B, 6) of both -> float or (B,). motion.hands_apart only compares the TCPs."""
        Pl, rl = self.body(0, q_left, half[0])
        Pr, rr = self.body(1, q_right, half[1])
        d = torch.cdist(Pl, Pr) - rl[None, :, None] - rr[None, None, :]
        g = d.flatten(1).min(-1).values
        single = torch.as_tensor(q_left).dim() == 1
        return float(g[0]) if single else g

    def path_clear(self, arm, q0, q1, n=8, **kw):
        """Whether the straight joint-space move q0 -> q1 stays clear (n samples)."""
        q0, q1 = torch.as_tensor(q0, dtype=torch.float32), torch.as_tensor(q1, dtype=torch.float32)
        f = torch.linspace(0.0, 1.0, n + 1)[1:, None]
        return bool(self.clear(arm, q0 + (q1 - q0) * f, **kw).all())

    def _targets(self, arm, pos, rot):
        return self.BR.T @ (torch.as_tensor(pos, dtype=torch.float32, device=self.device) - self.base[arm]), self.BR.T @ torch.as_tensor(rot, dtype=torch.float32, device=self.device)

    def solve(self, arm, pos, rot, q_near, seeds=24, iters=40, pos_tol=0.004, rot_tol=0.04):
        """The solution nearest q_near over random starts, or (q, False). Keeps every joint above the table."""
        pb, rb = self._targets(arm, pos, rot)
        q0 = self.q_lo + (self.q_hi - self.q_lo) * torch.rand(seeds, 6, generator=_gen(pb), device=self.device)
        q0[0] = torch.as_tensor(q_near, dtype=torch.float32, device=self.device)
        q0[1] = 0.5 * (self.q_lo + self.q_hi)
        q, pe, re = self.kin.ik(q0, pb.expand(seeds, 3), rb.expand(seeds, 3, 3), self.q_lo, self.q_hi, iters=iters)
        _, jp, _ = self.kin.fk(q)
        high = (jp[:, 1:, 2] + self.base[arm][2] > calib.TABLE_Z + 0.01).all(-1)
        ok = (pe < pos_tol) & (re < rot_tol) & high
        move = (q - q0[0]).abs().amax(-1) + 100.0 * ~ok
        j = int(move.argmin())
        return q[j], bool(ok[j])

    def follow(self, arm, pos, rot, q0, iters=25, pos_tol=0.003, rot_tol=0.03):
        """From a nearby solution, staying on its branch."""
        pb, rb = self._targets(arm, pos, rot)
        q, pe, re = self.kin.ik(q0[None], pb[None], rb[None], self.q_lo, self.q_hi, iters=iters)
        return q[0], bool(pe[0] < pos_tol and re[0] < rot_tol)

    def solve_many(self, arm, poses, q_near, seeds=12, iters=45, pos_tol=0.004, rot_tol=0.04, accept=None):
        """Batched solve: poses [(pos, R)] -> [(q, ok)], each the feasible start nearest q_near.
        accept(Q (B, 6)) -> (B,) bool rejects solutions (e.g. Arms.clear with obstacles)."""
        M = len(poses)
        if M == 0:
            return []
        pb = torch.stack([self.BR.T @ (torch.as_tensor(p, dtype=torch.float32) - self.base[arm]) for p, _ in poses])
        rb = torch.stack([self.BR.T @ torch.as_tensor(R, dtype=torch.float32) for _, R in poses])
        q0 = self.q_lo + (self.q_hi - self.q_lo) * torch.rand(M, seeds, 6, generator=_gen(pb))
        q0[:, 0] = torch.as_tensor(q_near, dtype=torch.float32)
        q0[:, 1] = 0.5 * (self.q_lo + self.q_hi)
        q, pe, re = self.kin.ik(q0.view(-1, 6), pb[:, None].expand(M, seeds, 3).reshape(-1, 3), rb[:, None].expand(M, seeds, 3, 3).reshape(-1, 3, 3),
                                self.q_lo, self.q_hi, iters=iters)
        _, jp, _ = self.kin.fk(q)
        high = (jp[:, 1:, 2] + self.base[arm][2] > calib.TABLE_Z + 0.01).all(-1)
        ok = (pe < pos_tol) & (re < rot_tol) & high
        if accept is not None:
            ok &= accept(q)
        ok = ok.view(M, seeds)
        q = q.view(M, seeds, 6)
        move = (q - torch.as_tensor(q_near, dtype=torch.float32)).abs().amax(-1) + 100.0 * ~ok
        j = move.argmin(-1)
        return [(q[m, j[m]], bool(ok[m, j[m]])) for m in range(M)]

    def follow_path(self, arm, Ps, Rs, q0, max_jump=0.12, iters=30):
        """IK along a list of poses from q0, each from the previous solution. -> (traj [q], ok)."""
        q, traj, ok = torch.as_tensor(q0, dtype=torch.float32), [], True
        for p, R in zip(Ps, Rs):
            qn, good = self.follow(arm, p, R, q, iters=iters)
            if not good or float((qn - q).abs().max()) > max_jump:
                ok = False
            traj.append(qn)
            q = qn
        return traj, ok


def pack_q(state14):
    """RoboDojo joint state (14,) [left 6, left grip, right 6, right grip] -> q (2, 6), grip (2,)."""
    s = torch.as_tensor(np.asarray(state14, dtype=np.float32))
    return torch.stack((s[:6], s[7:13])), torch.stack((s[6], s[13]))
