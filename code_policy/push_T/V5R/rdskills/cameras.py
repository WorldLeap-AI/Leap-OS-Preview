"""Camera models and the multi-camera rig: the fixed head camera, the two wrist cameras from forward kinematics x hand-eye calibration,
ray-plane intersection, projection, metric top views, triangulation, and look-pose planning (where to put a wrist camera to see something).

Harvested from ablation/meshfree/mfskills (cameras.py, topview.py) and extended. No depth sensor, no meshes.
"""

from __future__ import annotations

import math

import cv2
import numpy as np
import torch

from . import calib
from .calib import E_HOME, HEAD_E, HEAD_K, IMAGE_SHAPE, TABLE_Z, WRIST_K


class Cam:
    """Pinhole camera, K = (fx, fy, cx, cy), E = camera-to-env 4x4 (OpenGL axes: looks down -z, image up = +y)."""

    def __init__(self, K, E, shape=IMAGE_SHAPE, name=""):
        self.K = tuple(float(v) for v in K)
        self.E = np.asarray(E, dtype=np.float64)
        self.Ei = np.linalg.inv(self.E)
        self.H, self.W = shape
        self.name = name

    @property
    def pos(self):
        return self.E[:3, 3]

    @property
    def view_dir(self):
        """Unit vector the camera looks along (env frame)."""
        return -self.E[:3, 2]

    def project(self, P):
        """P (..., 3) env -> u, v, depth (depth > 0 in front of the camera; pixel centres at integer + 0.5)."""
        P = np.asarray(P, dtype=np.float64)
        c = P @ self.Ei[:3, :3].T + self.Ei[:3, 3]
        d = -c[..., 2]
        dd = np.where(d > 1e-6, d, 1e-6)
        fx, fy, cx, cy = self.K
        return cx + fx * c[..., 0] / dd, cy - fy * c[..., 1] / dd, d

    def project_t(self, P):
        Ei = torch.as_tensor(self.Ei, dtype=P.dtype, device=P.device)
        c = P @ Ei[:3, :3].T + Ei[:3, 3]
        d = -c[..., 2]
        dd = d.clamp(min=1e-6)
        fx, fy, cx, cy = self.K
        return cx + fx * c[..., 0] / dd, cy - fy * c[..., 1] / dd, d

    def rays(self, u, v):
        """Pixel coordinates (u, v arrays, pixel centres at integer + 0.5) -> unit directions (..., 3) in env."""
        fx, fy, cx, cy = self.K
        u, v = np.asarray(u, dtype=np.float64), np.asarray(v, dtype=np.float64)
        d = np.stack(((u - cx) / fx, -(v - cy) / fy, -np.ones_like(u)), -1) @ self.E[:3, :3].T
        return d / np.linalg.norm(d, axis=-1, keepdims=True)

    def to_plane(self, u, v, z):
        """Pixels -> their points on the horizontal plane z (..., 3); NaN where the ray does not reach it."""
        d = self.rays(u, v)
        z = np.broadcast_to(np.asarray(z, dtype=np.float64), d.shape[:-1])
        t = (z - self.pos[2]) / np.where(np.abs(d[..., 2]) > 1e-9, d[..., 2], np.nan)
        P = self.pos + d * t[..., None]
        P[t <= 0] = np.nan
        return P

    def backproject(self, depth, u=None, v=None):
        """Metric depth (distance to the image plane) -> env points. depth (H, W) with u, v None: all pixels (H, W, 3)."""
        if u is None:
            vs, us = np.mgrid[0 : depth.shape[0], 0 : depth.shape[1]]
            u, v = us + 0.5, vs + 0.5
        fx, fy, cx, cy = self.K
        d = np.asarray(depth, dtype=np.float64)
        c = np.stack(((u - cx) / fx * d, -(v - cy) / fy * d, -d), -1)
        return c @ self.E[:3, :3].T + self.E[:3, 3]

    def mask_points_on_plane(self, mask, z):
        vs, us = np.nonzero(mask)
        return self.to_plane(us + 0.5, vs + 0.5, z)

    def silhouette(self, P, dilate=0):
        """Points (N, 3) -> their pixel footprint (H, W) bool."""
        u, v, d = self.project(P)
        m = np.zeros((self.H, self.W), bool)
        ok = (d > 0.01) & (u >= 0) & (u < self.W) & (v >= 0) & (v < self.H)
        m[v[ok].astype(int), u[ok].astype(int)] = True
        if dilate:
            m = cv2.dilate(m.astype(np.uint8), np.ones((2 * dilate + 1, 2 * dilate + 1), np.uint8)).astype(bool)
        return m

    def pixel_size_at(self, dist):
        """Metres per pixel at distance `dist`."""
        return dist / self.K[0]


def head_cam():
    return Cam(HEAD_K, HEAD_E, name="cam_head")


def look_rotation(cam_pos, target, roll=0.0, up=(0.0, 0.0, 1.0)):
    """Camera-to-env rotation (OpenGL) looking from cam_pos at target, image up ~ `up`, then rolled about the view axis."""
    d = np.asarray(target, dtype=np.float64) - np.asarray(cam_pos, dtype=np.float64)
    d /= np.linalg.norm(d)
    x = np.cross(d, np.asarray(up, dtype=np.float64))
    if np.linalg.norm(x) < 1e-6:
        x = np.array([1.0, 0.0, 0.0])
    x /= np.linalg.norm(x)
    y = np.cross(-d, x)
    R = np.stack((x, y, -d), 1)
    if roll:
        c, s = math.cos(roll), math.sin(roll)
        R = R @ np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    return R


def topview(rgb, cam: Cam, centre, yaw, z, span, res=0.0003):
    """Warp the image onto the horizontal plane z around centre (x, y), axes turned by yaw: rows = local y increasing, cols = local x.
    span = (sx, sy) metres. -> (image, valid mask)."""
    sx, sy = span
    w, h = int(round(sx / res)), int(round(sy / res))
    us, vs = np.meshgrid(np.arange(w), np.arange(h))
    lx = (us + 0.5) * res - w * res / 2
    ly = (vs + 0.5) * res - h * res / 2
    c, s = math.cos(yaw), math.sin(yaw)
    X = centre[0] + c * lx - s * ly
    Y = centre[1] + s * lx + c * ly
    P = np.stack((X, Y, np.full_like(X, z)), -1).reshape(-1, 3)
    u, v, d = cam.project(P)
    mapx = u.reshape(h, w).astype(np.float32) - 0.5
    mapy = v.reshape(h, w).astype(np.float32) - 0.5
    img = cv2.remap(rgb, mapx, mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    valid = (d.reshape(h, w) > 0) & (mapx >= 0) & (mapx < rgb.shape[1] - 1) & (mapy >= 0) & (mapy < rgb.shape[0] - 1)
    return img, valid


def triangulate(cams, pixels):
    """Least-squares point nearest the rays of several cameras through the given pixels [(u, v)]. -> (point, rms distance to the rays)."""
    A = np.zeros((3, 3))
    b = np.zeros(3)
    rays = []
    for cam, (u, v) in zip(cams, pixels):
        d = cam.rays(u, v)
        M = np.eye(3) - np.outer(d, d)
        A += M
        b += M @ cam.pos
        rays.append((cam.pos, d))
    P = np.linalg.solve(A, b)
    res = [np.linalg.norm((P - o) - d * ((P - o) @ d)) for o, d in rays]
    return P, float(np.sqrt(np.mean(np.square(res))))


class WristRig:
    """Wrist cameras from the joints (FK x hand-eye), and joints that put a wrist camera at a chosen viewpoint (the 'wrist look' skill)."""

    def __init__(self, arms):
        self.arms = arms
        self.T_tcp_cam = {a: np.linalg.inv(arms.fk_T(a, torch.zeros(6))) @ E_HOME[a] for a in (0, 1)}

        self.clear_pitch = {}
        for arm in self.T_tcp_cam:
            q = torch.zeros(6)
            cam = self.cam(arm, q)
            blocked = finger_free_region(cam, arm, self, q, 0.0)
            cx, cy = WRIST_K[2:]
            rows = np.flatnonzero(blocked[:, int(cx)])
            # [src:model] Put the measured outline midway between the image top and the projected fingertips.
            v = min(cy, rows[0] / 2) if len(rows) else cy
            pitch = -math.atan2(cy - v, WRIST_K[1])
            cs, sn = math.cos(pitch), math.sin(pitch)
            self.clear_pitch[arm] = np.array([[1, 0, 0], [0, cs, -sn], [0, sn, cs]])

    def E(self, arm, q):
        return self.arms.fk_T(arm, q) @ self.T_tcp_cam[arm]

    def cam(self, arm, q):
        return Cam(WRIST_K, self.E(arm, q), name=calib.WRIST_NAMES[arm])

    def cams(self, q):
        """q (2, 6) -> {camera name: Cam} for the head and both wrists."""
        out = {"cam_head": head_cam()}
        for a in (0, 1):
            out[calib.WRIST_NAMES[a]] = self.cam(a, q[a])
        return out

    def tcp_for_camera(self, arm, E):
        """TCP pose (4x4) that puts the wrist camera at E."""
        return E @ np.linalg.inv(self.T_tcp_cam[arm])

    def solve_view(self, arm, cam_pos, target, q_near, rolls=(0.0, 0.5, -0.5, 1.0, -1.0, 1.57, -1.57, 2.3, -2.3, 3.14), seeds=24, iters=60,
                   obstacles=None, table_margin=0.012, obstacle_margin=0.025):
        """Joints that put `arm`'s wrist camera at cam_pos looking at target, with any roll about the view axis from the list: the
        solution nearest q_near whose body clears the table and the obstacle points (N, 3). -> (q, E) or None."""
        Es, poses = [], []
        for roll in rolls:
            E = np.eye(4)
            E[:3, :3] = look_rotation(cam_pos, target, roll) @ self.clear_pitch[arm]
            E[:3, 3] = cam_pos
            T = self.tcp_for_camera(arm, E)
            Es.append(E)
            poses.append((torch.tensor(T[:3, 3], dtype=torch.float32), torch.tensor(T[:3, :3], dtype=torch.float32)))
        accept = lambda Q: self.arms.clear(arm, Q, table_margin=table_margin, obstacles=obstacles, obstacle_margin=obstacle_margin)  # noqa: E731
        sol = self.arms.solve_many(arm, poses, q_near, seeds=seeds, iters=iters, accept=accept)
        qn = torch.as_tensor(q_near, dtype=torch.float32)
        best = None
        for (q, ok), E in zip(sol, Es):
            if not ok:
                continue
            move = float((q - qn).abs().max())
            if best is None or move < best[0]:
                best = (move, q, E)
        return None if best is None else (best[1], best[2])

    def solve_views(self, arm, specs, q_near, **kw):
        """Several (cam_pos, target) specs -> list of (q, E) or None, each solved from the previous success."""
        out, q = [], q_near
        for pos, target in specs:
            got = self.solve_view(arm, pos, target, q, **kw)
            out.append(got)
            if got is not None:
                q = got[0]
        return out

    def plan_look(self, arm, target, q_near, dists=(0.26, 0.22, 0.32), elevs_deg=(30.0, 40.0, 22.0, 50.0), azims_deg=None, min_z=TABLE_Z + 0.08,
                  obstacles=None):
        """A low oblique viewpoint on `target` (env point) for `arm`: camera at distance d, elevation e above the horizontal, coming from
        azimuth a (deg, 0 = from the robot's side, i.e. camera at -y; positive = from the arm's own outer side). Low views see an
        object's top edge against what is behind it, which the head camera (60 deg down) cannot. `obstacles` (N, 3): points the arm must
        keep clear of (other objects' coarse shapes). -> dict(q, E, dist, elev, azim) or None."""
        side = -1.0 if arm == 0 else 1.0
        azims = azims_deg if azims_deg is not None else (0.0, 30.0, 60.0, -30.0, 90.0)
        target = np.asarray(target, dtype=np.float64)
        for e in elevs_deg:
            for a in azims:
                for d in dists:
                    ar = math.radians(a) * side
                    horiz = np.array([math.sin(ar), -math.cos(ar), 0.0])  # from target towards the camera
                    pos = target + d * (math.cos(math.radians(e)) * horiz + np.array([0.0, 0.0, math.sin(math.radians(e))]))
                    if pos[2] < min_z:
                        continue
                    got = self.solve_view(arm, pos, target, q_near, obstacles=obstacles)
                    if got is not None:
                        return {"q": got[0], "E": got[1], "dist": d, "elev": e, "azim": a, "arm": arm}
        return None

    def plan_top_look(self, arm, target, q_near, heights=(0.16, 0.2, 0.24, 0.13), offsets=((0.0, 0.0), (0.03, -0.03), (-0.03, -0.03), (0.0, -0.05)),
                      obstacles=None):
        """A near top-down viewpoint on `target` for `arm` (camera above it looking down): for metric top views of flat faces, holes, slots.
        heights are above the target point."""
        target = np.asarray(target, dtype=np.float64)
        for h in heights:
            for dx, dy in offsets:
                pos = target + np.array([dx, dy, h])
                got = self.solve_view(arm, pos, target + np.array([0.0, 1e-4, 0.0]), q_near, rolls=(0.0, 0.8, -0.8, 1.57, -1.57, 2.4, -2.4, 3.14),
                                      obstacles=obstacles)
                if got is not None:
                    return {"q": got[0], "E": got[1], "dist": h, "elev": 90.0, "azim": 0.0, "arm": arm}
        return None


def robot_mask(cam: Cam, arms, q, grow=1.5, shape=IMAGE_SHAPE):
    """Pixels of `cam`'s image that the robot's own arms cover at joints q (2, 6): discs around the body sample points and thick lines
    along the links, from the robot model (a self-mask; a real robot has it from its URDF)."""
    m = np.zeros(shape, np.uint8)
    for lo, hi in calib.STAND_BOXES:  # the rig's own structure (the head camera's stand)
        C = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])], dtype=np.float64)
        u, v, d = cam.project(C)
        if (d > 0.05).all():
            cv2.fillConvexPoly(m, np.round(cv2.convexHull(np.stack((u, v), 1).astype(np.float32))).astype(np.int32), 1)
    for arm in (0, 1):
        P, rad = arms.body(arm, torch.as_tensor(q[arm], dtype=torch.float32))
        P, rad = P[0].cpu().numpy(), rad.cpu().numpy()
        chain = arms.joint_points(arm, q[arm]).cpu().numpy()
        base = np.asarray(calib.ARM_BASE_POS[arm], dtype=np.float64)
        chain = np.concatenate((base[None], chain))
        u, v, d = cam.project(chain)
        for k in range(len(chain) - 1):
            if d[k] > 0.05 and d[k + 1] > 0.05:
                r = 0.045 * cam.K[0] / max(0.5 * (d[k] + d[k + 1]), 0.05) * grow
                cv2.line(m, (int(u[k]), int(v[k])), (int(u[k + 1]), int(v[k + 1])), 1, max(1, int(2 * r)))
        u, v, d = cam.project(P)
        for k in range(len(P)):
            if d[k] > 0.05:
                cv2.circle(m, (int(u[k]), int(v[k])), max(1, int(rad[k] * cam.K[0] / d[k] * grow) + 2), 1, -1)
    return m.astype(bool)


def finger_free_region(cam: Cam, arm, rig: WristRig, q, grip_cmd):
    """Rough mask of the wrist image that the arm's own fingers occupy, for the current gripper opening: each finger as a box from the
    cross beam to the fingertip (the convex hull of its projected corners). Used to ignore the hand in segmentation and carving."""
    T = rig.arms.fk_T(arm, q)
    a, u, z = T[:3, 0], T[:3, 1], T[:3, 2]
    half = 0.0005 + 0.054 * float(grip_cmd) - 0.01 + 0.006  # fingertip half gap for the command (+ half the finger's thickness)
    half = max(half, 0.006)
    m = np.zeros((cam.H, cam.W), np.uint8)
    for s in (-1.0, 1.0):
        pts = []
        for da in (-0.085, 0.013):
            for du in (-0.008, 0.008):
                for dz in (-0.013, 0.013):
                    pts.append(T[:3, 3] + a * da + (s * half + du) * u + dz * z)
        pts = np.asarray(pts)
        _, _, depth = cam.project(pts)
        near = 0.01  # [src:calib] near plane for projecting the finger box into the wrist view
        visible = list(pts[depth >= near])
        # Clip the box edges crossing the near plane; the finger roots can sit behind the optical centre.
        for start in range(len(pts)):
            for bit in (1, 2, 4):
                end = start ^ bit
                if depth[start] < near <= depth[end]:
                    w = (near - depth[start]) / (depth[end] - depth[start])
                    visible.append(pts[start] + w * (pts[end] - pts[start]))
        if len(visible) >= 3:
            uu, vv, _ = cam.project(np.asarray(visible))
            hull = cv2.convexHull(np.stack((uu, vv), 1).astype(np.float32))
            cv2.fillConvexPoly(m, np.round(hull).astype(np.int32), 1)
    return cv2.dilate(m, np.ones((7, 7), np.uint8)).astype(bool)
