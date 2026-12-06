"""Monocular metric depth from generic pretrained models (Depth Anything V2 Metric Indoor, Depth Pro), rescaled to the calibrated
table plane: the table is a known surface, so the depth map's scale (and a shift) are fitted on table pixels before use.

Weights: <RDSK_WEIGHTS>/<name> (default: weights/<name>, see README). Models load lazily; depth(rgb, cam) -> metres (H, W).
"""

from __future__ import annotations

import math
import os
import threading

import numpy as np
import torch

from . import calib
from .cameras import Cam

_PKG_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEIGHTS = os.environ.get("RDSK_WEIGHTS", os.path.join(_PKG_ROOT, "weights"))
DEV = "cuda" if torch.cuda.is_available() else "cpu"
MODELS = {
    "da2": ("depth_anything_v2_metric_indoor_large", "Depth Anything V2 Metric (Indoor, Large), depth-anything/Depth-Anything-V2-Metric-Indoor-Large-hf"),
    "depthpro": ("depthpro", "Depth Pro, apple/DepthPro-hf"),
}


class MonoDepth:
    def __init__(self, name="da2", device=DEV):
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        self.name = name
        path = os.path.join(WEIGHTS, MODELS[name][0])
        self.proc = AutoImageProcessor.from_pretrained(path, local_files_only=True)
        self.model = AutoModelForDepthEstimation.from_pretrained(path, local_files_only=True).to(device).eval()
        if device.startswith("cuda"):
            self.model = self.model.half()
        self.dev = device
        self.lock = threading.Lock()

    @torch.no_grad()
    def raw(self, rgb, cam: Cam | None = None):
        """Model depth in metres (H, W), before any table rescale. Depth Pro's output is corrected with the known focal length."""
        H, W = rgb.shape[:2]
        with self.lock:
            inputs = self.proc(images=rgb, return_tensors="pt").to(self.dev)
            if self.dev.startswith("cuda"):
                inputs = {k: (v.half() if torch.is_floating_point(v) else v) for k, v in inputs.items()}
            out = self.model(**inputs)
            if self.name == "depthpro":
                post = self.proc.post_process_depth_estimation(out, target_sizes=[(H, W)])[0]
                d = post["predicted_depth"].float()
                fl = post.get("focal_length")
                if cam is not None and fl is not None:  # metric depth scales with the focal length: use the calibrated one
                    d = d * (cam.K[0] / float(fl))
            else:
                d = out.predicted_depth.float()
                d = torch.nn.functional.interpolate(d[None], size=(H, W), mode="bicubic", align_corners=False)[0, 0]
        return d.cpu().numpy().astype(np.float32)


_MD = {}


def mono(name="da2"):
    if name not in _MD:
        _MD[name] = MonoDepth(name)
    return _MD[name]


def table_fit(depth, cam: Cam, table_mask=None, table_z=calib.TABLE_Z, iters=3):
    """Fit depth' = a * depth + b so that pixels believed to be the table land on z = table_z. table_mask: pixels of bare table
    (default: the lower 70 % of the image minus nothing; outliers are rejected iteratively). -> (a, b, inlier share)."""
    H, W = depth.shape
    if table_mask is None:
        table_mask = np.zeros((H, W), bool)
        table_mask[int(0.25 * H) :, :] = True
    vs, us = np.nonzero(table_mask)
    if len(vs) > 20000:
        sel = np.random.default_rng(0).choice(len(vs), 20000, replace=False)
        vs, us = vs[sel], us[sel]
    rays = cam.rays(us + 0.5, vs + 0.5)  # unit rays; depth along the optical axis = -z_cam component
    axis = cam.view_dir
    cosang = rays @ axis  # depth_along_axis * (1 / cos) = range
    # z of the point = cam_z + range * ray_z = cam_z + (depth / cos) * ray_z; want z = table_z
    k = rays[:, 2] / np.maximum(cosang, 1e-6)  # z per unit of depth
    d = depth[vs, us].astype(np.float64)
    good = np.isfinite(d) & (d > 0.05)
    a, b = 1.0, 0.0
    for _ in range(iters):
        # (a d + b) k + cam_z = table_z  ->  a (d k) + b k = table_z - cam_z
        A = np.stack((d[good] * k[good], k[good]), 1)
        y = np.full(good.sum(), table_z - cam.pos[2])
        sol = np.linalg.lstsq(A, y, rcond=None)[0]
        a, b = float(sol[0]), float(sol[1])
        z = cam.pos[2] + (a * d + b) * k
        r = np.abs(z - table_z)
        thr = max(0.004, float(np.percentile(r[good], 60)))
        good = good & (r < thr)
        if good.sum() < 100:
            break
    return a, b, float(good.mean())


def table_scale_only(depth, cam, table_mask=None, table_z=calib.TABLE_Z):
    """Scale-only variant (b = 0): fewer degrees of freedom, more robust when little table is visible."""
    H, W = depth.shape
    if table_mask is None:
        table_mask = np.zeros((H, W), bool)
        table_mask[int(0.25 * H) :, :] = True
    vs, us = np.nonzero(table_mask)
    if len(vs) > 20000:
        sel = np.random.default_rng(0).choice(len(vs), 20000, replace=False)
        vs, us = vs[sel], us[sel]
    rays = cam.rays(us + 0.5, vs + 0.5)
    k = rays[:, 2] / np.maximum(rays @ cam.view_dir, 1e-6)
    d = depth[vs, us].astype(np.float64)
    good = np.isfinite(d) & (d > 0.05)
    s = np.median((table_z - cam.pos[2]) / (d[good] * k[good]))
    for _ in range(2):
        z = cam.pos[2] + s * d * k
        r = np.abs(z - table_z)
        good = good & (r < max(0.004, float(np.percentile(r[good], 60))))
        s = np.median((table_z - cam.pos[2]) / (d[good] * k[good]))
    return float(s), 0.0, float(good.mean())


def points_of_mask(depth, cam: Cam, mask, max_pts=20000):
    vs, us = np.nonzero(mask)
    if len(vs) > max_pts:
        sel = np.random.default_rng(0).choice(len(vs), max_pts, replace=False)
        vs, us = vs[sel], us[sel]
    return cam.backproject(depth[vs, us], us + 0.5, vs + 0.5)


def bare_table_mask(cam: Cam, object_masks, robot_mask=None, margin_px=12):
    """Pixels that look at the table top (ray hits the table rectangle) and are not on any object/robot mask (dilated)."""
    import cv2

    H, W = cam.H, cam.W
    vs, us = np.mgrid[0:H, 0:W]
    P = cam.to_plane((us + 0.5).reshape(-1), (vs + 0.5).reshape(-1), calib.TABLE_Z).reshape(H, W, 3)
    (x0, x1), (y0, y1) = calib.TABLE_XY
    m = np.isfinite(P[..., 0]) & (P[..., 0] > x0 + 0.05) & (P[..., 0] < x1 - 0.05) & (P[..., 1] > y0 + 0.05) & (P[..., 1] < y1 - 0.05)
    occ = np.zeros((H, W), np.uint8)
    for om in object_masks:
        occ |= om.astype(np.uint8)
    if robot_mask is not None:
        occ |= robot_mask.astype(np.uint8)
    occ = cv2.dilate(occ, np.ones((2 * margin_px + 1, 2 * margin_px + 1), np.uint8)).astype(bool)
    return m & ~occ
