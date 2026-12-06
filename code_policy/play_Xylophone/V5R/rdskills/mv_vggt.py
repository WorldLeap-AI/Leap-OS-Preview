"""OPTIONAL multi-view geometry model: VGGT-1B (facebookresearch/vggt), inference only. The library does not depend on it.

VGGT's code (VGGT License, Meta research materials) and weights (facebook/VGGT-1B, CC-BY-NC-4.0) are not part of this repository and
must never be copied into it. To use it:
  - put a checkout of the official repository on PYTHONPATH or pip-install it (pinned commit: PINNED below);
  - put the model files in <RDSK_WEIGHTS>/vggt_1b, or point RDSK_VGGT_WEIGHTS at their folder.
If either is missing, available() is False, depths() returns None and why() says what is missing. Callers must then fall back to the
calibrated multi-view path (visual hull, plane looks). No script may require this module.

    from rdskills import mv_vggt
    out = mv_vggt.depths([rgb0, rgb1, rgb2, rgb3]) if mv_vggt.available() else None
    if out is not None:
        depth, conf, centres = out     # (S, H, W) along each optical axis, ONE common unknown scale; (S, H, W); (S, 3) in VGGT's frame

The depths of all views share one scale, and the camera centres are in VGGT's own frame (first camera at the origin). Metric alignment
is the caller's job: fit a * d + b on surfaces of known height (the calibrated table plus one measured height fix both numbers), or
align the centres to the known camera positions (FK x hand-eye).

Measured 2026-11-10 by the tool-case port (4 views from above, 518 px wide, against simulator truth in development): height error inside
the case median 8 mm / p90 16 mm after a joint table + rim fit. The structure is right but edges are soft and relief is flattened, so it
is not good enough where 2-3 mm matter. Uses about 5 GB of weights; run it in the GPU worker (the model is loaded once, calls are locked).
"""

from __future__ import annotations

import importlib.util
import os
import threading

import cv2
import numpy as np

from . import depth as _depth

PINNED = "a288dd0f14786c93483e45524328726ab7b1b4ce"  # the commit of facebookresearch/vggt this wrapper was written against
WEIGHTS = os.environ.get("RDSK_VGGT_WEIGHTS", os.path.join(_depth.WEIGHTS, "vggt_1b"))
PATCH = 14
_S = {"lock": threading.Lock(), "why": "", "model": None, "dev": None}


def why():
    """Why available() is False or the last depths() call returned None ('' if nothing went wrong)."""
    return _S["why"]


def available():
    """True if VGGT's code can be imported and its weights are on disk. Loads nothing."""
    try:
        if importlib.util.find_spec("vggt") is None:
            _S["why"] = "VGGT is not installed: make the official facebookresearch/vggt package importable (see the docstring of rdskills/mv_vggt.py)"
            return False
    except (ImportError, ValueError) as e:
        _S["why"] = f"VGGT is not importable: {e}"
        return False
    if not any(os.path.exists(os.path.join(WEIGHTS, n)) for n in ("model.safetensors", "model.pt")):
        _S["why"] = f"VGGT weights not found in {WEIGHTS} (set RDSK_VGGT_WEIGHTS)"
        return False
    return True


def _model():
    if _S["model"] is None:
        import torch
        from vggt.models.vggt import VGGT

        dev = "cuda" if torch.cuda.is_available() else "cpu"
        _S["model"] = VGGT.from_pretrained(WEIGHTS).to(dev).eval()
        _S["dev"] = dev
    return _S["model"], _S["dev"]


def depths(rgbs, size=518, crops=None):
    """VGGT on S images of one scene (HxWx3 uint8, all the same size), in one forward pass.
    Each image is resized to `size` pixels wide (height rounded to the patch size); with crops = [(u0, v0, side), ...] each view is first
    cut to that square and resized to size x size (whole images did better than crops on the tool case).
    -> (depth (S, H, W) float32 at the input image size, NaN outside a crop; confidence (S, H, W) float32; camera centres (S, 3)),
    or None if VGGT is not installed or the call failed (see why())."""
    if not available():
        return None
    try:
        import torch
        from vggt.utils.pose_enc import pose_encoding_to_extri_intri

        H, W = rgbs[0].shape[:2]
        ims = []
        for k, rgb in enumerate(rgbs):
            if crops is not None:
                a, b, sd = crops[k]
                ims.append(cv2.resize(np.ascontiguousarray(rgb[b:b + sd, a:a + sd]), (size, size), interpolation=cv2.INTER_AREA))
            else:
                h = max(PATCH, int(round(H * size / W / PATCH)) * PATCH)
                ims.append(cv2.resize(np.ascontiguousarray(rgb), (size, h), interpolation=cv2.INTER_AREA))
        with _S["lock"], torch.no_grad():
            model, dev = _model()
            x = torch.from_numpy(np.stack(ims)).permute(0, 3, 1, 2).float().div(255.0).to(dev)
            with torch.autocast(device_type="cuda" if dev == "cuda" else "cpu", dtype=torch.bfloat16, enabled=dev == "cuda"):
                out = model(x)
            ext, _ = pose_encoding_to_extri_intri(out["pose_enc"].float(), x.shape[-2:])
            ext = ext[0].float().cpu().numpy()  # (S, 3, 4), world -> camera
            d = out["depth"][0, ..., 0].float().cpu().numpy()
            c = out["depth_conf"][0].float().cpu().numpy()
        centres = np.stack([-e[:, :3].T @ e[:, 3] for e in ext])
        depth = np.full((len(rgbs), H, W), np.nan, np.float32)
        conf = np.zeros((len(rgbs), H, W), np.float32)
        for k in range(len(rgbs)):
            if crops is not None:
                a, b, sd = crops[k]
                depth[k, b:b + sd, a:a + sd] = cv2.resize(d[k], (sd, sd), interpolation=cv2.INTER_LINEAR)
                conf[k, b:b + sd, a:a + sd] = cv2.resize(c[k], (sd, sd), interpolation=cv2.INTER_LINEAR)
            else:
                depth[k] = cv2.resize(d[k], (W, H), interpolation=cv2.INTER_LINEAR)
                conf[k] = cv2.resize(c[k], (W, H), interpolation=cv2.INTER_LINEAR)
        _S["why"] = ""
        return depth, conf, centres
    except Exception as e:  # an optional model must never take the policy down
        _S["why"] = f"VGGT failed: {type(e).__name__}: {e}"
        return None
