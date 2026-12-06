"""Simulator ground truth for labels and held-out evaluation (development only): every object's pose and bounding box in an env."""

from __future__ import annotations

import math

import numpy as np

TYPES = ("Rigid", "Dynamic", "Geometry", "Articulation", "Garment", "Fluid")


def _np(x):
    if x is None:
        return None
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    return np.asarray(x, dtype=float).reshape(-1)


def quat_to_R(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def env_origin(env, i):
    try:
        return _np(env.scene_manager.env_origins[i])[:3]
    except Exception:
        return np.zeros(3)


def objects(env, i):
    """All objects of env i: list of dicts (inst, label, type, category, model_idx, pos (env frame), quat (w, x, y, z), scale,
    aligned_bbox vertices/extents (object frame, before scale), oriented_bbox vertices, mass). Poses from the simulator."""
    lm = env.scene_manager.layout_manager
    out = []
    for t in TYPES:
        rec = lm.object_records_by_type.get(t) if hasattr(lm.object_records_by_type, "get") else None
        if rec is None:
            continue
        try:
            cfgs = rec.layout_records_by_env[i]
        except Exception:
            continue
        for c in cfgs:
            inst = c.get("inst_name")
            if inst is None:
                continue
            d = {"inst": inst, "label": c.get("label"), "type": t, "category": c.get("category"), "model_idx": c.get("category_idx"),
                 "scale": list(c.get("scale", [1.0, 1.0, 1.0])), "default_pos": list(c.get("default_pos", [])), "default_ori": list(c.get("default_ori", []))}
            try:
                pos, rot = lm.get_instance_pose(i, inst_name=inst)
                d["pos"], d["quat"] = _np(pos).tolist(), _np(rot).tolist()
            except Exception as ex:
                d["pose_error"] = repr(ex)
            try:
                md = lm.get_instance_metadata(i, inst_name=inst) or {}
                g = md.get("geometry", {})
                d["aligned_bbox"] = g.get("aligned_bbox")
                d["oriented_bbox"] = g.get("oriented_bbox")
                d["mass"] = (md.get("physics") or {}).get("mass")
                d["model_name"] = md.get("model_name")
            except Exception as ex:
                d["meta_error"] = repr(ex)
            out.append(d)
    return out


def poses(env, i, insts):
    """Current poses of the named instances of env i: (N, 7) [x, y, z, qw, qx, qy, qz] in the env frame (NaN where unavailable)."""
    lm = env.scene_manager.layout_manager
    out = np.full((len(insts), 7), np.nan)
    for k, inst in enumerate(insts):
        try:
            pos, rot = lm.get_instance_pose(i, inst_name=inst)
            out[k, :3], out[k, 3:] = _np(pos)[:3], _np(rot)[:4]
        except Exception:
            pass
    return out


def box_in_env(o):
    """The object's aligned bbox corners in the env frame (8, 3), or None."""
    bb = o.get("aligned_bbox")
    if not bb or "pos" not in o:
        return None
    V = np.asarray(bb["vertices"], dtype=float) * np.asarray(o.get("scale", [1, 1, 1]), dtype=float)
    R = quat_to_R(o["quat"])
    return V @ R.T + np.asarray(o["pos"])


def box_samples(o, step=0.03):
    """Points on the object's box surface in the env frame (K, 3), about `step` apart: obstacle points for dev tools."""
    bb = o.get("aligned_bbox")
    if not bb or "pos" not in o:
        return np.zeros((0, 3))
    V = np.asarray(bb["vertices"], dtype=float) * np.asarray(o.get("scale", [1, 1, 1]), dtype=float)
    lo, hi = V.min(0), V.max(0)
    axes = [np.linspace(lo[k], hi[k], max(2, int(np.ceil((hi[k] - lo[k]) / step)) + 1)) for k in range(3)]
    G = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    on = ((np.abs(G - lo) < 1e-9) | (np.abs(G - hi) < 1e-9)).any(1)
    return G[on] @ quat_to_R(o["quat"]).T + np.asarray(o["pos"])


def footprint_truth(o, table_z=0.765):
    """Truth summary for perception metrics: centre xy of the box, top z, height above the table, footprint rect (long, short, yaw of the
    long side) of the box projected on the table. Yaw is meaningful only when long/short > 1.25."""
    C = box_in_env(o)
    if C is None:
        return None
    import cv2

    xy = C[:, :2].astype(np.float32) * 1000.0
    (cx, cy), (w, h), ang = cv2.minAreaRect(xy)
    a = math.radians(ang)
    if w < h:
        w, h = h, w
        a += math.pi / 2
    a = (a + math.pi / 2) % math.pi - math.pi / 2
    return {"cx": cx / 1000.0, "cy": cy / 1000.0, "top": float(C[:, 2].max()), "bottom": float(C[:, 2].min()), "height": float(C[:, 2].max() - table_z),
            "long": w / 1000.0, "short": h / 1000.0, "yaw": a, "centre_xyz": C.mean(0).tolist()}
