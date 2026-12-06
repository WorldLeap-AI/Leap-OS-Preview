"""Print what a collected multi-view file holds and check the calibration: FK wrist camera poses against the simulator's, and the true
depth of a truth object centre against its projection (development only).  python tools/inspect_views.py <file.npz> [--png out_dir]"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rdskills import calib  # noqa: E402
from rdskills.cameras import Cam, head_cam  # noqa: E402

path = sys.argv[1]
z = np.load(path, allow_pickle=True)
meta = json.loads(str(z["meta"]))
print("task", meta["task"], "seed", meta["seed"], "layout", meta["layout"], "instr", meta["instruction"])
print("views", meta["views"], "origin", meta["env_origin"], "unstable", meta["unstable"])
print("obj_look", json.dumps(meta.get("obj_look"))[:600])
for o in meta["truth"]:
    print("  obj", o["inst"], o.get("label"), o.get("category"), o.get("type"), "pos", np.round(o.get("pos", [np.nan] * 3), 3).tolist(), "scale", o.get("scale"),
          "bbox" if o.get("aligned_bbox") else "nobbox", "mass", o.get("mass"))
keys = sorted(z.files)
print(len(keys), "arrays; first view keys:", [k for k in keys if k.startswith("clear/")])
org = np.array(meta["env_origin"])
for v in meta["views"]:
    line = [v, "step", int(z[f"{v}/step"]) if f"{v}/step" in z.files else None]
    for cam in calib.WRIST_NAMES:
        kt, kf = f"{v}/E_true/{cam}", f"{v}/E_fk/{cam}"
        if kt in z.files:
            Et, Ef = z[kt].copy(), z[kf]
            Et = Et.reshape(4, 4)
            d0 = np.linalg.norm(Et[:3, 3] - Ef[:3, 3])
            d1 = np.linalg.norm(Et[:3, 3] - org - Ef[:3, 3])
            R = Et[:3, :3].T @ Ef[:3, :3]
            ang = np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))
            line += [cam[4:], f"dpos {min(d0, d1) * 1000:.2f}mm rot {ang:.2f}deg"]
    kd = f"{v}/depth/cam_head"
    if kd in z.files:
        d = z[kd]
        line += ["depth", d.shape, f"{np.nanmin(d):.3f}-{np.nanmax(d[np.isfinite(d)]):.3f}"]
    if f"{v}/truth_pose" in z.files:
        tp = z[f"{v}/truth_pose"]
        tp0 = z["home/truth_pose"]
        line += ["moved_mm", np.round(np.nanmax(np.linalg.norm(tp[:, :3] - tp0[:, :3], axis=1)) * 1000, 1)]
    print(" ", *line)
if "clear/E_true/cam_head" in z.files:
    print("head E_true\n", np.round(z["clear/E_true/cam_head"].reshape(4, 4), 4), "\nhead calib\n", np.round(calib.HEAD_E, 4))
# depth check: table depth at the image centre of the head camera
hc = head_cam()
if "clear/depth/cam_head" in z.files:
    d = z["clear/depth/cam_head"].squeeze()
    P = hc.backproject(d)
    zz = P[..., 2]
    print("head true depth -> z: median of lower half", float(np.median(zz[300:])), "table", calib.TABLE_Z)
if len(sys.argv) > 3 and sys.argv[2] == "--png":
    import cv2
    os.makedirs(sys.argv[3], exist_ok=True)
    base = os.path.basename(path)[:-4]
    for v in meta["views"]:
        row = [z[f"{v}/rgb/{c}"] for c in calib.CAM_NAMES if f"{v}/rgb/{c}" in z.files]
        if row:
            cv2.imwrite(os.path.join(sys.argv[3], f"{base}_{v}.jpg"), cv2.cvtColor(np.concatenate(row, 1), cv2.COLOR_RGB2BGR))
    print("pngs in", sys.argv[3])
