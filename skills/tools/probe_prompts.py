"""Try SAM 3 prompts on collected head images and say which true object each mask is (development: choosing wording for instructions'
phrases).  bash tools/run_gpu.sh <gpu> tools/probe_prompts.py --views outputs/views/push_T --prompts "T-shaped block" "gray T-shaped pad" [--limit 6]"""
import argparse
import glob
import json
import os
import sys

import numpy as np

SK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, SK)
from rdskills import calib  # noqa: E402
from rdskills.cameras import head_cam  # noqa: E402
from rdskills.seg import mask_centroid, segmenter  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--views", required=True)
ap.add_argument("--prompts", nargs="+", required=True)
ap.add_argument("--view", default="clear")
ap.add_argument("--limit", type=int, default=6)
a = ap.parse_args()
seg, cam = segmenter(), head_cam()
for f in sorted(glob.glob(os.path.join(a.views, "*.npz")))[: a.limit]:
    z = np.load(f, allow_pickle=True)
    meta = json.loads(str(z["meta"]))
    rgb = z[f"{a.view}/rgb/cam_head"]
    objs = [(o["inst"], o.get("label"), np.array(o["pos"][:2])) for o in meta["truth"] if "pos" in o and o.get("label") != "camera_stand"]
    print(os.path.basename(f), meta["instruction"])
    res = seg.many(rgb, a.prompts, 0.05, 30)
    for p in a.prompts:
        sc, ms = res[p]
        out = []
        for s, m in list(zip(sc, ms))[:4]:
            u, v = mask_centroid(m)
            xy = cam.to_plane(np.array([u]), np.array([v]), calib.TABLE_Z + 0.005)[0][:2]
            near = min(objs, key=lambda o: np.linalg.norm(o[2] - xy)) if objs else None
            out.append(f"{s:.2f} a{int(m.sum())} ({xy[0]:+.3f},{xy[1]:+.3f}) -> {near[1] or near[0]} {1000 * np.linalg.norm(near[2] - xy):.0f}mm" if near else f"{s:.2f}")
        print(f"   {p!r}: " + " | ".join(out))
