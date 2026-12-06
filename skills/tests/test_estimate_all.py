"""GPU check of skills._estimate_all_job on collected views (the 'wide' view: arms at the observation pose): every true object's
centre / height error from the three images at hand, no extra looks.
  bash tools/run_gpu.sh <gpu> tests/test_estimate_all.py outputs/views/general_pickup [n_files]"""
import glob
import json
import os
import sys

import numpy as np

SK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, SK)
from rdskills import calib, depth as D, seg as S, skills as SKL  # noqa: E402
from rdskills.cameras import Cam, head_cam  # noqa: E402
from rdskills.dev import truth as T  # noqa: E402

files = sorted(glob.glob(os.path.join(sys.argv[1], "*.npz")))[: int(sys.argv[2]) if len(sys.argv) > 2 else 6]
head, seg = head_cam(), S.segmenter()
selfm = np.load(os.path.join(SK, "rdskills", "data", "wrist_self_open.npz"))
rows = []
for f in files:
    z = np.load(f, allow_pickle=True)
    meta = json.loads(str(z["meta"]))
    rgb = z["wide/rgb/cam_head"]
    cands = S.candidates(seg, head, rgb, ["object"], threshold=0.15, max_area=90000)
    raw = D.mono("da2").raw(rgb, head)
    a, b, _ = D.table_fit(raw, head, D.bare_table_mask(head, [c[1] for c in cands]))
    wrists = [(Cam(calib.WRIST_K, z[f"wide/E_fk/{n}"], name=n), z[f"wide/rgb/{n}"], selfm[n].astype(bool), n) for n in calib.WRIST_NAMES]
    ests = SKL._estimate_all_job(head, [(c[1], ["object"]) for c in cands], wrists, a * raw + b, 0.003, 0.05)
    truths = [T.footprint_truth(o) for o in meta["truth"] if o.get("label") != "camera_stand"]
    truths = [t for t in truths if t is not None]
    for e in ests:
        if not e.ok or not truths:
            continue
        t = min(truths, key=lambda t: np.hypot(e.centre[0] - t["cx"], e.centre[1] - t["cy"]))
        d = 1000 * np.hypot(e.centre[0] - t["cx"], e.centre[1] - t["cy"])
        if d < 40:
            rows.append((e.info["n_views"], d, 1000 * (e.height - t["height"])))
    print(os.path.basename(f), len(cands), "masks", flush=True)
rows = np.array(rows)
for nv in sorted(set(rows[:, 0])):
    r = rows[rows[:, 0] == nv]
    print(f"views {int(nv)}: n {len(r)}  centre mm median {np.median(r[:, 1]):.1f} p90 {np.percentile(r[:, 1], 90):.1f}  height mm median abs {np.median(np.abs(r[:, 2])):.1f} mean {r[:, 2].mean():+.1f}")
