"""One line per collected file: views, steps, goal errors, how far objects moved.  python tools/views_summary.py <dir>"""
import glob
import json
import sys

import numpy as np

for f in sorted(glob.glob(sys.argv[1] + "/*.npz")):
    z = np.load(f, allow_pickle=True)
    meta = json.loads(str(z["meta"]))
    out = []
    for v in meta["views"]:
        ge = np.round(z[v + "/goal_err"], 3).tolist() if v + "/goal_err" in z.files else None
        mv = round(float(np.nanmax(np.linalg.norm(z[v + "/truth_pose"][:, :3] - z["home/truth_pose"][:, :3], axis=1))) * 1000, 1) if v + "/truth_pose" in z.files else None
        out.append(f"{v}@{int(z[v + '/step'])} err{ge} mv{mv}")
    print(f[-8:-4], meta.get("obj_look", {}).get("inst"), " | ".join(out))
