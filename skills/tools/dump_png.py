"""Overlay the masks of eval_inproc.py --dump files on their images.  python tools/dump_png.py <out_dir> <dump npz ...>"""
import os
import sys

import cv2
import numpy as np

out = sys.argv[1]
os.makedirs(out, exist_ok=True)
for f in sys.argv[2:]:
    z = np.load(f, allow_pickle=True)
    img = cv2.cvtColor(z["rgb"], cv2.COLOR_RGB2BGR).copy()
    cols = [(0, 255, 0), (0, 200, 255), (255, 0, 255), (255, 255, 0), (0, 0, 255), (255, 128, 0)]
    masks = list(z["masks"]) if "masks" in z.files else ([z["mask"]] if "mask" in z.files else [])
    if "unknown" in z.files and z["unknown"].dtype != object:
        masks.append(z["unknown"])
    for k, m in enumerate(masks):
        cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(img, cs, -1, cols[k % 6], 1)
    cv2.imwrite(os.path.join(out, os.path.basename(f)[:-4] + ".jpg"), img)
