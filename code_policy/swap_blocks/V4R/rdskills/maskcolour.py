"""Redrawing a segmentation mask from colour. SAM 3 fills the holes of small shapes (the loops of 0 6 8 9, a ring, a handle) and blurs
their edges; anything that reads a shape from its silhouette needs them back.

  refine(rgb, mask, margin=5)   inside `margin` px around the mask, a pixel belongs to the piece when its colour is nearer the piece's own
                                (median of the mask's core) than the surroundings' (median of a ring just outside): CIELAB, lightness at a
                                quarter weight. Falls back to the given mask when the colours do not separate.

The same idea, written by another port and also in the library unchanged: glyphs_flat.colour_refine (it adds a minimum-contrast test).

Merged 2026-11-11 from acct2-solve_equation's `_solve_equation_scene.py` (this one function, unchanged), after its held-out validation
in simulation as the step in front of glyphs.read_digit: the frozen V1R end to end, in-process on new layouts (s102 0-19): 15/20.
"""

from __future__ import annotations

import cv2
import numpy as np


def refine(rgb, m, margin=5):
    """Redraw a mask from colour: inside `margin` px around it, a pixel belongs to the piece when its colour is nearer the piece's own
    (median of the mask's core) than the surroundings' (median of a ring just outside the mask) — CIELAB chroma, lightness at a
    quarter weight (shading changes lightness most). Holes of the piece show the surroundings and come back; dark shading on the piece
    stays piece. Parts of at least a tenth of the biggest are kept (a highlight can split a glossy piece)."""
    m8 = m.astype(np.uint8)
    core = cv2.erode(m8, np.ones((3, 3), np.uint8)).astype(bool)
    if core.sum() < 20:
        core = m
    ring = cv2.dilate(m8, np.ones((2 * margin + 1, 2 * margin + 1), np.uint8)).astype(bool)
    outside = cv2.dilate(m8, np.ones((2 * margin + 7, 2 * margin + 7), np.uint8)).astype(bool) & ~ring
    if outside.sum() < 20:
        return m
    lab = cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2LAB).astype(np.float32)
    w = np.array([0.25, 1.0, 1.0], np.float32)
    ref_p, ref_b = np.median(lab[core], 0), np.median(lab[outside], 0)
    d_p = np.linalg.norm((lab - ref_p) * w, axis=-1)
    d_b = np.linalg.norm((lab - ref_b) * w, axis=-1)
    out = ring & (d_p < d_b)
    out = cv2.morphologyEx(out.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    n, lab_, st, _ = cv2.connectedComponentsWithStats(out, 8)
    if n <= 1:
        return m
    big = st[1:, cv2.CC_STAT_AREA].max()
    out = np.isin(lab_, [k for k in range(1, n) if st[k, cv2.CC_STAT_AREA] >= 0.1 * big])
    if out.sum() < 0.5 * m.sum() or out.sum() > 1.6 * m.sum():
        return m  # the colour split failed (the piece's colour is not apart from its surroundings): keep SAM's mask
    return out
