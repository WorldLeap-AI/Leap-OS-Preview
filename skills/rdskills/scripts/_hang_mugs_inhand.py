"""hang_mugs: where the cup's handle is in the hand, from the holding hand's own wrist camera (V3R).

Right after the turn the cup hangs in front of the fingers and fills the wrist camera's view; how far it has swung in the pinch shows
directly in the image (the camera is fixed to the hand). A small CNN (an ensemble of a few) maps the image (120x160) plus our own
measurements (the cup's measured shape, the gripper reading, which arm) to the handle point in the TCP frame. It was trained in
simulation on the simulator's truth (tasks_dev/hang_mugs/rl/train_inhand.py); at run time it sees only the image and the measurements.
The weights are a small .npz in rdskills/data. Pure torch inference (CPU), same layers as the training code (flax): SAME-padded 3x3
convs with GroupNorm(8), spatial-softmax keypoints, two LayerNorm'd dense layers.
"""

from __future__ import annotations

import os

import numpy as np
import torch
import torch.nn.functional as F

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
FILE = os.environ.get("RDSK_HANG_INHAND", "hang_mugs_inhand.npz")  # "none" = no estimate
CAMS = ("cam_left_wrist", "cam_right_wrist")


def _same_pad(x, k, s):
    h, w = x.shape[-2:]
    oh, ow = -(-h // s), -(-w // s)
    ph, pw = max((oh - 1) * s + k - h, 0), max((ow - 1) * s + k - w, 0)
    return F.pad(x, (pw // 2, pw - pw // 2, ph // 2, ph - ph // 2))


class _Member:
    def __init__(self, z, pre):
        g = lambda k: torch.as_tensor(np.asarray(z[f"{pre}/{k}"]), dtype=torch.float32)  # noqa: E731
        self.convs = []
        for i, st in enumerate((2, 2, 2, 1)):
            w = g(f"params/Conv_{i}/kernel").permute(3, 2, 0, 1).contiguous()  # HWIO -> OIHW
            self.convs.append((w, g(f"params/Conv_{i}/bias"), g(f"params/GroupNorm_{i}/scale"), g(f"params/GroupNorm_{i}/bias"), st))
        self.dense = [(g(f"params/Dense_{i}/kernel"), g(f"params/Dense_{i}/bias")) for i in range(3)]
        self.ln = [(g(f"params/LayerNorm_{i}/scale"), g(f"params/LayerNorm_{i}/bias")) for i in range(2)]

    def __call__(self, img, aux):
        x = img.permute(0, 3, 1, 2) / 255.0 - 0.5
        for w, b, gs, gb, st in self.convs:
            x = F.conv2d(_same_pad(x, 3, st), w, b, stride=st)
            x = F.relu(F.group_norm(x, 8, gs, gb, eps=1e-6))
        B, c, h, w_ = x.shape
        sm = torch.softmax(x.permute(0, 2, 3, 1).reshape(B, h * w_, c), dim=1)
        ys, xs = torch.meshgrid(torch.linspace(-1, 1, h), torch.linspace(-1, 1, w_), indexing="ij")
        kx = (sm * xs.reshape(1, -1, 1)).sum(1)
        ky = (sm * ys.reshape(1, -1, 1)).sum(1)
        zz = torch.cat([kx, ky, aux], -1)
        for (W, b), (ls, lb) in zip(self.dense[:2], self.ln):
            zz = F.relu(F.layer_norm(zz @ W + b, (W.shape[1],), ls, lb, eps=1e-6))
        return zz @ self.dense[2][0] + self.dense[2][1]


class InHand:
    def __init__(self, path):
        z = np.load(path)
        self.n = int(z["n_members"])
        self.members = [_Member(z, f"m{k}") for k in range(self.n)]
        self.a_mu, self.a_sd = torch.as_tensor(z["a_mu"]), torch.as_tensor(z["a_sd"])
        self.y_mu, self.y_sd = torch.as_tensor(z["y_mu"]), torch.as_tensor(z["y_sd"])
        self.target = np.asarray(z["target_tip"], dtype=np.float64)  # handle point against the perceived peg tip on hangs that worked (along, up, side; m)
        self.clip = float(z["clip"]) if "clip" in z.files else 0.02
        self.max_spread = float(z["max_spread"]) if "max_spread" in z.files else 0.008
        # act only when needed: the estimated handle point is this far (up and sideways together) from where it is on good hangs
        # (diagnosis on the training layouts: beyond 20 mm 47-89 % of hangs fail, within it 4-15 %); otherwise exactly V2R
        self.gate = float(os.environ.get("RDSK_HANG_GATE_MM", "nan")) / 1000.0 if "RDSK_HANG_GATE_MM" in os.environ else (float(z["gate"]) if "gate" in z.files else 0.0)
        self.name = str(z["name"]) if "name" in z.files else os.path.basename(path)

    @torch.no_grad()
    def __call__(self, rgb, shape, grip, arm):
        """rgb: the holding hand's wrist image (H, W, 3) uint8 -> (handle point in the TCP frame (3,) m, ensemble spread (m))."""
        import cv2

        small = cv2.resize(np.asarray(rgb)[..., :3], (160, 120), interpolation=cv2.INTER_AREA)
        img = torch.as_tensor(small, dtype=torch.float32)[None]
        aux = torch.as_tensor(np.concatenate([10.0 * np.asarray(shape, np.float64), [10.0 * grip], np.eye(2)[arm]]), dtype=torch.float32)[None]
        aux = (aux - self.a_mu) / self.a_sd
        out = torch.stack([m(img, aux)[0, :12] * self.y_sd + self.y_mu for m in self.members])  # (members, 12); any extra outputs were training aids
        hp = out[:, :3].numpy().astype(np.float64) / 100.0
        return hp.mean(0), float(np.linalg.norm(hp.std(0)))


_CACHE = {}


def deployed():
    if FILE.lower() in ("", "none", "0"):
        return None
    if FILE not in _CACHE:
        path = FILE if os.path.isabs(FILE) else os.path.join(DATA, FILE)
        _CACHE[FILE] = InHand(path) if os.path.exists(path) else None
    return _CACHE[FILE]


def shape_vec(cs):
    return [cs.r, (getattr(cs, "r_grip", None) or cs.r), cs.reach, cs.height, cs.h_lo, cs.h_hi, float(getattr(cs, "lean", 0.0) or 0.0)]


def correction(ctx, arm, cs, peg, Fp, ih=None):
    """Right after the turn: the hand's shift (world, m) that puts the estimated handle point where it is on hangs that worked (against
    the perceived peg tip, in the peg frame: up and sideways; along the peg is the slide's job), clipped; zero when the ensemble disagrees.
    -> (shift (3,), info dict) or (zeros, None) without an estimator or an image."""
    ih = ih or deployed()
    if ih is None or ctx.vision is None or CAMS[arm] not in ctx.vision:
        return np.zeros(3), None
    hp_tcp, spread = ih(ctx.rgb(CAMS[arm]), shape_vec(cs), float(ctx.grip[arm]), arm)
    p, R = ctx.arms.fk(arm, ctx.q[arm])
    hp = p.numpy().astype(np.float64) + R.numpy().astype(np.float64) @ hp_tcp
    err = Fp.T @ (hp - np.asarray(peg.tip, dtype=np.float64))  # along, up, side
    dev = (err - ih.target) * np.array([0.0, 1.0, 1.0])
    c = np.clip(-dev, -ih.clip, ih.clip)
    used = spread <= ih.max_spread and float(np.linalg.norm(dev)) > ih.gate
    if not used:
        c = np.zeros(3)
    return Fp @ c, {"err_mm": np.round(1000 * (err - ih.target), 1).tolist(), "shift_mm": np.round(1000 * c, 1).tolist(),
                    "spread_mm": round(1000 * spread, 1), "dev_mm": round(1000 * float(np.linalg.norm(dev)), 1), "used": bool(used), "est": ih.name}
