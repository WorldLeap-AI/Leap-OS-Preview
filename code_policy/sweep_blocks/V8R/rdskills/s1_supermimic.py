"""System 1 "SuperMimic": a shared arm+payload differentiable world model, a short-horizon BPTT trajectory tracker and a residual
contact / payload observer, for both ARX X5 arms. Inputs: joint readings, the joint targets sent, the gripper reading and command,
the URDF (FK). Nothing else (no simulator state, no efforts / currents).

Switch: RDSK_S1=1 turns it on (default 0: the policy sends exactly the script's targets, bit for bit as upstream).
Weights: RDSK_S1_MODEL (default rdskills/data/s1_supermimic.pt), trained once on <= 45 000 task-agnostic calibration steps
(s1_train/), reused unchanged on every task.

Model (per arm; the two arms share weights: same robot, same base orientation, so the same joint-space dynamics):
  history encoder   z_t = E(h_{t-L+1..t}),  h = [sin q, cos q, 10 dq, 5 (u - q), grip reading, grip command]   (L = 8)
                    + an auxiliary head m_load(z) in [0, 1] (holding something: gripper closed on a reading > EMPTY)
  predictor         q_{t+1} = q_t + a * (u_t - q_t) + b * dq_t + c + g(sin q_t, cos q_t, 10 dq_t, 5 (u_t - q_t), z_t)
Tracker (u = what is sent; r_t = the target the script emits at step t, i.e. what q_{t+1} should be):
  u_t = clip(r_t + kp * du(h_t, z_t, r_{t..t+H-1} - q_t), lead clamp),    |du| <= DU_MAX (tanh),
  lead clamp: |u - q| <= max(LEAD_GAIN |r - q|, LEAD_MAX) per joint (S1 never leads the arm more than 1.25 x the script or LEAD_MAX),
  trained by BPTT through the frozen predictor (H = 8): TCP error (FK) + joint error + jerk + |du|.
Modes: 'track' (kp = 1) for free space / approach / transport / handover; 'compliant' (kp = 0: u = r, the upstream target) for
  contact descents (lower_until_contact, slow lines). In any mode, when the observer says the arm is held up (|r_TCP| beyond the
  free-motion band), kp falls to 0 at once and comes back over 5 steps: S1 never pushes into a contact harder than upstream.
Observer: r_TCP,t = FK(q_t) - FK(q_free,t), q_free,t = the 1-step prediction from t-1 with z frozen (begin_guard) or the live z.
"""

from __future__ import annotations

import math
import os

import numpy as np
import torch
from torch import nn

# v5: a frozen copy may turn S1 on by default with rdskills/data/S1_ON (like s1_native's NATIVE_ON); RDSK_S1 still overrides it
ENABLED = os.environ.get("RDSK_S1", "1" if os.path.exists(os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "S1_ON")) else "0") == "1"
L_HIST = 8
H_TRACK = 8
Z_DIM = 8
FEAT = 26  # per-step history features
DU_MAX = 0.10  # [src:hand-set] largest correction the tracker may add to a target (rad)
LEAD_MAX = 0.18  # [src:hand-set] lead over the measured joint S1 may always use (rad) ...
LEAD_GAIN = 1.25  # [src:hand-set] ... or 1.25 x the script's own lead, whichever is larger (anti wind-up: bounded when blocked)
SLOW_LINE = 0.005  # [src:hand-set] lines at or below this speed (m/step) are contact approaches: compliant
_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.environ.get("RDSK_S1_MODEL", os.path.join(_DIR, "data", "s1_supermimic.pt"))


# ------------------------------------------------------------------ differentiable FK (both arms, env frame)
class DiffFK(nn.Module):
    """TCP position (and rotation) in the env frame for q (..., 6) of one arm; pure tensor ops (differentiable), same chain as kin.Arms."""

    def __init__(self, arms=None):
        super().__init__()
        if arms is None:
            from .kin import Arms

            arms = Arms()
        k = arms.kin
        self.register_buffer("origins", k._origins.detach().clone().float())  # (n, 4, 4)
        self.register_buffer("axes", k._axes.detach().clone().float())  # (n, 3)
        self.register_buffer("tip", k._tip.detach().clone().float())  # (4, 4)
        self.register_buffer("base", arms.base.detach().clone().float())  # (2, 3)
        self.register_buffer("BR", arms.BR.detach().clone().float())  # (3, 3)

    @staticmethod
    def _rot(axis, ang):
        """Rodrigues: axis (3,), ang (B,) -> (B, 3, 3)."""
        x, y, z = axis[0], axis[1], axis[2]
        K = torch.stack([torch.stack([0 * x, -z, y]), torch.stack([z, 0 * x, -x]), torch.stack([-y, x, 0 * x])])
        s, c = torch.sin(ang)[:, None, None], torch.cos(ang)[:, None, None]
        eye = torch.eye(3, dtype=ang.dtype, device=ang.device)
        return eye + s * K + (1 - c) * (K @ K)

    def forward(self, q, arm, with_rot=False):
        shp = q.shape[:-1]
        qf = q.reshape(-1, q.shape[-1])
        B = qf.shape[0]
        R = torch.eye(3, dtype=qf.dtype, device=qf.device).expand(B, 3, 3)
        p = torch.zeros(B, 3, dtype=qf.dtype, device=qf.device)
        for i in range(self.origins.shape[0]):
            O = self.origins[i]
            p = p + R @ O[:3, 3]
            R = R @ O[:3, :3] @ self._rot(self.axes[i], qf[:, i])
        p = p + R @ self.tip[:3, 3]
        R = R @ self.tip[:3, :3]
        if isinstance(arm, int):
            base = self.base[arm]
        else:  # (B,) tensor of arm ids
            base = self.base[arm.reshape(-1)]
        pe = base + p @ self.BR.T
        if not with_rot:
            return pe.reshape(*shp, 3)
        return pe.reshape(*shp, 3), (self.BR @ R).reshape(*shp, 3, 3)


def step_features(q, dq, u, grip, gcmd):
    """(..., 6) x3 + (...,) x2 -> (..., FEAT)."""
    return torch.cat([torch.sin(q), torch.cos(q), 10.0 * dq, 5.0 * (u - q), grip[..., None], gcmd[..., None]], -1)


class WorldModel(nn.Module):
    """prev_u (v3, for drives with a command delay): the target sent one step earlier is a second input, with its own learned lag
    a2 (q_{t+1} = q + a (u_t - q) + a2 (u_{t-1} - q) + b dq + c + g(..., 5 (u_{t-1} - q), z)); False = the v1/v2 model exactly."""

    def __init__(self, hidden=256, prev_u=False):
        super().__init__()
        self.prev_u = bool(prev_u)
        self.enc = nn.Sequential(nn.Linear(L_HIST * FEAT, 128), nn.SiLU(), nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, Z_DIM))
        self.load_head = nn.Linear(Z_DIM, 1)
        n_in = 6 + 6 + 6 + 6 + (6 if self.prev_u else 0) + Z_DIM
        self.g = nn.Sequential(nn.Linear(n_in, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(),
                               nn.Linear(hidden, 6))
        self.a_logit = nn.Parameter(torch.zeros(6))
        self.b = nn.Parameter(torch.zeros(6))
        self.c = nn.Parameter(torch.zeros(6))
        if self.prev_u:
            self.a2_logit = nn.Parameter(torch.full((6,), -3.0))
        self.g_scale = 0.01

    def encode(self, hist):
        """hist (B, L, FEAT) -> z (B, Z), m_load logit (B,)."""
        z = self.enc(hist.reshape(hist.shape[0], -1))
        return z, self.load_head(z)[:, 0]

    def step(self, q, dq, u, z, u_prev=None):
        """One step: (B, 6) x3, z (B, Z) [, u_prev (B, 6): the target sent one step earlier, prev_u models only] -> q_next (B, 6)."""
        a = torch.sigmoid(self.a_logit)
        if not self.prev_u:
            x = torch.cat([torch.sin(q), torch.cos(q), 10.0 * dq, 5.0 * (u - q), z], -1)
            return q + a * (u - q) + self.b * dq + self.c + self.g_scale * self.g(x)
        up = u if u_prev is None else u_prev
        x = torch.cat([torch.sin(q), torch.cos(q), 10.0 * dq, 5.0 * (u - q), 5.0 * (up - q), z], -1)
        return q + a * (u - q) + torch.sigmoid(self.a2_logit) * (up - q) + self.b * dq + self.c + self.g_scale * self.g(x)

    def rollout(self, hist, q, dq, us, z=None, grips=None, gcmds=None, u_prev=None):
        """Open-loop H-step prediction from the true state: hist (B, L, F), q/dq (B, 6), us (B, H, 6) [, u_prev (B, 6): the target sent
        before us[:, 0]] -> q_pred (B, H, 6), z, load logit."""
        if z is None:
            z, ll = self.encode(hist)
        else:
            ll = self.load_head(z)[:, 0]
        out = []
        up = u_prev
        for k in range(us.shape[1]):
            qn = self.step(q, dq, us[:, k], z, up)
            up = us[:, k]
            dq, q = qn - q, qn
            out.append(q)
        return torch.stack(out, 1), z, ll


class Tracker(nn.Module):
    def __init__(self, hidden=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(6 + 6 + 6 + 6 + Z_DIM + H_TRACK * 6 + 1, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(),
                                 nn.Linear(hidden, 6))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, q, dq, u_prev, z, ref_chunk, kp):
        """q, dq, u_prev (B, 6); z (B, Z); ref_chunk (B, H, 6) absolute targets r_t..r_{t+H-1}; kp (B,) -> du (B, 6) in [-DU_MAX, DU_MAX]."""
        rel = (ref_chunk - q[:, None, :]).reshape(q.shape[0], -1) * 5.0
        x = torch.cat([torch.sin(q), torch.cos(q), 10.0 * dq, 5.0 * (u_prev - q), z, rel, kp[:, None]], -1)
        return DU_MAX * torch.tanh(self.net(x))


def lead_clamp(u, r, q, lead_max=LEAD_MAX, gain=LEAD_GAIN):
    """|u - q| <= max(gain |r - q|, lead_max) per joint."""
    lim = torch.maximum(gain * (r - q).abs(), torch.full_like(q, lead_max))
    return torch.maximum(torch.minimum(u, q + lim), q - lim)


def track_command(tracker, q, dq, u_prev, z, ref_chunk, kp):
    r = ref_chunk[:, 0]
    du = tracker(q, dq, u_prev, z, ref_chunk, kp)
    return lead_clamp(r + kp[:, None] * du, r, q), du


# ------------------------------------------------------------------ runtime (one per Policy)
class S1Runtime:
    """Per-agent, per-arm history buffers; batched model calls for all agents each control step."""

    BLOCK_MM = 6.0  # [src:dose:s1_calib] |r_TCP| above this = held up (free-motion band upper tail, see EXPERIMENT_LOG M1)
    RECOVER = 5  # steps for kp to come back after a block

    def __init__(self, path=MODEL_PATH, device="cpu"):
        blob = torch.load(path, map_location=device, weights_only=False)
        self.wm = WorldModel(**blob.get("wm_kw", {}))
        self.wm.load_state_dict(blob["wm"])
        self.tr = Tracker(**blob.get("tr_kw", {}))
        self.tr.load_state_dict(blob["tr"])
        self.wm.eval(), self.tr.eval()
        self.fk = DiffFK()
        self.meta = blob.get("meta", {})
        self.BLOCK_MM = float(self.meta.get("block_mm", self.BLOCK_MM))
        self.contact_mm = float(self.meta.get("contact_mm", 2.5))
        self.soft_lo = float(self.meta.get("soft_lo_mm", 1.0))  # v3 progressive compliance band (observer residual, mm)
        self.soft_hi = float(self.meta.get("soft_hi_mm", self.BLOCK_MM))
        for p in list(self.wm.parameters()) + list(self.tr.parameters()):
            p.requires_grad_(False)
        print(f"[s1] SuperMimic S1_VERSION {S1_VERSION} on: weights {path} ({self.meta.get('trained', '?')})", flush=True)

    # agent state lives on the agent: ag.s1 = dict(hist=deque per arm ...)
    def _state(self, ag):
        st = getattr(ag, "s1", None)
        if st is None:
            st = ag.s1 = {"hist": [[], []], "q_prev": [None, None], "u_prev": [None, None], "kp_scale": [1.0, 1.0], "z_frz": [None, None],
                          "res": np.zeros((2, 3), np.float32), "res_frz": np.zeros((2, 3), np.float32), "load": np.zeros(2, np.float32),
                          "pred_next": [None, None], "pred_next_frz": [None, None]}
        return st

    @torch.no_grad()
    def command(self, agents):
        """For every agent: update the observer with the newest reading, then the joint targets to send (2, 6). Sets ag.u_sent, ag.s1_info."""
        rows = []  # (agent, arm)
        for ag in agents:
            st = self._state(ag)
            for a in (0, 1):
                q = ag.q[a].float()
                qp = st["q_prev"][a]
                dq = torch.zeros(6) if qp is None else q - qp
                # observer: the reading now against what the model predicted for it at the last step
                for key, rkey in (("pred_next", "res"), ("pred_next_frz", "res_frz")):
                    pn = st[key][a]
                    if pn is not None:
                        st[rkey][a] = (self.fk(q[None], a)[0] - self.fk(pn[None], a)[0]).numpy() * 1000.0
                    else:
                        st[rkey][a] = 0.0
                st["dq"] = st.get("dq", [None, None])
                st["dq"][a] = dq
                rows.append((ag, a, q, dq))
        if not rows:
            return
        n = len(rows)
        Hs, Q, DQ, UP, REF, KP, ZF = [], [], [], [], [], [], []
        for ag, a, q, dq in rows:
            st = ag.s1
            hist = st["hist"][a]
            up = st["u_prev"][a] if st["u_prev"][a] is not None else q
            if len(hist) < L_HIST:
                pad = [hist[0] if hist else step_features(q, dq, up, ag.grip[a].float(), ag.tg[a].float())] * (L_HIST - len(hist))
                hh = pad + hist
            else:
                hh = hist[-L_HIST:]
            Hs.append(torch.stack(hh))
            Q.append(q), DQ.append(dq), UP.append(up)
            ahead = getattr(ag, "s1_ahead", None)
            r = ag.tq[a].float()
            if ahead is not None and ahead[a] is not None and getattr(ag, "s1_ahead_t", [None, None])[a] == ag.t and torch.allclose(ahead[a][0], r):
                chunk = ahead[a][:H_TRACK]
                chunk = chunk + [chunk[-1]] * (H_TRACK - len(chunk))
            else:
                chunk = [r] * H_TRACK
            REF.append(torch.stack(chunk))
            mode = (getattr(ag, "s1_mode", None) or [None, None])[a]
            if getattr(ag, "s1_ahead_t", [None, None])[a] != ag.t:
                mode = "compliant"  # v2: the script set the target itself: send it as is
            if mode == "compliant":
                kp = 0.0
            elif mode == "progressive":  # v3: track in free air, yield smoothly to the script's target as the residual grows
                r = float(np.linalg.norm(st["res_frz"][a]))
                kp = min(1.0, max(0.0, 1.0 - (r - self.soft_lo) / max(self.soft_hi - self.soft_lo, 1e-6)))
            else:
                kp = 1.0
            KP.append(kp * st["kp_scale"][a])
            ZF.append(st["z_frz"][a])
        Hs, Q, DQ, UP, REF = torch.stack(Hs), torch.stack(Q), torch.stack(DQ), torch.stack(UP), torch.stack(REF)
        KP = torch.tensor(KP, dtype=torch.float32)
        z, ll = self.wm.encode(Hs)
        u, du = track_command(self.tr, Q, DQ, UP, z, REF, KP)
        u = torch.where(torch.isfinite(u), u, REF[:, 0])  # never send NaN: fall back to the script's target
        zf = torch.stack([z[k] if ZF[k] is None else ZF[k] for k in range(n)])
        q_next = self.wm.step(Q, DQ, u, z, UP)
        q_next_f = self.wm.step(Q, DQ, u, zf, UP)
        load = torch.sigmoid(ll)
        for k, (ag, a, q, dq) in enumerate(rows):
            st = ag.s1
            if getattr(ag, "u_sent", None) is None or not isinstance(ag.u_sent, torch.Tensor):
                ag.u_sent = ag.tq.clone()
            ag.u_sent[a] = u[k]
            st["u_prev"][a] = u[k].clone()
            st["q_prev"][a] = q.clone()
            st["pred_next"][a] = q_next[k].clone()
            st["pred_next_frz"][a] = q_next_f[k].clone()
            st["hist"][a].append(step_features(q, dq, u[k], ag.grip[a].float(), ag.tg[a].float()))
            if len(st["hist"][a]) > L_HIST:
                st["hist"][a].pop(0)
            st["load"][a] = float(load[k])
            # auto-yield: held up -> kp 0 now, back over RECOVER steps
            blocked = float(np.linalg.norm(st["res"][a])) > self.BLOCK_MM
            st["kp_scale"][a] = 0.0 if blocked else min(1.0, st["kp_scale"][a] + 1.0 / self.RECOVER)
        for ag in agents:
            st = ag.s1
            ag.s1_info = {"res": st["res"].copy(), "res_frz": st["res_frz"].copy(), "load": st["load"].copy(),
                          "kp": np.array([float(KP[k]) for k, (g, a, _, _) in enumerate(rows) if g is ag], np.float32)}


_RUNTIME = None


S1_VERSION = 4  # v4: contact-class Cartesian tracks compliant
# v3 (2026-11-22): with the SuperMimic-native execution layer on (s1_native.ENABLED) the modes come from mode_of_v3 (every motion
# with a lookahead is tracked; contact / guarded / hold motions progressively); with it off, the v2 rule below holds unchanged.
# v2 strict opt-in (2026-11-22): S1 tracks only these core primitives of rdskills.motion, which give a real lookahead (peek); every
# other motion - task scripts' own servo classes (e.g. make_toast's Track), Grip / Hold / Wait / Do, slow lines, anything run under an
# `until` guard (contact / stall / slip watch), and targets a script sets itself - is sent exactly as upstream (u = r, kp = 0), while
# the observer still follows it. v1 tracked everything with a stop-dead lookahead, which changed the legacy guarded servos.
TRACKED = ("JointMove", "SoftJointMove", "Path", "Line", "Chain")


def _core(m):
    return type(m).__name__ in TRACKED and str(type(m).__module__).endswith("rdskills.motion") and hasattr(type(m), "peek")


def _native():
    from . import s1_native

    return s1_native.ENABLED


def mode_of_v3(m, guarded=False):
    """v3 (the SuperMimic-native layer on): 'track' for free motions; 'progressive' for contact tracks, guarded runs, slow lines and
    holds (tracks in free air, yields on contact); 'compliant' for motions without a lookahead (sent exactly as the script set them)."""
    md = m.__dict__.get("s1_mode") if hasattr(m, "__dict__") else None
    if md:  # an explicit per-motion choice (lower_until_contact: 'progressive')
        return md
    if getattr(type(m), "s1_mode_v3", None) is not None:  # a natively executed Cartesian track
        md3 = m.s1_mode_v3
        return "compliant" if md3 == "progressive" else md3  # v4: contact tracks are sent exactly as the script sets them
    name = type(m).__name__
    if not (hasattr(type(m), "peek") and str(type(m).__module__).endswith("rdskills.motion")):
        return "compliant"
    if name == "Chain":
        return mode_of_v3(m.motions[m.k], guarded) if m.motions else "compliant"
    if guarded or name in ("Hold", "Grip", "Wait", "Do"):
        return "progressive"
    v = getattr(m, "s1_v", None)
    if v is not None and v <= SLOW_LINE:
        return "progressive"
    return "track"


def mode_of(m, guarded=False):
    """'track' | 'compliant' for a motion (v2 strict opt-in, see TRACKED); v3 modes when the native layer is on."""
    if _native():
        return mode_of_v3(m, guarded)
    if guarded:
        return "compliant"
    md = m.__dict__.get("s1_mode") if hasattr(m, "__dict__") else None
    if md:  # an explicit per-motion choice (lower_until_contact sets 'compliant')
        return md
    if not _core(m):
        return "compliant"
    if type(m).__name__ == "Chain":
        return mode_of(m.motions[m.k]) if m.motions else "compliant"
    v = getattr(m, "s1_v", None)
    if v is not None and v <= SLOW_LINE:
        return "compliant"
    return "track"


def note_motion(ag, a, m, done, guarded=False):
    """Agent.run, after a motion's step for arm a: the lookahead r_t..r_{t+H-1} and the mode (guarded: run under an `until` watch)."""
    if getattr(ag, "s1_ahead", None) is None:
        ag.s1_ahead, ag.s1_ahead_t, ag.s1_mode = [None, None], [None, None], [None, None]
    cur = ag.tq[a].clone()
    nxt = []
    mode = mode_of(m, guarded)
    if mode in ("track", "progressive") and not done:
        try:
            nxt = [torch.as_tensor(x, dtype=torch.float32) for x in m.peek(H_TRACK - 1)]
        except Exception:
            nxt, mode = [], "compliant"
    ag.s1_ahead[a] = [cur] + nxt
    ag.s1_ahead_t[a] = ag.t
    ag.s1_mode[a] = mode


def contact_n():
    return int(runtime().meta.get("contact_n", 2)) if ENABLED else 2


def runtime():
    global _RUNTIME
    if _RUNTIME is None:
        _RUNTIME = S1Runtime()
    return _RUNTIME


def apply(agents):
    """Called by Policy.get_action_batch after the scripts ticked: sets ag.u_sent for every agent (RDSK_S1=1 only)."""
    rt = runtime()
    for ag in agents:
        ag.u_sent = ag.tq.clone()
    if agents:
        rt.command([ag for ag in agents if ag.q is not None])


# ------------------------------------------------------------------ observer API for skills (contact / payload)
def begin_guard(ctx, arm):
    """Freeze the payload/friction state z for a guarded move: contact shows up as residual instead of being absorbed by z."""
    if not ENABLED or getattr(ctx, "s1", None) is None:
        return
    rt = runtime()
    st = ctx.s1
    hist = st["hist"][arm]
    if len(hist) >= 1:
        hh = ([hist[0]] * (L_HIST - len(hist)) + hist)[-L_HIST:]
        with torch.no_grad():
            z, _ = rt.wm.encode(torch.stack(hh)[None])
        st["z_frz"][arm] = z[0]


def end_guard(ctx, arm):
    if getattr(ctx, "s1", None) is not None:
        ctx.s1["z_frz"][arm] = None


def residual_mm(ctx, arm, frozen=True):
    """The observer's TCP residual (3,) in mm for the NEWEST reading: FK(q_t) - FK(prediction of q_t made at t-1) (v2: computed on demand,
    so a script's check sees the same reading upstream's rule would; v1 returned the residual of q_{t-1}). None when S1 is off / cold."""
    st = getattr(ctx, "s1", None)
    if not ENABLED or st is None:
        return None
    pn = st["pred_next_frz" if frozen else "pred_next"][arm]
    if pn is None:
        return None
    with torch.no_grad():
        fk = runtime().fk
        return ((fk(ctx.q[arm].float()[None], arm)[0] - fk(pn[None], arm)[0]).numpy() * 1000.0).astype(np.float64)


def load_estimate(ctx, arm):
    st = getattr(ctx, "s1", None)
    if not ENABLED or st is None:
        return None
    return float(st["load"][arm])


def contact_mm():
    return runtime().contact_mm if ENABLED else None
