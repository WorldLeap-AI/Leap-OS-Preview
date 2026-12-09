# `rdskills`: Shared Manipulation Skill Library

This directory contains the development copy of `rdskills`, the shared RGB-perception, geometry, motion-planning, and dual-arm manipulation skill library used by **Leap-OS Preview**.

> **Note:** Official benchmark evaluations execute the self-contained frozen snapshots under [`code_policy/<task>/<version>/`](../code_policy) (each verified by `FROZEN` and `MD5SUMS`). This `skills/` tree provides the unified library layout, unit tests, and developer tooling.

## Design Principles

- **Deployable observations only:** Policies consume head and dual-wrist RGB images, joint angles, gripper readings, task instructions, robot URDF / gripper geometry, camera intrinsics and hand-eye calibration, table height, and general pretrained vision models (frozen SAM 3 segmentation, plus optional monocular depth via Depth Anything V2).
- **No simulator privilege at runtime:** Task scripts do not read simulator ground-truth poses, object meshes, textures, asset metadata, or layout constants, and do not branch on task or mode names.
- **Active multi-view geometry:** Wrist camera poses are computed via forward kinematics and hand-eye calibration. Skills move the wrist cameras on demand to close-up side and top viewpoints and fuse multi-view silhouettes with overhead observations for millimeter-scale alignment.
- **Closed-loop execution:** Grasp, transport, handover, insertion, and pushing primitives use gripper-width checks, joint-stall guards, and visual re-observation to detect and recover from misses.

## Runtime Architecture

```text
RoboDojo eval client
  ──(WebSocket)──> XPolicyLab/policy/Leap_OS_Preview (adapter/Leap_OS_Preview)
  ──(local socket)──> tools/server.py (rdskills.policy.Policy)
```

- **`rdskills/policy.py` (`Policy` / `Agent`):** Runs one Python generator script per environment instance, yielding joint and gripper targets each control step (`yield from skills.xxx(ctx, ...)`). Perception and planning jobs run on background worker threads (`pool="gpu"` / `pool="cpu"`). Dual-arm sub-scripts execute concurrently via `ctx.parallel` with shared workspace locking (`ctx.ws`).
- **`rdskills/ground.py`:** Dispatches incoming `obs["instruction"]` strings to registered `@script(...)` workflows in `rdskills/scripts/` using regular expressions (verified for uniqueness across all 42 RoboDojo instructions by `tests/test_ground.py`).
- **`adapter/Leap_OS_Preview/`:** Unified XPolicyLab policy adapter shared across all tasks.

## Directory Layout

```text
skills/
├── adapter/Leap_OS_Preview/   # XPolicyLab policy-server forwarding adapter
├── rdskills/
│   ├── calib.py               # Robot, gripper, camera, and table calibration constants
│   ├── kin.py                 # URDF FK, batched DLS IK, and self-collision checking
│   ├── cameras.py             # Head/wrist camera models, triangulation, and active-view planning
│   ├── seg.py                 # Frozen SAM 3 segmentation and multi-prompt consensus
│   ├── depth.py               # On-demand Depth Anything V2 monocular depth estimation
│   ├── objects.py             # Multi-view 3D estimation, rim/top geometry, and shape fitting
│   ├── grasp.py / grasp_search.py  # Antipodal, rim, and flat grasp candidate generation
│   ├── motion.py              # JointMove, Line, Path, Chain, Grip, Hold, and safe transitions
│   ├── skills.py              # Core high-level skills (observe_pose, see, scene, inspect, pick, transport)
│   ├── planar.py / push.py    # 2D footprint registration and closed-loop planar pushing
│   ├── stacking.py / placing.py / insertion.py / pouring.py / handover.py / two_hands.py
│   ├── ground.py / policy.py  # Instruction routing and generator-based policy runtime
│   ├── scripts/               # Per-instruction task workflows
│   └── dev/                   # Offline development utilities (never imported by runtime policies)
├── tests/                     # CPU unit tests for grounding, geometry, control flow, and helpers
├── tools/                     # Policy server (`server.py`), freezing (`freeze.sh`), and eval helpers
└── PORTING.md                 # Archived developer & agent skill-authoring reference
```

## Running Unit Tests

From the `skills/` directory with your Python environment active:

```bash
PYTHONPATH=. pytest tests/test_ground.py tests/test_flow.py tests/test_planar.py
```

For full RoboDojo-Sim reproduction instructions, model weights, and frozen bundle paths, see the root [`README.md`](../README.md).
