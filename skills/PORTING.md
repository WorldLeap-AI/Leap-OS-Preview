# Skill Authoring & Porting Guide (Archived Agent Development Reference)

> **Archived Development Artifact:** This document is a sanitized reference distilled from the internal skill-authoring workflow used by autonomous coding agents during Leap-OS Preview development. It documents coordinate conventions, the `rdskills` API quick reference, and bundle verification checks.

## 1. Coordinate & Observation Conventions

- **Context (`ctx`):** Per-environment `Agent` instance.
- **Arms:** `0` = left arm, `1` = right arm.
- **Environment frame:** `+x` right, `+y` away from the robot, `+z` up; table surface at `z = 0.765` m.
- **Gripper command:** `1` = open, `0` = close.
- **State attributes:** `ctx.q` (`(2, 6)` joint positions), `ctx.grip` (`(2,)` gripper width readings), `ctx.t` (step counter), `ctx.instruction` (task text), `ctx.mem` (episode scratchpad), `ctx.note()`, `ctx.result`.
- **Execution model:**
  - `yield from ctx.run({arm: motion})` executes motion primitives.
  - `x = yield from ctx.call(fn, *args, pool="gpu"|"cpu")` offloads perception or planning to a worker pool while holding the robot stationary.

## 2. Core Constraints

1. **Deployable inputs only:** Use head/wrist RGB, joint states, gripper readings, instructions, URDF/gripper geometry, camera calibration, table height, and general pretrained models (SAM 3, optional Depth Anything V2). Never read simulator ground truth, meshes, or layout internals inside task scripts.
2. **Instruction-based routing:** Register each task workflow with `@script(<regex>)` in `rdskills/scripts/` and verify uniqueness with `tests/test_ground.py`.
3. **Generalization over memorization:** Develop and tune against held-out seeds (`seed >= 100`) rather than benchmark seeds `0–2`.
4. **Frozen release bundles:** Package evaluated policies with `tools/freeze.sh`, which records `FROZEN` and `MD5SUMS` for reproducible evaluation.

## 3. Shared Skill Quick Reference

| Purpose | Call | Notes |
| --- | --- | --- |
| Clear head camera view | `S.observe_pose(ctx)` | Raises and retracts both arms (~17 steps) |
| Detect objects | `found = yield from S.see(ctx, prompts, consensus=False)` | SAM 3 on head RGB (`Found.mask/.score/.xy`); `consensus=True` ranks multi-prompt agreement first |
| Coarse scene obstacles | `yield from S.scene(ctx)` / `S.obstacles_except(ctx, mask)` | Coarse tabletop obstacle map from monocular depth |
| Active multi-view measurement | `est = yield from S.inspect(ctx, found, prompts, looks=("low", "top"))` | Close-up wrist views for 3D pose & dimensions (`Estimate.centre/size/yaw/height/points`) |
| Rim / top geometry | `O.rim_circle(est)`, `O.top_centre(est)` | Geometry helpers for bowls, cups, and cylinders |
| Grasp | `held = yield from S.pick(ctx, est, lift=..., cands=None, reach=None, relook=None)` | Searches top/side grasps (or `G.rim_grasps(est)`) with slip/miss retry |
| Transport & place | `yield from S.transport(ctx, held, target_xy, carry_bottom, release_bottom, ref_xy=None)` | Lift, transit, guarded descent, release, and retreat |
| Stacking | `yield from stacking.build_stack(ctx, prompts, n_want, nest, budget)` | `nest=True` for nesting bowls, `False` for stacking blocks |
| Planar registration | `PL.footprint`, `PL.register(src, dst)`, `PL.hull_edges`, `S.plane_look` | 2D footprint grids and SE(2) alignment |
| Planar pushing | `PU.choose(shape, goal)` -> `PU.plan_stroke(...)` -> `S.run_stroke(ctx, stroke)` | Closed-loop edge pushing (see `scripts/push.py`) |
| Re-localize after contact | `est2, info = yield from S.track_estimate(ctx, est, arm, prompts)` | Re-acquires an object shifted on the table |
| Finish / home | `S.retreat(ctx, arm)`, `S.go_home(ctx)`, `S.hold(ctx)` | Returns arms cleanly to home pose |
| Color & text parsing | `seg.median_hsv`, `seg.colour_name`, `skills.lab_of`, `ground.phrase_prompts`, `ground.colour_words` | Instruction and appearance utilities |
| Motion primitives | `motion.JointMove / Line / Path / Chain / Grip / Hold / Wait`, `safe_joint_move` | IK via `ctx.arms.solve / follow / solve_many`; collision check via `ctx.arms.clear` |

## 4. Typical Step Budgets & Empirical Readings

- **Step counts:** grasp ~45 steps; transport & place ~60–85 steps; push + re-observe ~40–60 steps.
- **Gripper width readings:** empty `< 0.006`; thin 3 mm wall `0.012–0.023`; standard solid objects `> 0.06`.
- **Perception accuracy:** active multi-view (low + top wrist views) achieves ~1 mm center accuracy on opaque targets, versus 3–20 mm from a single overhead view.

## 5. Pre-Freeze Checklist

1. Run static checks (`tools/check_script.py`) and grounding tests (`pytest tests/test_ground.py`).
2. Verify held-out seed improvement against the previous frozen snapshot before running official seeds `0, 1, 2`.
3. Freeze the bundle (`tools/freeze.sh`) and confirm `md5sum -c MD5SUMS` passes inside the snapshot directory.
