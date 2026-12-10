# Leap-OS Preview

**Leap-OS Preview is WorldLeap’s Robot-Use Agent for general-purpose manipulation.** An offline coding agent develops and refines executable robot skills. During an episode, frozen Python programs combine RGB perception, calibrated geometry, and feedback control to command an ARX X5 dual-arm robot.

[Technical report (EN)](https://worldleap-ai.github.io/Leap-OS-Preview/) · [中文报告](https://worldleap-ai.github.io/Leap-OS-Preview/zh.html) · [Evaluation summary](eval_result/RoboDojo/_summary.md) · [Raw results](eval_result/RoboDojo) · [XPolicyLab integration](https://github.com/XPolicyLab/XPolicyLab/pull/284)

## How it works

**Offline skill development.** The coding agent inspects failure trajectories, proposes changes to perception and control code, and tests them in simulation. The report describes parameter sweeps around contact events and counterfactual replays from the same saved state. Validated changes become reusable primitives for grasping, pushing, handover, insertion, and recovery.

**Online execution.** The evaluator loads a frozen bundle for the requested task. Inside that bundle, the runtime matches the instruction to a prewritten workflow. The workflow uses head and wrist RGB, joint state, end-effector poses, and calibrated robot and camera geometry to emit joint targets and gripper commands. Frozen SAM 3 provides segmentation. Some skills also use monocular depth estimated from RGB with Depth Anything V2. The coding agent runs during development, outside the robot’s control loop.

For example, the [Hang Mugs workflow](code_policy/hang_mugs/V4R/rdskills/scripts/hang_mugs.py) routes the mug around the rack’s central post when a direct transfer has insufficient clearance. The [Push T workflow](code_policy/push_T/V5R/rdskills/scripts/push.py) combines coarse pushing with visual re-observation and fine adjustment. The report includes the failure analyses that led to these changes. [Technical report (EN)](https://worldleap-ai.github.io/Leap-OS-Preview/) · [中文报告](https://worldleap-ai.github.io/Leap-OS-Preview/zh.html)

## RoboDojo-Sim results

We evaluated the frozen bundles locally with **RoboDojo Verified v1.1**, **Isaac Sim 5.1**, and **ARX X5** joint control. The archive covers **42 tasks, 54 configurations, and 6,300 episodes** across seeds 0, 1, and 2. Each Generalization task contributes 25 standard and 25 randomized episodes per seed. Every other task contributes 50 episodes per seed.

| Scope | Tasks | Configurations | Episodes | Score | Success rate |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Four core suites** | 34 | 46 | 5,100 | **90.91 ± 0.65** | **86.60% ± 0.60 pp** |
| All five suites, including Open | 42 | 54 | 6,300 | 91.04 ± 0.54 | 86.52% ± 0.57 pp |

The aggregate weights suite means equally. Values are means and population standard deviations across the three seeds. The four-suite row covers Generalization, Precision, Long-Horizon, and Memory.

| Suite | Score | Success rate |
| --- | ---: | ---: |
| Generalization | 84.50 | 80.11% |
| Precision | 93.99 | 93.08% |
| Long-Horizon | 90.11 | 78.67% |
| Memory | 95.04 | 94.56% |
| Open | 91.58 | 86.17% |

These are the archived local results. We requested evaluation as a starred Agent entry because development uses simulator feedback and execution uses task-specific programs prepared offline. The committee determines the official evaluation outcome. Both the technical report and the numbers above match the committed episode records. [Benchmark protocol](https://robodojo-benchmark.com/leaderboard/protocol?lang=en) · [Per-task and per-seed results](eval_result/RoboDojo/_summary.md)

The report also describes a UR12e fastener-assembly hardware proof of concept. This repository packages the ARX X5 simulation policies. The hardware demonstration has its own calibration and evaluation scope. [Hardware demonstration (EN)](https://worldleap-ai.github.io/Leap-OS-Preview/#sim2real) · [硬件演示 (中文)](https://worldleap-ai.github.io/Leap-OS-Preview/zh.html#sim2real)

## Repository contents

| Path | Contents |
| --- | --- |
| [`code_policy/<task>/<version>/`](code_policy) | Frozen task bundles, including the workflow in `rdskills/scripts/`, required skill modules, the XPolicyLab adapter, and `tools/server.py`. Each bundle includes `FROZEN` and `MD5SUMS` (any bundled `NOTE.md` files are preserved verbatim as archived raw agent development notes so `MD5SUMS` remains verifiable). |
| [`eval_result/RoboDojo/`](eval_result/RoboDojo) | The official-tool summary and 162 per-configuration and per-seed `_result.json` files. |
| [`skills/`](skills) | Development copy of the shared skill library. |
| [`export/`](export) | Scripts used to assemble the release snapshot. |
| [`website/`](website) | Static English and Chinese technical report pages (`site/index.html`, `site/zh.html`), Flask server (`app.py`), and accompanying demonstration videos. |

The evaluated policy tree comes from `308beb012b2e8157932cb98020ce62025f581a2d`. The result archive at `001be0638913362f2a28582a97eaff738657dfbe` contains the same policy tree plus the evaluation outputs.

## Reproduce one run

### Environment and weights

- Use [RoboDojo Verified v1.1](https://github.com/RoboDojo-Benchmark/RoboDojo/tree/87c83151bcd040c9d22dfeb81873321b60e4f477) at `87c8315`, with the 2026-12-01 assets, Isaac Sim 5.1, and the XPolicyLab submodule at `e17e8b0`.
- The skill server uses Python 3.11, CUDA PyTorch, NumPy, SciPy, OpenCV, and Transformers. The evaluated environment used torch `2.7.0+cu128`, NumPy `1.26.0`, SciPy `1.15.3`, opencv-python-headless `4.11.0.86`, Transformers `5.22.1`, tokenizers `0.23.3`, huggingface_hub `1.33.0`, and safetensors `0.8.0`.
- Use a separate XPolicyLab server environment with `websockets>=14`. Run the evaluator with the Isaac Sim environment active. The skill server and simulator used about 26 GB of GPU memory together on an RTX 5090.
- Set `RDSK_SAM3` to the [SAM 3](https://huggingface.co/facebook/sam3) Transformers snapshot at `3c879f39826c281e95690f02c7821c4de09afae7`. Hugging Face access is gated.
- Put [Depth Anything V2 Metric Indoor Large](https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Indoor-Large-hf) under `$RDSK_WEIGHTS/depth_anything_v2_metric_indoor_large`. The runtime loads it on demand. The archived runs used Hugging Face revision `d2fc6a93601aabb1139a3bf0ebfcb4e89c67817f` (`model.safetensors` SHA-256 `04d3295ff4f9cbee72b8998a85930fe870b45ba4431e7af47415fbded02388ca`).

### Run `make_toast`

Run the blocks in order in a Bash shell with the Isaac Sim environment active. Fill in the local paths. If Transformers dependencies are installed directly in the skill-server environment, set `SERVER_LIBS` to an empty string.

```bash
REPO=/path/to/Leap-OS-Preview
RD=/path/to/RoboDojo
SERVER_PY=/path/to/skill-server/bin/python
XPL_PY=/path/to/xpolicylab/bin/python
SERVER_LIBS=/path/to/optional/pip-target-directory
RDSK_SAM3=/path/to/sam3
RDSK_WEIGHTS=/path/to/weights

TASK=make_toast
CODE="$REPO/code_policy/make_toast/V10R"
SEED=0
GPU=0
XPL_PORT=21400
SKILL_PORT=21500

ADAPTER="$RD/XPolicyLab/policy/Leap_OS_Preview"
mkdir -p "$ADAPTER"
cp -R "$CODE/adapter/Leap_OS_Preview/." "$ADAPTER/"

(
  cd "$CODE" || exit
  CUDA_VISIBLE_DEVICES="$GPU" ROBODOJO_ROOT="$RD" \
    RDSK_SAM3="$RDSK_SAM3" RDSK_WEIGHTS="$RDSK_WEIGHTS" \
    PYTHONPATH="${SERVER_LIBS:+$SERVER_LIBS:}$RD:$RD/XPolicyLab:$CODE" \
    exec "$SERVER_PY" -u tools/server.py --port "$SKILL_PORT" \
      --env_cfg_type arx_x5 --action_type joint --seed "$SEED" --warm
) &
SKILL_PID=$!
```

Wait until the skill server prints `[rd_server] serving on 21500`, then start the XPolicyLab bridge.

```bash
(
  cd "$RD/XPolicyLab" || exit
  PYTHONPATH="$RD:$RD/XPolicyLab" \
    exec "$XPL_PY" -u setup_policy_server.py \
      --config_path policy/Leap_OS_Preview/deploy.yml --overrides \
      port="$XPL_PORT" host=localhost bench_name=RoboDojo task_name="$TASK" \
      ckpt_name=default env_cfg_type=arx_x5 action_type=joint seed="$SEED" \
      rd_port="$SKILL_PORT"
) &
XPL_PID=$!

bash "$RD/XPolicyLab/utils/wait_for_policy_server.sh" \
  localhost "$XPL_PORT" "$XPL_PID" "XPolicyLab" 120 && \
  (
    cd "$RD" || exit
    bash scripts/eval_policy.sh --root_dir "$RD" --task_name "$TASK" \
      --env_cfg_type arx_x5 --device_id "$GPU" --policy_name Leap_OS_Preview \
      --port "$XPL_PORT" --seed "$SEED" \
      --additional_info "ckpt_name=308beb0,action_type=joint"
  )

kill "$XPL_PID" "$SKILL_PID"
```

Set `TASK=make_toast_random` to run the randomized configuration with the same bundle. Restart the servers for each task and seed. Give concurrent runs distinct ports and use the frozen defaults for other `RDSK_*` options.

The evaluator writes per-episode results under `$RD/eval_result/RoboDojo/$TASK/Leap_OS_Preview/arx_x5/`. To regenerate the summary from a completed result tree, run `bash scripts/robodojo.sh summarize` from the RoboDojo root.

<details>
<summary>Frozen task bundles and evaluation configurations</summary>

| Task | RoboDojo configurations | Bundle |
| --- | --- | --- |
| align_blocks | align_blocks | [`code_policy/align_blocks/V4R`](code_policy/align_blocks/V4R) |
| arrange_largest_number | arrange_largest_number, arrange_largest_number_random | [`code_policy/arrange_largest_number/V5R`](code_policy/arrange_largest_number/V5R) |
| build_tower | build_tower | [`code_policy/build_tower/V2R`](code_policy/build_tower/V2R) |
| classify_objects | classify_objects | [`code_policy/classify_objects/V3R`](code_policy/classify_objects/V3R) |
| classify_objects_by_language | classify_objects_by_language | [`code_policy/classify_objects_by_language/V4R`](code_policy/classify_objects_by_language/V4R) |
| cover_blocks | cover_blocks | [`code_policy/cover_blocks/V1R`](code_policy/cover_blocks/V1R) |
| deposit_coin | deposit_coin | [`code_policy/deposit_coin/V5R`](code_policy/deposit_coin/V5R) |
| fasten_screws | fasten_screws | [`code_policy/fasten_screws/V5R`](code_policy/fasten_screws/V5R) |
| fill_egg_holder | fill_egg_holder | [`code_policy/fill_egg_holder/V6R`](code_policy/fill_egg_holder/V6R) |
| fill_pen_holder | fill_pen_holder | [`code_policy/fill_pen_holder/V6R`](code_policy/fill_pen_holder/V6R) |
| fold_clothes | fold_clothes, fold_clothes_random | [`code_policy/fold_clothes/V3R`](code_policy/fold_clothes/V3R) |
| general_pickup | general_pickup | [`code_policy/general_pickup/V3R`](code_policy/general_pickup/V3R) |
| hang_mugs | hang_mugs, hang_mugs_random | [`code_policy/hang_mugs/V4R`](code_policy/hang_mugs/V4R) |
| imitate_sorting_sequence | imitate_sorting_sequence | [`code_policy/imitate_sorting_sequence/V3R`](code_policy/imitate_sorting_sequence/V3R) |
| insert_key | insert_key | [`code_policy/insert_key/V2R`](code_policy/insert_key/V2R) |
| insert_tubes | insert_tubes | [`code_policy/insert_tubes/V2R`](code_policy/insert_tubes/V2R) |
| make_kong | make_kong | [`code_policy/make_kong/V2R`](code_policy/make_kong/V2R) |
| make_toast | make_toast, make_toast_random | [`code_policy/make_toast/V10R`](code_policy/make_toast/V10R) |
| match_and_pick_from_conveyor | match_and_pick_from_conveyor | [`code_policy/match_and_pick_from_conveyor/V8R`](code_policy/match_and_pick_from_conveyor/V8R) |
| organize_table | organize_table | [`code_policy/organize_table/V6R`](code_policy/organize_table/V6R) |
| pack_objects_into_box | pack_objects_into_box, pack_objects_into_box_random | [`code_policy/pack_objects_into_box/V10R`](code_policy/pack_objects_into_box/V10R) |
| pick_from_conveyor_by_image | pick_from_conveyor_by_image | [`code_policy/pick_from_conveyor_by_image/V9R`](code_policy/pick_from_conveyor_by_image/V9R) |
| play_stacking_toy | play_stacking_toy | [`code_policy/play_stacking_toy/V2R`](code_policy/play_stacking_toy/V2R) |
| play_tic_tac_toe | play_tic_tac_toe | [`code_policy/play_tic_tac_toe/V4R`](code_policy/play_tic_tac_toe/V4R) |
| play_Xylophone | play_Xylophone | [`code_policy/play_Xylophone/V5R`](code_policy/play_Xylophone/V5R) |
| plug_in_charger | plug_in_charger | [`code_policy/plug_in_charger/V1R`](code_policy/plug_in_charger/V1R) |
| pour_balls_into_vase | pour_balls_into_vase | [`code_policy/pour_balls_into_vase/V2R`](code_policy/pour_balls_into_vase/V2R) |
| pour_by_language | pour_by_language | [`code_policy/pour_by_language/V4R`](code_policy/pour_by_language/V4R) |
| pour_liquid_into_cup | pour_liquid_into_cup, pour_liquid_into_cup_random | [`code_policy/pour_liquid_into_cup/V3R`](code_policy/pour_liquid_into_cup/V3R) |
| press_by_number | press_by_number | [`code_policy/press_by_number/V4R`](code_policy/press_by_number/V4R) |
| push_T | push_T, push_T_random | [`code_policy/push_T/V5R`](code_policy/push_T/V5R) |
| put_bottles_into_dustbin | put_bottles_into_dustbin | [`code_policy/put_bottles_into_dustbin/V5R`](code_policy/put_bottles_into_dustbin/V5R) |
| solve_equation | solve_equation | [`code_policy/solve_equation/V4R`](code_policy/solve_equation/V4R) |
| sort_nesting_dolls_by_size | sort_nesting_dolls_by_size, sort_nesting_dolls_by_size_random | [`code_policy/sort_nesting_dolls_by_size/V5R`](code_policy/sort_nesting_dolls_by_size/V5R) |
| stack_blocks | stack_blocks, stack_blocks_random | [`code_policy/stack_blocks/V3R`](code_policy/stack_blocks/V3R) |
| stack_blocks_by_language | stack_blocks_by_language | [`code_policy/stack_blocks_by_language/V2R`](code_policy/stack_blocks_by_language/V2R) |
| stack_bowls | stack_bowls, stack_bowls_random | [`code_policy/stack_bowls/V3R`](code_policy/stack_bowls/V3R) |
| store_laptop_and_headphones | store_laptop_and_headphones, store_laptop_and_headphones_random | [`code_policy/store_laptop_and_headphones/V11R`](code_policy/store_laptop_and_headphones/V11R) |
| store_tools_in_toolbox | store_tools_in_toolbox | [`code_policy/store_tools_in_toolbox/V9R`](code_policy/store_tools_in_toolbox/V9R) |
| swap_blocks | swap_blocks | [`code_policy/swap_blocks/V4R`](code_policy/swap_blocks/V4R) |
| swap_T | swap_T | [`code_policy/swap_T/V2R`](code_policy/swap_T/V2R) |
| sweep_blocks | sweep_blocks, sweep_blocks_random | [`code_policy/sweep_blocks/V8R`](code_policy/sweep_blocks/V8R) |

</details>
