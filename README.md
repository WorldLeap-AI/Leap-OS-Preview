# solve_robodojo

Our policies for the 42 tasks of RoboDojo Verified (v1.1). Each task has one policy folder. All of them are built from one
skill library and connect to RoboDojo through the same XPolicyLab policy, `Leap_OS_Preview`.

## Repository layout

```
code_policy/<task>/<version>/   the policy for <task>, used for every mode of the task (one folder per task)
    rdskills/                   policy code: the task script in rdskills/scripts/, the skill modules it uses, small data files
    adapter/Leap_OS_Preview/            XPolicyLab policy that forwards observations to the policy server (the same in every folder)
    tools/server.py             the policy server; the other files in tools/ are our own launch helpers
    FROZEN, MD5SUMS             freeze record and checksums of the folder
skills/                         development copy of the skill library; not used to run the policies
export/                         scripts that rebuild this repository; not used to run the policies
```

The policy uses only what the RoboDojo eval client sends: the head and two wrist RGB images, joint positions, end-effector
poses and the instruction text. The instruction selects the task script (`rdskills/ground.py`), and the script returns joint
targets (`action_type: joint`). The policy also reads the robot model and camera configuration that RoboDojo publishes
(`Assets/Robots/x5`, `env_cfg/`) and uses two pretrained models, SAM 3 and Depth Anything V2.

| Task | RoboDojo task names (modes) | Folder |
|---|---|---|
| align_blocks | align_blocks | `code_policy/align_blocks/V4R` |
| arrange_largest_number | arrange_largest_number, arrange_largest_number_random | `code_policy/arrange_largest_number/V5R` |
| build_tower | build_tower | `code_policy/build_tower/V2R` |
| classify_objects | classify_objects | `code_policy/classify_objects/V3R` |
| classify_objects_by_language | classify_objects_by_language | `code_policy/classify_objects_by_language/V4R` |
| cover_blocks | cover_blocks | `code_policy/cover_blocks/V1R` |
| deposit_coin | deposit_coin | `code_policy/deposit_coin/V5R` |
| fasten_screws | fasten_screws | `code_policy/fasten_screws/V5R` |
| fill_egg_holder | fill_egg_holder | `code_policy/fill_egg_holder/V6R` |
| fill_pen_holder | fill_pen_holder | `code_policy/fill_pen_holder/V6R` |
| fold_clothes | fold_clothes, fold_clothes_random | `code_policy/fold_clothes/V3R` |
| general_pickup | general_pickup | `code_policy/general_pickup/V3R` |
| hang_mugs | hang_mugs, hang_mugs_random | `code_policy/hang_mugs/V4R` |
| imitate_sorting_sequence | imitate_sorting_sequence | `code_policy/imitate_sorting_sequence/V3R` |
| insert_key | insert_key | `code_policy/insert_key/V2R` |
| insert_tubes | insert_tubes | `code_policy/insert_tubes/V2R` |
| make_kong | make_kong | `code_policy/make_kong/V2R` |
| make_toast | make_toast, make_toast_random | `code_policy/make_toast/V10R` |
| match_and_pick_from_conveyor | match_and_pick_from_conveyor | `code_policy/match_and_pick_from_conveyor/V8R` |
| organize_table | organize_table | `code_policy/organize_table/V6R` |
| pack_objects_into_box | pack_objects_into_box, pack_objects_into_box_random | `code_policy/pack_objects_into_box/V10R` |
| pick_from_conveyor_by_image | pick_from_conveyor_by_image | `code_policy/pick_from_conveyor_by_image/V9R` |
| play_stacking_toy | play_stacking_toy | `code_policy/play_stacking_toy/V2R` |
| play_tic_tac_toe | play_tic_tac_toe | `code_policy/play_tic_tac_toe/V4R` |
| play_Xylophone | play_Xylophone | `code_policy/play_Xylophone/V5R` |
| plug_in_charger | plug_in_charger | `code_policy/plug_in_charger/V1R` |
| pour_balls_into_vase | pour_balls_into_vase | `code_policy/pour_balls_into_vase/V2R` |
| pour_by_language | pour_by_language | `code_policy/pour_by_language/V4R` |
| pour_liquid_into_cup | pour_liquid_into_cup, pour_liquid_into_cup_random | `code_policy/pour_liquid_into_cup/V3R` |
| press_by_number | press_by_number | `code_policy/press_by_number/V4R` |
| push_T | push_T, push_T_random | `code_policy/push_T/V5R` |
| put_bottles_into_dustbin | put_bottles_into_dustbin | `code_policy/put_bottles_into_dustbin/V5R` |
| solve_equation | solve_equation | `code_policy/solve_equation/V4R` |
| sort_nesting_dolls_by_size | sort_nesting_dolls_by_size, sort_nesting_dolls_by_size_random | `code_policy/sort_nesting_dolls_by_size/V5R` |
| stack_blocks | stack_blocks, stack_blocks_random | `code_policy/stack_blocks/V3R` |
| stack_blocks_by_language | stack_blocks_by_language | `code_policy/stack_blocks_by_language/V2R` |
| stack_bowls | stack_bowls, stack_bowls_random | `code_policy/stack_bowls/V3R` |
| store_laptop_and_headphones | store_laptop_and_headphones, store_laptop_and_headphones_random | `code_policy/store_laptop_and_headphones/V11R` |
| store_tools_in_toolbox | store_tools_in_toolbox | `code_policy/store_tools_in_toolbox/V9R` |
| swap_blocks | swap_blocks | `code_policy/swap_blocks/V4R` |
| swap_T | swap_T | `code_policy/swap_T/V2R` |
| sweep_blocks | sweep_blocks, sweep_blocks_random | `code_policy/sweep_blocks/V8R` |

## How to run

### Requirements

- **RoboDojo Verified v1.1** (code `87c8315`, assets 2026.12.01) with Isaac Sim 5.1, installed as usual. `RD` below is its root.
  The eval client runs in this environment, as for any policy.
- **Python for the policy server**: Python 3.11 with CUDA PyTorch, numpy, scipy, opencv-python-headless and transformers 5.x
  (SAM 3 needs it). We used the Isaac Sim environment's torch 2.7.0+cu128, numpy 1.26.0, scipy 1.15.3 and
  opencv-python-headless 4.11.0.86, plus transformers 5.22.1, tokenizers 0.23.3, huggingface_hub 1.33.0 and safetensors 0.8.0
  installed with `pip install --target $LIBS` and put first on `PYTHONPATH`.
- **Python for the XPolicyLab policy server**: XPolicyLab's usual policy-server environment (websockets 14 or newer).
- **Model weights**, not in this repository:
  - SAM 3: `facebook/sam3` on Hugging Face (gated access; transformers format; we used revision
    `3c879f39826c281e95690f02c7821c4de09afae7`). `RDSK_SAM3` points to its folder.
  - Depth Anything V2 Metric Indoor Large: `depth-anything/Depth-Anything-V2-Metric-Indoor-Large-hf`, in the folder
    `$RDSK_WEIGHTS/depth_anything_v2_metric_indoor_large`. It is loaded on first use, and not every task uses it.
- **GPU**: one GPU per run holds the policy server and the simulator, about 26 GB.

### Install the adapter (once)

```bash
cp -r code_policy/align_blocks/V4R/adapter/Leap_OS_Preview $RD/XPolicyLab/policy/Leap_OS_Preview   # identical in every task folder
```

### One run

A run is one task folder, one RoboDojo task name and one seed. Example: make_toast, standard mode, seed 0. For the random mode,
use `TASK=make_toast_random` with the same folder.

```bash
REPO=/path/to/solve_robodojo; RD=/path/to/RoboDojo
SERVER_PY=/path/to/server/python; XPL_PY=/path/to/xpolicylab/python; LIBS=/path/to/transformers5/libs
CODE=$REPO/code_policy/make_toast/V10R; TASK=make_toast; SEED=0; GPU=0
PORT=21400; RD_PORT=21500   # any two free ports

# 1. policy server, started from the task's folder; wait until it prints "[rd_server] serving on 21500"
cd $CODE
CUDA_VISIBLE_DEVICES=$GPU ROBODOJO_ROOT=$RD RDSK_SAM3=/path/to/sam3 RDSK_WEIGHTS=/path/to/weights \
  PYTHONPATH=$LIBS:$RD:$RD/XPolicyLab:$CODE $SERVER_PY -u tools/server.py --port $RD_PORT --env_cfg_type arx_x5 --action_type joint --seed $SEED --warm &

# 2. XPolicyLab policy server with the Leap_OS_Preview config
cd $RD/XPolicyLab
PYTHONPATH=$RD:$RD/XPolicyLab $XPL_PY setup_policy_server.py --config_path policy/Leap_OS_Preview/deploy.yml --overrides \
  port=$PORT host=localhost bench_name=RoboDojo task_name=$TASK ckpt_name=default env_cfg_type=arx_x5 seed=$SEED action_type=joint rd_port=$RD_PORT &

# 3. RoboDojo's eval client (the one `scripts/robodojo.sh client` runs), in the Isaac Sim environment
cd $RD
bash scripts/eval_policy.sh --root_dir $RD --task_name $TASK --env_cfg_type arx_x5 --device_id $GPU \
  --policy_name Leap_OS_Preview --port $PORT --seed $SEED

# 4. stop both servers before the next run
kill %1 %2
```

Results are written to `$RD/eval_result/RoboDojo/$TASK/Leap_OS_Preview/arx_x5/`.

- Start the policy server again for every run. It loads the task scripts of the folder it is started from, so each task needs
  its own folder.
- Leave the other `RDSK_*` environment variables unset. They are development switches; the defaults are the submitted behaviour.
- Our results use seeds 0, 1 and 2 with the client's default number of episodes. A run took 0.9 hours (median) and at most
  3.8 hours on one RTX 5090.
