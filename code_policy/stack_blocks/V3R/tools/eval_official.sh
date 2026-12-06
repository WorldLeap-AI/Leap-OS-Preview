#!/usr/bin/env bash
# The rdskills policy through RoboDojo's own eval client and websocket, nothing bypassed (the official route), for ANY task: the same
# forwarder (Leap_OS_Preview), the same server, the same command; only TASK (which env RoboDojo builds) differs. Normally run through
# eval_official.py (tasks.json entries "<task>@skills"):
#   GPU=<gpu> SEED=0 PORT=29000 TASK=general_pickup RUN=general_pickup_std_s0_V1R bash tools/eval_official.sh     (EVAL_NUM limits the episodes)
# CODE: the code folder (default: this folder; a frozen version folder for official runs). Results go to overlays/<base task>/eval_result.
set -uo pipefail
GPU=${GPU:-0}; SEED=${SEED:-0}; PORT=${PORT:-29000}; POLICY_PORT=$((PORT + 100)); TASK=${TASK:?TASK}; NUM_ENVS=${NUM_ENVS:-10}
ME=$(cd "$(dirname "$0")/.." && pwd); SK=${SK:-$ME}; CODE=${CODE:-$ME}
BASE=${BASE_TASK:-${TASK%_random}}
TASKS_ROOT=${TASKS_ROOT:-${ROBODOJO_TASKS:-tasks}}
SRC=${SRC:-$(ls -d "$TASKS_ROOT/$BASE"/RoboDojo* 2>/dev/null | head -1)}
[ -n "$SRC" ] || { echo "no RoboDojo copy for $BASE"; exit 2; }
RD=$SK/overlays/$BASE
ISAAC_VENV=${ISAAC_VENV:-${ROBODOJO_ISAAC_VENV:-venv/robodojo}}; XPL_VENV=${XPL_VENV:-${ROBODOJO_XPL_VENV:-venv/xpl}}; SERVER_LIBS=${SERVER_LIBS:-${ROBODOJO_SERVER_LIBS:-libs/sam3}}
RUN=${RUN:-rd_official_${TASK}_s${SEED}_$$}
LOGS=$SK/logs/official; mkdir -p "$LOGS"
( flock 9; SK_ADAPTER=$CODE/adapter bash "$CODE/tools/make_overlay.sh" "$SRC" "$RD" ) 9> "$SK/overlays/.lock_$BASE" || exit 3
export ROBODOJO_ROOT=$RD OMNI_KIT_ACCEPT_EULA=YES PYTHONPYCACHEPREFIX=$SK/.pycache OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
XPL_PATH=$RD:$RD/XPolicyLab
PYTHONPATH=$SERVER_LIBS:$XPL_PATH:$CODE CUDA_VISIBLE_DEVICES=$GPU "$ISAAC_VENV/bin/python" -u "$CODE/tools/server.py" --port "$POLICY_PORT" --warm > "$LOGS/${RUN}_server.log" 2>&1 &
SRV=$!
until grep -q serving "$LOGS/${RUN}_server.log"; do sleep 3; kill -0 $SRV 2>/dev/null || { echo "rd server died"; exit 2; }; done
# the XPolicyLab ws server needs websockets>=14, the Isaac venv pins 12: run it from its own small venv
(cd "$RD/XPolicyLab" && PYTHONPATH=$XPL_PATH exec "$XPL_VENV/bin/python" setup_policy_server.py --config_path policy/Leap_OS_Preview/deploy.yml --overrides \
  port="$PORT" host=localhost bench_name=RoboDojo task_name="$TASK" env_cfg_type=arx_x5 seed="$SEED" action_type=joint rd_port="$POLICY_PORT") > "$LOGS/${RUN}_ws.log" 2>&1 &
WS=$!
sleep 20
source "$ISAAC_VENV/bin/activate"
EVAL_LOG=$LOGS/${RUN}_eval.log
# the renderer never exits when it runs out of GPU memory, and memory grows at every reset: restart, RoboDojo's manifest resumes.
# The eval client gets its own process group (job control, set -m) so that it can be killed as a whole, but stays in the gpuq job's session.
set -m
for try in 1 2 3 4 5 6 7 8; do
  (cd "$RD" && ROBODOJO_RUN_ID="$RUN" PYTHONPATH=$XPL_PATH exec bash scripts/eval_policy.sh --root_dir "$RD" --task_name "$TASK" --env_cfg_type arx_x5 \
    --device_id "$GPU" --policy_name Leap_OS_Preview --port "$PORT" --seed "$SEED" --num_envs "$NUM_ENVS") >> "$EVAL_LOG" 2>&1 &
  EV=$!
  while kill -0 $EV 2>/dev/null && ! tail -c 20000 "$EVAL_LOG" | grep -qs ERROR_OUT_OF_DEVICE_MEMORY; do sleep 20; done
  if kill -0 $EV 2>/dev/null; then
    kill -9 -- -$EV 2>/dev/null
    echo "[rd_eval_official] GPU out of memory on try $try" >> "$EVAL_LOG"
    sleep 30
    continue
  fi
  wait $EV
  break
done
kill $WS $SRV 2>/dev/null
wait 2>/dev/null
echo "[rd_eval_official] $RUN done; results under $RD/eval_result/RoboDojo/$TASK/Leap_OS_Preview/arx_x5/"
