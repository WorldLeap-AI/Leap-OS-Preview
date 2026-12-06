#!/usr/bin/env bash
# Run a skills tool in-process (RoboDojo eval loop, no policy server) against a private overlay of a task's RoboDojo copy:
#   bash tools/run_inproc.sh <task> <gpu> <script> <args...>
# The overlay (overlays/<task>) is made/refreshed from the task folder's RoboDojo copy (read only; results land in the overlay).
set -uo pipefail
TASK=$1; GPU=$2; SCRIPT=$3; shift 3
SK=/root/robodojo/skills
SRC=$(ls -d /root/robodojo/tasks/$TASK/RoboDojo* 2>/dev/null | head -1)
[ -n "$SRC" ] || { echo "no RoboDojo copy for $TASK"; exit 2; }
RD=$SK/overlays/$TASK
bash $SK/tools/make_overlay.sh "$SRC" "$RD" || exit 3
source /root/envs/robodojo/bin/activate
cd "$RD"
export OMNI_KIT_ACCEPT_EULA=YES PYTHONPATH=/root/envs/sam3_libs:$RD:$RD/XPolicyLab:$SK ROBODOJO_ROOT=$RD CUDA_VISIBLE_DEVICES=$GPU ROBODOJO_RUN_ID=rdsk_$$
export PYTHONPYCACHEPREFIX=$SK/.pycache OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
exec python -u "$SK/$SCRIPT" --enable_cameras --headless --kit_args "--enable isaacsim.replicator.behavior --enable isaacsim.sensors.camera" "$@"
