#!/usr/bin/env bash
# Run a skills tool that needs a GPU but no simulator (SAM 3, depth models, offline evaluation):
#   bash tools/run_gpu.sh <gpu> <script> <args...>
set -uo pipefail
GPU=$1; SCRIPT=$2; shift 2
SK=/root/robodojo/skills
source /root/envs/robodojo/bin/activate
cd "$SK"
export PYTHONPATH=/root/envs/sam3_libs:$SK CUDA_VISIBLE_DEVICES=$GPU PYTHONPYCACHEPREFIX=$SK/.pycache OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
exec python -u "$SK/$SCRIPT" "$@"
