#!/bin/bash
# Usage:
#   sbatch --array=0-9 benchmarks/libero/rollout.sbatch            # init states 0-19 per task
#   INITS=20-29 sbatch --array=3,7 benchmarks/libero/rollout.sbatch # top-up selected tasks
#   EXTRA=--check sbatch --array=0 benchmarks/libero/rollout.sbatch # equivalence check only
#SBATCH -A tritondroids
#SBATCH -p normal
#SBATCH --gres=rtx2080ti:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH -J libero-roll
#SBATCH -o /home/ogershony/fm-likelihood/benchmarks/libero/results/logs/%x_%A_%a.log
cd /home/ogershony/fm-likelihood
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
.venv/bin/python benchmarks/libero/rollout.py --task-id "${SLURM_ARRAY_TASK_ID}" --init-states "${INITS:-0-19}" ${EXTRA} 2>&1 \
  | grep --line-buffered -v -i "warn\|Loading weights\|Fetching\|ctypes\|FFmpeg version\|^\s*$"
exit ${PIPESTATUS[0]}
