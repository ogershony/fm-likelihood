#!/bin/bash
# Runs the two stalled Slurm jobs inside one Antioch session (one GPU, shared):
#   sig-extra   = signals_extra.sbatch  (offline, exploration data uploaded to results/)
#   goal-pilot  = rollout.sbatch with INITS=0-4 --suite libero_goal --mode signals --batch 5, tasks 0-9, 4 at a time
# Logs: benchmarks/libero/results/logs/{sig-extra,goal-pilot_<task>}_antioch.log
cd /workspace/project
L=benchmarks/libero/results/logs; mkdir -p $L
export MUJOCO_EGL_DEVICE_ID=${MUJOCO_EGL_DEVICE_ID:-0}
# Fetch LIBERO assets once before the parallel rollouts (otherwise 4 processes download into the same place).
python -c "import sys; sys.path.insert(0,'benchmarks/libero'); import rollout; rollout.ensure_libero_config(); from libero.libero import get_assets_path; print('assets', get_assets_path())" 2>&1 | tail -2
F='warn\|Loading weights\|Fetching\|ctypes\|FFmpeg version\|^\s*$'
( python benchmarks/libero/signals_extra.py 2>&1 | grep --line-buffered -v -i "$F" > $L/sig-extra_antioch.log; echo "exit ${PIPESTATUS[0]}" >> $L/sig-extra_antioch.log ) &
seq 0 9 | xargs -P 4 -I{} bash -c "python benchmarks/libero/rollout.py --task-id {} --init-states 0-4 --suite libero_goal --mode signals --batch 5 --out benchmarks/libero/results_goal_pilot 2>&1 | grep --line-buffered -v -i '$F' > $L/goal-pilot_{}_antioch.log; echo \"exit \${PIPESTATUS[0]}\" >> $L/goal-pilot_{}_antioch.log"
wait
echo ALL DONE
