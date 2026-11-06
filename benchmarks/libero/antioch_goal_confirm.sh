#!/bin/bash
# Pre-registered libero_goal confirmation run (PREREGISTRATION_goal.md): tasks 0-9, inits 5-49, then the
# offline signals_extra pass on the same data (secondary). Output: benchmarks/libero/results_goal_confirm/
cd /workspace/project
OUT=benchmarks/libero/results_goal_confirm; L=$OUT/logs; mkdir -p $L
export MUJOCO_EGL_DEVICE_ID=${MUJOCO_EGL_DEVICE_ID:-0}
python -c "import sys; sys.path.insert(0,'benchmarks/libero'); import rollout; rollout.ensure_libero_config(); from libero.libero import get_assets_path; print('assets', get_assets_path())" 2>&1 | tail -1
F='warn\|Loading weights\|Fetching\|ctypes\|FFmpeg version\|^\s*$'
seq 0 9 | xargs -P ${PAR:-5} -I{} bash -c "python benchmarks/libero/rollout.py --task-id {} --init-states 5-49 --suite libero_goal --mode signals --batch 15 --seed 0 --out $OUT 2>&1 | grep --line-buffered -v -i '$F' > $L/task{}.log; echo \"exit \${PIPESTATUS[0]}\" >> $L/task{}.log"
grep -H exit $L/task*.log
python benchmarks/libero/signals_extra.py --src $OUT --out $OUT 2>&1 | grep --line-buffered -v -i "$F" > $L/sig-extra.log; echo "exit ${PIPESTATUS[0]}" >> $L/sig-extra.log
tail -2 $L/sig-extra.log
echo ALL DONE
