#!/bin/bash
# Full data collection for one suite: rollouts (signals mode, all 10 tasks) + signals_extra + signals_extra2.
# Usage: SUITE=libero_spatial INITS=0-49 OUT=benchmarks/libero/results_spatial benchmarks/libero/antioch_suite.sh
cd /workspace/project
OUT=${OUT:?}; L=$OUT/logs; mkdir -p $L
export MUJOCO_EGL_DEVICE_ID=${MUJOCO_EGL_DEVICE_ID:-0}
python -c "import sys; sys.path.insert(0,'benchmarks/libero'); import rollout; rollout.ensure_libero_config(); from libero.libero import get_assets_path; print('assets', get_assets_path())" 2>&1 | tail -1
F='warn\|Loading weights\|Fetching\|ctypes\|FFmpeg version\|^\s*$'
seq 0 9 | xargs -P ${PAR:-5} -I{} bash -c "python benchmarks/libero/rollout.py --task-id {} --init-states ${INITS:-0-49} --suite $SUITE --mode signals --batch 15 --seed 0 --out $OUT 2>&1 | grep --line-buffered -v -i '$F' > $L/task{}.log; echo \"exit \${PIPESTATUS[0]}\" >> $L/task{}.log"
grep -H exit $L/task*.log
python benchmarks/libero/signals_extra.py --src $OUT --out $OUT 2>&1 | grep -v -i "$F" > $L/sig-extra.log; echo "exit ${PIPESTATUS[0]}" >> $L/sig-extra.log
python benchmarks/libero/signals_extra.py --out $OUT --merge-only >> $L/sig-extra.log 2>&1
python benchmarks/libero/signals_extra2.py --src $OUT --out $OUT 2>&1 | grep -v -i "$F" > $L/sig-extra2.log; echo "exit ${PIPESTATUS[0]}" >> $L/sig-extra2.log
tail -1 $L/sig-extra.log $L/sig-extra2.log
cd benchmarks/libero && tar cf /workspace/project/$(basename $OUT).tar $(basename $OUT) && echo TAR_OK
