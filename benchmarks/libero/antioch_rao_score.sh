#!/bin/bash
# Merge shards (their sharding.merge_*), then their geometry + failure_detection scoring (accel), then our controls.
set -e
cd /workspace/project/fmgeo
export PYTHONPATH=/workspace/project/fmgeo FMACCEL_OUTPUT_DIR=/workspace/project/fmgeo_out HF_HUB_OFFLINE=1 MPLBACKEND=Agg
L=/workspace/project/benchmarks/libero/rao_launch.py
RD=$(ls -d /workspace/project/fmgeo_out/runs/*rao); RID=$(basename $RD)
/opt/venv/bin/python - <<PY
import json, sys; sys.path.insert(0, ".")
from pathlib import Path
from fmaccel.core import sharding, runs
rd = Path("$RD")
m = sharding.merge_eval_info(sorted((rd / "eval").glob("eval_info_s*.json")))
(rd / "eval" / "eval_info.json").write_text(json.dumps(m, indent=1))
mm = sharding.merge_fm_manifests(sorted((rd / "fm").glob("manifest_s*.json")))
(rd / "fm" / "manifest.json").write_text(json.dumps(mm, indent=1, default=str))
runs.resolve_run(str(rd)).record_stage("eval", {"overall": m["overall"], "sharded": "antioch sA+sB"})
print("overall", m["overall"]); print({g: (v["n_episodes"], round(v["pc_success"], 1)) for g, v in m["per_group"].items()})
print(len(mm["rollouts"]), "rollout files")
PY
/opt/venv/bin/python $L cli/geometry.py --run $RD 2>&1 | grep -v -i "warn\|ro[0-9]*:" | tail -3
CELL=pi05:libero_all_rerun
/opt/venv/bin/python $L experiments/failure_detection.py --register-cell $CELL:$RID:10:eval_info score --cell $CELL \
   --detectors accel,straightness --repeats 5 --device cuda 2>&1 | grep -v -i "warn\|legend" | grep -E "labels|eps|CUSUM" | tail -20
/opt/venv/bin/python $L experiments/failure_detection.py --register-cell $CELL:$RID:10:eval_info aggregate 2>&1 | grep -v -i warn | tail -3
REP=$(ls -d /workspace/project/fmgeo_out/failure_detection/repeats/k32/repeat_00/*rerun* | head -1); echo "scored: $REP"
/opt/venv/bin/python /workspace/project/benchmarks/libero/rao_controls.py --repo /workspace/project/fmgeo --scored $REP \
   --out /workspace/project/rao_controls_pi05.json 2>&1 | grep -v -i warn
cd /workspace/project && tar cf rao_results.tar rao_controls_pi05.json fmgeo_out/failure_detection fmgeo_out/runs/$RID/eval fmgeo_out/runs/$RID/run.json fmgeo_out/runs/$RID/chunk_geometry && echo TAR_OK
