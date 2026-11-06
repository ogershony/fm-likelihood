#!/bin/bash
# Record pi0.5 x LIBERO-all with Rao et al.'s fm-geometry (unmodified; run via rao_launch.py) on one Antioch session.
# Usage: TASKS="0 1 2" PREFIX=sA N_EP=50 bash benchmarks/libero/antioch_rao_eval.sh
set -e
cd /workspace/project
[ -d fmgeo ] || { tar xf fmgeo.tar && mv rrrrrrzy_fm-geometry fmgeo; }
[ -d /opt/hf/hub/models--google--paligemma-3b-pt-224 ] || tar xf paligemma_tok.tar -C /opt/hf
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBERO_CONFIG_PATH=/opt/libero-config HF_HOME=/opt/hf
/opt/venv/bin/python -c "import sys; sys.path.insert(0,'benchmarks/libero'); import rollout; rollout.ensure_libero_config(); from libero.libero import get_assets_path; print('assets', get_assets_path())" 2>&1 | tail -1
/opt/venv/bin/python -c "from huggingface_hub import snapshot_download; snapshot_download('lerobot/pi05_libero_finetuned_v044')" 2>&1 | tail -1
cd fmgeo
printf "PI05_LIBERO_CHECKPOINT=lerobot/pi05_libero_finetuned_v044\nFMACCEL_OUTPUT_DIR=/workspace/project/fmgeo_out\nHF_HUB_OFFLINE=1\n" > .env
export PYTHONPATH=/workspace/project/fmgeo HF_HUB_OFFLINE=1 FMACCEL_OUTPUT_DIR=/workspace/project/fmgeo_out
L=/workspace/project/benchmarks/libero/rao_launch.py
# shared run dir (same id on every session), then this session's shard into it, like cli/multigpu.py does
RUN=$(/opt/venv/bin/python -c "
import sys; sys.path.insert(0,'.')
from fmaccel.core import runs
from fmaccel.registry import get_dataset
ds = get_dataset('libero')(task_group='libero_all', task_ids=list(range(10)))
r = runs.create_run(model={'name':'pi05','checkpoint':'lerobot/pi05_libero_finetuned_v044'},
    dataset={'name':'libero','task_group':'libero_all','task_ids':list(range(10)),'run_slug':ds.run_slug},
    stage='eval', tag='rao', args={'sharded_by':'antioch sessions'})
print(r.run_id)" 2>/dev/null | tail -1)
echo "run $RUN tasks $TASKS prefix $PREFIX"
/opt/venv/bin/python $L cli/eval.py --model pi05 --dataset libero --task-group libero_all --task-ids $TASKS \
  --n-episodes ${N_EP:-50} --batch-size ${BS:-10} --record-fm --disable-compile --max-episodes-rendered 0 \
  --num-inference-steps 10 --n-action-steps 10 \
  --into-run $RUN --file-prefix ${PREFIX}_ --worker-id $PREFIX 2>&1 | grep -v -i "warn\|deprecat" | tail -${TAILN:-15}
cd /workspace/project && tar cf rao_$PREFIX.tar fmgeo_out && echo TAR_OK
