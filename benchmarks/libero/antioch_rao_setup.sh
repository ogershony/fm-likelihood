#!/bin/bash
# Set up Rao et al.'s fm-geometry (pinned lerobot 0.5.2) in a separate venv on an Antioch session.
set -e
cd /workspace/project
[ -d fmgeo ] || { tar xf fmgeo.tar && mv rrrrrrzy_fm-geometry fmgeo; }
if [ ! -x /opt/rao/bin/python ] || ! /opt/rao/bin/python -c "import lerobot" 2>/dev/null; then
  dpkg -s python3.12-dev >/dev/null 2>&1 || { apt-get update -qq && apt-get install -y -qq python3.12-dev >/dev/null; }
  uv venv /opt/rao --python 3.12 --python-preference only-managed -q
  # lerobot 0.5.2 (the repo pin) was never released; 0.5.1 is the closest published version
  uv pip install --python /opt/rao/bin/python -q -e "fmgeo[learned]" "lerobot[libero,pi]==0.5.1" "gymnasium>=0.29" "imageio>=2.31" "opencv-python>=4.8" 2>&1 | tail -3
fi
cd fmgeo
printf "PI05_LIBERO_CHECKPOINT=lerobot/pi05_libero_finetuned_v044\nFMACCEL_OUTPUT_DIR=/workspace/project/fmgeo_out\nHF_HUB_OFFLINE=0\n" > .env
/opt/rao/bin/python -c "import lerobot, libero, torch; print('lerobot', lerobot.__version__, 'torch', torch.__version__, torch.cuda.is_available())"
/opt/rao/bin/python -c "from huggingface_hub import snapshot_download; print(snapshot_download('lerobot/pi05_libero_finetuned_v044'))" 2>&1 | tail -1
df -h /workspace | tail -1
