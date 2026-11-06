FROM antioch-engine/base
# fm-likelihood LIBERO benchmarks (smolvla_libero + hf-libero/robosuite, MuJoCo EGL rendering).
# Python deps are the exact freeze of the cluster .venv (antioch/requirements.txt).
ENV ANTIOCH_PROJECT_DIR=/workspace/project \
    DEBIAN_FRONTEND=noninteractive \
    PATH=/opt/venv/bin:/root/.local/bin:$PATH \
    VIRTUAL_ENV=/opt/venv \
    UV_LINK_MODE=copy \
    MUJOCO_GL=egl PYOPENGL_PLATFORM=egl \
    LIBERO_CONFIG_PATH=/opt/libero-config \
    PYTHONPATH=/workspace/project/src \
    HF_HOME=/opt/hf
RUN apt-get update -y && apt-get install -y --no-install-recommends \
      git curl ca-certificates cmake build-essential ffmpeg \
      libegl1 libgl1 libgles2 libglvnd0 libglib2.0-0 libosmesa6 \
    && rm -rf /var/lib/apt/lists/*
RUN curl -LsSf https://astral.sh/uv/install.sh | sh && uv venv --python 3.12 /opt/venv
COPY antioch/requirements.txt /tmp/requirements.txt
RUN uv pip install --python /opt/venv/bin/python -r /tmp/requirements.txt
# Bake the policy weights (and its VLM backbone) into the image so sessions do not re-download them.
RUN python -c "from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy; SmolVLAPolicy.from_pretrained('lerobot/smolvla_libero')"
WORKDIR /workspace/project
