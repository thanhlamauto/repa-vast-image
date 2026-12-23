FROM vastai/pytorch:cuda-13.0.3-auto

ENV REPA_PREBAKED_IMAGE=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HUB_DISABLE_TELEMETRY=1 \
    DEBIAN_FRONTEND=noninteractive

# 1. Lightweight system tools (keep Vast.ai base SSH/Jupyter/entrypoint untouched)
RUN apt-get update -qq && \
    apt-get install -y -qq --no-install-recommends \
      aria2 git curl ca-certificates python3-venv && \
    rm -rf /var/lib/apt/lists/*

# 2. Pinned upstream repositories
RUN mkdir -p /opt/repos /opt/adm && \
    git clone -q https://github.com/sihyun-yu/REPA.git /opt/repos/REPA && \
    git -C /opt/repos/REPA checkout -q 67f714503e3892f993844aab088ffc5791c92613 && \
    git clone -q https://github.com/openai/guided-diffusion.git /opt/repos/guided-diffusion && \
    git -C /opt/repos/guided-diffusion checkout -q 22e0df8183507e13a7813f8d38d51b072ca1e67c

# 3. Pre-install Python packages into Vast's main PyTorch environment
RUN set -eux; \
    PYBIN=""; \
    for cand in /venv/main/bin/python /opt/conda/bin/python /usr/local/bin/python3 "$(command -v python3)"; do \
      if [ -x "$cand" ] && "$cand" -c "import torch" >/dev/null 2>&1; then \
        PYBIN="$cand"; \
        break; \
      fi; \
    done; \
    test -n "$PYBIN"; \
    echo "$PYBIN" > /opt/repa_pybin.txt; \
    "$PYBIN" -m pip install --no-cache-dir -q \
      "timm>=1.0.9" \
      "diffusers>=0.30.0" \
      "huggingface_hub>=0.25.0" \
      "hf_transfer" \
      "safetensors" \
      "scikit-learn" \
      "wandb" \
      "requests" \
      "pillow" \
      "scipy" \
      "webdataset" \
      "matplotlib" \
      "tqdm" \
      "einops" \
      "open_clip_torch" \
      "ftfy" \
      "regex"; \
    rm -rf /root/.cache/pip

# 4. Isolated /opt/venv-adm for TensorFlow ADM FID evaluator (numpy<2)
RUN set -eux; \
    if command -v uv >/dev/null 2>&1; then \
      (uv venv --python 3.11 /opt/venv-adm || uv venv /opt/venv-adm); \
      (uv pip install --no-cache --python /opt/venv-adm/bin/python \
        "tensorflow[and-cuda]>=2.18,<2.20" "scipy" "numpy<2" "requests" "tqdm" "pillow" \
      || uv pip install --no-cache --python /opt/venv-adm/bin/python \
        "tensorflow>=2.16,<2.20" "scipy" "numpy<2" "requests" "tqdm" "pillow"); \
      rm -rf /root/.cache/uv; \
    else \
      PY311="$(command -v python3.11 || command -v python3)"; \
      "$PY311" -m venv /opt/venv-adm; \
      /opt/venv-adm/bin/pip install --no-cache-dir -q --upgrade pip; \
      (/opt/venv-adm/bin/pip install --no-cache-dir -q \
        "tensorflow[and-cuda]>=2.18,<2.20" "scipy" "numpy<2" "requests" "tqdm" "pillow" \
      || /opt/venv-adm/bin/pip install --no-cache-dir -q \
        "tensorflow>=2.16,<2.20" "scipy" "numpy<2" "requests" "tqdm" "pillow"); \
      rm -rf /root/.cache/pip; \
    fi

# 5. Pre-bake ADM Inception graph (~95 MB) and verify SHA-256
RUN curl -4 --http1.1 -sSLf --retry 5 -o /opt/adm/classify_image_graph_def.pb \
      "https://openaipublic.blob.core.windows.net/diffusion/jul-2021/ref_batches/classify_image_graph_def.pb" && \
    echo "009d6814d1bc560d4e7b236e170e9b2d5ca6f4b57bd8037f6db05776204415c6  /opt/adm/classify_image_graph_def.pb" | sha256sum -c -

# 6. Verify both environments, tools, repos, and write manifest
RUN set -eux; \
    PYBIN="$(cat /opt/repa_pybin.txt)"; \
    aria2c --version | head -n 1; \
    test -f /opt/repos/REPA/models/sit.py; \
    test -f /opt/repos/guided-diffusion/evaluations/evaluator.py; \
    test -f /opt/adm/classify_image_graph_def.pb; \
    "$PYBIN" - <<'PY'
import json, subprocess, sys
import torch, timm, diffusers, huggingface_hub, safetensors, sklearn, wandb, scipy, PIL, webdataset, open_clip, einops, matplotlib, tqdm, requests, ftfy, regex, hf_transfer
repa_sha = subprocess.check_output(["git", "-C", "/opt/repos/REPA", "rev-parse", "HEAD"], text=True).strip()
gd_sha = subprocess.check_output(["git", "-C", "/opt/repos/guided-diffusion", "rev-parse", "HEAD"], text=True).strip()
adm_info = subprocess.check_output([
    "/opt/venv-adm/bin/python", "-c",
    "import json, tensorflow as tf, numpy as np, scipy; "
    "assert int(np.__version__.split('.')[0]) < 2, np.__version__; "
    "print(json.dumps({'tf': tf.__version__, 'numpy': np.__version__, 'scipy': scipy.__version__}))"
], text=True).strip()
manifest = {
    "base_image": "vastai/pytorch:cuda-13.0.3-auto",
    "pybin": sys.executable,
    "python": sys.version.split()[0],
    "torch": torch.__version__,
    "timm": timm.__version__,
    "diffusers": diffusers.__version__,
    "huggingface_hub": huggingface_hub.__version__,
    "open_clip": open_clip.__version__,
    "adm_venv": json.loads(adm_info),
    "repa_sha": repa_sha,
    "guided_diffusion_sha": gd_sha,
    "adm_pb_sha256": "009d6814d1bc560d4e7b236e170e9b2d5ca6f4b57bd8037f6db05776204415c6",
}
with open("/opt/repa_image_manifest.json", "w") as f:
    json.dump(manifest, f, indent=2)
print("IMAGE_VERIFY_OK", json.dumps(manifest))
PY
