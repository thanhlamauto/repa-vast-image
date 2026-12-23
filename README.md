# repa-vast-image

Pre-baked Vast.ai Docker image (`ghcr.io/thanhlamauto/repa-vast:latest` / `:cuda13.0-v1`) built on `vastai/pytorch:cuda-13.0.3-auto` (`linux/amd64`, supports RTX 4090 & RTX 5090 `sm_120`).

## Pre-baked contents
- Base: `vastai/pytorch:cuda-13.0.3-auto` (keeps Vast.ai SSH/Jupyter/entrypoint intact)
- Tools: `aria2`, `git`, `curl`, `ca-certificates`, `python3-venv`
- Main PyTorch env (auto-detected into `/opt/repa_pybin.txt`): `timm`, `diffusers`, `huggingface_hub`, `hf_transfer`, `safetensors`, `scikit-learn`, `wandb`, `requests`, `pillow`, `scipy`, `webdataset`, `matplotlib`, `tqdm`, `einops`, `open_clip_torch`, `ftfy`, `regex`
- Isolated ADM TensorFlow env: `/opt/venv-adm` (`tensorflow[and-cuda]>=2.18,<2.20` with fallback to `tensorflow>=2.16,<2.20`, `scipy`, `numpy<2`, `requests`, `tqdm`, `pillow`)
- Pinned repos:
  - `/opt/repos/REPA` @ `67f714503e3892f993844aab088ffc5791c92613`
  - `/opt/repos/guided-diffusion` @ `22e0df8183507e13a7813f8d38d51b072ca1e67c`
- Pre-baked ADM Inception graph: `/opt/adm/classify_image_graph_def.pb` (SHA-256 verified)
- Version manifest: `/opt/repa_image_manifest.json`

## Usage with Vast.ai CLI
```bash
vastai create instance <OFFER_ID> \
  --image ghcr.io/thanhlamauto/repa-vast:latest \
  --ssh --direct \
  --disk 180 \
  --label my_run \
  --cancel-unavail --raw
```
