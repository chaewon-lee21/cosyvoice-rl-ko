#!/usr/bin/env bash
# One-shot setup on a fresh machine (after `git clone`):
#   1. uv venv (Python 3.11, torch cu128) + extras
#   2. CosyVoice source checkout at the pinned commit (+ Matcha-TTS submodule)
#   3. .env from .env.example (kept if it already exists)
#   4. pretrained CosyVoice2-0.5B + reward/eval models   (skip: --no-models)
#   5. trained weights from the GitHub release            (skip: --no-weights)
#   6. HF conversion of the base LLM + config check
# Usage: scripts/setup_env.sh [--no-models] [--no-weights] [extra ...]
#   extras: sensevoice utmosv2 onnx-gpu dnsmos   (npm run setup:full adds all of them)
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
COSYVOICE_COMMIT=074ca6dc9e80a2f424f1f74b48bdd7d3fea531cc   # tested 2026-09..10; newer upstream may break the HF conversion
MODELS=1; WEIGHTS=1; EXTRAS=(--extra dev --extra ecapa)
for a in "$@"; do
  case "$a" in
    --no-models) MODELS=0 ;;
    --no-weights) WEIGHTS=0 ;;
    *) EXTRAS+=(--extra "$a") ;;
  esac
done
command -v uv >/dev/null || { echo "[!] uv not found: curl -LsSf https://astral.sh/uv/install.sh | sh" >&2; exit 1; }
if command -v nvidia-smi >/dev/null; then
  nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader | sed 's/^/[setup] GPU /'
else
  echo "[setup] WARNING: nvidia-smi not found — an NVIDIA GPU and driver are required (verified with driver 550.144)" >&2
fi

# uv-managed CPython ships its headers; a distro python without python3.11-dev cannot build pyworld (needed by CosyVoice)
export UV_PYTHON_PREFERENCE="${UV_PYTHON_PREFERENCE:-only-managed}"
echo "[setup] 1/6 uv sync ${EXTRAS[*]}"
uv sync "${EXTRAS[@]}"

echo "[setup] 2/6 CosyVoice @ ${COSYVOICE_COMMIT:0:10}"
if [[ ! -d third_party/CosyVoice/.git ]]; then
  git clone https://github.com/FunAudioLLM/CosyVoice.git third_party/CosyVoice
fi
(cd third_party/CosyVoice && git fetch -q origin "$COSYVOICE_COMMIT" 2>/dev/null || true
 git checkout -q "$COSYVOICE_COMMIT" && git submodule update --init --recursive -q)

echo "[setup] 3/6 .env"
if [[ -f .env ]]; then echo "[setup]   .env exists — kept"; else cp .env.example .env; echo "[setup]   created .env from .env.example"; fi

if (( MODELS )); then
  echo "[setup] 4/6 pretrained models (CosyVoice2-0.5B ~4.6 GB, Whisper-large-v3, SV models)"
  .venv/bin/python -m src.data.download --yes --rewards
else
  echo "[setup] 4/6 skipped (--no-models)"
fi

if (( WEIGHTS )); then
  echo "[setup] 5/6 trained weights (GitHub release)"
  scripts/fetch_weights.sh
else
  echo "[setup] 5/6 skipped (--no-weights)"
fi

echo "[setup] 6/6 config check + base HF conversion"
.venv/bin/python -m src.config --export
if (( MODELS )); then
  source scripts/_common.sh
  CUDA_VISIBLE_DEVICES= "$PY" -c "from src.config import load_settings; from src.train.common import ensure_hf_policy; print('[setup]   base HF policy:', ensure_hf_policy(load_settings()))"
fi
cat <<MSG
[setup] done.
  웹 화면   : scripts/webui.sh          (http://<host>:7860)
  합성      : scripts/tts.sh --ref voice.wav --ref-lang ko --text "안녕하세요" --out out/
  학습      : README 의 "학습" 절 참고
MSG
