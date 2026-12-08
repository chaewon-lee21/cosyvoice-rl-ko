#!/usr/bin/env bash
# Shared preamble: run from repo root, activate .venv, expose CosyVoice + Matcha on PYTHONPATH, validate .env.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
if [[ ! -x .venv/bin/python ]]; then
  echo "[!] .venv missing — run scripts/setup_env.sh first" >&2
  exit 1
fi
PY=".venv/bin/python"
ENV_FILE="${COSYVOICE_RL_ENV_FILE:-$ROOT/.env}"
if [[ ! -f "$ENV_FILE" ]]; then
  echo "[!] $ENV_FILE not found — cp .env.example .env and fill it in" >&2
  exit 1
fi
COSY_DIR="$(grep -E '^COSYVOICE_REPO_DIR=' "$ENV_FILE" | head -1 | cut -d= -f2 | sed 's/[[:space:]]*#.*//' | xargs)"
COSY_DIR="${COSY_DIR:-third_party/CosyVoice}"
export PYTHONPATH="$ROOT:$ROOT/$COSY_DIR:$ROOT/$COSY_DIR/third_party/Matcha-TTS${PYTHONPATH:+:$PYTHONPATH}"
# Physical GPUs from .env -> CUDA_VISIBLE_DEVICES (policy GPU first so the Trainer's cuda:0 is it)
if [[ -z "${CUDA_VISIBLE_DEVICES+x}" ]]; then
  envval() { grep -E "^$1=" "$ENV_FILE" | head -1 | cut -d= -f2- | sed 's/[[:space:]]*#.*//' | xargs; }
  P="$(envval DEVICE)"; R="$(envval REWARD_DEVICE)"
  if [[ "$P" == cuda:* ]]; then
    VIS="${P#cuda:}"
    [[ "$R" == cuda:* && "${R#cuda:}" != "$VIS" ]] && VIS="$VIS,${R#cuda:}"
    export CUDA_VISIBLE_DEVICES="$VIS"
  fi
fi
export TOKENIZERS_PARALLELISM=false
export TRL_EXPERIMENTAL_SILENCE=1
"$PY" -m src.config --export

# pyarrow's bundled jemalloc background thread segfaulted intermittently (libarrow jemalloc_bg_thd,
# seen 2026-10-06 when torch + whisper + speechbrain + pyarrow share a process); disable it.
export JE_ARROW_MALLOC_CONF="${JE_ARROW_MALLOC_CONF:-background_thread:false}"
