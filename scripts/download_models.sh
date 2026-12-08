#!/usr/bin/env bash
# Model downloads (see src/data/download.py). Options: --yes  --rewards  --dry-run
#   scripts/download_models.sh              # CosyVoice model, asks for confirmation (several GB)
#   scripts/download_models.sh --yes --rewards   # no prompt, also prefetch reward/eval models
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
"$PY" -m src.data.download "$@"
