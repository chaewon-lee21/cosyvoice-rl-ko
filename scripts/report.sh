#!/usr/bin/env bash
# Rebuild <OUTPUT_DIR>/grpo/<speaker>/progress/index.html (listen to fixed sentences per training step).
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
"$PY" -m src.eval.progress_report "$@"
