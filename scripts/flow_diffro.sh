#!/usr/bin/env bash
# Phase B/C: flow LoRA DiffRO training (src/train/flow_diffro.py)
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
"$PY" -m src.train.flow_diffro "$@"
