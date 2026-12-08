#!/usr/bin/env bash
# Step 2 (optional, SFT_ENABLED=true): target-speaker LoRA SFT with TRL SFTTrainer.
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
"$PY" -m src.train.sft_lora "$@"
