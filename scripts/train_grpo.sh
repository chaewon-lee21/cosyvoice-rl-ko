#!/usr/bin/env bash
# Step 3: GRPO with TRL GRPOTrainer (custom rollout + composite audio reward).
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
"$PY" -m src.train.grpo "$@"
