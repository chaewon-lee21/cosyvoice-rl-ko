#!/usr/bin/env bash
# Step 4: held-out SIM / CER / MOS table for base, SFT, SFT+GRPO, best-of-N.
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
"$PY" -m src.eval.run_eval "$@"
