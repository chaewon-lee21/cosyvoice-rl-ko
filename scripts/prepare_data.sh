#!/usr/bin/env bash
# Step 1: clean reference/speaker clips, resolve transcripts, validate prompts, calibrate length model.
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
"$PY" -m src.data.prepare "$@"
