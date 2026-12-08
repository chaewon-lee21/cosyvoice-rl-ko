#!/usr/bin/env bash
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
"$PY" scripts/cache_sft_flow.py "$@"
