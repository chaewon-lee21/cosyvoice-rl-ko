#!/usr/bin/env bash
# Phase B: cache speech tokens + base-flow mel for flow-DiffRO training
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
"$PY" scripts/cache_tokens.py "$@"
