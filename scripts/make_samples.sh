#!/usr/bin/env bash
# Demo sample pack for the trained model (see scripts/make_samples.py)
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
"$PY" scripts/make_samples.py "$@"
