#!/usr/bin/env bash
# Phase A gate: mel -> adapter -> CAM++ vs wav -> fbank -> CAM++ (see scripts/verify_mel_sv.py)
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
"$PY" scripts/verify_mel_sv.py "$@"
