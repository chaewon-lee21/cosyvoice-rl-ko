#!/usr/bin/env bash
# Synthesise with any reference voice (see scripts/tts.py)
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
"$(dirname "${BASH_SOURCE[0]}")/fetch_weights.sh" || echo "[!] could not fetch trained weights (network / release access?) - continuing with what is on disk" >&2
"$PY" scripts/tts.py "$@"
