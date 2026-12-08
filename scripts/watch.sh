#!/usr/bin/env bash
# Live view of the current training run: step summaries only (reward / held-out / loss / errors).
# Usage: scripts/watch.sh [logfile]   (default: newest outputs/train_*.log)
cd "$(dirname "${BASH_SOURCE[0]}")/.."
LOG="${1:-$(ls -t outputs/train_*.log 2>/dev/null | head -1)}"
[[ -f "$LOG" ]] || { echo "no training log found"; exit 1; }
echo "== $LOG =="
tail -n 200 -f "$LOG" | grep --line-buffered -v "DEBUG\|Warning\|warn" \
  | grep --line-buffered -o "\[reward\].*\|\[heldout\] step=[0-9]* heldout/[^ ]* heldout/[^ ]*\|\[grpo\].*\|'loss': '[^']*'\|'kl': '[^']*'\|Error.*\|Traceback.*\|CHAIN_EXIT=.*\|\[eval\].*\|^| .*"
