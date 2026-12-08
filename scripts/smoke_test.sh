#!/usr/bin/env bash
# End-to-end smoke test (TASK §8): 1 reference clip + 5 prompts, GRPO_STEPS=2, GRPO_GROUP_SIZE=2.
# Requires the CosyVoice model directory (scripts/download_models.sh) and reward models (auto-download on first use).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
SRC_ENV="${1:-.env}"
[[ -f "$SRC_ENV" ]] || { echo "[!] $SRC_ENV not found" >&2; exit 1; }
SMOKE_ENV="$ROOT/outputs/smoke/.env.smoke"
mkdir -p "$ROOT/outputs/smoke"
grep -vE '^(TARGET_SPEAKER_NAME|PROMPT_TEXT_FILE|GRPO_STEPS|GRPO_GROUP_SIZE|GRPO_BATCH_PROMPTS|SFT_ENABLED|GRPO_MAX_NEW_TOKENS|EVAL_EVERY_STEPS|LOG_BACKEND|REWARD_DUMP_AUDIO_EVERY|OUTPUT_DIR)=' "$SRC_ENV" > "$SMOKE_ENV"
cat >> "$SMOKE_ENV" <<EOT
TARGET_SPEAKER_NAME=smoke
PROMPT_TEXT_FILE=data/prompts.example.txt
GRPO_STEPS=2
GRPO_GROUP_SIZE=2
GRPO_BATCH_PROMPTS=1
SFT_ENABLED=false
GRPO_MAX_NEW_TOKENS=200
EVAL_EVERY_STEPS=1
LOG_BACKEND=none
REWARD_DUMP_AUDIO_EVERY=1
OUTPUT_DIR=outputs/smoke/
EOT
export COSYVOICE_RL_ENV_FILE="$SMOKE_ENV"
echo "[smoke] config: $SMOKE_ENV"
scripts/prepare_data.sh
scripts/train_grpo.sh --max-steps 2
echo "[smoke] reward log:"; head -c 2000 outputs/smoke/grpo/smoke/reward_log.jsonl; echo
echo "[smoke] OK"
