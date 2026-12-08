#!/usr/bin/env bash
# Download the trained weights (GitHub release assets) into weights/, where scripts/tts.py expects them.
#   weights/lm_ko_grpo3000/      merged HF policy: CosyVoice2-0.5B LM + Korean GRPO LoRA (3000 steps)
#   weights/flow_lora_diffro.pt  flow LoRA (DiffRO, 2000 steps)
#   weights/flow_merged.pt       the same LoRA folded into the stock flow.pt (drop-in replacement)
# An asset already on disk is skipped, so this is safe to call on every launch.
# Uses `gh` when it is installed and logged in (needed while the repository is private), otherwise plain HTTPS.
# Override the source with WEIGHTS_REPO=<owner>/<repo> and WEIGHTS_TAG=<tag>.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; cd "$ROOT"
TAG="${WEIGHTS_TAG:-weights-v1}"
REPO="${WEIGHTS_REPO:-$(git remote get-url origin 2>/dev/null | sed -E 's#(git@github.com:|https://github.com/)##; s#\.git$##')}"
if [[ -f weights/lm_ko_grpo3000/model.safetensors && -f weights/flow_lora_diffro.pt && -f weights/flow_merged.pt ]]; then echo "[weights] all installed"; exit 0; fi
[[ -n "$REPO" ]] || { echo "[!] cannot tell which GitHub repository holds the weights: set WEIGHTS_REPO=<owner>/<repo>" >&2; exit 1; }
mkdir -p weights

fetch() {  # fetch <asset> -> stdout
  if command -v gh >/dev/null && gh auth status >/dev/null 2>&1; then
    gh release download "$TAG" -R "$REPO" -p "$1" -O -
  else
    curl -fL --retry 3 "https://github.com/$REPO/releases/download/$TAG/$1"
  fi
}

if [[ -f weights/lm_ko_grpo3000/model.safetensors ]]; then echo "[weights] lm_ko_grpo3000 already installed"; else
  echo "[weights] downloading lm_ko_grpo3000.tar from $REPO@$TAG"
  fetch lm_ko_grpo3000.tar | tar -xf - -C weights || { rm -rf weights/lm_ko_grpo3000; echo "[!] lm_ko_grpo3000.tar: download failed" >&2; exit 1; }
fi
for a in flow_lora_diffro.pt flow_merged.pt; do
  if [[ -f "weights/$a" ]]; then echo "[weights] $a already installed"; continue; fi
  echo "[weights] downloading $a from $REPO@$TAG"
  fetch "$a" > "weights/$a.part" || { rm -f "weights/$a.part"; echo "[!] $a: download failed" >&2; exit 1; }
  mv "weights/$a.part" "weights/$a"
done
echo "[weights] done"
