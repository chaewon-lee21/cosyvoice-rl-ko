"""Explicit model downloads (scripts/download_models.sh / `npm run download*`).

Nothing downloads implicitly elsewhere: training/eval fail with a clear message when the CosyVoice
model dir is missing.  Reward/eval models are fetched by their libraries on first use unless
prefetched here with --rewards.
"""
from __future__ import annotations

import argparse
import sys
from typing import Optional

from src.config import load_settings

COSYVOICE_HF_IDS = {2: "FunAudioLLM/CosyVoice2-0.5B", 3: "FunAudioLLM/Fun-CosyVoice3-0.5B-2512"}  # verified 2026-09-10


def build_plan(settings, rewards: bool) -> list[tuple[str, str, Optional[str]]]:
    """(label, repo_id, local_dir | None (= HF cache) | 'utmosv2')."""
    plan = []
    target = settings.path(settings.COSYVOICE_MODEL_PATH)
    if (target / f"cosyvoice{settings.COSYVOICE_VERSION}.yaml").exists():
        print(f"[download] CosyVoice{settings.COSYVOICE_VERSION} already present at {target}")
    else:
        plan.append((f"CosyVoice{settings.COSYVOICE_VERSION} (several GB)", COSYVOICE_HF_IDS[settings.COSYVOICE_VERSION], str(target)))
    if rewards:
        sv = set(settings.sim_models) | {settings.EVAL_SV_MODEL_HELDOUT}
        if "wavlm_sv" in sv:
            plan.append(("WavLM-SV", settings.SV_WAVLM_MODEL_ID, None))
        if "ecapa" in sv:
            plan.append(("ECAPA-TDNN", settings.SV_ECAPA_MODEL_ID, None))
        if settings.REWARD_CER_ASR == "whisper_large_v3":
            plan.append(("Whisper large-v3 (~3 GB)", settings.ASR_WHISPER_MODEL_ID, None))
        else:
            plan.append(("SenseVoiceSmall", settings.ASR_SENSEVOICE_MODEL_ID, None))
        if settings.REWARD_MOS_ENABLED and settings.REWARD_MOS_MODEL == "utmosv2":
            plan.append(("UTMOSv2 weights (via utmosv2 package, needs `wget`)", "sarulab-speech/UTMOSv2", "utmosv2"))
    return plan


def confirm(prompt: str) -> bool:
    if not sys.stdin.isatty():
        print(f"{prompt} — stdin is not a terminal; re-run with --yes (npm run download:yes) to skip the prompt")
        return False
    try:
        return input(f"{prompt} [y/N] ").strip().lower() == "y"
    except EOFError:
        print("\naborted (no input)")
        return False


def run(plan) -> None:
    from huggingface_hub import snapshot_download

    for label, repo, local in plan:
        print(f"[download] {label} ...")
        if local == "utmosv2":
            try:
                import utmosv2

                utmosv2.create_model(pretrained=True, device="cpu")
            except ImportError:
                print("  utmosv2 not installed (scripts/setup_env.sh utmosv2); skipped")
            continue
        if local:
            snapshot_download(repo, local_dir=local)
        else:
            snapshot_download(repo)
    print("[download] done")


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Download the CosyVoice model (and optionally reward models).")
    parser.add_argument("--yes", action="store_true", help="do not ask for confirmation")
    parser.add_argument("--rewards", action="store_true", help="also prefetch the reward/eval models named in .env")
    parser.add_argument("--dry-run", action="store_true", help="print the plan and exit")
    args = parser.parse_args(argv)
    settings = load_settings()
    plan = build_plan(settings, args.rewards)
    if not plan:
        print("[download] nothing to do")
        return 0
    print("[download] plan:")
    for label, repo, local in plan:
        dest = f" -> {local}" if local and local != "utmosv2" else " -> HF cache"
        print(f"  - {label}: {repo}{dest}")
    if args.dry_run:
        return 0
    if not args.yes and not confirm("Proceed with the download?"):
        print("aborted")
        return 1
    run(plan)
    return 0


if __name__ == "__main__":
    sys.exit(main())
