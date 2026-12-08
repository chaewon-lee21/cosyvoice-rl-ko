"""Stage 2: target-speaker LoRA SFT on the HF-format CosyVoice LLM with TRL's SFTTrainer.

Dataset rows are prompt/completion strings (see src.data.loaders.build_sft_dataset); loss is
computed on the completion (speech tokens + <|eos1|>) only.  The merged model is written to
<OUTPUT_DIR>/sft/<speaker>/merged and becomes the GRPO initial policy when SFT_ENABLED=true.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Optional

from src.backbone.policy import load_policy, lora_config, save_merged_policy
from src.config import export_framework_configs, load_settings
from src.data.loaders import build_sft_dataset, read_manifest
from src.train.common import CosyVoiceRuntime, ensure_hf_policy, init_logging_env, report_to, select_policy_device, set_seed, sft_merged_dir


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-steps", type=int, default=None, help="override SFT_STEPS (smoke tests)")
    parser.add_argument("--init-path", default=None, help="start from this merged HF policy (default: base HF conversion)")
    args = parser.parse_args(argv)
    settings = load_settings()
    if not settings.SFT_ENABLED:
        print("[sft] SFT_ENABLED=false; nothing to do")
        return 0
    export_framework_configs(settings)
    set_seed(settings.SEED)
    init_logging_env(settings)
    device = select_policy_device(settings)

    from trl import SFTConfig, SFTTrainer

    runtime = CosyVoiceRuntime(settings)
    hf_dir = Path(args.init_path) if args.init_path else ensure_hf_policy(settings)
    policy = load_policy(hf_dir, settings.torch_dtype, device)
    print(f"[sft] initial policy: {hf_dir}")
    refs = read_manifest(settings.reference_manifest)
    speaker = read_manifest(settings.speaker_manifest) if settings.speaker_manifest.exists() else []
    targets = speaker if speaker else refs
    pool = speaker + refs
    dataset = build_sft_dataset(settings, policy, runtime, targets, pool)
    print(f"[sft] {len(dataset)} prompt/completion pairs from {len(targets)} target clips")

    cfg = SFTConfig(
        output_dir=str(settings.sft_dir),
        seed=settings.SEED,
        learning_rate=settings.SFT_LR,
        max_steps=args.max_steps or settings.SFT_STEPS,
        per_device_train_batch_size=settings.SFT_BATCH_SIZE,
        gradient_accumulation_steps=settings.SFT_GRAD_ACCUM,
        max_length=settings.SFT_MAX_LENGTH,
        completion_only_loss=True,
        bf16=settings.PRECISION == "bf16",
        fp16=settings.PRECISION == "fp16",
        gradient_checkpointing=True,
        lr_scheduler_type="cosine",
        warmup_steps=max(1, int(0.05 * (args.max_steps or settings.SFT_STEPS))),  # TRL 1.13 dropped warmup_ratio
        logging_steps=10,
        save_steps=max(50, (args.max_steps or settings.SFT_STEPS) // 4),
        save_total_limit=2,
        report_to=report_to(settings),
        run_name=f"sft-{settings.TARGET_SPEAKER_NAME}",
        remove_unused_columns=True,
        dataset_kwargs={"skip_prepare_dataset": False},
    )
    trainer = SFTTrainer(
        model=policy.model,
        args=cfg,
        train_dataset=dataset,
        processing_class=policy.tokenizer,
        peft_config=lora_config(settings.SFT_LORA_RANK),
    )
    trainer.train()
    adapter_dir = settings.sft_dir / "adapter"
    trainer.save_model(str(adapter_dir))
    policy.model = trainer.model
    out = save_merged_policy(policy, sft_merged_dir(settings))
    print(f"[sft] adapter -> {adapter_dir}\n[sft] merged policy -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
