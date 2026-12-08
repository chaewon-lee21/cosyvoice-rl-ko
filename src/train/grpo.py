"""Stage 3: GRPO on the CosyVoice LLM with TRL GRPOTrainer.

  policy   : HF-format CosyVoice LLM (+ optional LoRA), on DEVICE
  rollout  : src.train.rollout (HF generate, CosyVoice length/stop constraints)  [rollout_func]
  reward   : src.rewards.composite (flow+hift decode + SIM/CER/MOS/prosody/length) on REWARD_DEVICE
  loss     : TRL GRPO (clipped ratio, k3 KL to the adapter-disabled reference when beta > 0)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional

from src.backbone.hf_convert import LAYOUT_FILE
from src.backbone.policy import load_policy, lora_config, save_merged_policy
from src.config import Settings, export_framework_configs, load_settings
from src.data.loaders import build_grpo_dataset, load_references, read_prompts, resolve_chars_per_sec
from src.rewards.composite import CompositeReward
from src.train.callbacks import HeldoutEvalCallback
from src.train.common import CosyVoiceRuntime, ensure_hf_policy, grpo_merged_dir, init_logging_env, report_to, select_policy_device, set_seed, sft_merged_dir
from src.train.rollout import make_rollout_func, plan_lengths


def grpo_config(settings: Settings, max_completion_length: int, max_steps: Optional[int] = None):
    from trl import GRPOConfig

    group = settings.GRPO_GROUP_SIZE
    micro = min(group, 4)  # full-vocab (158k) logits per sequence; 8 x 300 tokens OOMs on 24 GB
    accum = group * settings.GRPO_BATCH_PROMPTS // micro
    return GRPOConfig(
        output_dir=str(settings.grpo_dir),
        seed=settings.SEED,
        learning_rate=settings.GRPO_LR,
        lr_scheduler_type="constant",
        max_steps=max_steps or settings.GRPO_STEPS,
        num_generations=group,
        per_device_train_batch_size=micro,
        gradient_accumulation_steps=accum,
        steps_per_generation=accum,
        beta=settings.GRPO_KL_BETA,
        epsilon=settings.GRPO_EPSILON,
        num_iterations=settings.GRPO_NUM_ITERATIONS,
        loss_type=settings.GRPO_LOSS_TYPE,
        temperature=settings.GRPO_TEMPERATURE,
        top_k=settings.GRPO_TOP_K,
        top_p=settings.GRPO_TOP_P,
        max_completion_length=max_completion_length,
        scale_rewards="group" if settings.REWARD_NORMALIZATION == "none" else "none",
        mask_truncated_completions=True,
        max_grad_norm=1.0,
        gradient_checkpointing=False,  # 0.5B+LoRA fits in 24 GB; checkpointing only added ~30% compute
        bf16=settings.PRECISION == "bf16",
        fp16=settings.PRECISION == "fp16",
        logging_steps=1,
        save_steps=settings.GRPO_SAVE_EVERY_STEPS,
        save_total_limit=3,
        report_to=report_to(settings),
        run_name=f"grpo-{settings.TARGET_SPEAKER_NAME}",
        remove_unused_columns=False,
        log_completions=True,
        num_completions_to_print=0,
        shuffle_dataset=True,
    )


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-steps", type=int, default=None, help="override GRPO_STEPS (smoke tests)")
    parser.add_argument("--export-llm-pt", action="store_true", help="also write a CosyVoice-format llm.pt")
    parser.add_argument("--init", choices=["auto", "base", "sft"], default="auto")
    parser.add_argument("--init-path", default=None, help="start from this merged HF policy dir (e.g. a previous GRPO run) instead of base/sft")
    parser.add_argument("--resume", action="store_true", help="continue from the last checkpoint in the GRPO output dir (raise GRPO_STEPS first)")
    args = parser.parse_args(argv)
    settings = load_settings()
    settings.assert_supported_stage()
    settings.assert_supported_framework()
    export_framework_configs(settings)
    set_seed(settings.SEED)
    init_logging_env(settings)
    device = select_policy_device(settings)

    from trl import GRPOTrainer

    # 1. decode + reward side (REWARD_DEVICE)
    runtime = CosyVoiceRuntime(settings)
    set_seed(settings.SEED)  # cosyvoice*.yaml reseeds to 1986 on load; TRL reseeds again from args.seed
    refs = load_references(settings, runtime)
    prompts = read_prompts(settings)
    chars_per_sec = resolve_chars_per_sec(settings)

    # 2. policy side (DEVICE)
    base_dir = ensure_hf_policy(settings)
    init_dir = base_dir
    if args.init == "sft" or (args.init == "auto" and settings.SFT_ENABLED):
        sft_dir = sft_merged_dir(settings)
        if (sft_dir / LAYOUT_FILE).exists():
            init_dir = sft_dir
        elif args.init == "sft":
            raise SystemExit(f"{sft_dir} does not exist; run npm run sft first")
        else:
            print(f"[grpo] WARNING: SFT_ENABLED=true but {sft_dir} is missing -> starting from the base policy")
    if args.init_path:
        init_dir = Path(args.init_path)
        if not (init_dir / "config.json").exists():
            raise SystemExit(f"--init-path {init_dir} is not a merged HF policy dir")
    print(f"[grpo] initial policy: {init_dir}")
    policy = load_policy(init_dir, settings.torch_dtype, device)
    dataset, prompt_index = build_grpo_dataset(settings, policy, refs, prompts)
    _, maxs = plan_lengths(settings, [r["n_text_tokens"] for r in dataset])
    max_completion_length = max(maxs) + 1
    print(f"[grpo] {len(dataset)} prompts x {settings.GRPO_GROUP_SIZE} rollouts; max_completion_length={max_completion_length}")

    reward = CompositeReward(settings, runtime, refs, policy, settings.GRPO_GROUP_SIZE, settings.grpo_dir, chars_per_sec)
    # fixed listening set: data/<EVAL_CUSTOM_DIR>/sentences.txt if present, else the last 4 training prompts
    sent_file = settings.path(settings.EVAL_CUSTOM_DIR) / "sentences.txt" if settings.EVAL_CUSTOM_DIR.strip() else None
    if sent_file is not None and sent_file.exists():
        listen = [l.strip() for l in sent_file.read_text(encoding="utf-8").splitlines() if l.strip() and not l.startswith("#")]
    else:
        listen = [p["text"] for p in prompts[-4:]]
    progress_dir = settings.grpo_dir / "progress"
    heldout = HeldoutEvalCallback(settings, policy, runtime, refs, listen, settings.EVAL_EVERY_STEPS, progress_dir=progress_dir)
    trainer = GRPOTrainer(
        model=policy.model,
        reward_funcs=[reward],
        args=grpo_config(settings, max_completion_length, args.max_steps),
        train_dataset=dataset,
        processing_class=policy.tokenizer,
        peft_config=lora_config(settings.GRPO_LORA_RANK) if settings.GRPO_USE_LORA else None,
        rollout_func=make_rollout_func(policy, prompt_index, settings),
        callbacks=[heldout],
    )
    heldout.attach(trainer)
    resume = args.resume and any(settings.grpo_dir.glob("checkpoint-*"))
    if args.resume and not resume:
        print(f"[grpo] --resume given but no checkpoint-* in {settings.grpo_dir}; starting fresh")
    trainer.train(resume_from_checkpoint=resume or None)

    final_dir = settings.grpo_dir / ("adapter" if settings.GRPO_USE_LORA else "final")
    trainer.save_model(str(final_dir))
    policy.model = trainer.model
    merged = save_merged_policy(policy, grpo_merged_dir(settings))
    print(f"[grpo] saved {final_dir} and merged policy {merged}")
    if (progress_dir / "progress.jsonl").exists():
        from src.eval.progress_report import build

        print(f"[grpo] listening report: {build(progress_dir)}")
    if args.export_llm_pt:
        from src.backbone.hf_convert import convert_from_hf
        from src.backbone.runtime import resolve_model_dir

        out = convert_from_hf(merged, settings.grpo_dir / "llm.grpo.pt", reference_llm_pt=resolve_model_dir(settings) / "llm.pt")
        print(f"[grpo] CosyVoice-format checkpoint: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
