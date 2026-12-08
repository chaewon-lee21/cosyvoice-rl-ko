"""Shared helpers for the training entry points."""
from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch

from src.backbone.hf_convert import LAYOUT_FILE, convert_to_hf
from src.backbone.runtime import CosyVoiceRuntime, resolve_model_dir
from src.config import Settings


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def select_policy_device(settings: Settings) -> str:
    dev = settings.policy_device
    if dev.startswith("cuda") and torch.cuda.is_available():
        if ":" in dev:
            idx = int(dev.split(":")[1])
            if idx != 0:  # HF Trainer/accelerate always train on logical cuda:0
                raise SystemExit(f"DEVICE={settings.DEVICE} must be the first visible GPU; run via scripts/*.sh "
                                 "(which exports CUDA_VISIBLE_DEVICES with the policy GPU first) or set CUDA_VISIBLE_DEVICES yourself")
            torch.cuda.set_device(idx)
        return dev
    return "cpu"


def ensure_hf_policy(settings: Settings) -> Path:
    """Base HF policy directory, converting from llm.pt on first use."""
    hf_dir = settings.hf_llm_dir
    if (hf_dir / LAYOUT_FILE).exists():
        return hf_dir
    model_dir = resolve_model_dir(settings)
    print(f"[policy] converting {model_dir}/llm.pt -> {hf_dir}")
    convert_to_hf(model_dir, settings.COSYVOICE_VERSION, hf_dir, dtype=settings.torch_dtype)
    return hf_dir


def sft_merged_dir(settings: Settings) -> Path:
    return settings.sft_dir / "merged"


def grpo_merged_dir(settings: Settings) -> Path:
    return settings.grpo_dir / "merged"


def report_to(settings: Settings) -> list[str] | str:
    return "none" if settings.LOG_BACKEND == "none" else [settings.LOG_BACKEND]


def init_logging_env(settings: Settings) -> None:
    import os

    if settings.LOG_BACKEND == "wandb":
        os.environ.setdefault("WANDB_PROJECT", settings.WANDB_PROJECT)


__all__ = ["set_seed", "select_policy_device", "ensure_hf_policy", "sft_merged_dir", "grpo_merged_dir",
           "report_to", "init_logging_env", "CosyVoiceRuntime"]
