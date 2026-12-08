"""LoRA on the CosyVoice2 flow estimator (CausalConditionalDecoder: 56 attention blocks + feed-forwards).

Targets (names verified on the shipped checkpoint): attention `to_q/to_k/to_v/to_out.0` and feed-forward
`ff.net.0.proj/ff.net.2` inside every BasicTransformerBlock. Encoder, encoder_proj, spk affine, LLM and HiFT stay frozen.
"""
from __future__ import annotations

import re
from contextlib import contextmanager
from pathlib import Path

import torch
import torch.nn as nn

FLOW_LORA_TARGET_REGEX = r".*(attn1\.(to_q|to_k|to_v|to_out\.0)|ff\.net\.(0\.proj|2))$"


def attach_flow_lora(flow: nn.Module, rank: int, alpha: int | None = None, dropout: float = 0.0, ff: bool = True) -> nn.Module:
    """Injects LoRA into flow.decoder.estimator in place and freezes everything else. Returns the estimator (PEFT-injected)."""
    from peft import LoraConfig, inject_adapter_in_model

    for p in flow.parameters():
        p.requires_grad_(False)
    pattern = FLOW_LORA_TARGET_REGEX if ff else r".*attn1\.(to_q|to_k|to_v|to_out\.0)$"
    cfg = LoraConfig(r=rank, lora_alpha=alpha or 2 * rank, lora_dropout=dropout, bias="none", target_modules=pattern)
    est = inject_adapter_in_model(cfg, flow.decoder.estimator)
    n_lora = sum(p.numel() for n, p in est.named_parameters() if "lora_" in n)
    n_target = len([n for n, _ in est.named_modules() if re.fullmatch(pattern, n)])
    assert n_lora > 0, "no LoRA parameters injected — target regex matched nothing"
    for n, p in est.named_parameters():
        p.requires_grad_("lora_" in n)
    est._flow_lora = {"rank": rank, "alpha": alpha or 2 * rank, "targets": n_target, "params": n_lora}
    return est


def lora_state_dict(est: nn.Module) -> dict[str, torch.Tensor]:
    return {n: p.detach().cpu() for n, p in est.named_parameters() if "lora_" in n}


def save_flow_lora(est: nn.Module, path: Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"lora": lora_state_dict(est), "meta": getattr(est, "_flow_lora", {})}, path)


def load_flow_lora(flow: nn.Module, path: Path) -> nn.Module:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    est = attach_flow_lora(flow, rank=ckpt["meta"]["rank"], alpha=ckpt["meta"]["alpha"])
    missing, unexpected = est.load_state_dict(ckpt["lora"], strict=False)
    assert not unexpected and all("lora_" not in m for m in missing), (unexpected, [m for m in missing if "lora_" in m])
    return est


@contextmanager
def disabled_lora(est: nn.Module):
    """Temporarily run the estimator without its LoRA adapters (peft BaseTunerLayer.enable_adapters)."""
    from peft.tuners.tuners_utils import BaseTunerLayer

    layers = [m for m in est.modules() if isinstance(m, BaseTunerLayer)]
    for m in layers:
        m.enable_adapters(False)
    try:
        yield
    finally:
        for m in layers:
            m.enable_adapters(True)
