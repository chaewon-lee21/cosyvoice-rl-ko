"""Merge a GRPO LoRA checkpoint into a standalone HF policy dir so it can be evaluated mid-run.

  .venv/bin/python scripts/merge_checkpoint.py --ckpt outputs/grpo/<run>/checkpoint-600 --out outputs/grpo/<run>/merged_ckpt600

The base policy is read from the checkpoint's adapter_config.json (base_model_name_or_path).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

from src.backbone.policy import load_policy, save_merged_policy


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--base", default=None, help="override the base policy dir (default: from adapter_config.json)")
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args(argv)
    ckpt = Path(a.ckpt)
    base = Path(a.base) if a.base else Path(json.loads((ckpt / "adapter_config.json").read_text())["base_model_name_or_path"])
    if not (base / "config.json").exists():
        raise SystemExit(f"base policy {base} not found; pass --base")
    bundle = load_policy(base, torch.bfloat16, a.device, adapter_dir=ckpt, merge_adapter=True)
    out = save_merged_policy(bundle, Path(a.out))
    print(f"[merge] {ckpt.name} + {base} -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
