"""Fold the trained flow LoRA into the stock CosyVoice2 flow.pt.

  .venv/bin/python scripts/merge_flow_lora.py \
      --flow pretrained_models/CosyVoice2-0.5B/flow.pt --lora weights/flow_lora_diffro.pt --out weights/flow_merged.pt

The result is a plain state dict with the same keys as flow.pt, so it can replace flow.pt in a CosyVoice2-0.5B model
folder (stock CosyVoice code needs no LoRA support) or be loaded by scripts/tts.py (--flow merged).
For every LoRA target W (attention to_q/to_k/to_v/to_out.0 and feed-forward projections of the estimator):
    W_merged = W + (alpha / rank) * B @ A
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch


def merge(flow_sd: dict[str, torch.Tensor], ckpt: dict, prefix: str = "decoder.estimator.") -> tuple[dict[str, torch.Tensor], int]:
    lora, meta = ckpt["lora"], ckpt["meta"]
    scale = meta["alpha"] / meta["rank"]
    out = dict(flow_sd)
    n = 0
    for key, a in lora.items():
        if ".lora_A." not in key:
            continue
        module = key.split(".lora_A.")[0]
        b = lora[key.replace(".lora_A.", ".lora_B.")]
        target = f"{prefix}{module}.weight"
        if target not in out:
            raise KeyError(f"{target} not in the flow state dict (wrong flow.pt?)")
        w = out[target]
        out[target] = (w.double() + scale * (b.double() @ a.double())).to(w.dtype)
        n += 1
    if n != meta.get("targets", n):
        raise ValueError(f"merged {n} modules but the LoRA was trained on {meta['targets']}")
    return out, n


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--flow", default="pretrained_models/CosyVoice2-0.5B/flow.pt", help="stock flow.pt (state dict)")
    ap.add_argument("--lora", default="weights/flow_lora_diffro.pt")
    ap.add_argument("--out", default="weights/flow_merged.pt")
    args = ap.parse_args(argv)
    flow_sd = torch.load(args.flow, map_location="cpu", weights_only=True)
    ckpt = torch.load(args.lora, map_location="cpu", weights_only=False)
    merged, n = merge(flow_sd, ckpt)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(merged, args.out)
    print(f"[merge-flow] {n} LoRA modules (rank {ckpt['meta']['rank']}, alpha {ckpt['meta']['alpha']}) folded into {args.flow} -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
