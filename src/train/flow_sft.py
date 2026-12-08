"""Supervised fine-tuning of the CosyVoice2 flow on real Korean speech (no SV reward, so every SV stays held-out).

Reimplements `CausalMaskedDiffWithXvec.forward` inline so that (a) the flow-matching loss and an optional
*anchor* distillation term share the same noised sample, and (b) the prompt-prefix distribution is a knob:
the official recipe conditions on a random 0-`prefix_frac` prefix and drops it half the time, whereas zero-shot
inference always conditions on a long prompt prefix. Both hypotheses for the 41-min pilot's failure (drift from
the base velocity field; train/inference prefix mismatch) are therefore testable.

    loss = CFM(v_theta, real mel) + lambda_anchor * || v_theta(y,t,...) - v_base(y,t,...) ||^2

A held-out probe (`src/train/flow_eval.py`, ECAPA + WavLM on cached listening sentences) runs every
`--eval-every` steps; the best checkpoint by ECAPA is kept and training stops after `--patience` bad probes.
"""
from __future__ import annotations

import argparse
import copy
import json
import random
import sys
import time

import torch
import torch.nn.functional as F

from src.backbone.runtime import CosyVoiceRuntime
from src.config import load_settings
from src.data.loaders import load_references
from src.train.common import set_seed
from src.train.flow_eval import FlowEvaluator
from src.train.flow_lora import attach_flow_lora, disabled_lora, save_flow_lora


def collate(items):
    B = len(items)
    Tt = max(int(it["rows"].numel()) for it in items)
    tok = torch.zeros(B, Tt, dtype=torch.int32)
    feat = torch.zeros(B, 2 * Tt, 80)
    tl = torch.zeros(B, dtype=torch.int32)
    fl = torch.zeros(B, dtype=torch.int32)
    for i, it in enumerate(items):
        n = int(it["rows"].numel())
        tok[i, :n] = it["rows"]
        feat[i, : 2 * n] = it["mel"].float()
        tl[i], fl[i] = n, 2 * n
    return tok, tl, feat, fl, torch.stack([it["emb"] for it in items])


class FlowSFT:
    def __init__(self, flow, est, dev, args):
        self.flow, self.est, self.dev, self.args = flow, est, dev, args
        self.cfm = flow.decoder
        self.sigma = float(self.cfm.sigma_min)
        self.base_est = None
        if args.anchor > 0 and args.full_ft:
            self.base_est = copy.deepcopy(est).eval().requires_grad_(False)

    def conditioning(self, tok, tl, feat, fl, emb, rng):
        """Mirrors CausalMaskedDiffWithXvec.forward up to the estimator inputs."""
        from cosyvoice.utils.mask import make_pad_mask

        flow, dev = self.flow, self.dev
        tok, tl, feat, fl, emb = tok.to(dev), tl.to(dev), feat.to(dev), fl.to(dev), emb.to(dev)
        streaming = rng.random() < 0.5
        e = flow.spk_embed_affine_layer(F.normalize(emb, dim=1))
        mask_t = (~make_pad_mask(tl)).float().unsqueeze(-1).to(dev)
        h, h_len = flow.encoder(flow.input_embedding(torch.clamp(tok, min=0)) * mask_t, tl, streaming=streaming)
        mu = flow.encoder_proj(h).transpose(1, 2)
        conds = torch.zeros_like(feat)
        for i, j in enumerate(fl):
            if not self.args.prefix_always and rng.random() < 0.5:
                continue
            k = rng.randint(0, int(self.args.prefix_frac * int(j)))
            conds[i, :k] = feat[i, :k]
        mask = (~make_pad_mask(h_len.sum(dim=-1).squeeze(dim=1))).to(h)
        return mu, mask.unsqueeze(1), e, conds.transpose(1, 2), feat.transpose(1, 2).contiguous(), streaming

    def losses(self, batch, rng):
        mu, mask, spks, cond, x1, streaming = self.conditioning(*batch, rng)
        b = x1.shape[0]
        t = torch.rand([b, 1, 1], device=self.dev, dtype=x1.dtype)
        z = torch.randn_like(x1)
        y = (1 - (1 - self.sigma) * t) * z + t * x1
        u = x1 - (1 - self.sigma) * z
        keep = torch.rand(b, device=self.dev) > self.cfm.training_cfg_rate  # official cfg dropout
        mu_d, spk_d, cond_d = mu * keep.view(-1, 1, 1), spks * keep.view(-1, 1), cond * keep.view(-1, 1, 1)
        ts = t.squeeze()
        v = self.est(y, mask, mu_d, ts, spk_d, cond_d, streaming=streaming)
        cfm = F.mse_loss(v * mask, u * mask, reduction="sum") / (mask.sum() * x1.shape[1])
        anchor = torch.zeros((), device=self.dev)
        if self.args.anchor > 0:
            with torch.no_grad():
                if self.base_est is not None:
                    vb = self.base_est(y, mask, mu_d, ts, spk_d, cond_d, streaming=streaming)
                else:
                    with disabled_lora(self.est):
                        vb = self.est(y, mask, mu_d, ts, spk_d, cond_d, streaming=streaming)
            anchor = F.mse_loss(v * mask, vb * mask, reduction="sum") / (mask.sum() * x1.shape[1])
        return cfm, anchor


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="cache", help="cache dir under outputs/flow_sft (e.g. cache_zeroth_fleurs_local)")
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=None, help="default 1e-4 (LoRA) / 1e-5 (full fine-tune)")
    ap.add_argument("--full-ft", action="store_true", help="train the whole flow estimator instead of LoRA")
    ap.add_argument("--anchor", type=float, default=0.0, help="weight of the distillation term to the base velocity field")
    ap.add_argument("--prefix-frac", type=float, default=0.3, help="max prompt-prefix fraction (official recipe: 0.3)")
    ap.add_argument("--prefix-always", action="store_true", help="never drop the prefix (matches zero-shot inference)")
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--patience", type=int, default=4, help="stop after this many probes without a new best ECAPA")
    ap.add_argument("--max-tok", type=int, default=400, help="skip utterances longer than this (memory)")
    ap.add_argument("--run", default="sft_scale")
    args = ap.parse_args(argv)
    s = load_settings()
    if args.lr is None:
        args.lr = 1e-5 if args.full_ft else 1e-4
    rt = CosyVoiceRuntime(s, device=s.reward_device)
    set_seed(s.SEED)
    dev = rt.cv.model.device
    cache = s.output_dir / "flow_sft" / args.cache
    meta = [json.loads(l) for l in (cache / "index.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    meta = [m for m in meta if m["n_tok"] <= args.max_tok]
    ids = sorted({m["id"] for m in meta})
    hours = sum(m["sec"] for m in meta if m["id"] in set(ids)) / 3600
    flow = rt.cv.model.flow
    est = flow.decoder.estimator if args.full_ft else attach_flow_lora(flow, s.FLOW_LORA_RANK)
    if args.full_ft:
        for p in flow.parameters():
            p.requires_grad_(False)
        for p in est.parameters():
            p.requires_grad_(True)
    trainable = [p for p in est.parameters() if p.requires_grad]
    flow.train()
    trainer = FlowSFT(flow, est, dev, args)
    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.0)
    out = s.output_dir / "flow_sft" / args.run
    out.mkdir(parents=True, exist_ok=True)
    refs = load_references(s, rt)
    probe = FlowEvaluator(s, rt, refs, s.output_dir / "flow_diffro" / "cache" / s.FLOW_TOKEN_POLICY / "listen.jsonl")
    print(f"[flow-sft] {len(ids)} utts / {hours:.1f} h | {'full-FT' if args.full_ft else 'LoRA'} "
          f"{sum(p.numel() for p in trainable)/1e6:.1f}M params | lr {args.lr} anchor {args.anchor} "
          f"prefix_frac {args.prefix_frac} always {args.prefix_always}", flush=True)
    base = probe.run()
    print("[flow-sft] probe step=0 " + " ".join(f"{k}={v:.4f}" for k, v in base.items()), flush=True)
    best, best_step, bad = base["sim_ecapa"], 0, 0
    log = open(out / "train_log.jsonl", "a", encoding="utf-8")
    log.write(json.dumps({"step": 0, **base}) + "\n")
    rng = random.Random(s.SEED)
    t0 = time.time()
    for step in range(1, args.steps + 1):
        items = [torch.load(cache / "items" / f"{i}.pt", map_location="cpu") for i in rng.sample(ids, args.batch)]
        cfm, anchor = trainer.losses(collate(items), rng)
        loss = cfm + args.anchor * anchor
        opt.zero_grad(set_to_none=True)
        loss.backward()
        g = torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        log.write(json.dumps({"step": step, "cfm": float(cfm), "anchor": float(anchor), "grad_norm": float(g)}) + "\n")
        if step % 50 == 0:
            print(f"[flow-sft] step={step} cfm={float(cfm):.4f} anchor={float(anchor):.4f} gnorm={float(g):.3f} "
                  f"{(time.time()-t0)/step:.2f}s/step", flush=True)
        if step % args.eval_every == 0:
            p = probe.run()
            log.write(json.dumps({"step": step, **p}) + "\n")
            log.flush()
            flag = ""
            if p["sim_ecapa"] > best:
                best, best_step, bad = p["sim_ecapa"], step, 0
                save_flow_lora(est, out / "lora_best.pt") if not args.full_ft else torch.save(est.state_dict(), out / "est_best.pt")
                flag = " <- best"
            else:
                bad += 1
            print(f"[flow-sft] probe step={step} " + " ".join(f"{k}={v:.4f}" for k, v in p.items())
                  + f" (base {base['sim_ecapa']:.4f}){flag}", flush=True)
            if bad >= args.patience:
                print(f"[flow-sft] early stop: {bad} probes without improvement (best {best:.4f} @ {best_step})")
                break
    print(f"[flow-sft] done. best ECAPA {best:.4f} @ step {best_step} (base {base['sim_ecapa']:.4f}) -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
