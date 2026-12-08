"""Phase B: cache speech tokens + base-flow mel for the flow-DiffRO training set (the LLM is frozen, so this is reusable).

For each training sentence i (data/prompts.txt) paired with reference clip i (round-robin over data/reference, same
pairing as build_grpo_dataset) we store:
  rows      : acoustic speech tokens sampled once from FLOW_TOKEN_POLICY (base | grpo v2 merged), RAS sampler, SEED
  mel_base  : the frozen base flow's full 10-step ODE mel for those tokens (generated part only), float16 (F, 80)
Output: outputs/flow_diffro/cache/<policy>/{index.jsonl, mel/<i>.pt}
"""
from __future__ import annotations

import argparse
import json
import sys

import torch

from src.backbone.policy import load_policy
from src.backbone.runtime import CosyVoiceRuntime
from src.config import load_settings
from src.data.loaders import load_references, read_prompts
from src.train.common import ensure_hf_policy, grpo_merged_dir, select_policy_device, set_seed
from src.train.rollout import generate_completions


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", choices=["base", "grpo"], default=None, help="default: FLOW_TOKEN_POLICY from .env")
    ap.add_argument("--batch-size", type=int, default=16)
    args = ap.parse_args(argv)
    s = load_settings()
    policy_name = args.policy or s.FLOW_TOKEN_POLICY
    dev = select_policy_device(s)
    rt = CosyVoiceRuntime(s)
    set_seed(s.SEED)  # after the runtime: the yaml reseeds to 1986
    refs = load_references(s, rt)
    prompts = read_prompts(s)
    pol_dir = ensure_hf_policy(s) if policy_name == "base" else grpo_merged_dir(s)
    if not pol_dir.exists():
        raise SystemExit(f"policy dir {pol_dir} missing (FLOW_TOKEN_POLICY={policy_name})")
    policy = load_policy(pol_dir, s.torch_dtype, dev)
    ref_ids = sorted(refs)
    out = s.output_dir / "flow_diffro" / "cache" / policy_name
    (out / "mel").mkdir(parents=True, exist_ok=True)
    items = [(i, p["text"], refs[ref_ids[i % len(ref_ids)]]) for i, p in enumerate(prompts)]
    with open(out / "index.jsonl", "w", encoding="utf-8") as f:
        for b in range(0, len(items), args.batch_size):
            chunk = items[b: b + args.batch_size]
            P = [policy.build_prompt(r.prompt_text, t, r.llm_prompt_rows) for _, t, r in chunk]
            N = [policy.n_text_tokens(t) for _, t, _ in chunk]
            g = generate_completions(policy, P, N, s, batch_size=len(chunk))
            for (i, text, ref), rows, term in zip(chunk, g["speech_rows"], g["terminated"]):
                rows = [r for r in rows if 0 <= r < rt.speech_token_size]
                if len(rows) < 5:
                    continue
                with torch.no_grad():
                    mel = rt.base_flow_mel(rows, ref)  # (F, 80) generated part, base flow, fixed noise
                torch.save(mel.to(torch.float16).cpu(), out / "mel" / f"{i}.pt")
                f.write(json.dumps({"i": i, "text": text, "ref_id": ref.ref_id, "rows": rows, "terminated": bool(term),
                                    "n_mel": int(mel.shape[0])}, ensure_ascii=False) + "\n")
            print(f"[cache] {min(b + args.batch_size, len(items))}/{len(items)}", flush=True)
    # held-out listening sentences (never trained on), fixed tokens so that only the flow changes between evals
    sent_file = s.path(s.EVAL_CUSTOM_DIR) / "sentences.txt"
    listen = [l.strip() for l in sent_file.read_text(encoding="utf-8").splitlines() if l.strip() and not l.startswith("#")][:8] if sent_file.exists() else []
    if listen:
        L = [(i, t, refs[ref_ids[(len(prompts) + i) % len(ref_ids)]]) for i, t in enumerate(listen)]
        P = [policy.build_prompt(r.prompt_text, t, r.llm_prompt_rows) for _, t, r in L]
        g = generate_completions(policy, P, [policy.n_text_tokens(t) for _, t, _ in L], s, batch_size=len(L))
        with open(out / "listen.jsonl", "w", encoding="utf-8") as f:
            for (i, text, ref), rows in zip(L, g["speech_rows"]):
                rows = [r for r in rows if 0 <= r < rt.speech_token_size]
                f.write(json.dumps({"i": i, "text": text, "ref_id": ref.ref_id, "rows": rows}, ensure_ascii=False) + "\n")
        print(f"[cache] listening set: {len(L)} sentences")
    print(f"[cache] wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
