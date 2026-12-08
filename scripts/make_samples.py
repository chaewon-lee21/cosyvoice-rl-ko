"""Demo sample pack for the trained model.

Synthesises `data/demo/sentences.txt` with a few held-out reference speakers using
  base      : stock CosyVoice2
  combined  : GRPO LM (outputs/grpo/<spk>/merged) + flow-DiffRO LoRA
scores every clip with the held-out SV, Whisper CER and (optionally) UTMOSv2, and writes
outputs/samples/<tag>/{index.html, samples.jsonl, <condition>/<ref>_<i>.wav, refs/<ref>.wav}.

Reference speakers are picked from the evaluation pool (CV3 rows 0-49, never trained on) to be
maximally dissimilar to each other by CAM++ cosine, so the pack covers distinct voices.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from html import escape
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from src.backbone.policy import load_policy
from src.backbone.runtime import CosyVoiceRuntime
from src.config import load_settings
from src.eval.metrics import Evaluator
from src.eval.run_eval import load_cv3_eval
from src.train.common import ensure_hf_policy, grpo_merged_dir, select_policy_device, set_seed
from src.train.rollout import generate_completions


def pick_speakers(runtime, refs, n):
    """Greedy max-min selection on CAM++ embeddings so the demo covers distinct voices."""
    E = np.stack([runtime.campplus_embedding(r.wav_16k) for r in refs])
    E = E / np.linalg.norm(E, axis=1, keepdims=True)
    chosen = [int(np.argmin(E @ E.mean(0)))]
    while len(chosen) < n:
        sims = (E @ E[chosen].T).max(axis=1)
        sims[chosen] = 2.0
        chosen.append(int(np.argmin(sims)))
    return chosen


def synth(policy, runtime, settings, sentences, ref):
    prompts = [policy.build_prompt(ref.prompt_text, s, ref.llm_prompt_rows) for s in sentences]
    n_text = [policy.n_text_tokens(s) for s in sentences]
    out = generate_completions(policy, prompts, n_text, settings, batch_size=len(sentences))
    return [runtime.tokens_to_wav(rows, ref) for rows in out["speech_rows"]]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--speakers", type=int, default=4)
    ap.add_argument("--sentences", default="data/demo/sentences.txt")
    ap.add_argument("--flow-lora", default="weights/flow_lora_diffro.pt")
    ap.add_argument("--tag", default="demo")
    ap.add_argument("--no-mos", action="store_true")
    args = ap.parse_args(argv)
    s = load_settings()
    dev = select_policy_device(s)
    rt = CosyVoiceRuntime(s)
    set_seed(s.SEED)
    sentences = [l.strip() for l in Path(args.sentences).read_text(encoding="utf-8").splitlines()
                 if l.strip() and not l.startswith("#")]
    pool_sent, pool_refs = load_cv3_eval(s, rt, "zero_shot_ko")  # eval speakers = never trained on
    idx = pick_speakers(rt, pool_refs, args.speakers)
    refs = [pool_refs[i] for i in idx]
    print(f"[samples] {len(sentences)} sentences x {len(refs)} speakers: {[r.ref_id for r in refs]}", flush=True)

    out = s.output_dir / "samples" / args.tag
    (out / "refs").mkdir(parents=True, exist_ok=True)
    for r in refs:
        shutil.copy(r.wav_path, out / "refs" / f"{r.ref_id}.wav")
    evaluator = Evaluator(s, rt, with_mos=not args.no_mos)
    rows = []
    for cond, lora in (("base", None), ("combined", args.flow_lora)):
        if lora:
            from src.train.flow_lora import load_flow_lora

            load_flow_lora(rt.cv.model.flow, Path(lora))
            rt.cv.model.flow.decoder.estimator.eval()
        pol_dir = ensure_hf_policy(s) if cond == "base" else grpo_merged_dir(s)
        policy = load_policy(pol_dir, s.torch_dtype, dev)
        (out / cond).mkdir(parents=True, exist_ok=True)
        for r in refs:
            wavs = synth(policy, rt, s, sentences, r)
            metrics = evaluator.evaluate(wavs, sentences, [r] * len(sentences))
            for i, (w, m) in enumerate(zip(wavs, metrics)):
                name = f"{r.ref_id}_{i:02d}.wav"
                sf.write(str(out / cond / name), w, rt.sample_rate)
                rows.append({"condition": cond, "ref_id": r.ref_id, "i": i, "text": sentences[i], "wav": f"{cond}/{name}",
                             "ref_wav": f"refs/{r.ref_id}.wav", "sim": m.sim_heldout, "cer": m.cer, "mos": m.mos,
                             "duration": m.duration, "transcript": m.transcript})
            print(f"[samples] {cond}/{r.ref_id}: SIM {np.mean([m.sim_heldout for m in metrics]):.3f} "
                  f"CER {np.mean([m.cer for m in metrics]):.3f}", flush=True)
        del policy
        torch.cuda.empty_cache()

    (out / "samples.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    conds = ["base", "combined"]
    by = {(r["condition"], r["ref_id"], r["i"]): r for r in rows}
    mean = lambda c, k: np.mean([r[k] for r in rows if r["condition"] == c and r[k] is not None])
    head = "".join(f"<th>{c}<br><small>SIM {mean(c,'sim'):.3f} · CER {mean(c,'cer'):.3f}</small></th>" for c in conds)
    body = ""
    for r in refs:
        body += f"<tr><th colspan='{2+len(conds)}' class='sp'>참조 화자 {escape(r.ref_id)} &nbsp; <audio controls preload='none' src='refs/{r.ref_id}.wav'></audio></th></tr>"
        for i, sent in enumerate(sentences):
            cells = ""
            for c in conds:
                d = by[(c, r.ref_id, i)]
                mos = f" · MOS {d['mos']:.2f}" if d["mos"] is not None else ""
                cells += (f"<td><audio controls preload='none' src='{d['wav']}'></audio>"
                          f"<div class='m'>SIM {d['sim']:.3f} · CER {d['cer']:.2f}{mos} · {d['duration']:.1f}s</div>"
                          f"<div class='t'>{escape(d['transcript'])}</div></td>")
            body += f"<tr><td class='n'>{i+1}</td><th class='s'>{escape(sent)}</th>{cells}</tr>"
    html = f"""<!doctype html><meta charset='utf-8'><title>CosyVoice-RL 샘플</title>
<style>body{{font-family:sans-serif;margin:16px}}table{{border-collapse:collapse}}th,td{{border:1px solid #ccc;padding:6px;vertical-align:top}}
th.s{{text-align:left;max-width:24em;font-weight:400}}th.sp{{text-align:left;background:#f4f4f4}}td.n{{color:#999}}
audio{{width:240px}}.m{{font-size:12px;color:#333}}.t{{font-size:11px;color:#777;max-width:240px}}</style>
<h2>CosyVoice-RL 데모 샘플</h2>
<p>참조 화자는 학습에 쓰지 않은 CV3 평가 화자입니다. <b>base</b> = 원본 CosyVoice2, <b>combined</b> = GRPO LM(step 3000) + flow-DiffRO LoRA.
SIM 은 학습에 쓰지 않은 화자검증 모델({escape(s.EVAL_SV_MODEL_HELDOUT)}) 코사인, CER 은 Whisper 문자 오류율, 회색은 ASR 전사.</p>
<table><tr><th></th><th>문장</th>{head}</tr>{body}</table>"""
    (out / "index.html").write_text(html, encoding="utf-8")
    print(f"[samples] wrote {out / 'index.html'} ({len(rows)} clips)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
