"""scripts/eval.sh entry point: compare base / SFT / SFT+GRPO / best-of-N on held-out metrics.

Conditions generate through the same HF policy path (src.train.rollout) so that only the weights
differ.  best-of-N samples EVAL_BEST_OF_N candidates from the GRPO policy and keeps the one with the
highest *training* composite reward (normalisation disabled), then reports held-out metrics on it.
"""
from __future__ import annotations

import argparse
import json

import soundfile as sf
import sys
from pathlib import Path

import numpy as np
from typing import Optional

from src.backbone.hf_convert import LAYOUT_FILE
from src.backbone.policy import load_policy
from src.backbone.runtime import CosyVoiceRuntime, ReferenceBundle
from src.config import Settings, load_settings
from src.data.loaders import Clip, load_references, resolve_chars_per_sec
from src.eval.metrics import Evaluator, MetricRow, summarize
from src.rewards.composite import CompositeReward
from src.train.common import ensure_hf_policy, grpo_merged_dir, select_policy_device, set_seed, sft_merged_dir
from src.train.rollout import generate_completions


QUANT = None  # --quant: LM precision for synthesis (nf4/int8)
TRIM_REFS = False  # --trim-refs: tokenize only the sustained-speech region of each reference (CV3 clips carry ~3.4 s room tone)


def _ref_path(p: Path) -> Path:
    if not TRIM_REFS:
        return p
    from src.data.clean_ref import speech_bounds

    y, sr = sf.read(str(p), dtype="float32", always_2d=True)
    y = y.mean(axis=1)
    a, b = speech_bounds(y, sr)
    out = Path("outputs/_trimmed_eval_refs") / f"{p.stem}.wav"
    out.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out), y[a:b], sr)
    return out


def load_eval_set(settings: Settings, runtime: CosyVoiceRuntime) -> tuple[list[str], list[ReferenceBundle]]:
    """Returns (sentences, reference bundle per sentence)."""
    if settings.EVAL_SET == "custom":
        d = settings.path(settings.EVAL_CUSTOM_DIR)
        sent_file = d / "sentences.txt"
        if not sent_file.exists():
            raise SystemExit(f"{sent_file} not found (one sentence per line)")
        sentences = [l.strip() for l in sent_file.read_text(encoding="utf-8").splitlines() if l.strip() and not l.startswith("#")]
        ref_dir = d / "refs"
        if ref_dir.is_dir():  # held-out reference clips (wav + same-name .txt), independent of the training pool
            clips = []
            for w in sorted(ref_dir.glob("*.wav")):
                txt = w.with_suffix(".txt")
                if not txt.exists():
                    raise SystemExit(f"{txt} missing (transcript for eval reference {w.name})")
                info = sf.info(str(w))
                clips.append(Clip(w.stem, _ref_path(w), info.samplerate, info.duration, txt.read_text(encoding="utf-8").strip(), "file", 0.0, None))
            refs = load_references(settings, runtime, clips)
        else:
            refs = load_references(settings, runtime)
        ids = sorted(refs)
        sentences = sentences[: settings.EVAL_MAX_SAMPLES]
        return sentences, [refs[ids[i % len(ids)]] for i in range(len(sentences))]
    if settings.EVAL_SET.startswith("cv3:"):
        return load_cv3_eval(settings, runtime, settings.EVAL_SET.split(":", 1)[1])
    lang = settings.EVAL_SET.split("_")[-1]
    root = settings.path(settings.EVAL_SEED_TTS_DIR)
    meta = next((p for p in [root / lang / "meta.lst", root / f"{lang}" / "meta.lst", root / "meta.lst"] if p.exists()), None)
    if meta is None:
        raise SystemExit(f"meta.lst not found under {root} (expected <dir>/{lang}/meta.lst from seed-tts-eval)")
    sentences, refs = [], []
    for line in meta.read_text(encoding="utf-8").splitlines():
        parts = line.rstrip("\n").split("|")
        if len(parts) < 4:
            continue
        utt, prompt_text, prompt_wav, text = parts[0], parts[1], parts[2], parts[3]
        wav_path = Path(prompt_wav) if Path(prompt_wav).is_absolute() else meta.parent / prompt_wav
        refs.append(runtime.prepare_reference(_ref_path(wav_path), prompt_text, utt))
        sentences.append(text)
        if len(sentences) >= settings.EVAL_MAX_SAMPLES:
            break
    if not sentences:
        raise SystemExit(f"no usable lines in {meta}")
    return sentences, refs


CV3_EVAL_DATASET = "yuekai/CV3-Eval"  # HF, public, columns: id / prompt_text / prompt_audio / target_text (checked 2026-09-11)


def load_cv3_eval(settings: Settings, runtime: CosyVoiceRuntime, split: str) -> tuple[list[str], list[ReferenceBundle]]:
    """CosyVoice 3 eval set (e.g. zero_shot_ko: 500 rows, ~90 MB). Prompt audio is cached as wav under data/cv3/."""
    import io

    import soundfile as sf
    from datasets import Audio, load_dataset

    ds = load_dataset(CV3_EVAL_DATASET, split=split)
    ds = ds.select(range(min(settings.EVAL_MAX_SAMPLES, len(ds))))
    ds = ds.cast_column("prompt_audio", Audio(decode=False))  # datasets' own decoder needs torchcodec; use soundfile
    cache = settings.path("data") / "cv3" / split
    cache.mkdir(parents=True, exist_ok=True)
    sentences, refs = [], []
    for row in ds:
        wav = cache / f"{row['id']}.wav"
        if not wav.exists():
            audio, sr = sf.read(io.BytesIO(row["prompt_audio"]["bytes"]), dtype="float32", always_2d=True)
            sf.write(str(wav), audio.mean(axis=1), sr)
        refs.append(runtime.prepare_reference(_ref_path(wav), row["prompt_text"], row["id"]))
        sentences.append(row["target_text"])
    return sentences, refs


def synthesize(policy, settings, sentences, refs, n_samples: int, batch_size: int):
    prompts = [policy.build_prompt(r.prompt_text, s, r.llm_prompt_rows) for r, s in zip(refs, sentences)]
    n_text = [policy.n_text_tokens(s) for s in sentences]
    rep_prompts = [p for p in prompts for _ in range(n_samples)]
    rep_text = [n for n in n_text for _ in range(n_samples)]
    out = generate_completions(policy, rep_prompts, rep_text, settings, batch_size=batch_size)
    return out


def run_condition(name: str, policy_dir: Path, settings, runtime, evaluator, sentences, refs, out_dir: Path,
                  n_samples: int = 1, selector: Optional[CompositeReward] = None, device: str = "cpu") -> dict:
    import soundfile as sf

    if not (policy_dir / LAYOUT_FILE).exists():
        print(f"[eval] {name}: {policy_dir} missing -> n/a")
        return {"condition": name, "available": False}
    policy = load_policy(policy_dir, settings.torch_dtype, device, quant=QUANT)
    out = synthesize(policy, settings, sentences, refs, n_samples, batch_size=settings.REWARD_BATCH_SIZE)
    chosen_wavs, chosen_meta = [], []
    for i, (s, r) in enumerate(zip(sentences, refs)):
        cand_rows = out["speech_rows"][i * n_samples:(i + 1) * n_samples]
        wavs = [runtime.tokens_to_wav(rows, r) for rows in cand_rows]
        if n_samples > 1 and selector is not None:
            items = selector.make_items_from_wavs(wavs, [s] * n_samples, [r] * n_samples)
            final, *_ = selector.score_items(items, group_size=n_samples)
            best = max(range(n_samples), key=lambda k: final[k])
        else:
            best = 0
        chosen_wavs.append(wavs[best])
        chosen_meta.append({"sentence": s, "ref_id": r.ref_id, "ref_wav": str(r.wav_path), "picked": best, "n_tokens": len(cand_rows[best])})
    cond_dir = out_dir / name
    cond_dir.mkdir(parents=True, exist_ok=True)
    for i, w in enumerate(chosen_wavs):
        sf.write(str(cond_dir / f"{i:04d}.wav"), w, runtime.sample_rate)
    rows: list[MetricRow] = evaluator.evaluate(chosen_wavs, sentences, refs)
    with open(cond_dir / "per_utt.jsonl", "w", encoding="utf-8") as f:
        for m, row in zip(chosen_meta, rows):
            f.write(json.dumps({**m, "sim_heldout": row.sim_heldout, "sim_wavlm": row.sim_wavlm, "cer": row.cer, "mos": row.mos,
                                "duration": row.duration, "transcript": row.transcript}, ensure_ascii=False) + "\n")
    del policy
    import torch

    torch.cuda.empty_cache()
    return {"condition": name, "available": True, **summarize(rows)}


def format_table(results: list[dict], sv_name: str) -> str:
    head = f"| condition | n | SIM ({sv_name}, held-out) ↑ | CER ↓ | MOS ↑ | dur (s) |\n|---|---|---|---|---|---|\n"
    body = ""
    for r in results:
        if not r.get("available"):
            body += f"| {r['condition']} | – | n/a (not trained) | – | – | – |\n"
            continue
        mos = f"{r['mos']:.3f}" if r.get("mos") is not None else "–"
        body += f"| {r['condition']} | {r['n']} | {r['sim_heldout']:.4f} | {r['cer']:.4f} | {mos} | {r['duration']:.2f} |\n"
    return head + body


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--conditions", default="base,sft,grpo,best_of_n")
    parser.add_argument("--quant", choices=("none", "nf4", "int8"), default="none", help="LM precision for synthesis")
    parser.add_argument("--trim-refs", action="store_true", help="trim edge silence/room tone from reference clips before prompting")
    parser.add_argument("--no-mos", action="store_true")
    parser.add_argument("--external", default=None, metavar="NAME=DIR",
                        help="score externally synthesised wavs with the same metrics; DIR holds 0000.wav.. in eval-set order")
    parser.add_argument("--flow-lora", default=None, help="flow LoRA checkpoint; enables conditions 'flow' (base LM) and 'combined' (grpo LM)")
    parser.add_argument("--best-of-from", choices=["grpo", "sft", "base"], default="grpo",
                        help="which policy best-of-N samples from (control: 'base' isolates the GRPO effect)")
    args = parser.parse_args(argv)
    settings = load_settings()
    device = select_policy_device(settings)
    runtime = CosyVoiceRuntime(settings)
    set_seed(settings.SEED)  # after the runtime: cosyvoice*.yaml reseeds torch/random to 1986 when loaded
    global TRIM_REFS, QUANT
    TRIM_REFS = args.trim_refs
    QUANT = None if args.quant == "none" else args.quant
    sentences, refs = load_eval_set(settings, runtime)
    print(f"[eval] {len(sentences)} sentences, set={settings.EVAL_SET}, held-out SV={settings.EVAL_SV_MODEL_HELDOUT}")
    evaluator = Evaluator(settings, runtime, with_mos=not args.no_mos)
    out_dir = settings.eval_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    base_dir = ensure_hf_policy(settings)
    dirs = {"base": base_dir, "sft": sft_merged_dir(settings), "grpo": grpo_merged_dir(settings),
            "flow": base_dir, "combined": grpo_merged_dir(settings)}
    if args.flow_lora:
        from src.train.flow_lora import load_flow_lora

        load_flow_lora(runtime.cv.model.flow, Path(args.flow_lora))
        runtime.cv.model.flow.decoder.estimator.eval()
        print(f"[eval] flow LoRA loaded from {args.flow_lora} (applies to conditions flow / combined)")
        bad = [c for c in args.conditions.split(",") if c.strip() not in ("flow", "combined")]
        if bad:
            raise SystemExit(f"--flow-lora modifies the shared flow; run conditions {bad} in a separate invocation without it")
    elif any(c in ("flow", "combined") for c in args.conditions.split(",")):
        raise SystemExit("conditions flow/combined need --flow-lora <ckpt>")
    results = []
    selector = None
    if args.external:
        import shutil

        import soundfile as sf

        name, ext_dir = args.external.split("=", 1)
        ext = Path(ext_dir)
        wavs, missing = [], []
        for i in range(len(sentences)):
            cands = [ext / f"{i:04d}.wav", ext / f"{i}.wav"]
            p = next((c for c in cands if c.exists()), None)
            if p is None:
                missing.append(i)
                wavs.append(np.zeros(int(0.5 * runtime.sample_rate), dtype="float32"))
                continue
            y, sr = sf.read(str(p), dtype="float32", always_2d=True)
            y = y.mean(axis=1)
            if sr != runtime.sample_rate:
                import librosa

                y = librosa.resample(y, orig_sr=sr, target_sr=runtime.sample_rate)
            wavs.append(y)
        if missing:
            print(f"[eval] WARNING: {len(missing)} wavs missing in {ext} (indices {missing[:5]}...), scored as silence")
        cond_dir = out_dir / name
        cond_dir.mkdir(parents=True, exist_ok=True)
        for i, w in enumerate(wavs):
            sf.write(str(cond_dir / f"{i:04d}.wav"), w, runtime.sample_rate)
        rows = evaluator.evaluate(wavs, sentences, refs)
        with open(cond_dir / "per_utt.jsonl", "w", encoding="utf-8") as f:
            for i, (r, row) in enumerate(zip(refs, rows)):
                f.write(json.dumps({"sentence": sentences[i], "ref_id": r.ref_id, "ref_wav": str(r.wav_path), "picked": 0,
                                    "n_tokens": 0, "sim_heldout": row.sim_heldout, "sim_wavlm": row.sim_wavlm,
                                    "cer": row.cer, "mos": row.mos, "duration": row.duration,
                                    "transcript": row.transcript}, ensure_ascii=False) + "\n")
        results.append({"condition": name, "available": True, **summarize(rows)})
        print(f"[eval] external arm '{name}': " + " ".join(f"{k}={v}" for k, v in results[-1].items() if k != "condition"))
        del shutil
    for cond in [c.strip() for c in args.conditions.split(",") if c.strip()]:
        if cond == "best_of_n":
            src = args.best_of_from
            gdir = dirs[src] if (dirs[src] / LAYOUT_FILE).exists() else base_dir
            name = f"best_of_{settings.EVAL_BEST_OF_N}" + ("" if src == "grpo" else f"_{src}")
            if selector is None:
                ref_map = {r.ref_id: r for r in refs}
                pol = load_policy(gdir, settings.torch_dtype, device, quant=QUANT)
                selector = CompositeReward(settings, runtime, ref_map, pol, settings.EVAL_BEST_OF_N, out_dir / "best_of_n_selector",
                                           resolve_chars_per_sec(settings))
                selector.spec.normalization = "none"
                del pol
            results.append(run_condition(name, gdir, settings, runtime, evaluator, sentences, refs,
                                         out_dir, n_samples=settings.EVAL_BEST_OF_N, selector=selector, device=device))
        else:
            results.append(run_condition(cond, dirs[cond], settings, runtime, evaluator, sentences, refs, out_dir, device=device))
    man = out_dir / "manifest.jsonl"
    with open(man, "w", encoding="utf-8") as f:
        for i, (s_, r) in enumerate(zip(sentences, refs)):
            f.write(json.dumps({"index": i, "wav_name": f"{i:04d}.wav", "text": s_, "ref_id": r.ref_id,
                                "ref_wav": str(r.wav_path), "ref_text": r.extra.get("transcript", r.prompt_text)},
                               ensure_ascii=False) + "\n")
    table = format_table(results, settings.EVAL_SV_MODEL_HELDOUT)
    print("\n" + table)
    (out_dir / "results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False))
    (out_dir / "results.md").write_text(table)
    from src.eval.eval_report import build as build_eval_report

    print(f"[eval] wrote {out_dir / 'results.md'} and {build_eval_report(out_dir, [settings.processed_dir / 'reference'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
