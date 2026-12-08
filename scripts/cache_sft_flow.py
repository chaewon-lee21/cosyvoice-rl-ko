"""Supervised flow-training data: (speech tokens, 24 kHz mel, CAM++ embedding) per utterance.

Corpora (`--corpus`, comma list):
  local  : data/reference clips (CV3 training speakers; the 41-min pilot set)
  zeroth : HF kresnik/zeroth_korean train (read speech, 105 speakers, CC BY 4.0 via OpenSLR 40)
  fleurs : HF google/fleurs ko_kr train (read speech, different recording conditions, CC BY 4.0)
Utterances are filtered to 2-30 s (the speech tokenizer refuses >30 s). Output:
  outputs/flow_sft/cache_<tag>/{index.jsonl, items/<id>.pt}   (resumable: existing ids are skipped)
"""
from __future__ import annotations

import argparse
import io
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import soundfile as sf
import torch
import torchaudio

from src.backbone.runtime import CosyVoiceRuntime
from src.config import load_settings
from src.data.loaders import read_manifest
from src.rewards.mel_to_sv import flow_mel

HF = {"zeroth": ("kresnik/zeroth_korean", None, "audio", "text"),
      "fleurs": ("google/fleurs", "ko_kr", "audio", "transcription")}


def iter_local(settings):
    for c in read_manifest(settings.reference_manifest):
        y, sr = sf.read(str(c.path), dtype="float32", always_2d=True)
        yield f"local_{c.id}", torch.from_numpy(y.mean(axis=1)), sr, c.transcript


def iter_hf(tag, limit=None):
    from datasets import Audio, load_dataset

    name, cfg, acol, tcol = HF[tag]
    ds = load_dataset(name, cfg, split="train") if cfg else load_dataset(name, split="train")
    ds = ds.cast_column(acol, Audio(decode=False))
    for i, row in enumerate(ds):
        if limit and i >= limit:
            break
        a = row[acol]
        y, sr = sf.read(io.BytesIO(a["bytes"]), dtype="float32", always_2d=True)
        yield f"{tag}_{i:06d}", torch.from_numpy(y.mean(axis=1)), sr, row.get(tcol, "")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="local")
    ap.add_argument("--tag", default=None, help="cache dir suffix (default: the corpus string)")
    ap.add_argument("--limit", type=int, default=None, help="max utterances per corpus")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--min-sec", type=float, default=2.0)
    ap.add_argument("--max-sec", type=float, default=30.0)
    args = ap.parse_args(argv)
    s = load_settings()
    rt = CosyVoiceRuntime(s, device=s.reward_device)
    flow_mel(torch.zeros(1, 24000))  # warm the global mel-basis cache before threading
    tag = args.tag or args.corpus.replace(",", "_")
    out = s.output_dir / "flow_sft" / f"cache_{tag}"
    (out / "items").mkdir(parents=True, exist_ok=True)
    done = {p.stem for p in (out / "items").glob("*.pt")}
    print(f"[cache-sft] corpora={args.corpus} -> {out} (already cached: {len(done)})", flush=True)
    idx = open(out / "index.jsonl", "a", encoding="utf-8")
    t0, n, sec = time.time(), 0, 0.0

    def job(rec):
        uid, y, sr, text = rec
        y16 = y if sr == 16000 else torchaudio.functional.resample(y, sr, 16000)
        y24 = y if sr == 24000 else torchaudio.functional.resample(y, sr, 24000)
        tmp = out / "items" / f".{uid}.wav"
        sf.write(str(tmp), y16.numpy(), 16000)
        try:
            rows = rt.extract_speech_rows(tmp)
        finally:
            tmp.unlink(missing_ok=True)
        mel = flow_mel(y24.unsqueeze(0))[0].T
        T = min(len(rows), mel.shape[0] // 2)
        if T < 25:
            return None
        emb = torch.from_numpy(rt.campplus_embedding(y16.numpy()))
        torch.save({"rows": torch.tensor(rows[:T], dtype=torch.int32), "mel": mel[: 2 * T].to(torch.float16), "emb": emb},
                   out / "items" / f"{uid}.pt")
        return {"id": uid, "n_tok": T, "sec": round(T / 25, 2), "text": text}

    def source():
        for tag_ in args.corpus.split(","):
            it = iter_local(s) if tag_ == "local" else iter_hf(tag_, args.limit)
            for uid, y, sr, text in it:
                d = len(y) / sr
                if uid in done or not (args.min_sec <= d <= args.max_sec):
                    continue
                yield uid, y, sr, text

    with ThreadPoolExecutor(args.workers) as ex:
        for res in ex.map(job, source()):
            if res is None:
                continue
            idx.write(json.dumps(res, ensure_ascii=False) + "\n")
            n += 1
            sec += res["sec"]
            if n % 200 == 0:
                idx.flush()
                el = time.time() - t0
                print(f"[cache-sft] {n} utts / {sec/3600:.2f} h audio | {el/60:.1f} min elapsed ({sec/el:.0f}x RT)", flush=True)
    idx.close()
    print(f"[cache-sft] done: {n} new utts, {sec/3600:.2f} h audio in {(time.time()-t0)/60:.1f} min -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
