"""Export the multi-speaker Korean training pool used for the GRPO / flow-DiffRO runs.

  .venv/bin/python scripts/prepare_cv3_train.py            # rows 50-249 and 260-499 of CV3-Eval zero_shot_ko (440 rows)

Writes, for every selected row of the HF dataset yuekai/CV3-Eval (split zero_shot_ko):
  data/reference/cv3_<id>.wav + .txt   the row's prompt clip and its transcript  -> zero-shot reference voices
  data/prompts.txt                     the row's target sentence, one per line   -> training sentences
Rows 0-49 are the evaluation set (EVAL_SET=cv3:zero_shot_ko, EVAL_MAX_SAMPLES=50) and are never exported.
Then run `npm run data` (cleaning, speech tokens, per-speaker speaking rate) and `npm run grpo`.
"""
from __future__ import annotations

import argparse
import io
import sys
from pathlib import Path

import soundfile as sf

DATASET = "yuekai/CV3-Eval"


def parse_ranges(spec: str) -> list[int]:
    rows: list[int] = []
    for part in spec.split(","):
        a, b = part.split("-")
        rows.extend(range(int(a), int(b) + 1))
    return rows


def main(argv=None) -> int:
    from datasets import Audio, load_dataset

    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="zero_shot_ko")
    ap.add_argument("--rows", default="50-249,260-499", help="inclusive row ranges; must not overlap the evaluation rows 0-49")
    ap.add_argument("--ref-dir", default="data/reference")
    ap.add_argument("--prompts", default="data/prompts.txt")
    args = ap.parse_args(argv)
    rows = parse_ranges(args.rows)
    if min(rows) < 50:
        ap.error("rows 0-49 are the evaluation set; keep them out of training")
    ds = load_dataset(DATASET, split=args.split).select(rows).cast_column("prompt_audio", Audio(decode=False))
    ref_dir = Path(args.ref_dir)
    ref_dir.mkdir(parents=True, exist_ok=True)
    sentences = []
    for row in ds:
        audio, sr = sf.read(io.BytesIO(row["prompt_audio"]["bytes"]), dtype="float32", always_2d=True)
        stem = f"cv3_{row['id']}"
        sf.write(str(ref_dir / f"{stem}.wav"), audio.mean(axis=1), sr)
        (ref_dir / f"{stem}.txt").write_text(row["prompt_text"].strip() + "\n", encoding="utf-8")
        sentences.append(" ".join(row["target_text"].split()))
    Path(args.prompts).write_text("\n".join(sentences) + "\n", encoding="utf-8")
    print(f"[cv3-train] {len(sentences)} reference clips -> {ref_dir}/, {len(sentences)} sentences -> {args.prompts}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
