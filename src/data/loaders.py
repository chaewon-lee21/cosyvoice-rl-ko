"""Manifest readers and dataset builders for SFT (prompt/completion) and GRPO (prompt-only)."""
from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from src.backbone.policy import PolicyBundle
from src.backbone.runtime import CosyVoiceRuntime, ReferenceBundle
from src.config import Settings
from src.rewards.text_norm import normalize_text, text_lang


@dataclass
class Clip:
    id: str
    path: Path
    sr: int
    duration: float
    transcript: str
    transcript_source: str
    snr_db: float
    rows: Optional[list[int]] = None


def read_manifest(path: Path) -> list[Clip]:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run scripts/prepare_data.sh first")
    clips = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        clips.append(Clip(r["id"], Path(r["path"]), r["sr"], r["duration"], r["transcript"],
                          r.get("transcript_source", "file"), r.get("snr_db", 0.0), r.get("rows")))
    return clips


def read_prompts(settings: Settings) -> list[dict]:
    path = settings.prompts_manifest
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run scripts/prepare_data.sh first")
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def resolve_chars_per_sec(settings: Settings) -> Optional[float]:
    if settings.REWARD_LENGTH_CHARS_PER_SEC is not None:
        return settings.REWARD_LENGTH_CHARS_PER_SEC
    if settings.calibration_file.exists():
        return json.loads(settings.calibration_file.read_text()).get("chars_per_sec")
    return None


def load_references(settings: Settings, runtime: CosyVoiceRuntime, clips: Optional[list[Clip]] = None) -> dict[str, ReferenceBundle]:
    clips = clips if clips is not None else read_manifest(settings.reference_manifest)
    targets = {}
    if settings.REWARD_SIM_TARGETS_FILE.strip():
        tp = settings.path(settings.REWARD_SIM_TARGETS_FILE)
        if not tp.exists():
            raise FileNotFoundError(f"REWARD_SIM_TARGETS_FILE {tp} not found")
        targets = json.loads(tp.read_text(encoding="utf-8"))
    refs: dict[str, ReferenceBundle] = {}
    for c in clips:
        ref = runtime.prepare_reference(c.path, c.transcript, c.id)
        ref.extra["transcript"] = c.transcript
        if c.id in targets:
            ref.extra["sim_target_wavs"] = targets[c.id]
        # a clip's own rate is only used for targets in the clip's language (an English clip's letters/sec says nothing
        # about Korean syllables/sec); other-language targets use the pool median of that language (LengthPenaltyReward)
        lang = text_lang(c.transcript, settings.LANGUAGE)
        n = len(normalize_text(c.transcript, lang))
        ref.extra["lang"] = lang
        ref.extra["chars_per_sec"] = n / ref.duration if ref.duration > 0.5 and n >= 4 else None
        refs[c.id] = ref
    by_lang: dict[str, float] = {}
    for lang in {r.extra["lang"] for r in refs.values()}:
        v = sorted(r.extra["chars_per_sec"] for r in refs.values() if r.extra["lang"] == lang and r.extra["chars_per_sec"])
        if v:
            by_lang[lang] = v[len(v) // 2]
    for r in refs.values():
        r.extra["cps_by_lang"] = by_lang
    if not refs:
        raise ValueError("no reference clips")
    return refs


def build_grpo_dataset(settings: Settings, policy: PolicyBundle, refs: dict[str, ReferenceBundle], prompts: list[dict]):
    """One row per (sentence, reference clip) pairing, references assigned round-robin.  Returns
    (datasets.Dataset, prompt_index) where prompt_index maps the prompt string to its metadata for
    the rollout function (which only receives prompt strings from TRL)."""
    from datasets import Dataset

    ref_ids = sorted(refs)
    rng = random.Random(settings.SEED)
    rows, index = [], {}
    # cover every reference clip even when there are more clips than sentences (e.g. a mixed ko+en pool):
    # cycle both lists over max(len) rows instead of truncating the pool to the first len(prompts) ids
    n_rows = max(len(prompts), len(ref_ids))
    for i in range(n_rows):
        p = prompts[i % len(prompts)]
        ref = refs[ref_ids[i % len(ref_ids)]]
        text = p["text"]
        prompt = policy.build_prompt(ref.prompt_text, text, ref.llm_prompt_rows)
        n_text = policy.n_text_tokens(text)
        rows.append({"prompt": prompt, "tts_text": text, "ref_id": ref.ref_id, "prompt_id": p["id"], "n_text_tokens": n_text})
        index[prompt] = {"tts_text": text, "ref_id": ref.ref_id, "n_text_tokens": n_text, "prompt_id": p["id"]}
    rng.shuffle(rows)
    return Dataset.from_list(rows), index


def ensure_rows(clips: list[Clip], runtime: CosyVoiceRuntime, trim: bool = False) -> None:
    """trim=True: tokenize the sustained-speech region only (src/data/clean_ref.speech_bounds).  Real clips carry
    0.3-1 s of silence at both ends; as SFT *targets* those silence-token runs teach the LM to pad its output
    (SFT v1/v2 lengthened outputs 11-14% and hurt CER/SIM)."""
    import soundfile as sf

    from src.data.clean_ref import speech_bounds

    tmp = Path("outputs/_trimmed_rows")
    for c in clips:
        if c.rows is not None:
            continue
        if trim:
            y, sr = sf.read(str(c.path), dtype="float32", always_2d=True)
            y = y.mean(axis=1)
            a, b = speech_bounds(y, sr)
            tmp.mkdir(parents=True, exist_ok=True)
            q = tmp / f"{c.path.stem}.wav"
            sf.write(str(q), y[a:b], sr)
            c.rows = runtime.extract_speech_rows(q)
        else:
            c.rows = runtime.extract_speech_rows(c.path)


def build_sft_dataset(settings: Settings, policy: PolicyBundle, runtime: CosyVoiceRuntime,
                      targets: list[Clip], prompt_pool: list[Clip]):
    """Prompt/completion pairs in the zero-shot continuation format:
         prompt     = <|sos|> {prompt_clip.transcript}{target.transcript} <|task_id|> {prompt_clip rows}
         completion = {target rows} <|eos1|>
    The prompt clip is another clip of the same speaker (never the target itself)."""
    from datasets import Dataset

    ensure_rows(targets, runtime)
    ensure_rows(prompt_pool, runtime)
    rng = random.Random(settings.SEED)
    rows = []
    for t in targets:
        candidates = [c for c in prompt_pool if c.id != t.id]
        if not candidates:
            continue
        p = rng.choice(candidates)
        prompt = policy.build_prompt(runtime.format_prompt_text(p.transcript), t.transcript, p.rows)
        completion = policy.build_completion(t.rows)
        n_prompt = policy.n_text_tokens(prompt)
        if n_prompt + len(t.rows) + 1 > settings.SFT_MAX_LENGTH:
            print(f"[sft-data] skip {t.id}: {n_prompt + len(t.rows) + 1} tokens > SFT_MAX_LENGTH")
            continue
        rows.append({"prompt": prompt, "completion": completion, "target_id": t.id, "prompt_clip_id": p.id})
    if not rows:
        raise ValueError("no SFT pairs could be built (need >= 2 clips of the target speaker)")
    return Dataset.from_list(rows)

