"""scripts/prepare_data.sh entry point.

For REFERENCE_CLIPS_DIR (zero-shot prompts) and TARGET_SPEAKER_AUDIO_DIR (SFT, optional):
  * load -> mono -> trim leading/trailing silence (PREP_TRIM_TOP_DB) -> duration & SNR checks
  * transcript from `<stem>.txt`, else ASR (REWARD_CER_ASR) unless REFERENCE_TRANSCRIPT_REQUIRED
  * optional speech-token extraction with the CosyVoice tokenizer (needs the model directory)
  * manifests (jsonl) + calibration.json (chars_per_sec for the length penalty)
PROMPT_TEXT_FILE is validated and written to prompts.jsonl.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

import numpy as np

from src.config import Settings, load_settings
from src.rewards.text_norm import normalize_text, script_matches

AUDIO_EXTS = (".wav", ".flac", ".ogg", ".mp3")


def estimate_snr_db(y: np.ndarray, sr: int) -> float:
    """Crude SNR: mean power of the loudest 20% frames vs the quietest 10% frames (dB)."""
    frame, hop = int(0.025 * sr), int(0.010 * sr)
    if len(y) < frame * 4:
        return 0.0
    n = 1 + (len(y) - frame) // hop
    idx = np.arange(frame)[None, :] + hop * np.arange(n)[:, None]
    power = np.sort((y[idx] ** 2).mean(axis=1))
    noise = power[: max(1, int(0.1 * len(power)))].mean() + 1e-10
    signal = power[-max(1, int(0.2 * len(power))):].mean() + 1e-10
    return float(10.0 * np.log10(signal / noise))


def load_audio(path: Path) -> tuple[np.ndarray, int]:
    import soundfile as sf

    y, sr = sf.read(str(path), dtype="float32", always_2d=True)
    return y.mean(axis=1), int(sr)


def clean_clip(path: Path, out_dir: Path, settings: Settings) -> tuple[Optional[dict], str]:
    import librosa
    import soundfile as sf

    y, sr = load_audio(path)
    if sr < 16000:
        return None, f"sample rate {sr} < 16000 (CosyVoice requires >= 16 kHz)"
    y, _ = librosa.effects.trim(y, top_db=settings.PREP_TRIM_TOP_DB)
    dur = len(y) / sr
    if dur < settings.PREP_MIN_SECONDS:
        return None, f"too short after trimming ({dur:.2f}s < {settings.PREP_MIN_SECONDS}s)"
    if dur > settings.PREP_MAX_SECONDS:
        return None, f"too long ({dur:.2f}s > {settings.PREP_MAX_SECONDS}s); split it first"
    snr = estimate_snr_db(y, sr)
    if snr < settings.PREP_MIN_SNR_DB:
        return None, f"estimated SNR {snr:.1f} dB < {settings.PREP_MIN_SNR_DB} dB"
    peak = float(np.abs(y).max())
    if peak > 0.99:
        y = y / peak * 0.95
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{path.stem}.wav"
    sf.write(str(out), y, sr, subtype="PCM_16")
    return {"id": path.stem, "path": str(out), "source": str(path), "sr": sr, "duration": round(dur, 3),
            "snr_db": round(snr, 2)}, "ok"


def read_transcript_file(path: Path) -> Optional[str]:
    txt = path.with_suffix(".txt")
    if not txt.exists():
        return None
    lines = [l.strip() for l in txt.read_text(encoding="utf-8").splitlines() if l.strip()]
    return lines[0] if lines else None


def prepare_dir(kind: str, src_dir: Path, settings: Settings, runtime, asr_getter, with_tokens: bool) -> list[dict]:
    files = sorted(p for p in src_dir.iterdir() if p.suffix.lower() in AUDIO_EXTS) if src_dir.is_dir() else []
    out_dir = settings.processed_dir / kind
    records = []
    for p in files:
        rec, why = clean_clip(p, out_dir, settings)
        if rec is None:
            print(f"[prepare:{kind}] skip {p.name}: {why}")
            continue
        text = read_transcript_file(p)
        source = "file"
        if text is None:
            if settings.REFERENCE_TRANSCRIPT_REQUIRED:
                raise SystemExit(f"[prepare:{kind}] {p.name} has no {p.stem}.txt and REFERENCE_TRANSCRIPT_REQUIRED=true")
            asr = asr_getter()
            y16, _ = load_audio(Path(rec["path"]))
            import librosa

            y16 = librosa.resample(y16, orig_sr=rec["sr"], target_sr=16000)
            text = asr.transcribe([y16])[0]
            source = f"asr:{asr.name}"
            Path(rec["path"]).with_suffix(".auto.txt").write_text(text + "\n", encoding="utf-8")
        rec["transcript"] = text
        rec["transcript_source"] = source
        rec["n_chars"] = len(normalize_text(text, settings.LANGUAGE))
        rec["same_lang"] = script_matches(text, settings.LANGUAGE)
        if with_tokens and runtime is not None:
            rec["rows"] = runtime.extract_speech_rows(Path(rec["path"]))
        records.append(rec)
        print(f"[prepare:{kind}] ok   {p.name}: {rec['duration']}s snr={rec['snr_db']}dB transcript({source})={text[:40]!r}")
    return records


def validate_prompts(settings: Settings) -> list[str]:
    path = settings.path(settings.PROMPT_TEXT_FILE)
    if not path.exists():
        raise SystemExit(f"PROMPT_TEXT_FILE={path} not found (see data/prompts.example.txt)")
    seen, prompts = set(), []
    for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        t = line.strip()
        if not t or t.startswith("#"):
            continue
        if len(normalize_text(t, settings.LANGUAGE)) < 2:
            print(f"[prepare:prompts] line {i}: too short after normalisation, skipped: {t!r}")
            continue
        if "<|" in t and "|>" in t:
            raise SystemExit(f"[prepare:prompts] line {i} contains control tokens; not allowed: {t!r}")
        if t in seen:
            continue
        seen.add(t)
        prompts.append(t)
    if not prompts:
        raise SystemExit("PROMPT_TEXT_FILE has no usable sentences")
    return prompts


def calibrate(records: list[dict]) -> dict:
    # global chars/sec must come from clips spoken in the target language: an English clip's letters/sec
    # would inflate the Korean rate
    same = [r for r in records if r.get("same_lang", True)]
    records = same or records
    chars = sum(r["n_chars"] for r in records)
    secs = sum(r["duration"] for r in records)
    return {"chars_per_sec": round(chars / secs, 4) if secs > 0 else None, "n_clips": len(records),
            "total_seconds": round(secs, 2), "total_chars": chars}


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Clean reference/speaker clips, resolve transcripts, calibrate.")
    parser.add_argument("--with-tokens", choices=["auto", "yes", "no"], default="auto",
                        help="extract CosyVoice speech tokens now (needs the model dir); auto = if available")
    args = parser.parse_args(argv)
    settings = load_settings()

    runtime = None
    if args.with_tokens != "no":
        try:
            from src.backbone.runtime import CosyVoiceRuntime

            runtime = CosyVoiceRuntime(settings)
        except FileNotFoundError as e:
            if args.with_tokens == "yes":
                raise
            print(f"[prepare] speech tokens skipped ({e}); they will be extracted at training time")

    _asr = {}

    def asr_getter():
        if "asr" not in _asr:
            from src.rewards.asr_cer import get_asr

            print(f"[prepare] loading ASR ({settings.REWARD_CER_ASR}) for missing transcripts ...")
            _asr["asr"] = get_asr(settings)
        return _asr["asr"]

    with_tokens = runtime is not None
    refs = prepare_dir("reference", settings.path(settings.REFERENCE_CLIPS_DIR), settings, runtime, asr_getter, with_tokens)
    if not refs:
        raise SystemExit(f"no usable reference clips in {settings.REFERENCE_CLIPS_DIR}")
    spk = prepare_dir("speaker", settings.path(settings.TARGET_SPEAKER_AUDIO_DIR), settings, runtime, asr_getter, with_tokens)
    if settings.SFT_ENABLED and not spk:
        print("[prepare] WARNING: SFT_ENABLED=true but TARGET_SPEAKER_AUDIO_DIR has no usable clips; "
              "train_sft.sh will fall back to the reference clips only")
    prompts = validate_prompts(settings)

    write_jsonl(settings.reference_manifest, refs)
    write_jsonl(settings.speaker_manifest, spk)
    write_jsonl(settings.prompts_manifest, [{"id": f"p{i:05d}", "text": t} for i, t in enumerate(prompts)])
    calib = calibrate(refs + spk)
    settings.calibration_file.write_text(json.dumps(calib, indent=2))
    print(f"[prepare] reference clips: {len(refs)} | speaker clips: {len(spk)} | prompts: {len(prompts)}")
    print(f"[prepare] calibration: {calib} -> {settings.calibration_file}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
