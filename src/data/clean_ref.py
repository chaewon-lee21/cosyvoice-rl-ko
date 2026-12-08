"""Clean a user-recorded reference clip before voice transfer.

Recorded references usually carry a lead-in (mic click, breath, chair noise, silence) and a tail
(key press, silence).  `librosa.effects.trim` keys off the loudest sample, so a single click survives
it; here we look for *sustained* speech energy instead: the first/last run of >= MIN_RUN seconds of
frames above an adaptive threshold bounds the keep region, padded by PAD seconds.  Then: cap at the
speech-tokenizer limit (30 s), peak-normalise, estimate SNR.  Returns the cleaned path and a report.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

FRAME_S = 0.025
HOP_S = 0.010
MIN_RUN_S = 0.20   # shortest energy run that counts as speech (a click is ~20-50 ms)
PAD_S = 0.15       # keep this much context around the speech region
MAX_S = 30.0       # CosyVoice speech tokenizer refuses longer prompts
THRESH_DB_BELOW_PEAK = 30.0  # frame counts as speech if within this many dB of the loudest frames
STRONG_DB_BELOW_PEAK = 15.0  # a run must contain a frame this close to the peak to anchor the region (breaths/noise bursts don't)
NOISE_MARGIN_DB = 10.0       # ... and this far above the clip's own noise floor (10th-percentile frame); relative, so quiet recordings work


def _frame_rms_db(y: np.ndarray, sr: int) -> np.ndarray:
    n, h = int(FRAME_S * sr), int(HOP_S * sr)
    if len(y) < n:
        return np.array([20 * np.log10(np.sqrt(np.mean(y**2)) + 1e-9)])
    idx = np.arange(0, len(y) - n + 1, h)
    frames = np.stack([y[i:i + n] for i in idx])
    return 20 * np.log10(np.sqrt(np.mean(frames**2, axis=1)) + 1e-9)


def speech_bounds(y: np.ndarray, sr: int) -> tuple[int, int]:
    """Sample bounds [start, end) of the sustained-speech region (padded)."""
    db = _frame_rms_db(y, sr)
    peak = float(np.percentile(db, 95))  # robust to a single click
    floor = float(np.percentile(db, 10))
    # an absolute floor (was -45 dBFS) cut real speech from quiet recordings (peak ~-42 dBFS); stay relative
    voiced = db > max(peak - THRESH_DB_BELOW_PEAK, floor + NOISE_MARGIN_DB)
    min_run = max(1, int(MIN_RUN_S / HOP_S))
    runs, i = [], 0
    while i < len(voiced):
        if voiced[i]:
            j = i
            while j < len(voiced) and voiced[j]:
                j += 1
            if j - i >= min_run:
                runs.append((i, j))
            i = j
        else:
            i += 1
    # anchor on runs that contain strong (vowel-level) energy; breaths and noise bursts are sustained but weak.
    # The kept region spans from the start of the voiced run holding the first strong frame to the end of the
    # voiced run holding the last one, so soft onsets/offsets attached to real speech survive.
    strong = [(a, b) for a, b in runs if db[a:b].max() > peak - STRONG_DB_BELOW_PEAK]
    if not strong:
        strong = runs
    if not runs:
        return 0, len(y)
    h = int(HOP_S * sr)
    start = max(0, strong[0][0] * h - int(PAD_S * sr))
    end = min(len(y), strong[-1][1] * h + int(FRAME_S * sr) + int(PAD_S * sr))
    return start, end


def clean_reference(src: Path, out_dir: Path, enabled: bool = True) -> tuple[Path, dict]:
    import soundfile as sf

    from src.data.prepare import estimate_snr_db, load_audio

    y, sr = load_audio(src)
    total = len(y) / sr
    info = {"orig_sec": round(total, 2), "cut_head_sec": 0.0, "cut_tail_sec": 0.0, "capped": False}
    if enabled:
        s, e = speech_bounds(y, sr)
        info["cut_head_sec"], info["cut_tail_sec"] = round(s / sr, 2), round((len(y) - e) / sr, 2)
        y = y[s:e]
    if len(y) / sr > MAX_S:
        y = y[: int(MAX_S * sr)]
        info["capped"] = True
    peak = float(np.abs(y).max()) if len(y) else 0.0
    if peak > 0:
        y = y / peak * 0.95
    info["sec"] = round(len(y) / sr, 2)
    info["snr_db"] = round(estimate_snr_db(y, sr), 1) if len(y) > sr // 2 else None
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{src.stem}_clean.wav"
    sf.write(str(out), y.astype(np.float32), sr, subtype="PCM_16")
    return out, info


def describe(info: dict) -> str:
    s = f"참조 정리: {info['orig_sec']}s → {info['sec']}s (앞 {info['cut_head_sec']}s / 뒤 {info['cut_tail_sec']}s 제거"
    if info["capped"]:
        s += ", 30s 초과분 잘림"
    s += f"), SNR {info['snr_db']} dB" if info.get("snr_db") is not None else ")"
    if info.get("snr_db") is not None and info["snr_db"] < 15:
        s += " ⚠ 잡음이 큽니다 — 조용한 곳에서 다시 녹음하면 유사도가 올라갑니다"
    if info["sec"] < 3:
        s += " ⚠ 3초 미만 — 더 긴 클립을 권장합니다"
    return s


if __name__ == "__main__":  # self-check: noise + click lead-in and noisy tail around a 1 kHz 'speech' burst
    sr = 16000
    rng = np.random.default_rng(0)
    noise = lambda sec, amp: rng.normal(0, amp, int(sec * sr))
    click = np.zeros(int(0.03 * sr)); click[:40] = 0.9
    speech = 0.3 * np.sin(2 * np.pi * 220 * np.arange(int(2.0 * sr)) / sr) * (0.6 + 0.4 * np.sign(np.sin(2 * np.pi * 3 * np.arange(int(2.0 * sr)) / sr)))
    breath = (rng.normal(0, 0.02, int(0.3 * sr)) * np.hanning(int(0.3 * sr))).astype(np.float32)
    y = np.concatenate([noise(1.5, 0.003), click, breath, noise(0.5, 0.003), speech, noise(1.2, 0.003)]).astype(np.float32)
    s, e = speech_bounds(y, sr)
    exp_s, exp_e = int((1.5 + 0.03 + 0.3 + 0.5) * sr), int((1.5 + 0.03 + 0.3 + 0.5 + 2.0) * sr)
    assert abs(s - (exp_s - int(PAD_S * sr))) < 0.1 * sr, (s / sr, exp_s / sr)
    assert abs(e - (exp_e + int(PAD_S * sr))) < 0.1 * sr, (e / sr, exp_e / sr)
    print(f"self-check OK: kept {s/sr:.2f}-{e/sr:.2f}s of {len(y)/sr:.2f}s (speech at 2.33-4.33s; click at 1.50s and breath at 1.53-1.83s dropped)")
