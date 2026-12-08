"""Prosody reward (heuristic, off by default): closeness of the synthesised clip's log-F0 and
energy statistics to the reference clip, normalised by the reference's own spread.

    prosody = 0.5 * exp(-|mu_f0(out) - mu_f0(ref)| / (sd_f0(ref) + eps))
            + 0.5 * exp(-|cv_energy(out) - cv_energy(ref)| / (cv_energy(ref) + eps))   in (0, 1]

F0 comes from librosa.yin on 16 kHz audio (voiced frames only).  No published constants are
involved; the scale is fully data-driven from the reference clip.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from src.rewards.base import Reward, RewardItem, RewardResult

_EPS = 1e-6


def prosody_stats(wav16k: np.ndarray) -> dict[str, float]:
    import librosa

    wav = np.asarray(wav16k, dtype=np.float32)
    if len(wav) < 4096:
        return {"logf0_mean": 0.0, "logf0_std": _EPS, "energy_cv": 0.0}
    f0 = librosa.yin(wav, fmin=60, fmax=500, sr=16000, frame_length=1024, hop_length=256)
    rms = librosa.feature.rms(y=wav, frame_length=1024, hop_length=256)[0]
    voiced = rms > (0.1 * rms.max() + _EPS)
    f0v = f0[voiced] if voiced.any() else f0
    logf0 = np.log(np.clip(f0v, 60, 500))
    return {
        "logf0_mean": float(logf0.mean()),
        "logf0_std": float(logf0.std()),
        "energy_cv": float(rms.std() / (rms.mean() + _EPS)),
    }


class ProsodyReward(Reward):
    name = "prosody"

    def __init__(self):
        self._ref_cache: dict[str, dict[str, float]] = {}

    def _ref_stats(self, ref) -> dict[str, float]:
        if ref.ref_id not in self._ref_cache:
            self._ref_cache[ref.ref_id] = prosody_stats(ref.wav_16k)
        return self._ref_cache[ref.ref_id]

    def score_batch(self, items: list[RewardItem], context: dict[str, Any]) -> RewardResult:
        values, f0_dist = [], []
        for it in items:
            out, ref = prosody_stats(it.wav16k), self._ref_stats(it.ref)
            d_f0 = abs(out["logf0_mean"] - ref["logf0_mean"]) / (ref["logf0_std"] + _EPS)
            d_en = abs(out["energy_cv"] - ref["energy_cv"]) / (ref["energy_cv"] + _EPS)
            values.append(0.5 * float(np.exp(-d_f0)) + 0.5 * float(np.exp(-d_en)))
            f0_dist.append(float(d_f0))
        return RewardResult(values=values, extras={"prosody_f0_dist": f0_dist})
