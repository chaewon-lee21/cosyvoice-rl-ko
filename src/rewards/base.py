"""Reward interface.

Spec (TASK §5): `(wav, sr, ref_wav, text) -> float`.  Components are batched for throughput and
receive `RewardItem`s carrying the decoded waveform, its sample rate, the reference clip and the
target text; `Reward.score` keeps the single-sample signature for ad-hoc use.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from src.backbone.runtime import ReferenceBundle


@dataclass
class RewardItem:
    key: str  # unique id inside the batch (prompt index / rollout index)
    text: str  # target sentence
    wav: np.ndarray  # decoded waveform (float32) at `sr`
    sr: int
    wav16k: np.ndarray  # same waveform resampled to 16 kHz (all reward models take 16 kHz)
    ref: ReferenceBundle
    rows: list[int] = field(default_factory=list)  # acoustic speech tokens of the completion
    terminated: bool = True  # ended with a stop token
    n_invalid: int = 0  # non-speech tokens the policy emitted (should be 0)
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def duration(self) -> float:
        return float(len(self.wav) / self.sr)


@dataclass
class RewardResult:
    values: list[float]
    extras: dict[str, list] = field(default_factory=dict)  # per-item diagnostics (same length)


class Reward(ABC):
    name: str = "reward"

    @abstractmethod
    def score_batch(self, items: list[RewardItem], context: dict[str, Any]) -> RewardResult:
        """Return one value per item.  `context` is shared across components within one batch
        (e.g. ASR transcripts computed by the CER component are reused by others)."""

    def score(self, wav: np.ndarray, sr: int, ref: ReferenceBundle, text: str) -> float:
        item = RewardItem(key="0", text=text, wav=wav, sr=sr, wav16k=resample_to_16k(wav, sr), ref=ref)
        return self.score_batch([item], {}).values[0]


def resample_to_16k(wav: np.ndarray, sr: int) -> np.ndarray:
    if sr == 16000:
        return np.asarray(wav, dtype=np.float32)
    import librosa

    return librosa.resample(np.asarray(wav, dtype=np.float32), orig_sr=sr, target_sr=16000)
