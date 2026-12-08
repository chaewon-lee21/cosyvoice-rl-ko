"""Metric computation with models that were NOT used as training rewards where it matters:
SIM uses EVAL_SV_MODEL_HELDOUT; CER uses REWARD_CER_ASR (intelligibility is not gamed by ASR
identity); MOS uses REWARD_MOS_MODEL."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from src.backbone.runtime import CosyVoiceRuntime, ReferenceBundle
from src.config import Settings
from src.rewards.base import RewardItem, resample_to_16k


@dataclass
class MetricRow:
    sim_heldout: float
    sim_wavlm: Optional[float]
    cer: float
    mos: Optional[float]
    duration: float
    transcript: str


class Evaluator:
    def __init__(self, settings: Settings, runtime: CosyVoiceRuntime, with_mos: bool = True):
        from src.rewards.asr_cer import CerReward
        from src.rewards.speaker_sim import SpeakerSimReward

        self.settings = settings
        self.runtime = runtime
        self.sim = SpeakerSimReward([settings.EVAL_SV_MODEL_HELDOUT], settings, runtime)
        # WavLM-SV is evaluation-only for the flow stage (CAM++ is the flow reward); reported alongside the held-out SV
        self.sim_wavlm = SpeakerSimReward(["wavlm_sv"], settings, runtime) if settings.EVAL_SV_MODEL_HELDOUT != "wavlm_sv" else None
        self.cer = CerReward(settings)
        self.mos = None
        if with_mos:
            try:
                from src.rewards.mos import MOSReward

                self.mos = MOSReward(settings)
            except Exception as e:  # MOS predictor optional at eval time
                print(f"[eval] MOS predictor unavailable ({e}); MOS column will be empty")

    def items(self, wavs: list[np.ndarray], texts: list[str], refs: list[ReferenceBundle]) -> list[RewardItem]:
        sr = self.runtime.sample_rate
        return [RewardItem(key=str(i), text=t, wav=w, sr=sr, wav16k=resample_to_16k(w, sr), ref=r)
                for i, (w, t, r) in enumerate(zip(wavs, texts, refs, strict=True))]

    def evaluate(self, wavs, texts, refs) -> list[MetricRow]:
        items = self.items(wavs, texts, refs)
        ctx: dict = {}
        sims = self.sim.score_batch(items, ctx).values
        wl = self.sim_wavlm.score_batch(items, ctx).values if self.sim_wavlm is not None else [None] * len(items)
        cer_res = self.cer.score_batch(items, ctx)
        mos = self.mos.score_batch(items, ctx).values if self.mos is not None else [None] * len(items)
        return [MetricRow(float(s), (float(w) if w is not None else None), float(c), (float(m) if m is not None else None), it.duration, tr)
                for s, w, c, m, it, tr in zip(sims, wl, cer_res.extras["cer"], mos, items, cer_res.extras["transcript"])]


def summarize(rows: list[MetricRow]) -> dict:
    if not rows:
        return {"n": 0}
    mos = [r.mos for r in rows if r.mos is not None]
    wl = [r.sim_wavlm for r in rows if r.sim_wavlm is not None]
    return {
        "n": len(rows),
        "sim_heldout": float(np.mean([r.sim_heldout for r in rows])),
        "sim_wavlm": float(np.mean(wl)) if wl else None,
        "cer": float(np.mean([r.cer for r in rows])),
        "mos": float(np.mean(mos)) if mos else None,
        "duration": float(np.mean([r.duration for r in rows])),
    }
