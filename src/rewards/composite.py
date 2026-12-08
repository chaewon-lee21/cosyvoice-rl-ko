"""Composite reward used by GRPO (TRL reward callable) and by best-of-N selection in evaluation.

Pipeline per batch:  completion ids -> acoustic rows -> flow+hift decode (REWARD_DEVICE)
                     -> 16 kHz -> enabled components (batched) -> gate/normalise/weight
Every component value and the final value are logged (JSONL + TRL metrics + completion table).
All models are created once per process (this object is built once in the training script).
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np

from src.backbone.policy import PolicyBundle
from src.backbone.runtime import CosyVoiceRuntime, ReferenceBundle
from src.config import Settings
from src.rewards.aggregate import AggregateSpec, aggregate
from src.rewards.base import Reward, RewardItem, resample_to_16k


class CompositeReward:
    __name__ = "composite_reward"  # TRL uses the callable name in metric keys

    def __init__(
        self,
        settings: Settings,
        runtime: CosyVoiceRuntime,
        refs: dict[str, ReferenceBundle],
        policy: PolicyBundle,
        group_size: int,
        log_dir: Path,
        chars_per_sec: Optional[float] = None,
    ):
        from src.rewards.asr_cer import CerReward
        from src.rewards.length_penalty import LengthPenaltyReward
        from src.rewards.mos import MOSReward
        from src.rewards.prosody import ProsodyReward
        from src.rewards.speaker_sim import SpeakerSimReward

        self.settings = settings
        self.runtime = runtime
        self.refs = refs
        self.policy = policy
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = self.log_dir / "reward_log.jsonl"
        self.calls = 0

        self.components: dict[str, Reward] = {}
        weights: dict[str, float] = {}
        s = settings
        if s.REWARD_CER_ENABLED:  # first: its transcripts feed the gate and the hack detector
            self.components["cer"] = CerReward(s)
            weights["cer"] = s.REWARD_CER_WEIGHT
        if s.REWARD_SIM_ENABLED:
            self.components["sim"] = SpeakerSimReward(s.sim_models, s, runtime)
            weights["sim"] = s.REWARD_SIM_WEIGHT
        if s.REWARD_MOS_ENABLED:
            self.components["mos"] = MOSReward(s)
            weights["mos"] = s.REWARD_MOS_WEIGHT
        if s.REWARD_PROSODY_ENABLED:
            self.components["prosody"] = ProsodyReward()
            weights["prosody"] = s.REWARD_PROSODY_WEIGHT
        if s.REWARD_LENGTH_PENALTY_ENABLED:
            if chars_per_sec is None:
                raise ValueError("length penalty enabled but chars_per_sec unknown (run scripts/prepare_data.sh)")
            self.components["length"] = LengthPenaltyReward(chars_per_sec, s.REWARD_LENGTH_TOLERANCE, s.LANGUAGE)
            weights["length"] = 1.0  # penalty in [-1, 0]; scale is the tolerance, not a weight key
        self.spec = AggregateSpec(
            weights=weights,
            normalization=s.REWARD_NORMALIZATION,
            cer_gate_threshold=s.REWARD_CER_GATE_THRESHOLD,
            group_size=group_size,
        )

    # ------------------------------------------------------------------ item construction
    def make_items(self, completion_ids: list[list[int]], ref_ids: list[str], texts: list[str],
                   keys: Optional[list[str]] = None) -> list[RewardItem]:
        items = []
        for i, (ids, ref_id, text) in enumerate(zip(completion_ids, ref_ids, texts, strict=True)):
            rows, terminated, n_invalid = self.policy.completion_to_rows(list(ids))
            ref = self.refs[ref_id]
            wav = self.runtime.tokens_to_wav(rows, ref)
            items.append(RewardItem(
                key=keys[i] if keys else str(i), text=text, wav=wav, sr=self.runtime.sample_rate,
                wav16k=resample_to_16k(wav, self.runtime.sample_rate), ref=ref, rows=rows,
                terminated=terminated, n_invalid=n_invalid,
            ))
        return items

    # ------------------------------------------------------------------ scoring
    def score_items(self, items: list[RewardItem], group_size: Optional[int] = None):
        context: dict[str, Any] = {}
        raw: dict[str, list[float]] = {}
        extras: dict[str, list] = {}
        for name, comp in self.components.items():
            res = comp.score_batch(items, context)
            raw[name] = list(res.values)
            extras.update(res.extras)
        spec = self.spec
        if group_size is not None and group_size != spec.group_size:
            spec = AggregateSpec(spec.weights, spec.normalization, spec.cer_gate_threshold, group_size)
        if spec.normalization != "none" and len(items) % spec.group_size != 0:
            spec = AggregateSpec(spec.weights, "none", spec.cer_gate_threshold, spec.group_size)
        final, normalized, gated = aggregate(raw, spec, cer_values=extras.get("cer"))
        return final, raw, normalized, extras, gated

    # ------------------------------------------------------------------ TRL entry point
    def __call__(self, prompts, completions, completion_ids, **kwargs) -> list[float]:
        t0 = time.time()
        ref_ids = kwargs["ref_id"]
        texts = kwargs["tts_text"]
        state = kwargs.get("trainer_state")
        step = int(getattr(state, "global_step", self.calls)) if state is not None else self.calls
        items = self.make_items(completion_ids, ref_ids, texts, keys=[f"{step}_{i}" for i in range(len(prompts))])
        final, raw, normalized, extras, gated = self.score_items(items)
        self._log(step, items, final, raw, normalized, extras, gated, kwargs, time.time() - t0)
        self.calls += 1
        return final

    def _log(self, step, items, final, raw, normalized, extras, gated, kwargs, seconds):
        log_metric = kwargs.get("log_metric")
        log_extra = kwargs.get("log_extra")
        n = len(items)
        with open(self.log_path, "a", encoding="utf-8") as f:
            for i, it in enumerate(items):
                rec = {
                    "step": step, "key": it.key, "ref_id": it.ref.ref_id, "text": it.text,
                    "n_tokens": len(it.rows), "duration": round(it.duration, 3), "terminated": it.terminated,
                    "n_invalid": it.n_invalid, "gated": bool(gated[i]), "final": final[i],
                    "raw": {k: v[i] for k, v in raw.items()}, "norm": {k: v[i] for k, v in normalized.items()},
                    "extras": {k: (v[i] if isinstance(v[i], (int, float, str, bool)) else str(v[i])) for k, v in extras.items()},
                }
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        if log_metric is not None:
            for k, v in raw.items():
                log_metric(f"reward_raw/{k}", float(np.mean(v)))
            log_metric("reward/final", float(np.mean(final)))
            log_metric("reward/gated_frac", float(np.mean(gated)))
            log_metric("reward/truncated_frac", float(np.mean([not it.terminated for it in items])))
            log_metric("reward/invalid_tokens", float(np.mean([it.n_invalid for it in items])))
            log_metric("reward/duration_mean", float(np.mean([it.duration for it in items])))
            if "ref_overlap" in extras:
                log_metric("reward/ref_overlap", float(np.mean(extras["ref_overlap"])))
                log_metric("reward/ref_overlap_max", float(np.max(extras["ref_overlap"])))
            log_metric("reward/seconds_per_batch", float(seconds))
        if log_extra is not None:
            for k in ("transcript", "cer", "ref_overlap", "mos", "length_ratio"):
                if k in extras:
                    log_extra(k, list(extras[k]))
            for k, v in raw.items():
                log_extra(f"raw_{k}", list(v))
        every = self.settings.REWARD_DUMP_AUDIO_EVERY
        if every > 0 and step % every == 0:
            import soundfile as sf

            d = self.log_dir / "rollouts" / f"step{step:06d}"
            d.mkdir(parents=True, exist_ok=True)
            for it, r in zip(items, final):
                sf.write(str(d / f"{it.key}_r{r:+.2f}.wav"), it.wav, it.sr)
        print(f"[reward] step={step} n={n} final={np.mean(final):+.3f} "
              + " ".join(f"{k}={np.mean(v):.3f}" for k, v in raw.items())
              + f" gated={int(np.sum(gated))} trunc={sum(not it.terminated for it in items)} ({seconds:.1f}s)")

    # ------------------------------------------------------------------ eval helper
    def make_items_from_wavs(self, wavs, texts, refs, keys=None):
        items = []
        for i, (w, t, r) in enumerate(zip(wavs, texts, refs, strict=True)):
            items.append(RewardItem(key=keys[i] if keys else str(i), text=t, wav=w, sr=self.runtime.sample_rate,
                                    wav16k=resample_to_16k(w, self.runtime.sample_rate), ref=r))
        return items
