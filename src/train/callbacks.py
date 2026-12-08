"""Periodic held-out evaluation during GRPO: SIM with the held-out SV model + CER on fixed sentences."""
from __future__ import annotations


import numpy as np
from transformers import TrainerCallback

from src.backbone.policy import PolicyBundle
from src.backbone.runtime import CosyVoiceRuntime, ReferenceBundle
from src.config import Settings
from src.rewards.base import RewardItem, resample_to_16k
from src.train.rollout import generate_completions


class HeldoutEvalCallback(TrainerCallback):
    def __init__(self, settings: Settings, policy: PolicyBundle, runtime: CosyVoiceRuntime,
                 refs: dict[str, ReferenceBundle], sentences: list[str], every: int, max_sentences: int = 8,
                 progress_dir=None):
        from src.rewards.asr_cer import CerReward
        from src.rewards.speaker_sim import SpeakerSimReward

        self.settings, self.policy, self.runtime, self.refs = settings, policy, runtime, refs
        self.sentences = sentences[:max_sentences]
        self.every = every
        self.progress_dir = progress_dir  # save wavs + progress.jsonl here (listenable training progress)
        self.sim = SpeakerSimReward([settings.EVAL_SV_MODEL_HELDOUT], settings, runtime)
        self.cer = CerReward(settings) if settings.REWARD_CER_ENABLED else None
        self._trainer = None

    def attach(self, trainer):
        self._trainer = trainer

    def on_train_begin(self, args, state, control, **kwargs):
        if state.global_step == 0:
            self._evaluate(0, kwargs.get("model"))  # baseline before any update

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step % self.every == 0:
            self._evaluate(state.global_step, kwargs.get("model"))

    def _evaluate(self, step: int, model):
        import torch

        if not self.sentences:
            return
        torch.manual_seed(self.settings.SEED)  # same sampling noise every time -> differences come from the weights
        ref_ids = sorted(self.refs)
        refs = [self.refs[ref_ids[i % len(ref_ids)]] for i in range(len(self.sentences))]
        prompts = [self.policy.build_prompt(r.prompt_text, s, r.llm_prompt_rows) for r, s in zip(refs, self.sentences)]
        n_text = [self.policy.n_text_tokens(s) for s in self.sentences]
        out = generate_completions(self.policy, prompts, n_text, self.settings, model=model, batch_size=len(prompts))
        items = []
        for i, (rows, r, s) in enumerate(zip(out["speech_rows"], refs, self.sentences)):
            wav = self.runtime.tokens_to_wav(rows, r)
            items.append(RewardItem(key=str(i), text=s, wav=wav, sr=self.runtime.sample_rate,
                                    wav16k=resample_to_16k(wav, self.runtime.sample_rate), ref=r, rows=rows,
                                    terminated=out["terminated"][i]))
        sims = self.sim.score_batch(items, {}).values
        cers, transcripts = [0.0] * len(items), [""] * len(items)
        if self.cer is not None:
            res = self.cer.score_batch(items, {})
            cers, transcripts = res.extras["cer"], res.extras["transcript"]
        logs = {f"heldout/sim_{self.settings.EVAL_SV_MODEL_HELDOUT}": float(np.mean(sims)),
                "heldout/cer": float(np.mean(cers)),
                "heldout/duration": float(np.mean([it.duration for it in items]))}
        if self.progress_dir is not None:
            import json

            import soundfile as sf

            d = self.progress_dir / f"step{step:06d}"
            d.mkdir(parents=True, exist_ok=True)
            with open(self.progress_dir / "progress.jsonl", "a", encoding="utf-8") as f:
                for i, it in enumerate(items):
                    wav = d / f"{i:02d}.wav"
                    sf.write(str(wav), it.wav, it.sr)
                    f.write(json.dumps({"step": step, "idx": i, "text": it.text, "ref_id": it.ref.ref_id,
                                        "ref_wav": str(it.ref.wav_path), "sim": float(sims[i]), "cer": float(cers[i]),
                                        "duration": it.duration, "terminated": it.terminated, "transcript": transcripts[i],
                                        "wav": f"{d.name}/{wav.name}"}, ensure_ascii=False) + "\n")
        # print first: Trainer.log() mutates the dict (adds e.g. epoch, possibly None) and a format error here
        # would kill the run
        print(f"[heldout] step={step} " + " ".join(f"{k}={v:.3f}" if isinstance(v, (int, float)) else f"{k}={v}" for k, v in logs.items()))
        if self._trainer is not None and step > 0:
            self._trainer.log(dict(logs))
