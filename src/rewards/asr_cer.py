"""ASR-based intelligibility reward: reward = 1 - CER(text, ASR(wav)) in [0, 1].

Backends (verified 2026-09-10):
  whisper_large_v3 : openai/whisper-large-v3 via the transformers ASR pipeline (Apache-2.0)
  sensevoice       : FunAudioLLM/SenseVoiceSmall via funasr AutoModel(hub="hf") (FunASR model licence)
The transcript and its overlap with the *reference-clip transcript* are exported as diagnostics so
that "read the prompt instead of the target text" reward hacking is visible in the logs.
"""
from __future__ import annotations

from typing import Any, Optional

import numpy as np

from src.config import Settings
from src.rewards.base import Reward, RewardItem, RewardResult
from src.rewards.text_norm import character_error_rate, overlap_ratio, text_lang

WHISPER_LANGUAGE_NAMES = {
    "ko": "korean", "en": "english", "zh": "chinese", "ja": "japanese", "yue": "cantonese",
    "de": "german", "es": "spanish", "fr": "french", "it": "italian", "ru": "russian",
}
SENSEVOICE_LANGUAGES = {"ko": "ko", "en": "en", "zh": "zh", "ja": "ja", "yue": "yue"}


class ASRBackend:
    name = "asr"

    def transcribe(self, wavs_16k: list[np.ndarray]) -> list[str]:
        raise NotImplementedError


class WhisperHFBackend(ASRBackend):
    name = "whisper_large_v3"

    def __init__(self, model_id: str, device: str, language: str, batch_size: int):
        import torch
        from transformers import pipeline

        self.language = WHISPER_LANGUAGE_NAMES[language]
        self.batch_size = batch_size
        dtype = torch.float16 if device.startswith("cuda") else torch.float32
        self.pipe = pipeline("automatic-speech-recognition", model=model_id, torch_dtype=dtype, device=device)

    def transcribe(self, wavs_16k, language: Optional[str] = None):
        """`language`: None = the configured LANGUAGE; "auto" = let Whisper detect; else a LANGUAGE code (ko/en/...)."""
        inputs = [{"raw": np.asarray(w, dtype=np.float32), "sampling_rate": 16000} for w in wavs_16k]
        gen = {"task": "transcribe"}
        if language != "auto":
            gen["language"] = self.language if language is None else WHISPER_LANGUAGE_NAMES[language]
        outs = self.pipe(inputs, batch_size=self.batch_size, chunk_length_s=30, generate_kwargs=gen)
        if isinstance(outs, dict):
            outs = [outs]
        return [o["text"].strip() for o in outs]


class SenseVoiceBackend(ASRBackend):
    name = "sensevoice"

    def __init__(self, model_id: str, device: str, language: str):
        from funasr import AutoModel

        if language not in SENSEVOICE_LANGUAGES:
            raise ValueError(f"SenseVoice does not support LANGUAGE={language}; use whisper_large_v3")
        self.language = SENSEVOICE_LANGUAGES[language]
        self.model = AutoModel(model=model_id, device=device, hub="hf", disable_update=True)

    def transcribe(self, wavs_16k, language: Optional[str] = None):
        from funasr.utils.postprocess_utils import rich_transcription_postprocess

        lang = self.language if language is None else "auto" if language == "auto" else SENSEVOICE_LANGUAGES[language]
        res = self.model.generate(input=[np.asarray(w, dtype=np.float32) for w in wavs_16k], fs=16000,
                                  language=lang, use_itn=True, batch_size_s=60)
        return [rich_transcription_postprocess(r["text"]).strip() for r in res]


_BACKENDS: dict[str, ASRBackend] = {}


def get_asr(settings: Settings, device: Optional[str] = None, name: Optional[str] = None) -> ASRBackend:
    name = name or settings.REWARD_CER_ASR.split("+")[0]  # "a+b" = reward ensemble (CerReward); single-ASR callers get the first
    if name in _BACKENDS:
        return _BACKENDS[name]
    device = device or settings.reward_device
    if name == "whisper_large_v3":
        be = WhisperHFBackend(settings.ASR_WHISPER_MODEL_ID, device, settings.LANGUAGE, settings.REWARD_BATCH_SIZE)
    elif name == "sensevoice":
        be = SenseVoiceBackend(settings.ASR_SENSEVOICE_MODEL_ID, device, settings.LANGUAGE)
    else:
        raise ValueError(f"unknown ASR backend {name!r}")
    _BACKENDS[name] = be
    return be


class CerReward(Reward):
    """1 - CER.  REWARD_CER_ASR="a+b" averages the CER of several ASRs (a policy cannot please one recogniser's quirks);
    each item is transcribed in the language of its own target text (mixed ko/en prompt pools)."""
    name = "cer"

    def __init__(self, settings: Settings, device: Optional[str] = None, asr_name: Optional[str] = None):
        self.lang = settings.LANGUAGE
        self.names = (asr_name or settings.REWARD_CER_ASR).split("+")
        self.asrs = [get_asr(settings, device, n) for n in self.names]
        self.asr = self.asrs[0]

    def score_batch(self, items: list[RewardItem], context: dict[str, Any]) -> RewardResult:
        langs = [text_lang(it.text, self.lang) for it in items]
        per_asr = []
        for asr in self.asrs:
            hyps = [""] * len(items)
            for lang in sorted(set(langs)):
                idx = [i for i, x in enumerate(langs) if x == lang]
                for i, h in zip(idx, asr.transcribe([items[i].wav16k for i in idx], language=lang), strict=True):
                    hyps[i] = h
            per_asr.append(hyps)
        transcripts = per_asr[0]
        context["transcripts"] = transcripts
        each = [[character_error_rate(it.text, h, lang) for it, h, lang in zip(items, hyps, langs, strict=True)] for hyps in per_asr]
        cers = [float(np.mean(c)) for c in zip(*each)]
        overlaps = []
        for it, hyp, lang in zip(items, transcripts, langs, strict=True):
            ref_transcript = it.ref.extra.get("transcript", it.ref.prompt_text)
            overlaps.append(overlap_ratio(hyp, ref_transcript, lang))
        extras = {"cer": cers, "transcript": transcripts, "ref_overlap": overlaps}
        if len(self.asrs) > 1:
            for n, c, h in zip(self.names, each, per_asr):
                extras[f"cer_{n}"] = c
                extras[f"transcript_{n}"] = h
        return RewardResult(values=[1.0 - c for c in cers], extras=extras)
