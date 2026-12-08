"""Speaker-similarity reward: cosine similarity between speaker embeddings of the synthesised
waveform and the reference clip, averaged over an ensemble of SV models.

Models (ids and licences verified 2026-09-10):
  wavlm_sv : microsoft/wavlm-base-plus-sv      (transformers WavLMForXVector, 512-d, 16 kHz)
  campp    : campplus.onnx shipped with CosyVoice (CAM++, 192-d, 16 kHz kaldi fbank)
  ecapa    : speechbrain/spkrec-ecapa-voxceleb  (speechbrain EncoderClassifier, 192-d, 16 kHz)
Each embedder is instantiated once per process (module-level registry).
"""
from __future__ import annotations

from typing import Any, Optional

import numpy as np
import torch

from src.backbone.runtime import CosyVoiceRuntime, ReferenceBundle
from src.config import Settings
from src.rewards.base import Reward, RewardItem, RewardResult


class SpeakerEmbedder:
    name: str = "base"

    def embed(self, wavs_16k: list[np.ndarray]) -> torch.Tensor:  # (B, D), L2-normalised, on CPU
        raise NotImplementedError


class WavLMSVEmbedder(SpeakerEmbedder):
    name = "wavlm_sv"
    chunk = 8

    def __init__(self, model_id: str, device: str):
        from transformers import Wav2Vec2FeatureExtractor, WavLMForXVector

        self.device = device
        self.fe = Wav2Vec2FeatureExtractor.from_pretrained(model_id)
        self.model = WavLMForXVector.from_pretrained(model_id).to(device).eval()

    @torch.no_grad()
    def embed(self, wavs_16k):
        out = []
        for i in range(0, len(wavs_16k), self.chunk):  # chunked: one padded batch of a whole eval set (50 clips, one of them 25 s) ran out of 24 GB
            inputs = self.fe([np.asarray(w, dtype=np.float32) for w in wavs_16k[i:i + self.chunk]], sampling_rate=16000,
                             padding=True, return_tensors="pt").to(self.device)
            out.append(torch.nn.functional.normalize(self.model(**inputs).embeddings.float(), dim=-1).cpu())
        return torch.cat(out)


class CamPPEmbedder(SpeakerEmbedder):
    name = "campp"

    def __init__(self, runtime: CosyVoiceRuntime):
        self.runtime = runtime

    @torch.no_grad()
    def embed(self, wavs_16k):
        embs = [torch.from_numpy(self.runtime.campplus_embedding(w)) for w in wavs_16k]
        return torch.nn.functional.normalize(torch.stack(embs).float(), dim=-1)


class EcapaEmbedder(SpeakerEmbedder):
    name = "ecapa"

    def __init__(self, model_id: str, device: str, cache_dir: Optional[str] = None):
        from speechbrain.inference.speaker import EncoderClassifier

        self.device = device
        kwargs = {"source": model_id, "run_opts": {"device": device}}
        if cache_dir:
            kwargs["savedir"] = cache_dir
        self.model = EncoderClassifier.from_hparams(**kwargs)
        self.model.eval()

    @torch.no_grad()
    def embed(self, wavs_16k):
        out = []
        for w in wavs_16k:  # variable lengths; speechbrain pads with wav_lens, simpler to loop
            sig = torch.from_numpy(np.asarray(w, dtype=np.float32)).unsqueeze(0).to(self.device)
            out.append(self.model.encode_batch(sig).squeeze(0).squeeze(0).float().cpu())
        return torch.nn.functional.normalize(torch.stack(out), dim=-1)


_REGISTRY: dict[str, SpeakerEmbedder] = {}


def get_embedder(name: str, settings: Settings, runtime: Optional[CosyVoiceRuntime], device: Optional[str] = None) -> SpeakerEmbedder:
    if name in _REGISTRY:
        return _REGISTRY[name]
    device = device or settings.reward_device
    if name == "wavlm_sv":
        emb = WavLMSVEmbedder(settings.SV_WAVLM_MODEL_ID, device)
    elif name == "campp":
        if runtime is None:
            raise ValueError("campp embedder needs the CosyVoice runtime (campplus.onnx)")
        emb = CamPPEmbedder(runtime)
    elif name == "ecapa":
        emb = EcapaEmbedder(settings.SV_ECAPA_MODEL_ID, device, cache_dir=str(settings.output_dir / "cache" / "ecapa"))
    else:
        raise ValueError(f"unknown SV model {name!r}")
    _REGISTRY[name] = emb
    return emb


class SpeakerSimReward(Reward):
    name = "sim"

    def __init__(self, model_names: list[str], settings: Settings, runtime: Optional[CosyVoiceRuntime], device: Optional[str] = None):
        if not model_names:
            raise ValueError("SpeakerSimReward needs at least one SV model")
        self.embedders = [get_embedder(n, settings, runtime, device) for n in model_names]
        self._ref_cache: dict[tuple[str, str], torch.Tensor] = {}

    def reference_embedding(self, embedder: SpeakerEmbedder, ref: ReferenceBundle) -> torch.Tensor:
        """Target embedding.  Default: the prompt clip.  If the reference carries `sim_target_wavs` (speaker
        centroid, or the speaker's real Korean clips for a synthetic-English prompt) the target is the
        L2-normalised mean of those clips' embeddings — a less content/channel-noisy and, for cross-lingual
        prompts, language-matched notion of 'this speaker'."""
        key = (embedder.name, ref.ref_id)
        if key not in self._ref_cache:
            wavs = ref.extra.get("sim_target_wavs")
            if wavs:
                import librosa

                E = embedder.embed([librosa.load(str(w), sr=16000)[0] for w in wavs])
                E = E / E.norm(dim=-1, keepdim=True)
                self._ref_cache[key] = torch.nn.functional.normalize(E.mean(dim=0), dim=-1)
            else:
                self._ref_cache[key] = embedder.embed([ref.wav_16k])[0]
        return self._ref_cache[key]

    def score_batch(self, items: list[RewardItem], context: dict[str, Any]) -> RewardResult:
        per_model: dict[str, list[float]] = {}
        for emb in self.embedders:
            out = emb.embed([it.wav16k for it in items])
            refs = torch.stack([self.reference_embedding(emb, it.ref) for it in items])
            sims = torch.nn.functional.cosine_similarity(out, refs, dim=-1)
            per_model[emb.name] = [float(s) for s in sims]
        values = [float(np.mean([per_model[m][i] for m in per_model])) for i in range(len(items))]
        extras = {f"sim_{m}": v for m, v in per_model.items()}
        return RewardResult(values=values, extras=extras)
