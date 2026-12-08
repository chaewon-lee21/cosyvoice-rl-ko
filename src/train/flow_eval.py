"""Held-out speaker-similarity probe used *during* flow training (the pilot's monotonic decline was only
found post hoc). Synthesises the cached listening sentences with the current flow and scores them with
ECAPA + WavLM against their reference clips. No SV model is used as a training signal here."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from src.backbone.runtime import CosyVoiceRuntime, ReferenceBundle
from src.config import Settings


class FlowEvaluator:
    def __init__(self, settings: Settings, runtime: CosyVoiceRuntime, refs: dict[str, ReferenceBundle],
                 listen_jsonl: Path, sv_names: tuple[str, ...] = ("ecapa", "wavlm_sv")):
        from src.rewards.speaker_sim import get_embedder

        self.s, self.rt, self.refs = settings, runtime, refs
        self.dev = runtime.cv.model.device
        self.flow = runtime.cv.model.flow
        self.hift = runtime.cv.model.hift
        self.items = [json.loads(l) for l in Path(listen_jsonl).read_text(encoding="utf-8").splitlines() if l.strip()]
        self.embedders = {n: get_embedder(n, settings, runtime, device=str(self.dev)) for n in sv_names}
        self._ref_cache: dict[tuple[str, str], torch.Tensor] = {}

    def _ref_emb(self, name: str, ref: ReferenceBundle) -> torch.Tensor:
        key = (name, ref.ref_id)
        if key not in self._ref_cache:
            self._ref_cache[key] = self.embedders[name].embed([ref.wav_16k])[0]
        return self._ref_cache[key]

    @torch.no_grad()
    def run(self) -> dict[str, float]:
        import librosa

        from cosyvoice.utils.mask import make_pad_mask

        was = self.flow.training
        self.flow.eval()
        sims: dict[str, list[float]] = {n: [] for n in self.embedders}
        durs = []
        for it in self.items:
            ref = self.refs[it["ref_id"]]
            emb = self.flow.spk_embed_affine_layer(F.normalize(ref.flow_embedding.to(self.dev), dim=1))
            pt = ref.flow_prompt_speech_token.to(self.dev)
            token = torch.cat([pt, torch.tensor([it["rows"]], dtype=pt.dtype, device=self.dev)], dim=1)
            tlen = torch.tensor([token.shape[1]], dtype=torch.int32, device=self.dev)
            mask_t = (~make_pad_mask(tlen)).unsqueeze(-1).to(emb)
            h, _ = self.flow.encoder(self.flow.input_embedding(torch.clamp(token, min=0)) * mask_t, tlen, streaming=False)
            mu = self.flow.encoder_proj(h).transpose(1, 2)
            T = mu.shape[2]
            feat = ref.prompt_speech_feat.to(self.dev)
            L1 = feat.shape[1]
            cond = torch.zeros(1, T, 80, device=self.dev, dtype=mu.dtype)
            cond[:, :L1] = feat
            m = torch.ones(1, 1, T, device=self.dev, dtype=mu.dtype)
            mel, _ = self.flow.decoder(mu=mu, mask=m, spks=emb, cond=cond.transpose(1, 2), n_timesteps=10)
            mel = mel[:, :, L1:]
            f0 = self.hift.f0_predictor(mel)
            src = self.hift.f0_upsamp(f0[:, None]).transpose(1, 2)
            src, _, _ = self.hift.m_source(src)
            wav = self.hift.decode(x=mel, s=src.transpose(1, 2))[0].float().cpu().numpy()
            durs.append(len(wav) / 24000)
            w16 = librosa.resample(wav, orig_sr=24000, target_sr=16000)
            for n, e in self.embedders.items():
                sims[n].append(float(F.cosine_similarity(e.embed([w16])[0], self._ref_emb(n, ref), dim=0)))
        self.flow.train(was)
        out = {f"sim_{n}": float(np.mean(v)) for n, v in sims.items()}
        out["duration"] = float(np.mean(durs))
        return out
