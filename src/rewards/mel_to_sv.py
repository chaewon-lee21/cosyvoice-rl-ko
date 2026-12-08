"""Speaker-verification reward computed directly from flow-model mel (no vocoder), differentiable end to end.

Two feature spaces (facts from the shipped configs, see docs/results.md §5):
  flow mel  : 24 kHz, n_fft 1920, hop 480 (50 fps), hann, 80 slaney-mel bands 0-8 kHz, log(clamp(|X|, 1e-5))
  CAM++ in  : 16 kHz, kaldi fbank: 25 ms povey window, 10 ms hop (100 fps), 80 bins 20 Hz-8 kHz,
              preemphasis 0.97, log mel *power*, then per-utterance mean subtraction (CosyVoice frontend)
Adapter    : time x2 linear interpolation -> per-frame affine map 80->80 (ridge-fit on real speech) -> CMN.
CAM++      : campplus.onnx converted with onnx2torch (frozen; matches onnxruntime to ~4e-6).
"""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

MEL_KW = dict(n_fft=1920, num_mels=80, sampling_rate=24000, hop_size=480, win_size=1920, fmin=0, fmax=8000, center=False)


def flow_mel(wav24k: torch.Tensor) -> torch.Tensor:
    """(B, T) float waveform at 24 kHz -> (B, 80, F) log-mel exactly as CosyVoice's feat_extractor."""
    from matcha.utils.audio import mel_spectrogram

    return mel_spectrogram(wav24k, **MEL_KW)


def kaldi_fbank(wav16k: torch.Tensor) -> torch.Tensor:
    """(T,) or (1, T) waveform at 16 kHz -> (F, 80) CAM++ input as CosyVoice computes it (before CMN)."""
    import torchaudio.compliance.kaldi as kaldi

    w = wav16k if wav16k.dim() == 2 else wav16k.unsqueeze(0)
    return kaldi.fbank(w, num_mel_bins=80, dither=0, sample_frequency=16000)


class MelToFbank(nn.Module):
    """Differentiable mel(50 fps) -> fbank(100 fps, CMN) adapter: interpolation + affine (+ optional conv refinement)."""

    def __init__(self, conv_refine: bool = False):
        super().__init__()
        self.affine = nn.Linear(80, 80)
        self.conv = nn.Sequential(nn.Conv1d(80, 80, 5, padding=2), nn.GELU(), nn.Conv1d(80, 80, 5, padding=2)) if conv_refine else None
        with torch.no_grad():
            self.affine.weight.copy_(torch.eye(80))
            self.affine.bias.zero_()

    def forward(self, mel: torch.Tensor, mel_lens: torch.Tensor | None = None) -> torch.Tensor:
        """mel (B, 80, F) -> fbank (B, 2F, 80), mean-normalised over valid frames."""
        x = F.interpolate(mel, scale_factor=2, mode="linear", align_corners=False)  # (B, 80, 2F)
        x = self.affine(x.transpose(1, 2))  # (B, 2F, 80)
        if self.conv is not None:
            x = x + self.conv(x.transpose(1, 2)).transpose(1, 2)
        if mel_lens is None:
            return x - x.mean(dim=1, keepdim=True)
        lens = (mel_lens * 2).to(x.device)
        mask = (torch.arange(x.shape[1], device=x.device)[None, :] < lens[:, None]).unsqueeze(-1).to(x.dtype)
        mean = (x * mask).sum(1, keepdim=True) / lens.view(-1, 1, 1).to(x.dtype)
        return (x - mean) * mask

    @torch.no_grad()
    def fit_affine(self, mel_frames: torch.Tensor, fbank_frames: torch.Tensor, ridge: float = 1e-2) -> float:
        """Closed-form ridge regression of the 80->80 affine map on aligned (N, 80) frame pairs. Returns RMSE."""
        X = torch.cat([mel_frames, torch.ones(len(mel_frames), 1)], dim=1).double()
        Y = fbank_frames.double()
        A = torch.linalg.solve(X.T @ X + ridge * torch.eye(81, dtype=X.dtype), X.T @ Y)  # (81, 80)
        self.affine.weight.copy_(A[:80].T.float())
        self.affine.bias.copy_(A[80].float())
        return float((X @ A - Y).pow(2).mean().sqrt())


class DifferentiableCAMPP(nn.Module):
    """campplus.onnx as a frozen torch module. Input (B, T, 80) fbank (CMN applied), output L2-normalised (B, 192)."""

    def __init__(self, onnx_path: Path):
        super().__init__()
        import onnx
        from onnx2torch import convert

        self.net = convert(onnx.load(str(onnx_path))).eval()
        for p in self.net.parameters():
            p.requires_grad_(False)

    def forward(self, fbank: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.net(fbank), dim=-1)


class MelSVReward(nn.Module):
    """cos( CAM++(adapter(mel_hat)), CAM++(fbank(ref wav)) ) — mel_hat keeps its graph, references are cached."""

    def __init__(self, campplus_onnx: Path, adapter_ckpt: Path | None = None, device: str = "cpu"):
        super().__init__()
        self.campp = DifferentiableCAMPP(campplus_onnx).to(device)
        self.adapter = MelToFbank()
        if adapter_ckpt is not None:
            state = torch.load(adapter_ckpt, map_location="cpu")
            self.adapter = MelToFbank(conv_refine="conv.0.weight" in state)
            self.adapter.load_state_dict(state)
        self.adapter.to(device).eval()
        for p in self.adapter.parameters():
            p.requires_grad_(False)
        self.device = device
        self._ref_cache: dict[str, torch.Tensor] = {}

    @torch.no_grad()
    def reference_embedding(self, ref_id: str, wav16k) -> torch.Tensor:
        if ref_id not in self._ref_cache:
            fb = kaldi_fbank(torch.as_tensor(wav16k, dtype=torch.float32))
            fb = fb - fb.mean(dim=0, keepdim=True)
            self._ref_cache[ref_id] = self.campp(fb.unsqueeze(0).to(self.device))[0]
        return self._ref_cache[ref_id]

    def embed_mel(self, mel: torch.Tensor, mel_lens: torch.Tensor | None = None) -> torch.Tensor:
        return self.campp(self.adapter(mel.to(self.device), mel_lens))

    def forward(self, mel: torch.Tensor, ref_embs: torch.Tensor, mel_lens: torch.Tensor | None = None) -> torch.Tensor:
        """mel (B, 80, F) with grad, ref_embs (B, 192) -> cosine (B,)"""
        return F.cosine_similarity(self.embed_mel(mel, mel_lens), ref_embs.to(self.device), dim=-1)


class VocoderSVReward(nn.Module):
    """Route C (Phase A fallback): mel -> HiFT decode -> 16 kHz -> speaker-verification models -> cosine, all differentiable.
    No domain adapter: the reward path is exactly the evaluation path (re-encoding gap is zero by construction).

    Reward SV ensemble (`sv_models`, all verified 2026-09-19, Apache-2.0 unless noted):
      campp      : campplus.onnx shipped with CosyVoice (CAM++, CN-Celeb-style data, kaldi fbank input) via onnx2torch
      ecapa      : speechbrain/spkrec-ecapa-voxceleb   (ECAPA-TDNN, VoxCeleb)      — speechbrain torch pipeline
      resnet     : speechbrain/spkrec-resnet-voxceleb  (ResNet-TDNN, VoxCeleb)
      xvect      : speechbrain/spkrec-xvect-voxceleb   (x-vector TDNN, VoxCeleb)
      eres2netv2 : iic/speech_eres2netv2_sv_zh-cn_16k-common (ERes2NetV2, 200k CN speakers) — 3D-Speaker code
    The per-model cosine is averaged; embeddings are concatenated unit vectors with per-model dims in `self.dims`.
    """

    SPEECHBRAIN_IDS = {"ecapa": "speechbrain/spkrec-ecapa-voxceleb", "resnet": "speechbrain/spkrec-resnet-voxceleb",
                       "xvect": "speechbrain/spkrec-xvect-voxceleb"}
    ERES2NETV2_ID = "iic/speech_eres2netv2_sv_zh-cn_16k-common"

    def __init__(self, hift: nn.Module, campplus_onnx: Path, device: str = "cpu", sv_models: tuple[str, ...] = ("campp",),
                 ecapa_model_id: str | None = None, cache_dir: str | None = None):
        super().__init__()
        self.hift = hift.to(device).eval()
        for p in self.hift.parameters():
            p.requires_grad_(False)
        self.sv_models = tuple(sv_models)
        self.device = device
        self.campp = DifferentiableCAMPP(campplus_onnx).to(device) if "campp" in self.sv_models else None
        self.sb: dict[str, object] = {}
        for name in self.sv_models:
            if name in self.SPEECHBRAIN_IDS:
                from speechbrain.inference.speaker import EncoderClassifier

                mid = ecapa_model_id if (name == "ecapa" and ecapa_model_id) else self.SPEECHBRAIN_IDS[name]
                kw = {"source": mid, "run_opts": {"device": device}}
                if cache_dir:
                    kw["savedir"] = str(Path(cache_dir) / name)
                m = EncoderClassifier.from_hparams(**kw)
                m.eval()
                for p in m.mods.parameters():
                    p.requires_grad_(False)
                self.sb[name] = m
        self.eres2 = self._load_eres2netv2(cache_dir) if "eres2netv2" in self.sv_models else None
        unknown = [n for n in self.sv_models if n not in ("campp", "eres2netv2") and n not in self.SPEECHBRAIN_IDS]
        assert not unknown, f"unknown sv_models {unknown}"
        # per-model embedding dims, probed once on a dummy clip so `cos` can slice the concatenation
        with torch.no_grad():
            self.dims = [int(self._embed_one(n, torch.zeros(16000, device=device)).numel()) for n in self.sv_models]
        self._ref_cache: dict[str, torch.Tensor] = {}

    def _load_eres2netv2(self, cache_dir):
        import sys

        repo = Path("third_party/3D-Speaker").resolve()
        if str(repo) not in sys.path:
            sys.path.insert(0, str(repo))
        from modelscope import snapshot_download
        from speakerlab.models.eres2net.ERes2NetV2 import ERes2NetV2

        d = Path(snapshot_download(self.ERES2NETV2_ID, cache_dir=str(Path(cache_dir) / "modelscope") if cache_dir else None))
        m = ERes2NetV2(feat_dim=80, embedding_size=192, baseWidth=26, scale=2, expansion=2)  # 3D-Speaker infer_sv.py ERes2NetV2_COMMON
        m.load_state_dict(torch.load(d / "pretrained_eres2netv2.ckpt", map_location="cpu"), strict=True)
        m.to(self.device).eval()
        for p in m.parameters():
            p.requires_grad_(False)
        return m

    def _embed_one(self, name: str, w16: torch.Tensor) -> torch.Tensor:
        """(T,) 16 kHz waveform (grad allowed) -> unit embedding of model `name`."""
        if name in ("campp", "eres2netv2"):
            fb = kaldi_fbank(w16.unsqueeze(0))
            fb = fb - fb.mean(dim=0, keepdim=True)
            e = self.campp(fb.unsqueeze(0))[0] if name == "campp" else self.eres2(fb.unsqueeze(0))[0]
            return F.normalize(e, dim=-1)
        m = self.sb[name]
        x = w16.unsqueeze(0)
        lens = torch.ones(1, device=x.device)
        f = m.mods.compute_features(x)
        f = m.mods.mean_var_norm(f, lens)
        return F.normalize(m.mods.embedding_model(f, lens).squeeze(1)[0], dim=-1)

    def _embed16(self, w16: torch.Tensor) -> torch.Tensor:
        return torch.cat([self._embed_one(n, w16) for n in self.sv_models])

    def cos(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """Mean over models of per-model cosine on the concatenated unit embeddings."""
        out, off = 0.0, 0
        for d in self.dims:
            out = out + F.cosine_similarity(a[..., off:off + d], b[..., off:off + d], dim=-1)
            off += d
        return out / len(self.dims)

    def per_model_cos(self, a: torch.Tensor, b: torch.Tensor) -> dict[str, float]:
        res, off = {}, 0
        for n, d in zip(self.sv_models, self.dims):
            res[n] = float(F.cosine_similarity(a[..., off:off + d], b[..., off:off + d], dim=-1).mean())
            off += d
        return res

    def mel_to_wav(self, mel: torch.Tensor) -> torch.Tensor:
        """(B, 80, F) -> (B, 480F) at 24 kHz, gradient flows through the main decode branch (f0/source is no-grad upstream)."""
        f0 = self.hift.f0_predictor(mel)
        src = self.hift.f0_upsamp(f0[:, None]).transpose(1, 2)
        src, _, _ = self.hift.m_source(src)
        return self.hift.decode(x=mel, s=src.transpose(1, 2))

    def wav_to_embedding(self, wav24k: torch.Tensor, lens24k: torch.Tensor | None = None) -> torch.Tensor:
        import torchaudio

        wav16 = torchaudio.functional.resample(wav24k, 24000, 16000)
        embs = []
        for i in range(wav16.shape[0]):
            w = wav16[i] if lens24k is None else wav16[i, : int(lens24k[i]) * 2 // 3]
            embs.append(self._embed16(w))
        return torch.stack(embs)

    @torch.no_grad()
    def reference_embedding(self, ref_id: str, wav16k) -> torch.Tensor:
        if ref_id not in self._ref_cache:
            self._ref_cache[ref_id] = self._embed16(torch.as_tensor(wav16k, dtype=torch.float32).to(self.device))
        return self._ref_cache[ref_id]

    def forward(self, mel: torch.Tensor, ref_embs: torch.Tensor, mel_lens: torch.Tensor | None = None):
        """Returns (cosine (B,), wav24k (B, T)) — the waveform is reused for CER / re-encoding checks."""
        wav = self.mel_to_wav(mel.to(self.device))
        lens = None if mel_lens is None else mel_lens.to(self.device) * 480
        emb = self.wav_to_embedding(wav, lens)
        return self.cos(emb, ref_embs.to(self.device)), wav
