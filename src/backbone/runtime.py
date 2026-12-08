"""Thin adapter over the CosyVoice inference stack for everything except LLM sampling:
reference conditioning, token -> waveform decoding (flow + hift), speech-token extraction and
CAM++ speaker embeddings.  All heavy modules are created once per process.
"""
from __future__ import annotations

import sys
import uuid
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from src.config import Settings


def ensure_cosyvoice_on_path(repo_dir: Path) -> None:
    repo_dir = Path(repo_dir)
    matcha = repo_dir / "third_party" / "Matcha-TTS"
    if not (repo_dir / "cosyvoice").is_dir():
        raise FileNotFoundError(
            f"CosyVoice source not found at {repo_dir}. Run scripts/setup_env.sh "
            "(git clone --recursive https://github.com/FunAudioLLM/CosyVoice.git third_party/CosyVoice)."
        )
    if not (matcha / "matcha").is_dir():
        raise FileNotFoundError(f"Matcha-TTS submodule missing at {matcha}; run `git submodule update --init --recursive`")
    for p in (str(matcha), str(repo_dir)):
        if p not in sys.path:
            sys.path.insert(0, p)
    _patch_torchaudio_load()


def _patch_torchaudio_load() -> None:
    # ponytail: torchaudio>=2.9 routes torchaudio.load through torchcodec (needs FFmpeg); CosyVoice's
    # load_wav/tools call torchaudio.load(path, backend='soundfile'). Serve it from soundfile instead
    # of adding torchcodec. Drop this shim if torchcodec is ever installed on purpose.
    import soundfile as sf
    import torch
    import torchaudio

    if getattr(torchaudio.load, "_cosyvoice_rl_shim", False):
        return

    def load(path, *args, **kwargs):
        data, sr = sf.read(str(path), dtype="float32", always_2d=True)
        return torch.from_numpy(data.T.copy()), sr

    load._cosyvoice_rl_shim = True
    torchaudio.load = load


def resolve_model_dir(settings: Settings) -> Path:
    """Local model directory.  Downloads are a user decision (scripts/download_models.sh), never implicit."""
    p = settings.path(settings.COSYVOICE_MODEL_PATH)
    yaml = p / f"cosyvoice{settings.COSYVOICE_VERSION}.yaml"
    if not p.is_dir():
        raise FileNotFoundError(
            f"COSYVOICE_MODEL_PATH={settings.COSYVOICE_MODEL_PATH} is not a local directory. "
            "Download the model first with scripts/download_models.sh (needs your confirmation)."
        )
    if not yaml.exists():
        raise FileNotFoundError(
            f"{yaml} not found: the directory does not hold a CosyVoice{settings.COSYVOICE_VERSION} model "
            "(check COSYVOICE_VERSION vs the downloaded model)."
        )
    return p


@dataclass
class ReferenceBundle:
    """Everything derived from one reference clip, cached for the whole run."""

    ref_id: str
    wav_path: Path
    prompt_text: str  # transcript, already formatted for the CosyVoice version (v3 system prefix)
    llm_prompt_rows: list[int]  # speech tokens fed to the LLM after <|task_id|>
    flow_prompt_speech_token: torch.Tensor  # (1, T_tok) int32
    prompt_speech_feat: torch.Tensor  # (1, T_mel, 80)
    flow_embedding: torch.Tensor  # (1, 192) CAM++ embedding
    wav_16k: np.ndarray  # float32 mono 16 kHz, for speaker-verification references
    duration: float
    extra: dict = field(default_factory=dict)


class CosyVoiceRuntime:
    def __init__(self, settings: Settings, device: Optional[str] = None, keep_llm: bool = False):
        ensure_cosyvoice_on_path(settings.cosyvoice_repo)
        from cosyvoice.cli.cosyvoice import CosyVoice2, CosyVoice3

        import logging

        logging.getLogger().setLevel(logging.INFO)  # cosyvoice.utils.file_utils sets root DEBUG (floods httpx logs)
        for name in ("httpx", "httpcore", "urllib3", "filelock"):
            logging.getLogger(name).setLevel(logging.WARNING)

        self.settings = settings
        self.version = settings.COSYVOICE_VERSION
        self.device_str = device or settings.reward_device
        self.model_dir = resolve_model_dir(settings)
        self._cuda_index = None
        if self.device_str.startswith("cuda") and torch.cuda.is_available():
            self._cuda_index = int(self.device_str.split(":")[1]) if ":" in self.device_str else torch.cuda.current_device()
        cls = CosyVoice2 if self.version == 2 else CosyVoice3
        with self._ctx():
            # CosyVoice binds modules to the *current* CUDA device, hence the context manager.
            self.cv = cls(str(self.model_dir), load_trt=False, fp16=False)
            if not keep_llm:
                # The reward path never samples from the native LLM; free its memory on the reward GPU.
                self.cv.model.llm = None
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        self.sample_rate: int = self.cv.sample_rate
        self.speech_token_size: int = 6561  # cosyvoice{2,3}.yaml speech_token_size

    def _ctx(self):
        return torch.cuda.device(self._cuda_index) if self._cuda_index is not None else nullcontext()

    # ------------------------------------------------------------------ text formatting
    def format_prompt_text(self, transcript: str) -> str:
        transcript = transcript.strip()
        if self.version == 3:
            return f"{self.settings.COSYVOICE3_SYSTEM_PROMPT.strip()}<|endofprompt|>{transcript}"
        return transcript

    # ------------------------------------------------------------------ reference clips
    def prepare_reference(self, wav_path: Path, transcript: str, ref_id: str) -> ReferenceBundle:
        from cosyvoice.utils.file_utils import load_wav

        prompt_text = self.format_prompt_text(transcript)
        with self._ctx(), torch.no_grad():
            mi = self.cv.frontend.frontend_zero_shot("", prompt_text, str(wav_path), self.sample_rate, "")
            wav16 = load_wav(str(wav_path), 16000)[0].cpu().numpy().astype(np.float32)
        return ReferenceBundle(
            ref_id=ref_id,
            wav_path=Path(wav_path),
            prompt_text=prompt_text,
            llm_prompt_rows=mi["llm_prompt_speech_token"][0].tolist(),
            flow_prompt_speech_token=mi["flow_prompt_speech_token"].cpu(),
            prompt_speech_feat=mi["prompt_speech_feat"].cpu(),
            flow_embedding=mi["flow_embedding"].cpu(),
            wav_16k=wav16,
            duration=float(len(wav16) / 16000),
        )

    # ------------------------------------------------------------------ decoding
    def tokens_to_wav(self, rows: list[int], ref: ReferenceBundle) -> np.ndarray:
        """Decode acoustic speech-token rows into a float32 waveform at `self.sample_rate`."""
        rows = [int(r) for r in rows if 0 <= int(r) < self.speech_token_size]
        if not rows:
            return np.zeros(int(0.1 * self.sample_rate), dtype=np.float32)
        uid = str(uuid.uuid4())
        with self._ctx(), torch.no_grad():
            token = torch.tensor([rows], dtype=torch.int32)
            self.cv.model.hift_cache_dict[uid] = None
            try:
                speech = self.cv.model.token2wav(
                    token=token,
                    prompt_token=ref.flow_prompt_speech_token,
                    prompt_feat=ref.prompt_speech_feat,
                    embedding=ref.flow_embedding,
                    token_offset=0,
                    uuid=uid,
                    finalize=True,
                )
            finally:
                self.cv.model.hift_cache_dict.pop(uid, None)
        return speech[0].float().cpu().numpy()

    def base_flow_mel(self, rows: list[int], ref: ReferenceBundle) -> torch.Tensor:
        """Frozen-flow 10-step ODE mel for `rows` conditioned on `ref` -> (F, 80) generated frames (prompt frames dropped)."""
        with self._ctx(), torch.no_grad():
            dev = self.cv.model.device
            token = torch.tensor([rows], dtype=torch.int32, device=dev)
            mel, _ = self.cv.model.flow.inference(
                token=token, token_len=torch.tensor([len(rows)], dtype=torch.int32, device=dev),
                prompt_token=ref.flow_prompt_speech_token.to(dev),
                prompt_token_len=torch.tensor([ref.flow_prompt_speech_token.shape[1]], dtype=torch.int32, device=dev),
                prompt_feat=ref.prompt_speech_feat.to(dev),
                prompt_feat_len=torch.tensor([ref.prompt_speech_feat.shape[1]], dtype=torch.int32, device=dev),
                embedding=ref.flow_embedding.to(dev), streaming=False, finalize=True)
        return mel[0].transpose(0, 1).float()  # (F, 80)

    def batch_tokens_to_wav(self, rows_list: list[list[int]], refs: list[ReferenceBundle]) -> list[np.ndarray]:
        # flow/hift inference in CosyVoice is batch-size 1; loop (reference conditioning differs per item).
        return [self.tokens_to_wav(rows, ref) for rows, ref in zip(rows_list, refs, strict=True)]

    # ------------------------------------------------------------------ feature extraction
    def extract_speech_rows(self, wav_path: Path) -> list[int]:
        with self._ctx(), torch.no_grad():
            tok, _ = self.cv.frontend._extract_speech_token(str(wav_path))
        return tok[0].tolist()

    def campplus_embedding(self, wav_16k: np.ndarray) -> np.ndarray:
        import torchaudio.compliance.kaldi as kaldi

        speech = torch.from_numpy(np.asarray(wav_16k, dtype=np.float32)).unsqueeze(0)
        feat = kaldi.fbank(speech, num_mel_bins=80, dither=0, sample_frequency=16000)
        feat = feat - feat.mean(dim=0, keepdim=True)
        sess = self.cv.frontend.campplus_session
        emb = sess.run(None, {sess.get_inputs()[0].name: feat.unsqueeze(0).numpy()})[0].flatten()
        return emb.astype(np.float32)
