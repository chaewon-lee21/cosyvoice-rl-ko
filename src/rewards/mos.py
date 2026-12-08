"""Naturalness / quality reward from a MOS predictor (value = predicted MOS as-is).

  utmosv2 : sarulab-speech/UTMOSv2 (MIT), `pip install git+https://github.com/sarulab-speech/UTMOSv2.git`,
            weights auto-downloaded from HF on first use (needs the `wget` binary).  16 kHz input.
  dnsmos  : microsoft/DNS-Challenge DNSMOS (sig_bak_ovr.onnx + model_v8.onnx, 16 kHz, 9.01 s windows).
            We import the official `dnsmos_local.py` that sits next to the .onnx files so the
            polynomial calibration constants stay the authors' own; OVRL is used as the score.
"""
from __future__ import annotations

import importlib.util
import tempfile
from pathlib import Path
from typing import Any, Optional

import numpy as np

from src.config import Settings
from src.rewards.base import Reward, RewardItem, RewardResult


class MOSPredictor:
    name = "mos"

    def predict(self, wavs_16k: list[np.ndarray]) -> list[float]:
        raise NotImplementedError


class UTMOSv2Predictor(MOSPredictor):
    name = "utmosv2"

    def __init__(self, device: str):
        try:
            import utmosv2
        except ImportError as e:  # pragma: no cover
            raise ImportError("UTMOSv2 not installed: uv sync --extra utmosv2 (needs `wget` on PATH)") from e
        self.device = device
        self.model = utmosv2.create_model(pretrained=True, device=device)

    def predict(self, wavs_16k):
        out = []
        for w in wavs_16k:
            # utmosv2's predict() defaults to device="cuda:0" regardless of create_model(device=...)
            mos = self.model.predict(data=np.asarray(w, dtype=np.float32), sr=16000, device=self.device, verbose=False)
            if isinstance(mos, (list, tuple, np.ndarray)):
                mos = float(np.asarray(mos).reshape(-1)[0])
            out.append(float(mos))
        return out


class DNSMOSPredictor(MOSPredictor):
    name = "dnsmos"

    def __init__(self, sig_bak_ovr_onnx: Path):
        onnx = Path(sig_bak_ovr_onnx)
        folder = onnx.parent
        script = folder / "dnsmos_local.py"
        p808 = folder / "model_v8.onnx"
        for p in (onnx, script, p808):
            if not p.exists():
                raise FileNotFoundError(
                    f"{p} missing. Download the DNSMOS folder from https://github.com/microsoft/DNS-Challenge "
                    "(DNSMOS/sig_bak_ovr.onnx, DNSMOS/model_v8.onnx, DNSMOS/dnsmos_local.py) and point "
                    "MOS_DNSMOS_ONNX_PATH at sig_bak_ovr.onnx"
                )
        spec = importlib.util.spec_from_file_location("dnsmos_local", script)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)  # requires pandas, librosa, onnxruntime (dnsmos extra)
        self.scorer = mod.ComputeScore(str(onnx), str(p808))

    def predict(self, wavs_16k):
        import soundfile as sf

        out = []
        with tempfile.TemporaryDirectory() as td:
            for i, w in enumerate(wavs_16k):
                path = Path(td) / f"{i}.wav"
                sf.write(str(path), np.asarray(w, dtype=np.float32), 16000)
                d = self.scorer(str(path), 16000, False)
                out.append(float(d.get("OVRL", d.get("OVRL_raw"))))
        return out


_PREDICTORS: dict[str, MOSPredictor] = {}


def get_mos_predictor(settings: Settings, device: Optional[str] = None, name: Optional[str] = None) -> MOSPredictor:
    name = name or settings.REWARD_MOS_MODEL
    if name in _PREDICTORS:
        return _PREDICTORS[name]
    if name == "utmosv2":
        pred = UTMOSv2Predictor(device or settings.reward_device)
    elif name == "dnsmos":
        pred = DNSMOSPredictor(settings.path(settings.MOS_DNSMOS_ONNX_PATH))
    else:
        raise ValueError(f"unknown MOS model {name!r}")
    _PREDICTORS[name] = pred
    return pred


class MOSReward(Reward):
    name = "mos"

    def __init__(self, settings: Settings, device: Optional[str] = None, name: Optional[str] = None):
        self.predictor = get_mos_predictor(settings, device, name)

    def score_batch(self, items: list[RewardItem], context: dict[str, Any]) -> RewardResult:
        values = self.predictor.predict([it.wav16k for it in items])
        return RewardResult(values=values, extras={"mos": list(values)})
