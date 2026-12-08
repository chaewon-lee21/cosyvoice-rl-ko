"""Synthesise Korean speech in any reference voice with the trained model.

  npm run tts -- --ref my_voice.wav --text "안녕하세요" [--ref-text "참조 클립의 전사"] [--out outputs/tts]

--ref       3–30 s clip of the voice to imitate (any sample rate, mono/stereo)
--ref-text  what is said in the clip; omitted → transcribed automatically with Whisper (--ref-lang auto|ko|en|..., default auto-detect)
--text      sentence to speak (repeatable) or --text-file with one sentence per line
--model     final (GRPO LM + DiffRO flow, default) | base (stock CosyVoice2) — use base for A/B listening
--flow      how the trained flow is loaded: auto (default: merged flow.pt if present, else LoRA) | merged | lora
--quant     LM precision: none (bf16, default) | nf4 (4-bit: same quality, ~40% less GPU memory, ~15% slower)
--gpu       physical GPU for inference (default: GPU 1 on multi-GPU machines, else GPU 0); -1 = follow .env DEVICE
--n         candidates per sentence (default 4); the one whose length best matches the reference speaking
            rate is kept — removes the ~10% over-long/runaway samples at almost no cost (only the LM runs N times)

`Synthesizer` is also what scripts/webui.py uses, so CLI and UI produce identical audio.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

from src.backbone.policy import load_policy
from src.backbone.runtime import CosyVoiceRuntime, ReferenceBundle
from src.config import load_settings
from src.rewards.asr_cer import get_asr
from src.train.common import ensure_hf_policy, select_policy_device, set_seed
from src.train.flow_lora import load_flow_lora
from src.train.rollout import generate_completions

WEIGHTS = Path("weights")  # release assets (scripts/fetch_weights.sh)
FINAL_LM = WEIGHTS / "lm_ko_grpo3000"          # merged HF policy: CosyVoice2-0.5B LM + Korean GRPO LoRA (3000 steps)
FLOW_LORA = WEIGHTS / "flow_lora_diffro.pt"    # flow LoRA trained with the differentiable speaker reward (DiffRO, 2000 steps)
FLOW_MERGED = WEIGHTS / "flow_merged.pt"       # the same LoRA folded into the stock flow.pt (drop-in state dict, scripts/merge_flow_lora.py)
# selectable LMs (name -> merged HF policy dir); "base" is the stock CosyVoice2 and needs no entry.
# Register your own runs here, e.g. "my_run": Path("outputs/grpo/my_run/merged").
LM_CHOICES = {"final": FINAL_LM}
LM_CHOICES = {k: v for k, v in LM_CHOICES.items() if k == "final" or (v / "config.json").exists()}  # only models present on this machine


def _default_infer_gpu() -> int:
    """COSYVOICE_RL_INFER_GPU if set; else GPU 1 on multi-GPU machines (GPU 0 = training card), else GPU 0.
    Counted with nvidia-smi so CUDA is not initialised before CUDA_VISIBLE_DEVICES is set."""
    import os
    import subprocess

    if os.environ.get("COSYVOICE_RL_INFER_GPU", "").strip():
        return int(os.environ["COSYVOICE_RL_INFER_GPU"])
    try:
        n = len(subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=10).stdout.strip().splitlines())
    except (OSError, subprocess.SubprocessError):
        n = 1
    return 1 if n >= 2 else 0


INFER_GPU = _default_infer_gpu()


def pin_gpu(settings, gpu: int):
    """Run everything (policy, flow/hift, ASR) on physical GPU `gpu` regardless of .env DEVICE.
    Must be called before the first CUDA call; CUDA_VISIBLE_DEVICES is re-pointed and the settings'
    device fields are remapped so Settings._logical() resolves them to cuda:0."""
    import os

    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    return settings.model_copy(update={"DEVICE": f"cuda:{gpu}", "REWARD_DEVICE": f"cuda:{gpu}"})


class Synthesizer:
    """Loads the runtime once; policies (final / base) and the ASR are loaded on first use."""

    def __init__(self, flow_lora: Path = FLOW_LORA, gpu: int | None = INFER_GPU, final_lm: Path = FINAL_LM, quant: str | None = None,
                 flow: str = "auto", flow_merged: Path = FLOW_MERGED):
        self.quant = None if quant in (None, "", "none") else quant
        self.s = load_settings()
        self.final_lm = final_lm
        if gpu is not None and gpu >= 0:
            self.s = pin_gpu(self.s, gpu)
        self.dev = select_policy_device(self.s)
        self.rt = CosyVoiceRuntime(self.s)
        set_seed(self.s.SEED)  # after runtime: cosyvoice yaml reseeds on load
        self.flow_lora = flow_lora
        self.flow_merged = flow_merged
        if flow == "auto":
            flow = "merged" if Path(flow_merged).exists() else "lora"
        self.flow_mode = flow  # "merged": swap whole flow state dicts; "lora": inject the LoRA once and toggle it
        self._flow_sd: dict[str, dict] = {}
        self._flow_active = "base"
        # fallback speaking rate when the reference is not in the target script (chars/sec, Korean syllables ~4.5/s measured on CV3)
        from src.data.loaders import resolve_chars_per_sec

        self.fallback_cps = resolve_chars_per_sec(self.s) or 4.5
        self._policies: dict[str, object] = {}
        self._asr = None
        self._lora_loaded = False
        self.sample_rate = self.rt.sample_rate

    def transcribe(self, wav_path: str | Path, language: str | None = "auto") -> str:
        """Transcribe the reference clip. language: "auto" (Whisper detects — the reference voice may be
        English, Japanese, ...), a code like "ko"/"en", or None for the .env LANGUAGE."""
        import librosa

        if self._asr is None:
            self._asr = get_asr(self.s)
        wav16, _ = librosa.load(str(wav_path), sr=16000, mono=True)
        return self._asr.transcribe([wav16], language=language)[0].strip()

    def reference(self, wav_path: str | Path, ref_text: str | None, ref_lang: str | None = "auto",
                  clean: bool = True) -> tuple[ReferenceBundle, str]:
        """clean=True trims the recorded lead-in/tail (clicks, breaths, silence), caps at 30 s and
        normalises; the report is kept in self.last_clean (see src/data/clean_ref.py)."""
        from src.data.clean_ref import clean_reference

        src = Path(wav_path)
        wav_path, self.last_clean = clean_reference(src, Path("outputs/tts_refs"), enabled=clean)
        ref_text = (ref_text or "").strip() or self.transcribe(wav_path, ref_lang)
        return self.rt.prepare_reference(Path(wav_path), ref_text, src.stem), ref_text

    def _policy(self, model: str):
        if model == "final" and not (self.final_lm / "config.json").exists():
            raise SystemExit(f"final LM not found at {self.final_lm} — run `npm run fetch-weights` (or `npm run setup`)")
        if model not in self._policies:
            if model == "base":
                d = ensure_hf_policy(self.s)
            elif model == "final":
                d = self.final_lm
            else:
                d = LM_CHOICES[model]
            self._policies[model] = load_policy(d, self.s.torch_dtype, self.dev, quant=self.quant)
        return self._policies[model]

    def set_quant(self, quant: str | None) -> None:
        """Switch LM precision; cached policies are dropped and reloaded on next use."""
        q = None if quant in (None, "", "none") else quant
        if q != self.quant:
            import torch

            self.quant = q
            self._policies.clear()
            torch.cuda.empty_cache()

    def _set_flow(self, model: str):
        """Trained flow for every model except "base". merged: the stock and the merged state dicts are kept on CPU and
        swapped in; lora: the LoRA is injected once, then toggled on/off."""
        import torch

        flow = self.rt.cv.model.flow
        est = flow.decoder.estimator
        want = "base" if model == "base" else "trained"
        if self.flow_mode == "merged":
            if want != self._flow_active:
                if "base" not in self._flow_sd:
                    self._flow_sd["base"] = {k: v.detach().cpu().clone() for k, v in flow.state_dict().items()}
                if want == "trained" and "trained" not in self._flow_sd:
                    if not Path(self.flow_merged).exists():
                        raise SystemExit(f"merged flow not found at {self.flow_merged} — run `npm run fetch-weights`")
                    self._flow_sd["trained"] = torch.load(self.flow_merged, map_location="cpu", weights_only=True)
                flow.load_state_dict(self._flow_sd[want], strict=True)
                self._flow_active = want
        else:
            if want == "trained" and not self._lora_loaded:
                if not Path(self.flow_lora).exists():
                    raise SystemExit(f"flow LoRA not found at {self.flow_lora} — run `npm run fetch-weights`")
                load_flow_lora(flow, self.flow_lora)
                self._lora_loaded = True
            if self._lora_loaded:
                for m in est.modules():
                    if hasattr(m, "enable_adapters"):
                        m.enable_adapters(want == "trained")
        est.eval()

    def synth(self, ref: ReferenceBundle, ref_text: str, texts: list[str], model: str = "final",
              n: int = 4, seed: int | None = None) -> list[tuple[np.ndarray, dict]]:
        """Returns one (wav_24k, info) per text. info: tokens picked, candidate lengths, expected length."""
        if seed is not None:
            set_seed(seed)
        self._set_flow(model)
        policy = self._policy(model)
        N = max(1, n)
        prompts = [policy.build_prompt(ref.prompt_text, t, ref.llm_prompt_rows) for t in texts for _ in range(N)]
        n_tok = [policy.n_text_tokens(t) for t in texts for _ in range(N)]
        out = generate_completions(policy, prompts, n_tok, self.s, batch_size=min(len(prompts), 8))
        # expected speech length from the reference's own speaking rate (chars/sec); speech tokens are 25 Hz.
        # Only valid when the reference is spoken in the target script: an English clip's letters/sec says nothing
        # about Korean syllables/sec (it made the selector pick the *shortest* candidate) -> fall back to the
        # calibrated target-language rate (same guard as training, src/data/loaders.py).
        from src.rewards.text_norm import script_matches

        target_lang = self.s.LANGUAGE
        if script_matches(ref_text, target_lang):
            cps = max(1.0, len(re.sub(r"\s", "", ref_text)) / (len(ref.wav_16k) / 16000))
        else:
            cps = self.fallback_cps
        res = []
        for i, t in enumerate(texts):
            cands = out["speech_rows"][i * N:(i + 1) * N]
            expect = len(re.sub(r"\s", "", t)) / cps * 25
            rows = min(cands, key=lambda r: abs(len(r) - expect))
            wav = self.rt.tokens_to_wav(rows, ref)
            res.append((wav, {"tokens": len(rows), "candidates": [len(c) for c in cands], "expected": round(expect),
                              "duration": len(wav) / self.sample_rate}))
        return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--ref-text", default=None)
    ap.add_argument("--ref-lang", default="auto", help="language of the reference clip for auto-transcription: auto | ko | en | zh | ja | ...")
    ap.add_argument("--no-clean", action="store_true", help="use the reference clip as-is (default: trim lead-in/tail noise, cap 30 s, normalise)")
    ap.add_argument("--text", action="append", default=[])
    ap.add_argument("--text-file", default=None)
    ap.add_argument("--out", default="outputs/tts")
    ap.add_argument("--model", choices=("final", "base", *[k for k in LM_CHOICES if k != "final"]), default="final")
    ap.add_argument("--flow", choices=("auto", "merged", "lora"), default="auto", help="trained flow: merged flow.pt or stock flow + LoRA (same model)")
    ap.add_argument("--flow-lora", default=str(FLOW_LORA))
    ap.add_argument("--flow-merged", default=str(FLOW_MERGED))
    ap.add_argument("--lm", default=str(FINAL_LM), help="merged HF policy dir used as 'final'")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--gpu", type=int, default=INFER_GPU, help="physical GPU for inference; -1 = follow .env")
    ap.add_argument("--quant", choices=("none", "nf4", "int8"), default="none", help="LM precision (nf4: same quality, less memory)")
    args = ap.parse_args(argv)
    texts = list(args.text)
    if args.text_file:
        texts += [l.strip() for l in Path(args.text_file).read_text(encoding="utf-8").splitlines() if l.strip() and not l.startswith("#")]
    if not texts:
        ap.error("give --text or --text-file")

    syn = Synthesizer(Path(args.flow_lora), gpu=args.gpu, final_lm=Path(args.lm), quant=args.quant, flow=args.flow, flow_merged=Path(args.flow_merged))
    ref, ref_text = syn.reference(args.ref, args.ref_text, args.ref_lang, clean=not args.no_clean)
    from src.data.clean_ref import describe

    print(f"[tts] {describe(syn.last_clean)}", flush=True)
    if not args.ref_text:
        print(f"[tts] ref transcript (ASR): {ref_text}", flush=True)
    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)
    for i, (t, (wav, info)) in enumerate(zip(texts, syn.synth(ref, ref_text, texts, args.model, args.n, args.seed))):
        if args.n > 1:
            print(f"[tts] candidates {info['candidates']} tokens, expected ~{info['expected']} -> picked {info['tokens']}", flush=True)
        slug = re.sub(r"[^\w가-힣]+", "_", t)[:20].strip("_")
        p = outdir / f"{ref.ref_id}_{args.model}_{i:02d}_{slug}.wav"
        sf.write(str(p), wav, syn.sample_rate)
        print(f"[tts] {p}  ({info['duration']:.1f}s, {info['tokens']} tokens)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
