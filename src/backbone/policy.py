"""Load the HF-format CosyVoice policy, re-attach the speech-only output bias and build prompts.

Prompt layout (identical to CosyVoice zero-shot inference, see cosyvoice/llm/llm.py Qwen2LM.inference):
    <|sos|> {prompt_text}{tts_text} <|task_id|> <|s_i|>... (reference speech tokens)   -> policy continues
The completion is a sequence of acoustic tokens terminated by <|eos1|>.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import torch

from src.backbone.hf_convert import BIAS_FILE, load_layout_meta
from src.backbone.vocab import SpeechVocabLayout

# Finite instead of -inf so entropy/KL bookkeeping in TRL never sees NaN (exp(-1e4) underflows to 0).
NEG_LOGIT_BIAS = -1.0e4
LORA_TARGET_MODULES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


@dataclass
class PolicyBundle:
    model: torch.nn.Module
    tokenizer: object
    layout: SpeechVocabLayout
    hf_dir: Path
    speech_hf_start: int
    stop_hf_ids: list[int]
    eos_hf_id: int
    sos_hf_id: int
    task_hf_id: int
    pad_hf_id: int
    llm_hf_start: Optional[int]

    # ---- id <-> row helpers ----------------------------------------------------------------
    def row_to_hf(self, row: int) -> int:
        return self.speech_hf_start + row

    def hf_to_row(self, hf_id: int) -> Optional[int]:
        row = hf_id - self.speech_hf_start
        return row if 0 <= row < self.layout.n_speech_rows else None

    def completion_to_rows(self, ids: list[int]) -> tuple[list[int], bool, int]:
        """Acoustic rows of a completion.  Returns (rows, terminated_by_stop_token, n_invalid_tokens)."""
        rows: list[int] = []
        n_invalid = 0
        stop = set(self.stop_hf_ids)
        for t in ids:
            if t in stop:
                return rows, True, n_invalid
            row = self.hf_to_row(t)
            if row is not None and self.layout.is_acoustic_row(row):
                rows.append(row)
            else:
                n_invalid += 1
        return rows, False, n_invalid

    def build_prompt(self, prompt_text: str, tts_text: str, prompt_rows: list[int]) -> str:
        lay = self.layout
        return f"{lay.sos_token}{prompt_text}{tts_text}{lay.task_token}" + lay.rows_to_text(prompt_rows)

    def build_completion(self, rows: list[int]) -> str:
        return self.layout.rows_to_text(rows) + self.layout.eos_token

    def n_text_tokens(self, text: str) -> int:
        return len(self.tokenizer(text, add_special_tokens=False)["input_ids"])


def attach_speech_head_bias(model: torch.nn.Module, hf_dir: Path, meta: dict) -> None:
    """Replace lm_head by a biased Linear: llm_decoder bias on speech rows, NEG_LOGIT_BIAS elsewhere.

    This makes the vocabulary effectively speech-only for both sampling and the GRPO log-probs
    (the official recipe drops the bias and relies on zeroed weights instead)."""
    head = model.get_output_embeddings()
    if getattr(head, "bias", None) is not None and getattr(head, "_cosyvoice_rl_bias", False):
        return
    sidecar = torch.load(Path(hf_dir) / BIAS_FILE, map_location="cpu", weights_only=True)
    new = torch.nn.Linear(head.in_features, head.out_features, bias=True)
    with torch.no_grad():
        new.weight.copy_(head.weight)
        new.bias.fill_(NEG_LOGIT_BIAS)
        s0, n = meta["speech_hf_ids_start"], meta["n_speech_rows"]
        new.bias[s0: s0 + n] = sidecar.to(new.bias.dtype)
        # sos / task_id are inputs only (v2: llm_embedding rows, v3: rows inside speech_embedding).
        if meta.get("llm_hf_ids_start") is not None:
            l0 = meta["llm_hf_ids_start"]
            new.bias[l0: l0 + meta["n_llm_rows"]] = NEG_LOGIT_BIAS
        new.bias[meta["sos_hf_id"]] = NEG_LOGIT_BIAS
        new.bias[meta["task_hf_id"]] = NEG_LOGIT_BIAS
    new = new.to(device=head.weight.device, dtype=head.weight.dtype)
    new.weight.requires_grad_(head.weight.requires_grad)
    new.bias.requires_grad_(False)
    new._cosyvoice_rl_bias = True
    model.set_output_embeddings(new)


def load_policy(
    hf_dir: Path,
    dtype: torch.dtype,
    device: str,
    adapter_dir: Optional[Path] = None,
    merge_adapter: bool = False,
    quant: Optional[str] = None,
) -> PolicyBundle:
    """quant: None (dtype as given) | "nf4" (bitsandbytes 4-bit) | "int8" (bitsandbytes LLM.int8), inference only.
    Measured 2026-10-17 on the released LM: nf4 = same quality, LM 1224 -> 712 MiB, peak 2.16 -> 1.68 GiB, RTF 0.79 -> 0.94;
    int8 = same quality but ~4x slower on RTX 3090 (avoid).  lm_head is kept in full precision (speech-head bias)."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    hf_dir = Path(hf_dir)
    meta = load_layout_meta(hf_dir)
    layout = SpeechVocabLayout.for_version(meta["cosyvoice_version"], meta["speech_token_size"])
    tokenizer = AutoTokenizer.from_pretrained(str(hf_dir))
    tokenizer.padding_side = "left"
    if quant:
        if adapter_dir is not None:
            raise ValueError("quantized loading is inference-only (no adapters)")
        from transformers import BitsAndBytesConfig

        qc = {"nf4": BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=dtype,
                                         llm_int8_skip_modules=["lm_head"]),
              "int8": BitsAndBytesConfig(load_in_8bit=True, llm_int8_skip_modules=["lm_head"])}[quant]
        model = AutoModelForCausalLM.from_pretrained(str(hf_dir), quantization_config=qc, device_map={"": device})
    else:
        model = AutoModelForCausalLM.from_pretrained(str(hf_dir), dtype=dtype)
    model.config.use_cache = True
    attach_speech_head_bias(model, hf_dir, meta)
    if adapter_dir is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(adapter_dir))
        if merge_adapter:
            model = model.merge_and_unload()
    if quant:
        model.lm_head.to(device)  # quantized weights are already placed by device_map
    else:
        model.to(device)
    model.generation_config.eos_token_id = list(meta["stop_hf_ids"])
    model.generation_config.pad_token_id = meta["pad_hf_id"]
    return PolicyBundle(
        model=model,
        tokenizer=tokenizer,
        layout=layout,
        hf_dir=hf_dir,
        speech_hf_start=meta["speech_hf_ids_start"],
        stop_hf_ids=list(meta["stop_hf_ids"]),
        eos_hf_id=meta["eos_hf_id"],
        sos_hf_id=meta["sos_hf_id"],
        task_hf_id=meta["task_hf_id"],
        pad_hf_id=meta["pad_hf_id"],
        llm_hf_start=meta.get("llm_hf_ids_start"),
    )


def save_merged_policy(bundle: PolicyBundle, out_dir: Path) -> Path:
    """Save a merged (adapter-free) policy together with the layout/bias sidecars."""
    import shutil

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model = bundle.model
    if hasattr(model, "merge_and_unload"):
        model = model.merge_and_unload()
    # Drop the runtime bias before saving: HF Qwen2 has no lm_head bias; the sidecar restores it on load.
    head = model.get_output_embeddings()
    plain = torch.nn.Linear(head.in_features, head.out_features, bias=False).to(head.weight.device, head.weight.dtype)
    with torch.no_grad():
        plain.weight.copy_(head.weight)
    model.set_output_embeddings(plain)
    model.save_pretrained(str(out_dir), safe_serialization=True)
    bundle.tokenizer.save_pretrained(str(out_dir))
    for name in ("cosyvoice_rl_layout.json", BIAS_FILE):
        shutil.copy(bundle.hf_dir / name, out_dir / name)
    return out_dir


def lora_config(rank: int):
    from peft import LoraConfig

    return LoraConfig(
        r=rank,
        lora_alpha=2 * rank,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=list(LORA_TARGET_MODULES),
    )
