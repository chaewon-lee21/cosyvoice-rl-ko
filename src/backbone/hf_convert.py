"""Convert the native CosyVoice LLM checkpoint (llm.pt) into a stock `Qwen2ForCausalLM` whose
vocabulary contains the speech tokens, and back.

This mirrors examples/grpo/cosyvoice2/{pretrained_to_huggingface,huggingface_to_pretrained}.py
from the CosyVoice repository (NVIDIA, Apache-2.0) with three differences:
  1. the Qwen weights are read straight from llm.pt (no flow/hift instantiation needed);
  2. the `llm_decoder` bias (v2) is kept in a sidecar file `speech_head_bias.pt` instead of being
     dropped, and re-attached at load time by `src.backbone.policy`;
  3. CosyVoice3 (`CosyVoice3LM`) is supported through `SpeechVocabLayout` — UNVERIFIED against a
     real Fun-CosyVoice3 checkpoint.

Files written to the HF directory:
  config.json / model.safetensors / tokenizer files   (standard HF)
  cosyvoice_rl_layout.json                            (version, token names, hf ids, base vocab)
  speech_head_bias.pt                                 (float32 [n_speech_rows])
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Optional

import torch

from src.backbone.vocab import SpeechVocabLayout

LAYOUT_FILE = "cosyvoice_rl_layout.json"
BIAS_FILE = "speech_head_bias.pt"
QWEN_PREFIX = "llm.model."


def _cosyvoice_tokenizer(model_dir: Path, version: int):
    """The exact HF tokenizer CosyVoice uses for text (Qwen tokenizer + CosyVoice special tokens)."""
    from cosyvoice.tokenizer.tokenizer import get_qwen_tokenizer  # requires COSYVOICE_REPO_DIR on sys.path

    wrapper = get_qwen_tokenizer(
        token_path=str(model_dir / "CosyVoice-BlankEN"),
        skip_special_tokens=True,
        version=f"cosyvoice{version}",
    )
    return wrapper.tokenizer


def _load_llm_state(model_dir: Path) -> dict[str, torch.Tensor]:
    llm_pt = model_dir / "llm.pt"
    if not llm_pt.exists():
        raise FileNotFoundError(f"{llm_pt} not found; is COSYVOICE_MODEL_PATH a downloaded CosyVoice model dir?")
    return torch.load(llm_pt, map_location="cpu", weights_only=True)


def convert_to_hf(model_dir: Path, version: int, out_dir: Path, dtype: torch.dtype = torch.bfloat16) -> Path:
    from transformers import Qwen2ForCausalLM

    model_dir = Path(model_dir)
    out_dir = Path(out_dir)
    layout = SpeechVocabLayout.for_version(version)
    state = _load_llm_state(model_dir)

    # 1. Qwen body with the fine-tuned CosyVoice weights.
    qwen = Qwen2ForCausalLM.from_pretrained(str(model_dir / "CosyVoice-BlankEN"), dtype=torch.float32)
    qwen_state = {k[len(QWEN_PREFIX):]: v for k, v in state.items() if k.startswith(QWEN_PREFIX)}
    missing, unexpected = qwen.load_state_dict(qwen_state, strict=False)
    missing = [k for k in missing if k != "lm_head.weight"]  # tied to embed_tokens in BlankEN
    if missing or unexpected:
        raise RuntimeError(f"llm.pt does not match CosyVoice-BlankEN: missing={missing[:5]} unexpected={unexpected[:5]}")
    base_vocab_size = qwen.get_input_embeddings().weight.shape[0]

    # 2. Tokenizer: CosyVoice text tokenizer + one token per speech_embedding / llm_embedding row.
    tokenizer = _cosyvoice_tokenizer(model_dir, version)
    n_added = tokenizer.add_tokens(list(layout.added_tokens))
    if n_added != len(layout.added_tokens):
        raise RuntimeError(f"expected to add {len(layout.added_tokens)} tokens, added {n_added}")
    speech_ids = tokenizer.convert_tokens_to_ids(list(layout.speech_row_names))
    llm_ids = tokenizer.convert_tokens_to_ids(list(layout.llm_row_names)) if layout.llm_row_names else []
    for ids in (speech_ids, llm_ids):
        if ids and ids != list(range(ids[0], ids[0] + len(ids))):
            raise RuntimeError("added token ids are not contiguous")

    qwen.resize_token_embeddings(len(tokenizer), pad_to_multiple_of=128)
    vocab_size = qwen.get_input_embeddings().weight.shape[0]
    hidden = qwen.config.hidden_size

    # 3. Output head: zero for text rows, llm_decoder rows for speech tokens (bias kept in a sidecar).
    dec_w = state["llm_decoder.weight"]
    dec_b = state.get("llm_decoder.bias")
    if dec_w.shape[0] != layout.n_speech_rows:
        raise RuntimeError(f"llm_decoder has {dec_w.shape[0]} rows, layout expects {layout.n_speech_rows}")
    new_head = torch.nn.Linear(hidden, vocab_size, bias=False)
    with torch.no_grad():
        new_head.weight.zero_()
        new_head.weight[speech_ids[0]: speech_ids[0] + layout.n_speech_rows] = dec_w
        emb = qwen.get_input_embeddings().weight
        emb[speech_ids[0]: speech_ids[0] + layout.n_speech_rows] = state["speech_embedding.weight"]
        if layout.n_llm_rows:
            emb[llm_ids[0]: llm_ids[0] + layout.n_llm_rows] = state["llm_embedding.weight"]
    qwen.lm_head = new_head
    qwen.config.tie_word_embeddings = False
    qwen.config.vocab_size = vocab_size

    stop_ids = [speech_ids[r] for r in layout.stop_rows]
    eos_id = speech_ids[layout.eos_row]
    qwen.config.eos_token_id = eos_id
    qwen.generation_config.eos_token_id = stop_ids
    qwen.generation_config.pad_token_id = tokenizer.pad_token_id
    qwen.generation_config.do_sample = True
    qwen.generation_config.temperature = 1.0
    qwen.generation_config.top_k = 25  # cosyvoice2.yaml ras_sampling defaults
    qwen.generation_config.top_p = 0.8

    tokenizer.eos_token = layout.eos_token  # so TRL's truncation detection matches the speech EOS
    if tokenizer.pad_token is None or tokenizer.pad_token == tokenizer.eos_token:
        tokenizer.pad_token = "<|endoftext|>"

    out_dir.mkdir(parents=True, exist_ok=True)
    qwen.to(dtype).save_pretrained(str(out_dir), safe_serialization=True)
    tokenizer.save_pretrained(str(out_dir))
    bias = dec_b.float().clone() if dec_b is not None else torch.zeros(layout.n_speech_rows)
    torch.save(bias, out_dir / BIAS_FILE)
    meta = {
        "cosyvoice_version": version,
        "speech_token_size": layout.speech_token_size,
        "base_vocab_size": int(base_vocab_size),
        "vocab_size": int(vocab_size),
        "speech_hf_ids_start": int(speech_ids[0]),
        "n_speech_rows": layout.n_speech_rows,
        "llm_hf_ids_start": int(llm_ids[0]) if llm_ids else None,
        "n_llm_rows": layout.n_llm_rows,
        "stop_hf_ids": stop_ids,
        "eos_hf_id": eos_id,
        "sos_hf_id": int(tokenizer.convert_tokens_to_ids(layout.sos_token)),
        "task_hf_id": int(tokenizer.convert_tokens_to_ids(layout.task_token)),
        "pad_hf_id": int(tokenizer.pad_token_id),
        "source_model_dir": Path(model_dir).name,  # name only: an absolute path leaks the local user/home into shared weights
        "has_decoder_bias": dec_b is not None,
    }
    (out_dir / LAYOUT_FILE).write_text(json.dumps(meta, indent=2))
    return out_dir


def load_layout_meta(hf_dir: Path) -> dict:
    p = Path(hf_dir) / LAYOUT_FILE
    if not p.exists():
        raise FileNotFoundError(f"{p} missing: {hf_dir} was not produced by src.backbone.hf_convert")
    return json.loads(p.read_text())


def convert_from_hf(hf_dir: Path, out_llm_pt: Path, reference_llm_pt: Optional[Path] = None) -> Path:
    """Fold an (optionally LoRA-merged) HF policy back into CosyVoice `llm.pt` format."""
    from safetensors.torch import load_file

    hf_dir = Path(hf_dir)
    meta = load_layout_meta(hf_dir)
    layout = SpeechVocabLayout.for_version(meta["cosyvoice_version"], meta["speech_token_size"])
    tensors = {}
    for shard in sorted(hf_dir.glob("*.safetensors")):
        tensors.update(load_file(str(shard)))
    s0, n_s = meta["speech_hf_ids_start"], meta["n_speech_rows"]
    base = meta["base_vocab_size"]

    out: dict[str, torch.Tensor] = {}
    embed = tensors["model.embed_tokens.weight"]
    head = tensors["lm_head.weight"]
    for k, v in tensors.items():
        if k in ("lm_head.weight", "lm_head.bias"):
            continue
        out[QWEN_PREFIX + k] = v.clone()
    base_embed = embed[:base].clone()
    if reference_llm_pt is not None and s0 < base:
        # Added-token rows start inside the original (padded) embedding matrix; those rows are unused
        # by the text tokenizer, so restore the original padding rows for an exact round trip.
        ref_embed = torch.load(reference_llm_pt, map_location="cpu", weights_only=True)[QWEN_PREFIX + "model.embed_tokens.weight"]
        base_embed[s0:base] = ref_embed[s0:base].to(base_embed.dtype)
    out[QWEN_PREFIX + "model.embed_tokens.weight"] = base_embed
    out[QWEN_PREFIX + "lm_head.weight"] = out[QWEN_PREFIX + "model.embed_tokens.weight"]  # tied, as in BlankEN
    out["speech_embedding.weight"] = embed[s0: s0 + n_s].clone()
    if layout.n_llm_rows:
        l0 = meta["llm_hf_ids_start"]
        out["llm_embedding.weight"] = embed[l0: l0 + layout.n_llm_rows].clone()
    out["llm_decoder.weight"] = head[s0: s0 + n_s].clone()
    if meta.get("has_decoder_bias", False):
        bias_path = hf_dir / BIAS_FILE
        out["llm_decoder.bias"] = torch.load(bias_path, map_location="cpu", weights_only=True).to(head.dtype)
    if reference_llm_pt is not None:
        ref = torch.load(reference_llm_pt, map_location="cpu", weights_only=True)
        for k, v in ref.items():  # carry over buffers we do not model (e.g. criterion tables)
            out.setdefault(k, v)
    out_llm_pt = Path(out_llm_pt)
    out_llm_pt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, out_llm_pt)
    return out_llm_pt


def main(argv: Optional[list[str]] = None) -> int:
    import argparse

    from src.backbone.runtime import ensure_cosyvoice_on_path, resolve_model_dir
    from src.config import load_settings

    parser = argparse.ArgumentParser(description="Convert CosyVoice llm.pt <-> HF Qwen2ForCausalLM policy")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p1 = sub.add_parser("to-hf")
    p1.add_argument("--out", default=None, help="default: <OUTPUT_DIR>/hf_llm/cosyvoice<v>")
    p1.add_argument("--force", action="store_true")
    p2 = sub.add_parser("from-hf")
    p2.add_argument("--hf-dir", required=True)
    p2.add_argument("--out", required=True, help="path of the llm.pt to write")
    args = parser.parse_args(argv)

    settings = load_settings()
    ensure_cosyvoice_on_path(settings.cosyvoice_repo)
    if args.cmd == "to-hf":
        out = Path(args.out) if args.out else settings.hf_llm_dir
        if (out / LAYOUT_FILE).exists() and not args.force:
            print(f"[hf_convert] {out} already exists (use --force to rebuild)")
            return 0
        model_dir = resolve_model_dir(settings)
        convert_to_hf(model_dir, settings.COSYVOICE_VERSION, out, dtype=settings.torch_dtype)
        print(f"[hf_convert] wrote HF policy to {out}")
    else:
        model_dir = resolve_model_dir(settings)
        out = convert_from_hf(Path(args.hf_dir), Path(args.out), reference_llm_pt=model_dir / "llm.pt")
        print(f"[hf_convert] wrote {out}; copy it over <model_dir>/llm.pt to use native CosyVoice inference")
    return 0


if __name__ == "__main__":
    sys.exit(main())
