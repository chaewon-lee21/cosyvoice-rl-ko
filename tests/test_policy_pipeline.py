"""Plumbing tests with a tiny random Qwen2 body + the real CosyVoice tokenizer files:
llm.pt -> HF conversion -> prompt building -> rollout generation -> completion parsing -> back-conversion."""
import json
from pathlib import Path

import pytest
import torch

from src.backbone.hf_convert import BIAS_FILE, convert_from_hf, convert_to_hf, load_layout_meta
from src.backbone.policy import NEG_LOGIT_BIAS, load_policy
from src.backbone.vocab import SpeechVocabLayout

HIDDEN, LAYERS = 64, 2


def make_fake_model_dir(tmp_path: Path, tokenizer_dir: Path, version: int) -> Path:
    from transformers import Qwen2Config, Qwen2ForCausalLM

    model_dir = tmp_path / f"fake_cosyvoice{version}"
    blanken = model_dir / "CosyVoice-BlankEN"
    blanken.mkdir(parents=True)
    for f in ("vocab.json", "merges.txt", "tokenizer_config.json"):
        (blanken / f).write_bytes((tokenizer_dir / f).read_bytes())
    cfg_src = json.loads((tokenizer_dir / "config.json").read_text())
    cfg = Qwen2Config(**{**cfg_src, "hidden_size": HIDDEN, "intermediate_size": 128, "num_hidden_layers": LAYERS,
                         "num_attention_heads": 4, "num_key_value_heads": 2, "max_window_layers": LAYERS})
    torch.manual_seed(0)
    qwen = Qwen2ForCausalLM(cfg)
    qwen.save_pretrained(str(blanken))
    lay = SpeechVocabLayout.for_version(version)
    state = {f"llm.model.{k}": v.clone() for k, v in qwen.state_dict().items()}
    state["speech_embedding.weight"] = torch.randn(lay.n_speech_rows, HIDDEN)
    state["llm_decoder.weight"] = 0.1 * torch.randn(lay.n_speech_rows, HIDDEN)  # small logits: keep sampling spread
    if version == 2:
        state["llm_decoder.bias"] = 0.1 * torch.randn(lay.n_speech_rows)
        state["llm_embedding.weight"] = torch.randn(2, HIDDEN)
    torch.save(state, model_dir / "llm.pt")
    (model_dir / f"cosyvoice{version}.yaml").write_text("sample_rate: 24000\n")
    return model_dir


@pytest.mark.parametrize("version", [2, 3])
def test_convert_and_generate_roundtrip(tmp_path, tokenizer_dir, cosyvoice_on_path, version):
    model_dir = make_fake_model_dir(tmp_path, tokenizer_dir, version)
    hf_dir = convert_to_hf(model_dir, version, tmp_path / "hf", dtype=torch.float32)
    meta = load_layout_meta(hf_dir)
    lay = SpeechVocabLayout.for_version(version)
    assert meta["n_speech_rows"] == lay.n_speech_rows and meta["vocab_size"] % 128 == 0
    assert meta["eos_hf_id"] == meta["speech_hf_ids_start"] + lay.eos_row

    bundle = load_policy(hf_dir, torch.float32, "cpu")
    tok = bundle.tokenizer
    assert tok.eos_token == "<|eos1|>" and tok.pad_token_id != tok.eos_token_id
    # head bias: speech rows carry llm_decoder bias (v2) / zeros (v3); everything else is masked
    head = bundle.model.get_output_embeddings()
    assert head.bias[0].item() == NEG_LOGIT_BIAS
    assert head.bias[bundle.speech_hf_start + 3].item() != NEG_LOGIT_BIAS
    assert head.bias[bundle.sos_hf_id].item() == NEG_LOGIT_BIAS

    prompt_text = ("You are a helpful assistant.<|endofprompt|>" if version == 3 else "") + "참조 문장입니다."
    prompt = bundle.build_prompt(prompt_text, "안녕하세요 반갑습니다", [1, 2, 3, 6560])
    ids = tok(prompt, add_special_tokens=False)["input_ids"]
    assert ids[0] == bundle.sos_hf_id and ids[-4:] == [bundle.row_to_hf(r) for r in (1, 2, 3, 6560)]
    assert bundle.task_hf_id in ids
    if version == 3:
        assert 151646 in ids  # <|endofprompt|>, asserted by CosyVoice3LM.inference
    # text tokens are identical to tokenizing the text alone (boundary independence)
    text_ids = tok(prompt_text + "안녕하세요 반갑습니다", add_special_tokens=False)["input_ids"]
    assert ids[1:1 + len(text_ids)] == text_ids

    # rollout: random policy must only ever emit speech rows / stop tokens
    from src.train.rollout import generate_completions

    class S:  # minimal settings view used by rollout
        GRPO_MIN_TOKEN_TEXT_RATIO, GRPO_MAX_TOKEN_TEXT_RATIO, GRPO_MAX_NEW_TOKENS = 2, 20, 12
        GRPO_TEMPERATURE, GRPO_TOP_P, GRPO_TOP_K = 1.0, 0.8, 25

    out = generate_completions(bundle, [prompt, prompt], [5, 5], S(), batch_size=2)
    assert len(out["completion_ids"]) == 2 and len(out["prompt_ids"]) == 2
    assert out["prompt_ids"][0] == ids
    for comp, rows, term, inv in zip(out["completion_ids"], out["speech_rows"], out["terminated"], out["n_invalid"]):
        assert inv == 0 and 1 <= len(comp) <= 13
        assert all(bundle.hf_to_row(t) is not None for t in comp)
        assert len(rows) >= 10 or term  # PerRowMinNewTokens forbids early stop before min length
        assert all(lay.is_acoustic_row(r) for r in rows)
        if term:
            assert comp[-1] in bundle.stop_hf_ids and len(rows) == len(comp) - 1

    # back-conversion reproduces the original llm.pt tensors
    back = convert_from_hf(hf_dir, tmp_path / "llm_back.pt", reference_llm_pt=model_dir / "llm.pt")
    orig = torch.load(model_dir / "llm.pt", weights_only=True)
    new = torch.load(back, weights_only=True)
    for k in ("speech_embedding.weight", "llm_decoder.weight", "llm.model.model.embed_tokens.weight",
              "llm.model.model.layers.0.self_attn.q_proj.weight"):
        assert torch.allclose(orig[k].float(), new[k].float(), atol=1e-6), k
    if version == 2:
        assert torch.allclose(orig["llm_decoder.bias"], new["llm_decoder.bias"].float(), atol=1e-6)
        assert torch.allclose(orig["llm_embedding.weight"], new["llm_embedding.weight"].float(), atol=1e-6)
    assert (hf_dir / BIAS_FILE).exists()
