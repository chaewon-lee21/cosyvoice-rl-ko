"""Build flow/hift from the shipped cosyvoice2.yaml with random weights and check that the exact
`token2wav` call used by CosyVoiceRuntime.tokens_to_wav produces a waveform of the expected length
(25 Hz tokens -> 24 kHz audio, token_mel_ratio 2, hop 480)."""
import uuid

import pytest
import torch

pytestmark = pytest.mark.slow


def test_token2wav_shapes(tmp_path, tokenizer_dir, cosyvoice_on_path):
    from hyperpyyaml import load_hyperpyyaml

    yaml_path = cosyvoice_on_path.parents[1] / "tests" / "fixtures" / "cosyvoice2.yaml"
    # llm needs a Qwen checkpoint; build a tiny one from the tokenizer fixture config
    from transformers import Qwen2Config, Qwen2ForCausalLM
    import json

    blanken = tmp_path / "CosyVoice-BlankEN"
    blanken.mkdir()
    for f in ("vocab.json", "merges.txt", "tokenizer_config.json"):
        (blanken / f).write_bytes((tokenizer_dir / f).read_bytes())
    cfg = json.loads((tokenizer_dir / "config.json").read_text())
    Qwen2ForCausalLM(Qwen2Config(**{**cfg, "hidden_size": 896, "intermediate_size": 64, "num_hidden_layers": 1,
                                    "num_attention_heads": 14, "num_key_value_heads": 2, "max_window_layers": 1})).save_pretrained(str(blanken))
    with open(yaml_path) as f:
        configs = load_hyperpyyaml(f, overrides={"qwen_pretrain_path": str(blanken)})
    from cosyvoice.cli.model import CosyVoice2Model

    model = CosyVoice2Model(configs["llm"], configs["flow"], configs["hift"], fp16=False)
    model.device = torch.device("cpu")  # shape test only; keep it off the (possibly busy) GPU
    model.flow.to(model.device).eval()
    model.hift.to(model.device).eval()
    n_tok, n_prompt = 40, 30
    token = torch.randint(0, 6561, (1, n_tok), dtype=torch.int32)
    prompt_token = torch.randint(0, 6561, (1, n_prompt), dtype=torch.int32)
    prompt_feat = torch.randn(1, 2 * n_prompt, 80)
    embedding = torch.randn(1, 192)
    uid = str(uuid.uuid4())
    model.hift_cache_dict[uid] = None
    with torch.no_grad():
        wav = model.token2wav(token=token, prompt_token=prompt_token, prompt_feat=prompt_feat, embedding=embedding,
                              token_offset=0, uuid=uid, finalize=True)
    assert wav.shape[0] == 1
    expected = n_tok * 2 * 480  # tokens * token_mel_ratio * hop_size
    assert abs(wav.shape[1] - expected) <= 480, (wav.shape, expected)
