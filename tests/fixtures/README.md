# Test fixtures

* `blanken_tokenizer/` — tokenizer + config files of `FunAudioLLM/CosyVoice2-0.5B/CosyVoice-BlankEN`
  (Qwen2 tokenizer, Apache-2.0; no model weights).  Lets the tests exercise the real
  text-tokenizer path and the HF conversion with a tiny random Qwen2 body.
* `cosyvoice2.yaml`, `cosyvoice3.yaml` — the model-card yaml files shipped with the HF model repos
  (used to build flow/hift with random weights for shape tests).
