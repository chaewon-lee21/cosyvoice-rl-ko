"""GRPOTrainer end-to-end on CPU with a tiny random policy: verifies the rollout_func contract,
extra-field forwarding to the reward callable, per-group reward normalisation and that a training
step runs (loss finite, LoRA params updated).  No CosyVoice decode / audio models involved."""
import pytest
import torch

from src.backbone.hf_convert import convert_to_hf
from src.backbone.policy import load_policy, lora_config
from src.rewards.aggregate import AggregateSpec, aggregate
from tests.test_policy_pipeline import make_fake_model_dir

pytestmark = pytest.mark.slow


class FakeSettings:
    GRPO_MIN_TOKEN_TEXT_RATIO, GRPO_MAX_TOKEN_TEXT_RATIO, GRPO_MAX_NEW_TOKENS = 1, 4, 8
    GRPO_TEMPERATURE, GRPO_TOP_P, GRPO_TOP_K = 1.0, 0.9, 25
    GRPO_GROUP_SIZE, GRPO_BATCH_PROMPTS = 2, 2


def test_grpo_trainer_two_steps(tmp_path, tokenizer_dir, cosyvoice_on_path):
    from datasets import Dataset
    from trl import GRPOConfig, GRPOTrainer

    from src.train.rollout import make_rollout_func

    model_dir = make_fake_model_dir(tmp_path, tokenizer_dir, 2)
    hf_dir = convert_to_hf(model_dir, 2, tmp_path / "hf", dtype=torch.float32)
    bundle = load_policy(hf_dir, torch.float32, "cpu")
    settings = FakeSettings()
    # A random policy almost never samples the EOS row; bias it so completions terminate at
    # varying lengths (otherwise every rollout is truncated, masked out, and the loss is 0).
    with torch.no_grad():
        bundle.model.get_output_embeddings().bias[bundle.eos_hf_id] += 3.0

    sentences = ["안녕하세요", "반갑습니다", "좋은 하루", "고맙습니다"]
    rows, index = [], {}
    for i, s in enumerate(sentences):
        p = bundle.build_prompt("참조", s, [10, 20, 30])
        n = bundle.n_text_tokens(s)
        rows.append({"prompt": p, "tts_text": s, "ref_id": f"ref{i % 2}", "n_text_tokens": n})
        index[p] = {"tts_text": s, "ref_id": f"ref{i % 2}", "n_text_tokens": n}
    ds = Dataset.from_list(rows)

    seen = {}

    def reward(prompts, completions, completion_ids, **kwargs):
        # extra fields from rollout_func and dataset columns must arrive per completion
        assert len(kwargs["speech_rows"]) == len(prompts) == len(kwargs["ref_id"]) == len(kwargs["tts_text"])
        assert "trainer_state" in kwargs and callable(kwargs["log_metric"])
        # groups: consecutive num_generations completions share the prompt
        g = settings.GRPO_GROUP_SIZE
        for k in range(0, len(prompts), g):
            assert len(set(prompts[k:k + g])) == 1
        raw = {"len": [float(len(r)) for r in kwargs["speech_rows"]],
               "term": [1.0 if t else 0.0 for t in kwargs["terminated"]]}
        final, _, _ = aggregate(raw, AggregateSpec({"len": 1.0, "term": 0.5}, "group_zscore", None, g))
        seen["n"] = seen.get("n", 0) + len(prompts)
        kwargs["log_metric"]("reward_raw/len", sum(raw["len"]) / len(raw["len"]))
        return final

    cfg = GRPOConfig(
        output_dir=str(tmp_path / "out"), seed=0, learning_rate=1e-3, max_steps=2,
        num_generations=2, per_device_train_batch_size=2, gradient_accumulation_steps=2,
        steps_per_generation=2, beta=0.02, loss_type="grpo",
        max_completion_length=9, scale_rewards="none", mask_truncated_completions=True,
        logging_steps=1, report_to="none", remove_unused_columns=False, log_completions=False,
        save_strategy="no", use_cpu=True,
    )
    trainer = GRPOTrainer(
        model=bundle.model, reward_funcs=[reward], args=cfg, train_dataset=ds,
        processing_class=bundle.tokenizer, peft_config=lora_config(4),
        rollout_func=make_rollout_func(bundle, index, settings),
    )
    before = {n: p.detach().clone() for n, p in trainer.model.named_parameters() if "lora_" in n}
    assert before, "LoRA parameters expected"
    trainer.train()
    assert seen["n"] >= 4
    logs = [l for l in trainer.state.log_history if "loss" in l]
    assert logs and all(torch.isfinite(torch.tensor(l["loss"])) for l in logs)
    assert any(l["completions/clipped_ratio"] < 1.0 for l in logs), "no rollout terminated with a stop token"
    assert any(l["frac_reward_zero_std"] < 1.0 for l in logs), "rewards never varied inside a group"
    assert any(l["completions/min_length"] >= 1 for l in logs)
    changed = any(not torch.equal(before[n], p.detach()) for n, p in trainer.model.named_parameters() if n in before)
    assert changed, "LoRA weights did not change after training"
