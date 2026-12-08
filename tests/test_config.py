import pytest

from src.config import Settings, load_settings


def test_example_env_is_valid(env_file, monkeypatch):
    s = load_settings(env_file())
    assert s.COSYVOICE_VERSION == 2
    assert s.GRPO_MAX_NEW_TOKENS is None  # empty value -> None
    assert s.REWARD_CER_GATE_THRESHOLD == 0.15
    assert s.sim_models == ["campp"]
    assert s.torch_dtype is not None


def test_all_keys_in_example_are_fields(example_env_text):
    keys = {l.split("=", 1)[0].strip() for l in example_env_text.splitlines() if "=" in l and not l.startswith("#")}
    assert keys == set(Settings.model_fields), (keys ^ set(Settings.model_fields))


def test_missing_key_fails(env_file):
    with pytest.raises(SystemExit) as e:
        load_settings(env_file(drop=["GRPO_KL_BETA"]))
    assert "GRPO_KL_BETA" in str(e.value) and "missing" in str(e.value)


@pytest.mark.parametrize("key,value", [
    ("COSYVOICE_VERSION", "4"), ("GRPO_GROUP_SIZE", "1"), ("GRPO_TEMPERATURE", "0"), ("GRPO_TOP_P", "1.5"),
    ("PRECISION", "int8"), ("DEVICE", "gpu0"), ("LANGUAGE", "kr"), ("REWARD_NORMALIZATION", "zscore"),
    ("REWARD_SIM_MODELS", "wavlm_sv,foo"), ("REWARD_LENGTH_TOLERANCE", "0"), ("SEED", "abc"),
    ("REWARD_CER_ASR", "whisper"), ("GRPO_LOSS_TYPE", "ppo"),
])
def test_bad_values_fail(env_file, key, value):
    with pytest.raises(SystemExit) as e:
        load_settings(env_file({key: value}))
    assert key in str(e.value)


def test_heldout_sv_must_not_be_trained(env_file):
    with pytest.raises(SystemExit) as e:
        load_settings(env_file({"REWARD_SIM_MODELS": "wavlm_sv,campp", "EVAL_SV_MODEL_HELDOUT": "wavlm_sv"}))
    assert "held-out" in str(e.value)


def test_conditional_requirements(env_file):
    with pytest.raises(SystemExit):
        load_settings(env_file({"LOG_BACKEND": "wandb", "WANDB_PROJECT": ""}))
    with pytest.raises(SystemExit):
        load_settings(env_file({"REWARD_MOS_ENABLED": "true", "REWARD_MOS_MODEL": "dnsmos", "MOS_DNSMOS_ONNX_PATH": ""}))
    with pytest.raises(SystemExit):
        load_settings(env_file({"EVAL_SET": "seed_tts_en", "EVAL_SEED_TTS_DIR": ""}))
    s = load_settings(env_file({"EVAL_SET": "seed_tts_en", "EVAL_SEED_TTS_DIR": "data/seedtts"}))
    assert s.EVAL_SET == "seed_tts_en"


def test_dotenv_beats_process_env(env_file, monkeypatch):
    monkeypatch.setenv("LANGUAGE", "en_US:en")  # common shell variable that must not leak in
    monkeypatch.setenv("SEED", "999")
    s = load_settings(env_file())
    assert s.LANGUAGE == "ko" and s.SEED == 42


def test_flow_stage_not_implemented(env_file):
    s = load_settings(env_file({"RL_TARGET_STAGE": "flow"}))
    with pytest.raises(NotImplementedError):
        s.assert_supported_stage()
    s2 = load_settings(env_file({"RL_FRAMEWORK": "verl"}))
    with pytest.raises(NotImplementedError):
        s2.assert_supported_framework()


def test_export_configs(env_file, tmp_path):
    from src.config import export_framework_configs

    s = load_settings(env_file())
    out = export_framework_configs(s, tmp_path / "configs")
    assert set(out) == {"grpo_trl.yaml", "sft_trl.yaml", "reward.yaml", "resolved_env.yaml"}
    text = out["grpo_trl.yaml"].read_text()
    assert "num_generations: 8" in text and "GENERATED" in text


def test_device_remap_through_cuda_visible_devices(env_file, monkeypatch):
    s = load_settings(env_file({"DEVICE": "cuda:1", "REWARD_DEVICE": "cuda:1"}))
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    assert s.policy_device == "cuda:1"
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    assert s.policy_device == "cuda:0" and s.reward_device == "cuda:0"
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    with pytest.raises(SystemExit):
        s.policy_device


def test_eval_set_cv3(env_file):
    assert load_settings(env_file({"EVAL_SET": "cv3:zero_shot_ko"})).EVAL_SET == "cv3:zero_shot_ko"
    with pytest.raises(SystemExit):
        load_settings(env_file({"EVAL_SET": "cv3"}))
