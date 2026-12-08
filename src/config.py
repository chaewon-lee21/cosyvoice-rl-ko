"""Single configuration entry point.

Every user-facing knob lives in `.env` (template: `.env.example`).  This module loads,
type-checks and range-checks all keys with pydantic-settings and fails fast with a readable
error when a key is missing, mistyped or out of range.  Nothing else in the code base reads
environment variables directly.

Precedence (highest first): explicit kwargs -> `.env` file -> process environment.  The `.env`
file deliberately wins over the shell so that common shell variables such as `LANGUAGE`,
`DEVICE` or `SEED` cannot silently override the project configuration.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from functools import lru_cache
from pathlib import Path
from typing import Literal, Optional

import torch
from pydantic import Field, ValidationError, field_validator, model_validator
from pydantic_settings import BaseSettings, PydanticBaseSettingsSource, SettingsConfigDict

ENV_FILE_VAR = "COSYVOICE_RL_ENV_FILE"

SVModel = Literal["wavlm_sv", "campp", "ecapa"]
SV_MODEL_CHOICES: tuple[str, ...] = ("wavlm_sv", "campp", "ecapa")
LANGUAGE_CHOICES: tuple[str, ...] = ("ko", "en", "zh", "ja", "yue", "de", "es", "fr", "it", "ru")

_OPTIONAL_NUMERIC_KEYS = (
    "GRPO_MAX_NEW_TOKENS",
    "REWARD_CER_GATE_THRESHOLD",
    "REWARD_LENGTH_CHARS_PER_SEC",
)


def _env_file_path() -> Path:
    override = os.environ.get(ENV_FILE_VAR)
    return Path(override).expanduser() if override else Path.cwd() / ".env"


class Settings(BaseSettings):
    """Validated view of `.env`.  Field names are the exact `.env` keys."""

    model_config = SettingsConfigDict(
        env_file=None,  # injected in `load_settings` so the path can be overridden
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore",  # allow unrelated keys such as WANDB_API_KEY in the same .env
    )

    # ---- backbone -------------------------------------------------------------------------
    COSYVOICE_VERSION: Literal[2, 3]
    COSYVOICE_MODEL_PATH: str = Field(min_length=1)
    COSYVOICE_REPO_DIR: str = Field(min_length=1)
    COSYVOICE3_SYSTEM_PROMPT: str
    RL_TARGET_STAGE: Literal["llm", "flow"]
    DEVICE: str
    REWARD_DEVICE: str
    PRECISION: Literal["bf16", "fp16", "fp32"]

    # ---- target speaker -------------------------------------------------------------------
    TARGET_SPEAKER_NAME: str = Field(min_length=1, pattern=r"^[A-Za-z0-9_\-]+$")
    TARGET_SPEAKER_AUDIO_DIR: str = Field(min_length=1)
    REFERENCE_CLIPS_DIR: str = Field(min_length=1)
    REFERENCE_TRANSCRIPT_REQUIRED: bool
    PROMPT_TEXT_FILE: str = Field(min_length=1)
    LANGUAGE: str

    # ---- data preparation -----------------------------------------------------------------
    PREP_TRIM_TOP_DB: float = Field(gt=0)
    PREP_MIN_SECONDS: float = Field(gt=0)
    PREP_MAX_SECONDS: float = Field(gt=0, le=30.0)  # speech tokenizer refuses > 30 s
    PREP_MIN_SNR_DB: float

    # ---- SFT (LoRA) -----------------------------------------------------------------------
    SFT_ENABLED: bool
    SFT_LORA_RANK: int = Field(ge=1, le=1024)
    SFT_LR: float = Field(gt=0)
    SFT_STEPS: int = Field(ge=1)
    SFT_BATCH_SIZE: int = Field(ge=1)
    SFT_GRAD_ACCUM: int = Field(ge=1)
    SFT_MAX_LENGTH: int = Field(ge=64)

    # ---- GRPO -----------------------------------------------------------------------------
    RL_FRAMEWORK: Literal["trl", "verl", "custom"]
    GRPO_GROUP_SIZE: int = Field(ge=2)
    GRPO_TEMPERATURE: float = Field(gt=0)
    GRPO_TOP_K: int = Field(ge=0)  # 0 disables top-k
    GRPO_TOP_P: float = Field(gt=0, le=1.0)
    GRPO_KL_BETA: float = Field(ge=0)
    GRPO_LR: float = Field(gt=0)
    GRPO_STEPS: int = Field(ge=1)
    GRPO_BATCH_PROMPTS: int = Field(ge=1)
    GRPO_MAX_NEW_TOKENS: Optional[int] = Field(default=None, ge=1)
    GRPO_MIN_TOKEN_TEXT_RATIO: float = Field(ge=0)
    GRPO_MAX_TOKEN_TEXT_RATIO: float = Field(gt=0)
    GRPO_USE_LORA: bool
    GRPO_LORA_RANK: int = Field(ge=1, le=1024)
    GRPO_LOSS_TYPE: Literal["grpo", "bnpo", "dr_grpo", "dapo"]
    GRPO_EPSILON: float = Field(gt=0, lt=1)
    GRPO_NUM_ITERATIONS: int = Field(ge=1)
    GRPO_SAVE_EVERY_STEPS: int = Field(ge=1)

    # ---- flow-stage DiffRO ---------------------------------------------------------------
    FLOW_TOKEN_POLICY: Literal["base", "grpo"]
    FLOW_REWARD_SV: str  # comma list of campp | ecapa used as the flow reward (must not include EVAL_SV_MODEL_HELDOUT)
    FLOW_LORA_RANK: int = Field(ge=1, le=256)
    FLOW_LR: float = Field(gt=0)
    FLOW_STEPS: int = Field(ge=1)
    FLOW_BATCH: int = Field(ge=1)
    FLOW_K_STEP: int = Field(ge=0, le=10)
    FLOW_LAMBDA_ANCHOR: float = Field(ge=0)
    FLOW_LAMBDA_REF: float = Field(ge=0)
    FLOW_EVAL_EVERY: int = Field(ge=1)
    FLOW_SAVE_EVERY: int = Field(ge=1)
    FLOW_INIT_LORA: str = ""  # start from this flow LoRA checkpoint (lora_*.pt) instead of zero (round-2 training)

    # ---- rewards --------------------------------------------------------------------------
    REWARD_SIM_ENABLED: bool
    REWARD_SIM_WEIGHT: float = Field(ge=0)
    REWARD_SIM_MODELS: str
    REWARD_CER_ENABLED: bool
    REWARD_CER_WEIGHT: float = Field(ge=0)
    REWARD_CER_ASR: Literal["whisper_large_v3", "sensevoice", "whisper_large_v3+sensevoice"]
    REWARD_MOS_ENABLED: bool
    REWARD_MOS_WEIGHT: float = Field(ge=0)
    REWARD_MOS_MODEL: Literal["utmosv2", "dnsmos"]
    REWARD_PROSODY_ENABLED: bool
    REWARD_PROSODY_WEIGHT: float = Field(ge=0)
    REWARD_SIM_TARGETS_FILE: str = ""  # json {ref_id: [wav,...]}: SIM target = mean embedding of these clips (speaker centroid / cross-lingual target) instead of the prompt clip
    REWARD_LENGTH_PENALTY_ENABLED: bool
    REWARD_LENGTH_TOLERANCE: float = Field(gt=0, le=1.0)
    REWARD_LENGTH_CHARS_PER_SEC: Optional[float] = Field(default=None, gt=0)
    REWARD_CER_GATE_THRESHOLD: Optional[float] = Field(default=None, gt=0, le=1.0)
    REWARD_NORMALIZATION: Literal["group_zscore", "minmax", "none"]
    REWARD_BATCH_SIZE: int = Field(ge=1)
    REWARD_DUMP_AUDIO_EVERY: int = Field(ge=0)

    # ---- model ids ------------------------------------------------------------------------
    SV_WAVLM_MODEL_ID: str = Field(min_length=1)
    SV_ECAPA_MODEL_ID: str = Field(min_length=1)
    ASR_WHISPER_MODEL_ID: str = Field(min_length=1)
    ASR_SENSEVOICE_MODEL_ID: str = Field(min_length=1)
    MOS_DNSMOS_ONNX_PATH: str

    # ---- evaluation -----------------------------------------------------------------------
    EVAL_SV_MODEL_HELDOUT: SVModel
    EVAL_SET: str  # seed_tts_en | seed_tts_zh | custom | cv3:<split>  (e.g. cv3:zero_shot_ko, HF yuekai/CV3-Eval)
    EVAL_CUSTOM_DIR: str
    EVAL_SEED_TTS_DIR: str
    EVAL_EVERY_STEPS: int = Field(ge=1)
    EVAL_MAX_SAMPLES: int = Field(ge=1)
    EVAL_BEST_OF_N: int = Field(ge=2)

    # ---- logging --------------------------------------------------------------------------
    LOG_BACKEND: Literal["wandb", "tensorboard", "none"]
    WANDB_PROJECT: str
    OUTPUT_DIR: str = Field(min_length=1)
    SEED: int

    # ---------------------------------------------------------------------------------------
    # source precedence: kwargs > .env > OS environment
    # ---------------------------------------------------------------------------------------
    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls,
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ):
        return (init_settings, dotenv_settings, env_settings)

    # ---------------------------------------------------------------------------------------
    # validators
    # ---------------------------------------------------------------------------------------
    @field_validator(*_OPTIONAL_NUMERIC_KEYS, mode="before")
    @classmethod
    def _empty_string_is_none(cls, value):
        if isinstance(value, str) and value.strip() == "":
            return None
        return value

    @field_validator("COSYVOICE_VERSION", mode="before")
    @classmethod
    def _version_to_int(cls, value):
        if isinstance(value, str) and value.strip().isdigit():
            return int(value.strip())
        return value

    @field_validator("DEVICE", "REWARD_DEVICE")
    @classmethod
    def _check_device(cls, value: str) -> str:
        if not re.fullmatch(r"cpu|cuda(:\d+)?", value):
            raise ValueError(f"expected cpu | cuda | cuda:N, got {value!r}")
        return value

    @field_validator("LANGUAGE")
    @classmethod
    def _check_language(cls, value: str) -> str:
        if value not in LANGUAGE_CHOICES:
            raise ValueError(f"LANGUAGE must be one of {LANGUAGE_CHOICES}, got {value!r}")
        return value

    @field_validator("EVAL_SET")
    @classmethod
    def _check_eval_set(cls, value: str) -> str:
        if value in ("seed_tts_en", "seed_tts_zh", "custom") or re.fullmatch(r"cv3:[a-z_]+", value):
            return value
        raise ValueError("EVAL_SET must be seed_tts_en | seed_tts_zh | custom | cv3:<split> (e.g. cv3:zero_shot_ko)")

    @field_validator("REWARD_SIM_MODELS")
    @classmethod
    def _check_sim_models(cls, value: str) -> str:
        names = [v.strip() for v in value.split(",") if v.strip()]
        bad = [n for n in names if n not in SV_MODEL_CHOICES]
        if bad:
            raise ValueError(f"REWARD_SIM_MODELS contains unknown models {bad}; allowed {SV_MODEL_CHOICES}")
        if len(set(names)) != len(names):
            raise ValueError("REWARD_SIM_MODELS contains duplicates")
        return ",".join(names)

    @model_validator(mode="after")
    def _cross_checks(self) -> "Settings":
        errors: list[str] = []
        if self.REWARD_SIM_ENABLED and not self.sim_models:
            errors.append("REWARD_SIM_ENABLED=true requires a non-empty REWARD_SIM_MODELS")
        if self.REWARD_SIM_ENABLED and self.EVAL_SV_MODEL_HELDOUT in self.sim_models:
            errors.append(
                f"EVAL_SV_MODEL_HELDOUT={self.EVAL_SV_MODEL_HELDOUT} is also used as a training reward "
                f"(REWARD_SIM_MODELS={self.REWARD_SIM_MODELS}); the held-out SV model must not be trained against"
            )
        bad = [v for v in self.flow_reward_sv if v not in ("campp", "ecapa", "resnet", "xvect", "eres2netv2")]
        if bad or not self.flow_reward_sv:
            errors.append("FLOW_REWARD_SV must be a non-empty comma list of campp | ecapa | resnet | xvect | eres2netv2")
        if self.EVAL_SV_MODEL_HELDOUT in self.flow_reward_sv:
            errors.append(f"EVAL_SV_MODEL_HELDOUT={self.EVAL_SV_MODEL_HELDOUT} is also a flow reward SV (FLOW_REWARD_SV)")
        if not any(
            (
                self.REWARD_SIM_ENABLED,
                self.REWARD_CER_ENABLED,
                self.REWARD_MOS_ENABLED,
                self.REWARD_PROSODY_ENABLED,
                self.REWARD_LENGTH_PENALTY_ENABLED,
            )
        ):
            errors.append("at least one REWARD_*_ENABLED must be true")
        if self.REWARD_CER_GATE_THRESHOLD is not None and not self.REWARD_CER_ENABLED:
            errors.append("REWARD_CER_GATE_THRESHOLD is set but REWARD_CER_ENABLED=false")
        if self.REWARD_MOS_ENABLED and self.REWARD_MOS_MODEL == "dnsmos" and not self.MOS_DNSMOS_ONNX_PATH.strip():
            errors.append("REWARD_MOS_MODEL=dnsmos requires MOS_DNSMOS_ONNX_PATH")
        if self.EVAL_SET == "custom" and not self.EVAL_CUSTOM_DIR.strip():
            errors.append("EVAL_SET=custom requires EVAL_CUSTOM_DIR")
        if self.EVAL_SET.startswith("seed_tts") and not self.EVAL_SEED_TTS_DIR.strip():
            errors.append(f"EVAL_SET={self.EVAL_SET} requires EVAL_SEED_TTS_DIR (download seed-tts-eval manually)")
        if self.LOG_BACKEND == "wandb" and not self.WANDB_PROJECT.strip():
            errors.append("LOG_BACKEND=wandb requires WANDB_PROJECT")
        if self.PREP_MIN_SECONDS >= self.PREP_MAX_SECONDS:
            errors.append("PREP_MIN_SECONDS must be < PREP_MAX_SECONDS")
        if self.GRPO_MIN_TOKEN_TEXT_RATIO >= self.GRPO_MAX_TOKEN_TEXT_RATIO:
            errors.append("GRPO_MIN_TOKEN_TEXT_RATIO must be < GRPO_MAX_TOKEN_TEXT_RATIO")
        if self.PRECISION == "bf16" and self.DEVICE == "cpu":
            errors.append("PRECISION=bf16 with DEVICE=cpu is not supported; use fp32")
        if self.COSYVOICE_VERSION == 3 and "<|endofprompt|>" in self.COSYVOICE3_SYSTEM_PROMPT:
            errors.append("COSYVOICE3_SYSTEM_PROMPT must not contain <|endofprompt|>; it is inserted automatically")
        if errors:
            raise ValueError("\n".join(f"- {e}" for e in errors))
        return self

    # ---------------------------------------------------------------------------------------
    # derived values (never read env directly elsewhere)
    # ---------------------------------------------------------------------------------------
    @property
    def root(self) -> Path:
        return Path.cwd()

    def path(self, value: str) -> Path:
        p = Path(value).expanduser()
        return p if p.is_absolute() else self.root / p

    @property
    def sim_models(self) -> list[str]:
        return [v for v in self.REWARD_SIM_MODELS.split(",") if v]

    @property
    def flow_reward_sv(self) -> list[str]:
        return [v.strip() for v in self.FLOW_REWARD_SV.split(",") if v.strip()]

    @property
    def output_dir(self) -> Path:
        return self.path(self.OUTPUT_DIR)

    @property
    def hf_llm_dir(self) -> Path:
        return self.output_dir / "hf_llm" / f"cosyvoice{self.COSYVOICE_VERSION}"

    @property
    def sft_dir(self) -> Path:
        return self.output_dir / "sft" / self.TARGET_SPEAKER_NAME

    @property
    def grpo_dir(self) -> Path:
        return self.output_dir / "grpo" / self.TARGET_SPEAKER_NAME

    @property
    def eval_dir(self) -> Path:
        return self.output_dir / "eval" / self.TARGET_SPEAKER_NAME

    @property
    def processed_dir(self) -> Path:
        return self.path("data") / "processed" / self.TARGET_SPEAKER_NAME

    @property
    def reference_manifest(self) -> Path:
        return self.processed_dir / "reference_manifest.jsonl"

    @property
    def speaker_manifest(self) -> Path:
        return self.processed_dir / "speaker_manifest.jsonl"

    @property
    def prompts_manifest(self) -> Path:
        return self.processed_dir / "prompts.jsonl"

    @property
    def calibration_file(self) -> Path:
        return self.processed_dir / "calibration.json"

    # DEVICE / REWARD_DEVICE name *physical* GPUs. scripts/_common.sh exports CUDA_VISIBLE_DEVICES from
    # them (policy GPU first, so accelerate/Trainer's cuda:0 is the policy GPU); these map to the
    # logical index torch sees.
    @staticmethod
    def _logical(device: str) -> str:
        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        if not device.startswith("cuda:") or not visible:  # unset or "" (CPU-only runs)
            return device
        ids = [v.strip() for v in visible.split(",") if v.strip()]
        phys = device.split(":")[1]
        if phys not in ids:
            raise SystemExit(f"{device} is not in CUDA_VISIBLE_DEVICES={visible}; unset CUDA_VISIBLE_DEVICES or fix .env")
        return f"cuda:{ids.index(phys)}"

    @property
    def policy_device(self) -> str:
        return self._logical(self.DEVICE)

    @property
    def reward_device(self) -> str:
        return self._logical(self.REWARD_DEVICE)

    @property
    def torch_dtype(self) -> torch.dtype:
        return {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[self.PRECISION]

    @property
    def cosyvoice_repo(self) -> Path:
        return self.path(self.COSYVOICE_REPO_DIR)

    def assert_supported_stage(self) -> None:
        if self.RL_TARGET_STAGE != "llm":
            raise NotImplementedError(
                "RL_TARGET_STAGE=flow is outside the initial scope: flow-matching RL "
                "(FlowTTS-GRPO / F5R-TTS style) is not implemented. Set RL_TARGET_STAGE=llm."
            )

    def assert_supported_framework(self) -> None:
        if self.RL_FRAMEWORK != "trl":
            raise NotImplementedError(
                f"RL_FRAMEWORK={self.RL_FRAMEWORK} is not implemented. The survey selected "
                "TRL GRPOTrainer; verl requires Ray/vLLM infrastructure and 'custom' was not needed."
            )

    def resolved_dict(self) -> dict:
        return json.loads(self.model_dump_json())


def _format_validation_error(err: ValidationError, env_path: Path) -> str:
    lines = [f"Invalid configuration in {env_path} ({err.error_count()} problem(s)):"]
    for e in err.errors():
        loc = ".".join(str(x) for x in e["loc"]) or "<model>"
        msg = e["msg"]
        if e["type"] == "missing":
            msg = "key is missing (copy it from .env.example)"
        lines.append(f"  - {loc}: {msg}")
    return "\n".join(lines)


def load_settings(env_file: Optional[os.PathLike | str] = None, **overrides) -> Settings:
    """Load and validate `.env`.  Raises SystemExit with a readable message on any problem."""
    env_path = Path(env_file) if env_file is not None else _env_file_path()
    if not env_path.exists():
        raise SystemExit(f"{env_path} not found. Copy .env.example to .env and fill in the values.")
    # python-dotenv keeps an inline comment as the value when the value itself is empty
    # (`KEY=   # note`); treat such values as empty so validation reports the real problem.
    from dotenv import dotenv_values

    for key, value in dotenv_values(str(env_path)).items():
        if key in Settings.model_fields and value is not None and value.lstrip().startswith("#"):
            overrides.setdefault(key, "")
    try:
        return Settings(_env_file=str(env_path), **overrides)
    except ValidationError as err:
        raise SystemExit(_format_validation_error(err, env_path)) from None


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return load_settings()


# -------------------------------------------------------------------------------------------
# framework config export (configs/ is generated, never hand-edited)
# -------------------------------------------------------------------------------------------
def export_framework_configs(settings: Settings, configs_dir: Optional[Path] = None) -> dict[str, Path]:
    """Write yaml files derived from `.env` for the frameworks we drive (TRL GRPO / TRL SFT / reward)."""
    import yaml  # provided by hyperpyyaml / omegaconf dependency chain

    configs_dir = configs_dir or settings.root / "configs"
    configs_dir.mkdir(parents=True, exist_ok=True)
    group = settings.GRPO_GROUP_SIZE
    grpo = {
        "output_dir": str(settings.grpo_dir),
        "seed": settings.SEED,
        "learning_rate": settings.GRPO_LR,
        "max_steps": settings.GRPO_STEPS,
        "num_generations": group,
        "per_device_train_batch_size": group,
        "gradient_accumulation_steps": settings.GRPO_BATCH_PROMPTS,
        "generation_batch_size_derived": group * settings.GRPO_BATCH_PROMPTS,
        "steps_per_generation": settings.GRPO_BATCH_PROMPTS,
        "beta": settings.GRPO_KL_BETA,
        "epsilon": settings.GRPO_EPSILON,
        "num_iterations": settings.GRPO_NUM_ITERATIONS,
        "loss_type": settings.GRPO_LOSS_TYPE,
        "temperature": settings.GRPO_TEMPERATURE,
        "top_k": settings.GRPO_TOP_K,
        "top_p": settings.GRPO_TOP_P,
        "max_completion_length": settings.GRPO_MAX_NEW_TOKENS,
        "scale_rewards": "group" if settings.REWARD_NORMALIZATION == "none" else "none",
        "mask_truncated_completions": True,
        "save_steps": settings.GRPO_SAVE_EVERY_STEPS,
        "eval_steps": settings.EVAL_EVERY_STEPS,
        "bf16": settings.PRECISION == "bf16",
        "fp16": settings.PRECISION == "fp16",
        "report_to": settings.LOG_BACKEND if settings.LOG_BACKEND != "none" else "none",
        "use_lora": settings.GRPO_USE_LORA,
        "lora_rank": settings.GRPO_LORA_RANK,
    }
    sft = {
        "output_dir": str(settings.sft_dir),
        "seed": settings.SEED,
        "learning_rate": settings.SFT_LR,
        "max_steps": settings.SFT_STEPS,
        "per_device_train_batch_size": settings.SFT_BATCH_SIZE,
        "gradient_accumulation_steps": settings.SFT_GRAD_ACCUM,
        "max_length": settings.SFT_MAX_LENGTH,
        "lora_rank": settings.SFT_LORA_RANK,
        "bf16": settings.PRECISION == "bf16",
        "fp16": settings.PRECISION == "fp16",
        "report_to": settings.LOG_BACKEND if settings.LOG_BACKEND != "none" else "none",
    }
    reward = {
        "device": settings.reward_device,
        "batch_size": settings.REWARD_BATCH_SIZE,
        "normalization": settings.REWARD_NORMALIZATION,
        "components": {
            "sim": {"enabled": settings.REWARD_SIM_ENABLED, "weight": settings.REWARD_SIM_WEIGHT, "models": settings.sim_models},
            "cer": {"enabled": settings.REWARD_CER_ENABLED, "weight": settings.REWARD_CER_WEIGHT, "asr": settings.REWARD_CER_ASR,
                    "gate_threshold": settings.REWARD_CER_GATE_THRESHOLD},
            "mos": {"enabled": settings.REWARD_MOS_ENABLED, "weight": settings.REWARD_MOS_WEIGHT, "model": settings.REWARD_MOS_MODEL},
            "prosody": {"enabled": settings.REWARD_PROSODY_ENABLED, "weight": settings.REWARD_PROSODY_WEIGHT},
            "sim_targets_file": settings.REWARD_SIM_TARGETS_FILE,
            "length": {"enabled": settings.REWARD_LENGTH_PENALTY_ENABLED, "tolerance": settings.REWARD_LENGTH_TOLERANCE,
                       "chars_per_sec": settings.REWARD_LENGTH_CHARS_PER_SEC},
        },
    }
    out = {
        "grpo_trl.yaml": grpo,
        "sft_trl.yaml": sft,
        "reward.yaml": reward,
        "resolved_env.yaml": settings.resolved_dict(),
    }
    written = {}
    for name, payload in out.items():
        p = configs_dir / name
        with open(p, "w", encoding="utf-8") as f:
            f.write("# GENERATED from .env by src/config.py — do not edit by hand\n")
            yaml.safe_dump(payload, f, sort_keys=False, allow_unicode=True)
        written[name] = p
    return written


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Validate .env and optionally export framework configs.")
    parser.add_argument("--env-file", default=None)
    parser.add_argument("--export", action="store_true", help="write configs/*.yaml derived from .env")
    parser.add_argument("--print", action="store_true", help="print the resolved configuration as JSON")
    args = parser.parse_args(argv)
    settings = load_settings(args.env_file)
    print(f"[config] OK: {len(Settings.model_fields)} keys validated from {args.env_file or _env_file_path()}")
    if args.export:
        for name, p in export_framework_configs(settings).items():
            print(f"[config] wrote {p}")
    if args.print:
        print(json.dumps(settings.resolved_dict(), indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
