import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRATCH_TOK = Path(os.environ.get("COSYVOICE_RL_TEST_TOKENIZER", "")) if os.environ.get("COSYVOICE_RL_TEST_TOKENIZER") else None
TOK_DIR = ROOT / "tests" / "fixtures" / "blanken_tokenizer"


@pytest.fixture(scope="session")
def example_env_text() -> str:
    return (ROOT / ".env.example").read_text(encoding="utf-8")


@pytest.fixture
def env_file(tmp_path, example_env_text):
    """Write a valid .env derived from .env.example (TARGET_SPEAKER_NAME filled in)."""
    def _make(overrides: dict | None = None, drop: list[str] | None = None) -> Path:
        lines = []
        for line in example_env_text.splitlines():
            key = line.split("=", 1)[0].strip() if "=" in line and not line.startswith("#") else None
            if key and drop and key in drop:
                continue
            if key and overrides and key in overrides:
                lines.append(f"{key}={overrides[key]}")
                continue
            lines.append(line)
        if overrides:
            for k, v in overrides.items():
                if not any(l.split("=", 1)[0].strip() == k for l in lines if "=" in l and not l.startswith("#")):
                    lines.append(f"{k}={v}")
        p = tmp_path / ".env"
        text = "\n".join(lines) + "\n"
        if not (overrides and "TARGET_SPEAKER_NAME" in overrides):
            text = text.replace("TARGET_SPEAKER_NAME=", "TARGET_SPEAKER_NAME=testspk", 1)
        p.write_text(text, encoding="utf-8")
        return p
    return _make


@pytest.fixture(scope="session")
def tokenizer_dir() -> Path:
    """Real CosyVoice-BlankEN tokenizer files (Qwen2 tokenizer). Skips if not available offline."""
    cand = [TOK_DIR] + ([SCRATCH_TOK] if SCRATCH_TOK else [])
    for d in cand:
        if d and (d / "vocab.json").exists() and (d / "merges.txt").exists():
            return d
    pytest.skip("CosyVoice-BlankEN tokenizer files not available (tests/fixtures/blanken_tokenizer)")


@pytest.fixture(scope="session")
def cosyvoice_on_path():
    from src.backbone.runtime import ensure_cosyvoice_on_path

    repo = ROOT / "third_party" / "CosyVoice"
    if not (repo / "cosyvoice").is_dir():
        pytest.skip("third_party/CosyVoice not present")
    ensure_cosyvoice_on_path(repo)
    return repo
