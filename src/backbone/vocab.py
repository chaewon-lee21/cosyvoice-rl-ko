"""Speech-token vocabulary layout shared by the HF-format policy and the native CosyVoice LLM.

Facts taken from the CosyVoice source (cosyvoice/llm/llm.py @ 074ca6d) and cosyvoice{2,3}.yaml:
  * speech_token_size = 6561 for both versions.
  * CosyVoice2 (Qwen2LM): speech_embedding has 6561 + 3 rows (eos = 6561, unused 6562, fill = 6563),
    llm_embedding has 2 rows (sos = 0, task_id = 1); stop ids = {6561, 6562, 6563}.
  * CosyVoice3 (CosyVoice3LM): speech_embedding has 6561 + 200 rows with sos = 6561, eos = 6562,
    task_id = 6563, fill = 6564; stop ids = {6561 .. 6760}; no llm_embedding.

The HF policy exposes every speech_embedding row (and, for v2, the two llm_embedding rows) as an
added token.  Token names for v2 follow the official examples/grpo/cosyvoice2 converter so that
checkpoints in that format stay compatible.
"""
from __future__ import annotations

from dataclasses import dataclass

SPEECH_TOKEN_SIZE = 6561


@dataclass(frozen=True)
class SpeechVocabLayout:
    version: int
    speech_token_size: int
    speech_row_names: tuple[str, ...]  # index = speech_embedding row
    llm_row_names: tuple[str, ...]  # index = llm_embedding row (v2 only)
    sos_token: str
    task_token: str
    eos_token: str  # the end-of-speech token the model emits in non-streaming inference
    stop_rows: tuple[int, ...]  # speech_embedding rows that terminate generation

    @property
    def n_speech_rows(self) -> int:
        return len(self.speech_row_names)

    @property
    def n_llm_rows(self) -> int:
        return len(self.llm_row_names)

    @property
    def added_tokens(self) -> tuple[str, ...]:
        return self.speech_row_names + self.llm_row_names

    @property
    def eos_row(self) -> int:
        return self.speech_row_names.index(self.eos_token)

    def is_acoustic_row(self, row: int) -> bool:
        return 0 <= row < self.speech_token_size

    def acoustic_token(self, row: int) -> str:
        if not self.is_acoustic_row(row):
            raise ValueError(f"row {row} is not an acoustic speech token (0..{self.speech_token_size - 1})")
        return self.speech_row_names[row]

    def rows_to_text(self, rows: list[int]) -> str:
        return "".join(self.acoustic_token(r) for r in rows)

    @staticmethod
    def for_version(version: int, speech_token_size: int = SPEECH_TOKEN_SIZE) -> "SpeechVocabLayout":
        acoustic = tuple(f"<|s_{i}|>" for i in range(speech_token_size))
        if version == 2:
            speech_rows = acoustic + ("<|eos1|>", "<|eos2|>", "<|eos3|>")
            return SpeechVocabLayout(
                version=2,
                speech_token_size=speech_token_size,
                speech_row_names=speech_rows,
                llm_row_names=("<|sos|>", "<|task_id|>"),
                sos_token="<|sos|>",
                task_token="<|task_id|>",
                eos_token="<|eos1|>",
                stop_rows=tuple(range(speech_token_size, speech_token_size + 3)),
            )
        if version == 3:
            specials = ("<|sos|>", "<|eos1|>", "<|task_id|>", "<|fill|>")
            reserved = tuple(f"<|sp_{k}|>" for k in range(len(specials), 200))
            speech_rows = acoustic + specials + reserved
            assert len(speech_rows) == speech_token_size + 200
            return SpeechVocabLayout(
                version=3,
                speech_token_size=speech_token_size,
                speech_row_names=speech_rows,
                llm_row_names=(),
                sos_token="<|sos|>",
                task_token="<|task_id|>",
                eos_token="<|eos1|>",
                stop_rows=tuple(range(speech_token_size, speech_token_size + 200)),
            )
        raise ValueError(f"unsupported COSYVOICE_VERSION={version}")
