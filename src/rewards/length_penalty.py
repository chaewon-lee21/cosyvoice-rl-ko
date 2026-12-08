"""Length penalty: expected duration = n_chars / chars_per_sec; penalise |ratio - 1| beyond the
tolerance, linearly, capped at -1.  Value in [-1, 0].  `chars_per_sec` is calibrated from the
target speaker's own clips by scripts/prepare_data.sh unless REWARD_LENGTH_CHARS_PER_SEC is set;
when a reference clip has its own chars/sec (multi-speaker pools) that per-speaker rate is used instead.
Untermintated completions (no stop token) get the maximum penalty.
"""
from __future__ import annotations

from typing import Any

from src.rewards.base import Reward, RewardItem, RewardResult
from src.rewards.text_norm import normalize_text, text_lang


def expected_duration(text: str, chars_per_sec: float, lang: str) -> float:
    n = len(normalize_text(text, lang))
    return max(0.2, n / chars_per_sec)


def length_penalty(duration: float, expected: float, tolerance: float) -> float:
    ratio = duration / max(expected, 1e-3)
    excess = abs(ratio - 1.0) - tolerance
    return 0.0 if excess <= 0 else -min(1.0, excess)


class LengthPenaltyReward(Reward):
    name = "length"

    def __init__(self, chars_per_sec: float, tolerance: float, lang: str):
        if chars_per_sec <= 0:
            raise ValueError("chars_per_sec must be positive")
        self.cps, self.tol, self.lang = chars_per_sec, tolerance, lang

    def score_batch(self, items: list[RewardItem], context: dict[str, Any]) -> RewardResult:
        values, ratios = [], []
        for it in items:
            lang = text_lang(it.text, self.lang)  # mixed ko/en pools: rate and character count in the sentence's own language
            own = it.ref.extra.get("chars_per_sec") if it.ref.extra.get("lang", self.lang) == lang else None  # the speaker's own rate, same language only
            cps = own or (self.cps if lang == self.lang else it.ref.extra.get("cps_by_lang", {}).get(lang)) or self.cps
            exp = expected_duration(it.text, cps, lang)
            ratios.append(it.duration / exp)
            values.append(-1.0 if not it.terminated else length_penalty(it.duration, exp, self.tol))
        return RewardResult(values=values, extras={"length_ratio": ratios})
