"""Text normalisation for CER and for copy-paste (reference-transcript) detection.

Policy (documented in docs/results.md §3): NFC, lower-case, drop Unicode punctuation/symbol
categories (P*, S*), collapse whitespace; for space-insensitive scripts (ko, zh, ja, yue) spaces
are removed so word-spacing differences do not count as character errors.
"""
from __future__ import annotations

import difflib
import re
import unicodedata

SPACE_INSENSITIVE = {"ko", "zh", "ja", "yue"}


def normalize_text(text: str, lang: str) -> str:
    text = unicodedata.normalize("NFC", text).lower()
    text = re.sub(r"\[[^\]]*\]|\([^)]*\)", " ", text)  # bracketed annotations
    kept = []
    for ch in text:
        cat = unicodedata.category(ch)
        if cat.startswith("P") or cat.startswith("S"):
            kept.append(" ")
        else:
            kept.append(ch)
    text = re.sub(r"\s+", " ", "".join(kept)).strip()
    if lang in SPACE_INSENSITIVE:
        text = text.replace(" ", "")
    return text


def character_error_rate(reference: str, hypothesis: str, lang: str) -> float:
    import jiwer

    ref = normalize_text(reference, lang)
    hyp = normalize_text(hypothesis, lang)
    if not ref:
        return 0.0 if not hyp else 1.0
    if not hyp:
        return 1.0
    return float(min(1.0, jiwer.cer(ref, hyp)))


def overlap_ratio(a: str, b: str, lang: str) -> float:
    """Longest-common-subsequence style similarity in [0, 1] between two normalised strings."""
    a_n, b_n = normalize_text(a, lang), normalize_text(b, lang)
    if not a_n or not b_n:
        return 0.0
    return difflib.SequenceMatcher(None, a_n, b_n, autojunk=False).ratio()


_SCRIPT = {"ko": r"[\uac00-\ud7a3]", "ja": r"[\u3040-\u30ff\u4e00-\u9fff]", "zh": r"[\u4e00-\u9fff]", "yue": r"[\u4e00-\u9fff]"}


def text_lang(text: str, default: str) -> str:
    """Language of one target sentence in a mixed ko/en prompt pool: "ko" if mostly Hangul, "en" if mostly Latin
    letters, else `default` (= LANGUAGE).  Monolingual pools are unaffected."""
    body = re.sub(r"[\s\d\W]", "", text)
    if not body:
        return default
    if len(re.findall(_SCRIPT["ko"], body)) / len(body) >= 0.5:
        return "ko"
    if len(re.findall(r"[A-Za-z]", body)) / len(body) >= 0.5:
        return "en"
    return default


def script_matches(text: str, lang: str, min_ratio: float = 0.5) -> bool:
    """True when `text` is mostly written in `lang`'s script (always True for Latin-script langs).
    Used to decide whether a reference clip's own speaking rate (chars/sec) is comparable to the
    target language — an English reference's letters/sec says nothing about Korean syllables/sec."""
    pat = _SCRIPT.get(lang)
    if pat is None:
        return True
    body = re.sub(r"\s", "", text)
    return bool(body) and len(re.findall(pat, body)) / len(body) >= min_ratio
