import pytest

from src.backbone.vocab import SpeechVocabLayout
from src.rewards.aggregate import AggregateSpec, aggregate
from src.rewards.length_penalty import expected_duration, length_penalty
from src.rewards.text_norm import character_error_rate, normalize_text, overlap_ratio


def test_layout_v2():
    lay = SpeechVocabLayout.for_version(2)
    assert lay.n_speech_rows == 6561 + 3 and lay.n_llm_rows == 2
    assert lay.speech_row_names[6561] == "<|eos1|>" and lay.eos_row == 6561
    assert lay.stop_rows == (6561, 6562, 6563)
    assert lay.rows_to_text([0, 5]) == "<|s_0|><|s_5|>"
    assert lay.added_tokens[-2:] == ("<|sos|>", "<|task_id|>")


def test_layout_v3():
    lay = SpeechVocabLayout.for_version(3)
    assert lay.n_speech_rows == 6561 + 200 and lay.n_llm_rows == 0
    assert lay.speech_row_names[6561] == "<|sos|>" and lay.speech_row_names[6562] == "<|eos1|>"
    assert lay.speech_row_names[6563] == "<|task_id|>" and lay.speech_row_names[6564] == "<|fill|>"
    assert lay.stop_rows[0] == 6561 and lay.stop_rows[-1] == 6760
    assert len(set(lay.added_tokens)) == len(lay.added_tokens)


def test_normalize_and_cer():
    assert normalize_text("안녕하세요, 오늘은!  날씨가", "ko") == "안녕하세요오늘은날씨가"
    assert normalize_text("Hello, World!", "en") == "hello world"
    assert character_error_rate("안녕하세요", "안녕하세요", "ko") == 0.0
    assert 0 < character_error_rate("안녕하세요", "안녕하세유", "ko") < 0.5
    assert character_error_rate("abc", "", "en") == 1.0
    assert overlap_ratio("hello there", "hello there", "en") == 1.0
    assert overlap_ratio("완전히 다른 문장", "hello", "ko") < 0.2


def test_length_penalty():
    assert expected_duration("가나다라마바사아자차", 5.0, "ko") == pytest.approx(2.0)
    assert length_penalty(2.0, 2.0, 0.3) == 0.0
    assert length_penalty(2.5, 2.0, 0.3) == 0.0  # ratio 1.25 within tolerance
    assert length_penalty(3.0, 2.0, 0.3) == pytest.approx(-0.2)
    assert length_penalty(10.0, 2.0, 0.3) == -1.0


def test_aggregate_group_zscore_and_gate():
    raw = {"sim": [0.8, 0.6, 0.9, 0.5], "cer": [0.9, 0.5, 0.95, 0.85], "mos": [3.0, 3.5, 3.2, 2.9]}
    cer_values = [0.1, 0.5, 0.05, 0.15]  # second sample exceeds gate 0.3
    spec = AggregateSpec({"sim": 1.0, "cer": 1.0, "mos": 0.5}, "group_zscore", 0.3, group_size=2)
    final, norm, gated = aggregate(raw, spec, cer_values)
    assert gated == [False, True, False, False]
    for k in norm:  # z-scored within groups of 2 -> each group sums to ~0
        assert abs(norm[k][0] + norm[k][1]) < 1e-6 and abs(norm[k][2] + norm[k][3]) < 1e-6
    assert len(final) == 4
    spec_none = AggregateSpec({"sim": 2.0, "cer": 1.0}, "none", None, group_size=2)
    final2, _, gated2 = aggregate({"sim": raw["sim"], "cer": raw["cer"]}, spec_none, cer_values)
    assert gated2 == [False] * 4 and final2[0] == pytest.approx(2 * 0.8 + 0.9)
    with pytest.raises(ValueError):
        aggregate({"sim": [1.0, 2.0, 3.0]}, spec, None)  # not a multiple of the group size


def test_aggregate_minmax():
    spec = AggregateSpec({"sim": 1.0}, "minmax", None, group_size=3)
    final, norm, _ = aggregate({"sim": [0.1, 0.5, 0.9]}, spec)
    assert norm["sim"][0] == pytest.approx(0.0, abs=1e-5) and norm["sim"][2] == pytest.approx(1.0, abs=1e-5)


def test_mixed_language_pool_reward():
    """Mixed ko/en prompt pools: language per sentence, CER ensemble mean, speaking rate in the sentence's own language."""
    from types import SimpleNamespace

    import numpy as np

    from src.rewards.asr_cer import CerReward
    from src.rewards.base import RewardItem
    from src.rewards.length_penalty import LengthPenaltyReward
    from src.rewards.text_norm import text_lang

    assert text_lang("안녕하세요, 3시에 봐요.", "en") == "ko" and text_lang("See you at 3.", "ko") == "en" and text_lang("123", "ko") == "ko"

    class Fake:
        def __init__(self, out): self.out, self.seen = out, []
        def transcribe(self, wavs, language=None):
            self.seen.append((language, len(wavs))); return [self.out[language]] * len(wavs)

    ref = SimpleNamespace(extra={"transcript": "x", "lang": "ko", "chars_per_sec": 5.0, "cps_by_lang": {"en": 15.0, "ko": 4.0}}, prompt_text="x")
    w = np.zeros(16000, dtype=np.float32)
    items = [RewardItem("0", "hello there", w, 16000, w, ref), RewardItem("1", "안녕하세요", w, 16000, w, ref)]
    r = CerReward.__new__(CerReward); r.lang, r.names = "ko", ["a", "b"]
    r.asrs = [Fake({"en": "hello there", "ko": "안녕하세요"}), Fake({"en": "hello where", "ko": "안녕"})]
    res = r.score_batch(items, {})
    assert sorted(r.asrs[0].seen) == [("en", 1), ("ko", 1)]
    assert res.extras["cer_a"] == [0.0, 0.0] and res.extras["cer_b"][1] == pytest.approx(0.6)
    assert res.values[1] == pytest.approx(1 - 0.3)
    lp = LengthPenaltyReward(4.4, 0.3, "ko").score_batch(items, {})
    # en text with a ko reference: pool median en rate 15 -> 11 chars / 15 = 0.73 s expected; ko text: the speaker's own 5/s -> 1.0 s
    assert lp.extras["length_ratio"] == [pytest.approx(1.0 / (11 / 15)), pytest.approx(1.0)]
