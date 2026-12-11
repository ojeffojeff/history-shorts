"""Free macOS voice: timing maths always; a real `say` run only on a Mac."""

import json

import numpy as np
import pytest

from shorts import config, voice


def test_spread_words_covers_span_in_order():
    words = voice.spread_words(["Ashoka,", "the", "emperor", "wept."], 1.0, 3.0)
    assert words[0]["start"] == 1.0 and words[-1]["end"] == pytest.approx(3.0, abs=1e-3)
    assert all(a["end"] == pytest.approx(b["start"], abs=1e-3) for a, b in zip(words, words[1:]))
    durs = {w["word"]: w["end"] - w["start"] for w in words}
    assert durs["emperor"] > durs["the"]          # longer word, longer slot
    assert durs["Ashoka,"] > durs["emperor"]      # comma adds a pause


def test_speech_span_skips_silence():
    rate = voice.SAMPLE_RATE
    s = np.zeros(rate, dtype="<i2")
    s[rate // 4: rate // 2] = 10_000
    start, end = voice.speech_span(s)
    assert start == pytest.approx(0.25, abs=1e-3) and end == pytest.approx(0.5, abs=1e-3)


@pytest.mark.skipif(not voice.say_available(), reason="macOS `say` not available")
def test_say_engine_writes_wav_and_timings(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "VOICE_ENGINE", "say")
    path = tmp_path / voice.audio_name()
    assert path.suffix == ".wav"
    voice.synthesize("Ashoka ruled India. Then came the Kalinga war.", path)
    words, duration = voice.word_timestamps(path, "")
    assert [w["word"] for w in words] == ["Ashoka", "ruled", "India.", "Then", "came", "the", "Kalinga", "war."]
    assert 1.0 < duration < 10.0 and words[-1]["end"] <= duration
    assert json.loads(path.with_suffix(".words.json").read_text()) == words
