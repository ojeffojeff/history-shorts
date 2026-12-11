"""Subtitles timing, visuals maths, music choice, assembly timing, slugs. No network, no API."""

import numpy as np
import pytest

from shorts.assemble import segment_durations
from shorts.music import parse_mood, pick_track
from shorts.pipeline import slugify
from shorts.subtitles import (Word, align_words, group_lines, karaoke_events, render_event, smooth,
                              to_srt)
from shorts.visuals import cover_crop, ease_in_out_quad, is_free_license, zoom_frame, zoom_scale


def asr(words, step=0.4):
    return [{"word": w, "start": i * step, "end": i * step + 0.3} for i, w in enumerate(words)]


def test_align_exact_match_keeps_script_punctuation():
    toks = ["Who", "built", "Harappa?"]
    out = align_words(toks, asr(["who", "built", "harappa"]), 1.2)
    assert [w.text for w in out] == toks
    assert out[1].start == pytest.approx(0.4)


def test_align_survives_spelling_mismatch_without_shifting():
    # Whisper writes "13" where the script says "thirteen"; later words must keep their own times
    toks = "For thirteen days fear gripped everyone".split()
    words = asr(["for", "13", "days", "fear", "gripped", "everyone"])
    out = align_words(toks, words, 2.4)
    assert out[2].text == "days" and out[2].start == pytest.approx(0.8)
    assert out[1].start == pytest.approx(0.4)


def test_align_interpolates_missing_words():
    toks = "Ashoka ruled a huge empire".split()
    out = align_words(toks, asr(["ashoka", "empire"]), 2.0)  # ASR dropped three words
    assert len(out) == 5
    starts = [w.start for w in out]
    assert starts == sorted(starts) and out[-1].text == "empire"


def test_smooth_removes_zero_length_and_gaps():
    out = smooth([Word("a", 0.0, 0.0), Word("b", 0.0, 0.0), Word("c", 1.0, 1.5)])
    assert all(w.end > w.start for w in out)
    assert out[0].end == out[1].start and out[1].end == out[2].start


def test_srt_format():
    srt = to_srt([Word("Hi", 0.0, 0.5), Word("there", 0.5, 61.25)])
    assert srt.startswith("1\n00:00:00,000 --> 00:00:00,500\nHi\n\n2\n")
    assert "00:01:01,250" in srt


def test_lines_start_with_hook_and_break_at_sentence_end():
    words = [Word(t, i, i + 1) for i, t in enumerate("Imagine this. A king gave up war for peace.".split())]
    lines = [[w.text for w in l] for l in group_lines(words, 3)]
    assert lines[0] == ["Imagine"]
    assert lines[1] == ["this."]          # never crosses a sentence end
    assert lines[2] == ["A", "king", "gave"]
    events = karaoke_events(words)
    assert len(events) == len(words) and events[0].hook
    assert [e.active for e in events[2:5]] == [0, 1, 2]


def test_render_event_is_rgba_and_fits():
    from shorts.subtitles import Event

    img = render_event(Event(["Ashoka", "gave", "up"], 1, 0, 1))
    assert img.ndim == 3 and img.shape[2] == 4 and img.shape[1] <= 1020
    assert img[..., 3].max() > 0  # something visible


def test_free_license_filter():
    for ok in ["Public domain", "CC0", "CC BY-SA 4.0", "CC BY 2.0", "cc-by-sa-3.0"]:
        assert is_free_license(ok), ok
    for bad in ["CC BY-NC-SA 2.0", "CC BY-ND 4.0", "Fair use", "", "All rights reserved"]:
        assert not is_free_license(bad), bad


def test_cover_crop_fills_portrait_frame():
    from PIL import Image

    for size in [(1600, 900), (500, 2000), (300, 200)]:
        assert cover_crop(Image.new("RGB", size)).size == (1080, 1920)


def test_easing_and_zoom():
    assert ease_in_out_quad(0, 10) == 0 and ease_in_out_quad(10, 10) == 1
    assert ease_in_out_quad(5, 10) == pytest.approx(0.5)
    assert ease_in_out_quad(25, 10) == 1  # clamped after the zoom finishes
    assert zoom_scale(0, 10) == 1.0 and zoom_scale(10, 10) == pytest.approx(1.1)
    frame = np.random.default_rng(0).integers(0, 255, (192, 108, 3), dtype=np.uint8)
    assert zoom_frame(frame, 1.1).shape == frame.shape
    assert zoom_frame(frame, 1.0) is frame


def test_segment_durations_fill_total_with_crossfades():
    for n in (1, 2, 5):
        d = segment_durations(58.0, n, 1.5)
        assert sum(d) - (n - 1) * 1.5 == pytest.approx(58.0)
    with pytest.raises(ValueError):
        segment_durations(10, 0, 1)


def test_parse_mood():
    assert parse_mood("The best choice is **somber**.") == "somber"
    assert parse_mood("Upbeat, maybe intriguing") == "upbeat"
    assert parse_mood("no idea") == "intriguing"


def test_pick_track_is_deterministic(tmp_path):
    (tmp_path / "somber").mkdir()
    for n in "abc":
        (tmp_path / "somber" / f"{n}.mp3").write_bytes(b"")
    first = pick_track("somber", "ashoka", tmp_path)
    assert first == pick_track("somber", "ashoka", tmp_path)
    assert pick_track("upbeat", "x", tmp_path) is None


def test_slugify():
    assert slugify("Cuban Missile Crisis (1962)") == "cuban-missile-crisis-1962"
    assert slugify("Ashoka’s Kalinga war!") == "ashokas-kalinga-war"
    assert slugify("???") == "untitled"
