"""Renders a 3-second video from dummy images and a tone: checks the MoviePy/ffmpeg path offline.

Slow-ish (~15 s). Skip with: pytest -m "not slow"
"""

import shutil
import subprocess

import pytest

pytestmark = pytest.mark.slow


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_render_offline(tmp_path):
    from PIL import Image

    from shorts import assemble, subtitles, visuals

    voice = tmp_path / "voice.mp3"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=frequency=220:duration=2.5",
                    str(voice)], check=True)
    images = []
    for i, color in enumerate([(120, 60, 40), (40, 80, 140)]):
        p = tmp_path / f"{i}.jpg"
        visuals.cover_crop(Image.new("RGB", (800, 600), color)).save(p)
        images.append(p)
    toks = "Who built the first cities?".split()
    words = subtitles.align_words(toks, [{"word": t, "start": i * 0.4, "end": i * 0.4 + 0.3}
                                         for i, t in enumerate(toks)], 2.5)
    out = assemble.render(images=images, voice=voice, events=subtitles.karaoke_events(words),
                          out=tmp_path / "out.mp4", seed="t", fps=10, preset="ultrafast")
    probe = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_name,width,height",
                            "-of", "csv=p=0", str(out)], capture_output=True, text=True, check=True)
    assert "h264,1080,1920" in probe.stdout
    assert "aac" in probe.stdout
