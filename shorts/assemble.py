"""Put it together: zooming pictures with crossfades + vignette + karaoke subtitles + voice + music."""

from __future__ import annotations

import logging
import random
from pathlib import Path

from . import config
from .subtitles import Event, subtitle_clips
from .visuals import zoom_clip

log = logging.getLogger(__name__)


def segment_durations(total: float, n: int, crossfade: float) -> list[float]:
    """Durations for n clips that, overlapped by `crossfade`, exactly fill `total` seconds."""
    if n <= 0:
        raise ValueError("need at least one image")
    if n == 1:
        return [total]
    d = (total + (n - 1) * crossfade) / n
    return [d] * n


def render(*, images: list[Path], voice: Path, events: list[Event], out: Path,
           music: Path | None = None, seed: str = "", fps: int = config.FPS,
           crossfade: float = config.CROSSFADE, vignette: Path | None = config.VIGNETTE,
           max_seconds: float = config.MAX_SECONDS, music_volume: float = config.MUSIC_VOLUME,
           preset: str = "medium") -> Path:
    from moviepy import (AudioFileClip, CompositeAudioClip, CompositeVideoClip, ImageClip,
                         afx, concatenate_videoclips, vfx)

    W, H = config.VIDEO_SIZE
    voice_clip = AudioFileClip(str(voice))
    total = min(voice_clip.duration + 0.6, max_seconds)
    rng = random.Random(seed)

    durations = segment_durations(total, len(images), crossfade)
    clips = []
    for i, (img, d) in enumerate(zip(images, durations)):
        clip = zoom_clip(img, d, zoom_seconds=rng.uniform(8, 12))
        if i > 0:
            clip = clip.with_effects([vfx.CrossFadeIn(crossfade)])
        clips.append(clip)
    background = concatenate_videoclips(clips, method="compose",
                                        padding=-crossfade if len(clips) > 1 else 0)
    layers = [background.with_duration(total)]
    if vignette and Path(vignette).exists():
        layers.append(ImageClip(str(vignette)).with_duration(total).with_position("center"))
    layers += subtitle_clips([e for e in events if e.start < total], (W, H))
    video = CompositeVideoClip(layers, size=(W, H)).with_duration(total)

    audio_layers = [voice_clip.with_duration(min(voice_clip.duration, total))]
    if music:
        track = AudioFileClip(str(music))
        if track.duration < total:
            track = track.with_effects([afx.AudioLoop(duration=total)])
            start = 0.0
        else:
            start = rng.uniform(0, max(0.0, track.duration - total))
        track = (track.subclipped(start, start + total)
                 .with_effects([afx.MultiplyVolume(music_volume), afx.AudioFadeOut(1.5)]))
        audio_layers.insert(0, track)
    video = video.with_audio(CompositeAudioClip(audio_layers).with_duration(total))

    out.parent.mkdir(parents=True, exist_ok=True)
    video.write_videofile(str(out), fps=fps, codec="libx264", audio_codec="aac", preset=preset,
                          threads=4, logger="bar")
    for c in [voice_clip, video]:
        c.close()
    return out
