"""Narration-first scenes for Manim CE.

Each caption cue is a ``with self.say(caption, spoken=...) as beat:`` block. The cue is transcribed to
IPA (media/ipa_tts.py; script kept in narration/ipa/<Scene>.md) and read by the Piper voice at
PIPER_VOICE; its audio is placed at the start of
the block, and the animations inside are timed with ``beat.t(fraction)`` so picture and voice stay
locked. When the block ends the scene waits out the rest of the cue. Cue times are written to
``build/<Scene>.cues.json`` for the caption burn-in (see render.py).
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
import wave
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from manim import ManimColor, Scene, config

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ipa_tts import RATE, SYNTH_VERSION, Narrator  # noqa: E402
from manim.camera.camera import Camera

HERE = Path(__file__).resolve().parent
BUILD = HERE / "build"
TTS_CACHE = BUILD / "tts"
IPA_DIR = HERE / "narration" / "ipa"
# Characters the voice cannot read as words: math symbols, Greek, primes, sub/superscripts.
UNSPEAKABLE = re.compile(r"[=+\u2212\u00d7\u00b7/\u2208\u2192\u2190\u2264\u2265\u2260\u2297\u2295\u221a\u03c0\u2032\u2020"
                         r"\u1d40\u207a-\u209c\u2070-\u2079\u00b2\u00b3\u00b9\u0370-\u03ff\u2200-\u22ff\u2100-\u214f\u1d00-\u1dbf_^{}<>|]")
GAP = 0.35          # seconds of silence after each cue
BG = "#07070d"

_NARRATOR: Narrator | None = None


def narrator(scene: str) -> Narrator:
    """One narrator per chapter; its IPA script is narration/ipa/<Scene>.md."""
    global _NARRATOR
    if _NARRATOR is None:
        IPA_DIR.mkdir(parents=True, exist_ok=True)
        _NARRATOR = Narrator(IPA_DIR / f"{scene}.md", f"Self-attention, {scene}")
    return _NARRATOR


def synth(scene: str, text: str) -> tuple[Path, float]:
    """Synthesize one cue from its IPA (cached by voice, rate and IPA); return (wav, seconds)."""
    n = narrator(scene)
    ipa = n.ipa(text, scene)
    TTS_CACHE.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha1(f"{Path(n.voice_path).name}|{RATE}|{SYNTH_VERSION}|{ipa}".encode()).hexdigest()[:16]
    out = TTS_CACHE / f"{key}.wav"
    if not out.exists():
        pcm = n.synth_ipa(ipa)
        with wave.open(str(out), "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(n.sample_rate)
            w.writeframes(pcm.tobytes())
    with wave.open(str(out)) as w:
        dur = w.getnframes() / w.getframerate()
    return out, dur


class Beat:
    """Timing handle for one cue: ``t(f)`` is fraction f of the cue's spoken duration."""

    def __init__(self, duration: float) -> None:
        self.duration = duration

    def t(self, fraction: float) -> float:
        return max(1 / config.frame_rate, fraction * self.duration)


class NarratedScene(Scene):
    def setup(self) -> None:
        cam = self.camera
        if isinstance(cam, Camera):
            cam.background_color = ManimColor(BG)
        self.cues: list[dict[str, object]] = []

    @contextmanager
    def say(self, caption: str, spoken: str | None = None) -> Iterator[Beat]:
        text = spoken if spoken is not None else caption
        bad = sorted(set(UNSPEAKABLE.findall(text)))
        if bad:
            raise ValueError(f"spoken text contains symbols the voice garbles {bad}; pass spoken= in words: {text[:80]!r}")
        wav, dur = synth(type(self).__name__, text)
        start = self.renderer.time
        self.add_sound(str(wav))
        self.cues.append({"start": start, "end": start + dur, "text": caption})
        yield Beat(dur)
        elapsed = self.renderer.time - start
        remaining = dur + GAP - elapsed
        if remaining > 1 / config.frame_rate:
            self.wait(remaining)
        elif remaining < -0.5:
            print(f"[narrated] animations overran cue by {-remaining:.2f}s: {caption[:60]}", flush=True)

    def tear_down(self) -> None:
        BUILD.mkdir(parents=True, exist_ok=True)
        (BUILD / f"{type(self).__name__}.cues.json").write_text(
            json.dumps({"duration": self.renderer.time, "cues": self.cues}, ensure_ascii=False, indent=1))
        if _NARRATOR is not None:
            _NARRATOR.save()
