"""Narration-first scenes for Manim CE.

Each caption cue is a ``with self.say(caption, spoken=...) as beat:`` block. The cue is synthesized
(Piper if PIPER_VOICE points to a voice, otherwise espeak-ng), its audio is placed at the start of
the block, and the animations inside are timed with ``beat.t(fraction)`` so picture and voice stay
locked. When the block ends the scene waits out the rest of the cue. Cue times are written to
``build/<Scene>.cues.json`` for the caption burn-in (see render.py).
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import wave
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from manim import ManimColor, Scene, config
from manim.camera.camera import Camera

HERE = Path(__file__).resolve().parent
BUILD = HERE / "build"
TTS_CACHE = BUILD / "tts"
PIPER_VOICE = os.environ.get("PIPER_VOICE", "")
GAP = 0.35          # seconds of silence after each cue
BG = "#07070d"

# written form -> pronunciation cue (voice only; captions keep the written form)
SPEECH_SUBS: list[tuple[str, str]] = [
    ("Fano", "Fah-no"), ("spinors", "spin-ers"), ("spinor", "spin-er"), ("Lorentz", "Lor-ents"),
    ("Minkowski", "Min-koff-ski"), ("Hermitian", "Her-mish-un"), ("holonomy", "ho-lon-o-mee"),
    ("non-abelian", "non-a-beel-ian"), ("abelian", "a-beel-ian"), ("Aharonov", "Ah-ha-ron-off"),
    ("Bohm", "Bome"), ("Sylvester", "Sil-vester"), ("Coxeter", "Cox-eter"), ("triality", "try-al-ity"),
    ("Cartan", "Car-tahn"), ("JEPA", "Jep-uh"), ("RWKV", "R W K V"), ("L-GATr", "L gator"),
    ("GATr", "gator"), ("CHSH", "C H S H"), ("softmax", "soft max"),
]


def speech_text(text: str) -> str:
    for a, b in SPEECH_SUBS:
        text = text.replace(a, b)
    return text


def synth(spoken: str) -> tuple[Path, float]:
    """Synthesize one cue (cached by content) and return (wav path, duration in seconds)."""
    TTS_CACHE.mkdir(parents=True, exist_ok=True)
    engine = f"piper:{Path(PIPER_VOICE).name}" if PIPER_VOICE else "espeak:mb-us2"
    key = hashlib.sha1(f"{engine}|{spoken}".encode()).hexdigest()[:16]
    out = TTS_CACHE / f"{key}.wav"
    if not out.exists():
        if PIPER_VOICE:
            subprocess.run([sys.executable, "-m", "piper", "-m", PIPER_VOICE, "-f", str(out), "--", spoken],
                           check=True, stderr=subprocess.DEVNULL)
        else:
            subprocess.run(["espeak-ng", "-v", "mb-us2", "-s", "148", "-w", str(out), spoken],
                           check=True, stderr=subprocess.DEVNULL)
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
        wav, dur = synth(speech_text(spoken if spoken is not None else caption))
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
