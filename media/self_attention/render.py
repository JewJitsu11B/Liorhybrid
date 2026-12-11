"""Render the self-attention video: Manim chapters -> one MP4 with burned-in captions and an SRT.

Usage:
  PIPER_VOICE=/path/to/voice.onnx python render.py [--quality h|l] [chapter ...]

Chapters are listed in CHAPTERS; with no arguments every built chapter is rendered. Captions are
always on: burned into a band below the picture, from the cue times each NarratedScene records.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ipa_tts import MASTER_AF, MASTER_AUDIO  # noqa: E402

HERE = Path(__file__).resolve().parent
BUILD = HERE / "build"
OUT = HERE / "self_attention.mp4"
W, H, CAP_H, FPS = 1920, 1080, 120, 30

# (key, scene file, scene class) in video order; later chapters are added as they are built
CHAPTERS: list[tuple[str, str, str]] = [
    ("ch0", "scenes/ch0_intro.py", "Chapter0"),
    ("ch1", "scenes/ch1_attention.py", "Chapter1"),
    ("ch2", "scenes/ch2_map.py", "Chapter2"),
    ("ch3", "scenes/ch3_restrictions.py", "Chapter3"),
    ("ch4", "scenes/ch4_grades.py", "Chapter4"),
    ("ch5", "scenes/ch5_sylvester.py", "Chapter5"),
    ("ch6", "scenes/ch6_bloch.py", "Chapter6"),
    ("ch7", "scenes/ch7_holonomy.py", "Chapter7"),
    ("ch8", "scenes/ch8_forced.py", "Chapter8"),
]


def run(cmd: list[str], cwd: Path = HERE) -> None:
    print("$", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=cwd, check=True)


def duration(path: Path) -> float:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
                          str(path)], stdout=subprocess.PIPE, text=True, check=True).stdout
    return float(out.strip())


def chunks(text: str, limit: int = 110) -> list[str]:
    out: list[str] = []
    for sent in [x for x in re.split(r"(?<=[.?!])\s+", text.strip()) if x]:
        cur = ""
        for w in sent.split():
            if cur and len(cur) + 1 + len(w) > limit:
                out.append(cur)
                cur = w
            else:
                cur = (cur + " " + w).strip()
        if cur:
            out.append(cur)
    return out


def srt_time(x: float) -> str:
    h, r = divmod(x, 3600)
    m, r = divmod(r, 60)
    return ("%02d:%02d:%06.3f" % (h, m, r)).replace(".", ",")


CHAPTER_DIR = Path(__file__).parent / "chapters"   # per-chapter review copies (not committed)
STYLE = ("FontName=DejaVu Sans,FontSize=9,PrimaryColour=&H00F0E8E8,OutlineColour=&H00000000,"
         "BorderStyle=1,Outline=0.6,Shadow=0,Alignment=2,MarginV=6,MarginL=20,MarginR=20")


def write_srt(cues: list[tuple[float, float, str]], path: Path) -> None:
    path.write_text("".join(f"{n}\n{srt_time(s)} --> {srt_time(e)}\n{x}\n\n"
                            for n, (s, e, x) in enumerate(cues, 1)), encoding="utf-8")


def finish(src: Path, cues: list[tuple[float, float, str]], out: Path) -> None:
    """Burn captions into one chapter and master its audio, so it can be reviewed on its own."""
    out.parent.mkdir(exist_ok=True)
    srt = out.with_suffix(".srt")
    write_srt(cues, srt)
    vf = (f"scale={W}:{H},pad={W}:{H + CAP_H}:0:0:color=0x07070d,"
          f"subtitles={srt}:force_style='{STYLE}'")
    run(["ffmpeg", "-nostdin", "-y", "-loglevel", "error", "-i", str(src), "-vf", vf, "-c:v", "libx264",
         "-pix_fmt", "yuv420p", "-crf", "20", "-af", MASTER_AF, *MASTER_AUDIO, str(out)])
    print("chapter ready:", out, flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("chapters", nargs="*")
    ap.add_argument("--quality", default="h", choices=["h", "l"])
    ap.add_argument("--reuse", nargs="*", default=[],
                    help="chapters whose existing render is reused instead of re-running manim")
    a = ap.parse_args()
    todo = [c for c in CHAPTERS if not a.chapters or c[0] in a.chapters]

    parts: list[Path] = []
    cues: list[tuple[float, float, str]] = []
    t0 = 0.0
    for key, file, cls in todo:
        if key not in a.reuse:
            run(["manim", f"-q{a.quality}", "--frame_rate", str(FPS), "--disable_caching",
                 "--media_dir", str(BUILD / "manim"), file, cls])
        res = "1080" if a.quality == "h" else "480"
        mp4 = BUILD / "manim" / "videos" / Path(file).stem / f"{res}p{FPS}" / f"{cls}.mp4"
        n0 = len(cues)
        data = json.loads((BUILD / f"{cls}.cues.json").read_text())
        for c in data["cues"]:
            if re.search(r"[{}]", str(c["text"])):
                sys.exit(f"caption contains a brace (libass reads it as a style tag): {c['text']!r}")
            pieces = chunks(str(c["text"]))
            total = sum(len(p) for p in pieces)
            s, e = float(c["start"]), float(c["end"])
            for p in pieces:
                d = (e - s) * len(p) / total
                cues.append((t0 + s, t0 + s + d, p))
                s += d
        parts.append(mp4)
        finish(mp4, [(s - t0, e - t0, x) for s, e, x in cues[n0:]], CHAPTER_DIR / f"{key}.mp4")
        t0 += duration(mp4)

    if len(todo) < len(CHAPTERS):
        print("partial run: chapter files only; the joined video needs every chapter", flush=True)
        return
    BUILD.mkdir(exist_ok=True)
    srt = OUT.with_suffix(".srt")
    write_srt(cues, srt)
    lst = BUILD / "concat.txt"
    lst.write_text("".join(f"file '{p}'\n" for p in parts))
    joined = BUILD / "joined.mkv"
    run(["ffmpeg", "-nostdin", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(lst),
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-r", str(FPS), "-c:a", "pcm_s16le", str(joined)])
    vf = (f"scale={W}:{H},pad={W}:{H + CAP_H}:0:0:color=0x07070d,"
          f"subtitles={srt}:force_style='{STYLE}'")
    run(["ffmpeg", "-nostdin", "-y", "-loglevel", "error", "-i", str(joined), "-vf", vf, "-c:v", "libx264",
         "-pix_fmt", "yuv420p", "-crf", "20", "-af", MASTER_AF, *MASTER_AUDIO, str(OUT)])
    print("wrote", OUT, "and", srt)


if __name__ == "__main__":
    main()
