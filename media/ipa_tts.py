"""IPA-driven neural narration for the media renders.

The narration script for each video is kept in IPA (dictionary notation, General American) in a
Markdown file next to the video. The neural voice (Piper) reads the IPA directly, so the IPA
line is what gets spoken, not a guess from spelling.

Flow for one sentence of narration text:

1. If the script file already has an IPA line for this exact text, that line is used. Hand edits
   to the file therefore win on the next render.
2. Otherwise the IPA is built from the text: words in ``LEXICON`` take the dictionary IPA given
   there; everything else is transcribed by espeak-ng (the phonemizer Piper was trained with).
3. The IPA is converted to phoneme ids and synthesized at ``RATE`` times normal speaking rate.

``save()`` rewrites the script file in render order with every sentence and its IPA, plus the
lexicon table. ``MASTER_AF`` is the ffmpeg audio filter for the final mix (high-pass, EBU R128
loudness normalization to -16 LUFS, soxr resampling to 48 kHz).
"""
from __future__ import annotations

import os
import re
from pathlib import Path

import numpy as np
from jaxtyping import Int16
from numpy import ndarray

SYNTH_VERSION = 3              # bump when synthesis changes, so cached cue audio is regenerated
RATE = 0.8                      # speaking rate relative to the voice's default (20% slower)
MIN_SEC_PER_PHONE = 0.039       # per non-space IPA char at length_scale 1: normal ~0.045, collapsed ~0.028
CLAUSE_GAP = 0.12               # seconds of pause inserted where a collapsed sentence is split at a comma
SENTENCE_GAP = 0.3              # seconds of silence between sentences inside one utterance
MASTER_AF = ("highpass=f=70,loudnorm=I=-16:TP=-1.5:LRA=11,"
             "aresample=48000")
MASTER_AUDIO = ["-c:a", "aac", "-b:a", "192k", "-ar", "48000"]

# Dictionary IPA (General American) for words the phonemizer gets wrong or that must be fixed.
# Keys match whole words, case-sensitively. Stress marks: ˈ primary, ˌ secondary; ː long.
LEXICON: dict[str, str] = {
    "Fano": "fˈɑːnoʊ",
    "octonions": "ɑːktˈoʊniənz", "octonion": "ɑːktˈoʊniən",
    "spinors": "spˈaɪnɚz", "spinor": "spˈaɪnɚ",
    "quaternions": "kwətˈɜːniənz", "quaternion": "kwətˈɜːniən",
    "biquaternions": "bˌaɪkwətˈɜːniənz", "biquaternion": "bˌaɪkwətˈɜːniən",
    "biquaternionic": "bˌaɪkwətˌɜːniˈɑːnɪk",
    "ay": "ˈeɪ",                       # the letter A as a variable ("a" alone is read as the article)
    "carriers": "kˈæɹiɚz",
    "nonlinearity": "nˌɑːnlɪniˈæɹᵻɾi", "linearity": "lˌɪniˈæɹᵻɾi", "linear": "lˈɪniɚ",
    "Schrödinger's": "ʃɹˈoʊdɪŋɚz", "Schrödinger": "ʃɹˈoʊdɪŋɚ",
    "Pauli": "pˈaʊli",
    "pseudoscalar": "sˌuːdoʊskˈeɪlɚ",
    "bivector": "bˈaɪvɛktɚ", "bivectors": "bˈaɪvɛktɚz",
    "equivariant": "ˌiːkwɪvˈɛɹiənt", "Equivariant": "ˌiːkwɪvˈɛɹiənt",
    "interference": "ˌɪntɚfˈɪɹəns",
    "gluon": "ɡlˈuːɑːn", "disc's": "dˈɪsks", "periodicity": "pˌɪɹiədˈɪsᵻɾi",
    "adjugate": "ˈædʒʊɡət",
    "Majorana": "mˌɑːjoʊɹˈɑːnə", "Bott": "bˈɑːt", "Clifford": "klˈɪfɚd",
    "wind": "wˈaɪnd", "winds": "wˈaɪndz", "winding": "wˈaɪndɪŋ", "windings": "wˈaɪndɪŋz",
    "triality": "tɹaɪˈæləɾi",
    "Cartan": "kɑːɹtˈɑːn",
    "Coxeter": "kˈɑːksəɾɚ",
    "cosets": "kˈoʊsɛts", "coset": "kˈoʊsɛt",
    "stabiliser": "stˈeɪbəlˌaɪzɚ", "stabilizer": "stˈeɪbəlˌaɪzɚ",
    "automorphism": "ˌɔːɾəmˈɔːɹfɪzəm", "automorphisms": "ˌɔːɾəmˈɔːɹfɪzəmz",
    "Lorentz": "lˈɔːɹɛnts",
    "Minkowski": "mɪŋkˈɔːfski",
    "Hermitian": "hɚmˈɪʃən",
    "holonomy": "hoʊlˈɑːnəmi",
    "holonomic": "hˌɑːlənˈɑːmɪk",
    "non-abelian": "nˌɑːnəbˈiːliən", "abelian": "əbˈiːliən",
    "Aharonov": "əhˈɑːɹənˌɔːf",
    "Bohm": "bˈoʊm",
    "Sylvester": "sɪlvˈɛstɚ", "Sylvester's": "sɪlvˈɛstɚz",
    "JEPA": "dʒˈɛpə",
    "RWKV": "ˌɑːɹ dˌʌbəljuː kˌeɪ vˈiː",
    "L-GATr": "ˈɛl ɡˈeɪɾɚ", "GATr": "ɡˈeɪɾɚ",
    "CHSH": "sˌiː ˌeɪtʃ ˌɛs ˈeɪtʃ",
    "softmax": "sˈɔftmæks", "Softmax": "sˈɔftmæks",
    "Lie": "lˈiː",
    "Weyl": "vˈaɪl",
    "Riemann": "ɹˈiːmɑːn",
    "RoPE": "ɹˈoʊp",
    "Noether": "nˈɜːɾɚ",
    "Kähler": "kˈeɪlɚ",
    "Schur": "ʃˈʊɹ",
    "PhysLean": "fˈɪz lˈiːn",
    "hexagram": "hˈɛksəɡɹˌæm",
}

_WORD = re.compile(r"(?<![\w-])(" + "|".join(re.escape(k) for k in sorted(LEXICON, key=len, reverse=True))
                   + r")(?![\w-])")
_SENT = re.compile(r"(?<=[.?!])\s+")
_PUNCT_ONLY = re.compile(r"^[\s,.;:?!()'-]*$")


class Narrator:
    """Reads and writes one video's IPA script and synthesizes from it."""

    def __init__(self, script: Path, title: str, voice: str | None = None) -> None:
        from piper import PiperVoice  # imported here so type checks do not need the model
        self.script, self.title = script, title
        self.voice_path = voice or os.environ.get("PIPER_VOICE", "")
        if not self.voice_path:
            raise RuntimeError("set PIPER_VOICE to a Piper .onnx voice")
        self.voice = PiperVoice.load(self.voice_path)
        self.sample_rate: int = int(self.voice.config.sample_rate)
        self.known = set(self.voice.config.phoneme_id_map)
        self.stored = self._load()
        self.order: list[tuple[str, str, str]] = []      # (section, text, ipa) in render order

    # ---- script file
    def _load(self) -> dict[str, str]:
        out: dict[str, str] = {}
        if not self.script.exists():
            return out
        text: str | None = None
        for line in self.script.read_text(encoding="utf-8").splitlines():
            if line.startswith("> "):
                text = line[2:].strip()
            elif text is not None and line.startswith("/") and line.endswith("/") and len(line) > 2:
                out[text] = line[1:-1].strip()
                text = None
        return out

    def save(self) -> None:
        name = Path(self.voice_path).name.removesuffix(".onnx")
        lines = [f"# {self.title}: narration in IPA", "",
                 "The voice reads the IPA lines, not the spelling. Notation is dictionary IPA for "
                 "General American English: ˈ primary stress, ˌ secondary stress, ː long vowel, "
                 "ɚ r-coloured schwa, ɾ flapped t/d.", "",
                 f"Voice: Piper `{name}`, at {RATE:g}× its default speaking rate. To change a "
                 "pronunciation, edit the IPA line under its sentence and re-render; an edited "
                 "line is kept. Delete a line to regenerate it.", "",
                 "## Lexicon", "", "| word | IPA |", "|---|---|"]
        lines += [f"| {k} | /{v}/ |" for k, v in LEXICON.items()]
        section = None
        for sec, text, ipa in self.order:
            if sec != section:
                lines += ["", f"## {sec}"]
                section = sec
            lines += ["", f"> {text}", "", f"/{ipa}/"]
        self.script.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # ---- text -> IPA
    def _espeak(self, chunk: str) -> str:
        if _PUNCT_ONLY.match(chunk):
            return re.sub(r"\s+", " ", chunk).strip()
        lead = re.match(r"^\s*([,.;:?!]*)", chunk)
        head = lead.group(1) if lead else ""
        rest = chunk[lead.end():] if lead else chunk     # leading punctuation is kept as a pause, never read aloud
        body = " ".join("".join(s) for s in self.voice.phonemize(rest)).strip()
        return (head + " " + body) if head and not body.startswith(head) else body

    def _before(self, chunk: str, nxt: str) -> str:
        """Transcribe a chunk that ends right before a lexicon word.

        Phonemized alone, a final article loses its context: "a" is read as the letter /ˈeɪ/ and
        "the" is not raised before a vowel. Both are fixed here from the next word's IPA.
        """
        m = re.search(r"(?:^|\s)(a|the)\s+$", chunk, flags=re.I)
        if not m:
            return self._espeak(chunk)
        rest = chunk[:m.start(1)]
        vowel = nxt.lstrip("ˈˌ")[:1] in set("aeiouæɑɐɒɔəɚɛɜɪʊʌ")
        article = "ɐ" if m.group(1).lower() == "a" else ("ðɪ" if vowel else "ðə")
        head = self._espeak(rest) if rest.strip() else ""
        return (head + " " + article).strip()

    def transcribe(self, text: str) -> str:
        parts: list[str] = []
        pos = 0
        for m in _WORD.finditer(text):
            if m.start() > pos:
                parts.append(self._before(text[pos:m.start()], LEXICON[m.group(1)]))
            parts.append(LEXICON[m.group(1)])
            pos = m.end()
        if pos < len(text):
            parts.append(self._espeak(text[pos:]))
        ipa = " ".join(p for p in parts if p)
        ipa = ipa.replace("ʲ", "")          # espeak's linking glide between letter names garbles them
        ipa = ipa.replace("ʔ\u0329", "t\u0259").replace("ʔn\u0329", "tən")   # "written": glottal stop -> t
        ipa = re.sub(r"(\S)\u0329", "\u0259\\1", ipa)   # syllabic consonant (the voice lacks the mark) -> schwa + consonant
        ipa = re.sub(r"\s+([,.;:?!])", r"\1", ipa)
        return re.sub(r"\s+", " ", ipa).strip()

    def ipa(self, text: str, section: str) -> str:
        key = " ".join(text.split())
        ipa = self.stored.get(key) or self.transcribe(key)
        bad = sorted({c for c in ipa if c not in self.known})
        if bad:
            raise ValueError(f"IPA symbols the voice does not know {bad} in /{ipa}/")
        self.order.append((section, key, ipa))
        return ipa

    # ---- IPA -> audio
    def synth(self, text: str, section: str) -> Int16[ndarray, " samples"]:
        return self.synth_ipa(self.ipa(text, section))

    def _synth_raw(self, ipa: str) -> np.ndarray:
        from piper import SynthesisConfig
        audio = self.voice.phoneme_ids_to_audio(self.voice.phonemes_to_ids(list(ipa)),
                                                SynthesisConfig(length_scale=1.0 / RATE))
        assert isinstance(audio, np.ndarray)
        return audio.astype(np.float32)

    def _synth_checked(self, ipa: str) -> np.ndarray:
        """Synthesize one sentence, guarding against duration collapse.

        On some longer phoneme runs (many short words, e.g. "q sub i dot k sub j") the
        voice's duration predictor collapses and the whole sentence comes out at roughly
        twice normal speed, unintelligibly.  Normal speech here is about 0.045 s per IPA
        character at length_scale 1; a chunk well below that is split (at clause
        punctuation first, then at the middle word boundary) and each half resynthesized.
        """
        audio = self._synth_raw(ipa)
        n = len(ipa.replace(" ", "")) or 1
        if len(audio) / self.sample_rate / n >= MIN_SEC_PER_PHONE / RATE or ipa.strip().count(" ") < 5:
            return audio
        text = ipa.strip()
        cuts = [m.end() for m in re.finditer(r"[,;:]\s+", text)]
        if cuts:
            k = min(cuts, key=lambda c: abs(c - len(text) / 2))
            pause = CLAUSE_GAP
        else:
            spaces = [m.start() for m in re.finditer(" ", text)]
            k = min(spaces, key=lambda c: abs(c - len(text) / 2))
            pause = 0.0
        gap = np.zeros(int(pause * self.sample_rate), np.float32)
        return np.concatenate([self._synth_checked(text[:k]), gap, self._synth_checked(text[k:])])

    def synth_ipa(self, ipa: str) -> Int16[ndarray, " samples"]:
        gap = np.zeros(int(SENTENCE_GAP * self.sample_rate), np.float32)
        pieces: list[np.ndarray] = []
        for sent in _SENT.split(ipa):
            if not sent.strip():
                continue
            pieces += [self._synth_checked(sent), gap]
        if not pieces:
            return np.zeros(0, np.int16)
        wave = np.concatenate(pieces[:-1])
        peak = float(np.max(np.abs(wave))) or 1.0       # one gain per utterance; loudnorm evens the mix
        return np.clip(wave * (0.9 * 32767.0 / peak), -32768, 32767).astype(np.int16)
