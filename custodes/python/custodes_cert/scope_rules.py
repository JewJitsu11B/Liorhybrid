"""Scope rules for theorems of the Lean library that no certificate states (gates/g8_family_scope.toml,
`[[library_family]]`; run by gates/famscope_check.py over the same documents as the arrow-base-scope rule).

`image-not-dynamics` (v0.1.9 step 0d). The image theorems of lean/Custodes/Dynamics/ImageDynamics.lean say that two
curves run through the same set of points. They say nothing about time: `(cos t, sin t)` and `(cos 2t, sin 2t)` have
one image and different speeds. A paragraph (blank-line separated) that cites an image-equality theorem and speaks of
the same process, dynamics, trajectory or history must also cite a clock theorem of the module (`speed_diag`,
`accel_diag`, `curve_ne_...`), which states what differs. A sentence that denies the sameness passes in the same way,
by citing the clock theorem. A clock theorem named only in a comment is not cited: no reader sees it.

What the rule does not see: a claim split over two paragraphs (a list item after a blank line is one), a claim in words
outside the lists below, and a paragraph that cites a clock theorem and still claims the sameness. It is a floor for
documents, not a proof about them.
"""
from __future__ import annotations

import re

# rule name -> the function of this module that applies it (a literal: tools/audit/feature_audit.py reads it)
RULES = {"image-not-dynamics": "image_dynamics_violations"}

# The theorems of ImageDynamics the rule reads by name; `[[library_family]]` declares the same two lists.
IMAGE_THEOREMS = ("image_eq_of_proportional", "image_eq_iff_grid", "image_count")
CLOCK_THEOREMS = ("speed_diag", "accel_diag", "curve_ne_diag", "curve_ne_11_22")

_END = r"(?![A-Za-z0-9_'])"
# an image-equality theorem, or the module as a whole (`ImageDynamics`, ImageDynamics.lean), not another theorem of it
_CITES_IMAGE = re.compile(rf"(?<![A-Za-z0-9_])(?:{'|'.join(IMAGE_THEOREMS)}){_END}"
                          r"|(?<![A-Za-z0-9_])ImageDynamics(?![A-Za-z0-9_'])(?!\.(?!lean\b)[A-Za-z_])")
_CITES_CLOCK = re.compile(rf"(?<![A-Za-z0-9_])(?:{'|'.join(CLOCK_THEOREMS)}){_END}")

_SAME = r"(?:same|identical|equal|equivalent|indistinguishable|single|common)"
_NOUN = (r"(?:process(?:es)?|dynamics|dynamical\s+systems?|trajector(?:y|ies)|histor(?:y|ies)|motions?|evolutions?"
         r"|time[\s-]+courses?)")
# words that may stand between "same" and the noun ("the same underlying process"); one that turns to another
# subject ("the same image of two processes", "the same image but different dynamics") ends the phrase
_STOP = (r"(?:of|under|from|for|by|with|without|in|on|at|as|to|but|not|no|nor|yet|while|whereas|although|though|despite"
         r"|different|distinct|other|another|differing|unequal|whose|which|that|does|do|is|are|have|has)")
_BETWEEN = rf"(?:\s+(?!{_STOP}\b)[A-Za-z][\w'-]*)"
_SAME_NOUN = re.compile(rf"\b{_SAME}{_BETWEEN}{{0,3}}\s+{_NOUN}\b", re.IGNORECASE)
# "the processes are the same", "their dynamics coincide", "the trajectories of the two curves are identical"
_AFTER = r"(?=\s*(?:$|[.,;:!?)\]]|(?:and|or|as|to|for|in|since|because|when|if|by|up|too|here|there|whenever)\b))"
# "the processes agree on their image only", "the orbits of both processes coincide as sets": the sentence itself says
# that only the set of points agrees; "equal as sets and as motions" goes on to more than the set and is no such phrase
_POINTS = r"(?:on|in)\s+(?:(?:the|their|its)\s+)?(?:images?|ranges?|orbits?)"
_ONLY_SET = (rf"(?!\s+(?:(?:only\s+)?as\s+(?:(?:a|point)\s+){{0,2}}sets?|only\s+{_POINTS}|{_POINTS}\s+(?:only|alone))\b"
             r"(?!,?\s+(?:(?:and|but|or)\s+)?(?:also\s+)?(?:as|in|on)\b))")
_NOUN_SAME = re.compile(rf"\b{_NOUN}\b(?:\s+[A-Za-z][\w'-]*){{0,6}}?\s+(?:(?:are|is|be|being|remain|remains|stay|stays)"
                        rf"(?:\s+(?!{_STOP}\b)[A-Za-z][\w'-]*){{0,2}}?\s+{_SAME}{_ONLY_SET}{_AFTER}|(?:coincide|coincides|agree"
                        rf"|agrees)\b{_ONLY_SET}|(?:do|does)\s+not\s+differ\b)", re.IGNORECASE)
# "the images of the two processes are equal" speaks of the images: such a phrase is left out before _NOUN_SAME reads
_OF_NOUN = re.compile(rf"\b(?:images?|ranges?|sets?|points?|pictures?|shapes?|traces?)\s+of(?:\s+(?!{_STOP}\b)[A-Za-z][\w'-]*){{0,3}}\s+{_NOUN}\b",
                      re.IGNORECASE)
# "they share a process", "sharing their dynamics"
_SHARE = re.compile(rf"\b(?:share|shares|shared|sharing)\s+(?:(?:a|an|one|the|their|its|all)\s+){{0,2}}{_NOUN}\b", re.IGNORECASE)


# what a reader of the typeset or rendered document does not see
_HIDDEN_TEX = re.compile(r"(?<!\\)(?:\\\\)*(%[^\n]*)|(\\begin\{comment\}.*?\\end\{comment\})|(\\iffalse\b.*?\\fi\b)", re.S)
_HIDDEN_MD = re.compile(r"(<!--.*?-->)|(^ {0,3}<!--.*\Z)", re.S | re.M)


def visible(text: str, tex: bool) -> str:
    """The text with every comment (LaTeX if `tex`, else HTML) replaced by blanks, so that each character and each line
    keeps its place. In Markdown a `%` is text."""
    def blank(m: re.Match[str]) -> str:
        i = m.start(m.lastindex or 0) - m.start()
        return m[0][:i] + re.sub(r"[^\n]", " ", m[0][i:])
    return (_HIDDEN_TEX if tex else _HIDDEN_MD).sub(blank, text)


def plain(para: str) -> str:
    """A paragraph without the marks that would split a name or a phrase: LaTeX `\\_` and `\\allowbreak`, emphasis and
    code marks, commands with a braced argument, soft hyphens and zero-width characters, `~`; whitespace collapsed."""
    s = re.sub("[\u00ad\u200b\u200c\u200d\u2060\ufeff]", "", para)
    s = s.replace("\\_", "_").replace("\\allowbreak", "").replace("\\-", "")
    s = re.sub(r"\\(?:emph|textit|textbf|texttt|textsf|textrm|text|lean|code|math[a-z]+)\s*\{", "", s)
    s = re.sub(r"\\[A-Za-z]+\*?\s*\{", " ", s)   # any other command: \path{name} must not become \pathname
    s = re.sub(r"[`*{}]", "", s).replace("~", " ").replace("\u00a0", " ")
    s = re.sub(r"(?<![A-Za-z0-9])_+(?=[A-Za-z])|(?<=[A-Za-z])_+(?![A-Za-z0-9_])", "", s)   # _emphasis_
    s = re.sub(r"(?m)^\s*(?:>|%+|//|#)\s?", "", s)
    return re.sub(r"\s+", " ", s).strip()


def claims_same_dynamics(para: str) -> bool:
    """Whether a paragraph speaks of the same process, dynamics, trajectory or history."""
    s = plain(para)
    return bool(_SAME_NOUN.search(s) or _NOUN_SAME.search(_OF_NOUN.sub("images", s)) or _SHARE.search(s))


def image_dynamics_violations(text: str, tex: bool = False) -> list[str]:
    """One message per paragraph that cites an image-equality theorem of ImageDynamics for the sameness of a process
    and cites no clock theorem where a reader sees it, each starting with the rule's name `image-not-dynamics`. `tex`
    says that the document is LaTeX, which decides what a comment is. The claim is read with and without the comments."""
    shown = visible(text, tex)
    at = 0
    out: list[str] = []
    line = 1
    k = 0
    for part in re.split(r"(\n[ \t]*(?:\n[ \t]*)+)", text):
        if part.strip():
            k += 1
            seen = shown[at:at + len(part)]
            if (not _CITES_CLOCK.search(plain(seen))
                    and any(_CITES_IMAGE.search(plain(x)) and claims_same_dynamics(x) for x in (part, seen))):
                lead = len(part) - len(part.lstrip("\n"))
                out.append(f"image-not-dynamics: paragraph {k} (line {line + lead}) cites an image theorem of "
                           "ImageDynamics for the same process, dynamics, trajectory or history without a clock theorem "
                           f"({', '.join(CLOCK_THEOREMS)}); equal images do not make equal dynamics")
        line += part.count("\n")
        at += len(part)
    return out
