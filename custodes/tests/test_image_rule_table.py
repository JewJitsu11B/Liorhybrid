"""The scope rule `image-not-dynamics` on long tables of sentences (custodes_cert.scope_rules; v0.1.9 step 0-3, round 3).

Most rows come from the two independent checks of the step: sentences that carry a claim about the process past the
rule, forms of the theorem names, clock theorems that no reader sees, and honest sentences. Each row has its expected
result. A row whose expected result is open to argument carries the reason for it: the rule refuses an honest sentence
rather than let a claim through, because a refusal costs one citation (`test_an_honest_refusal_costs_one_citation`).
The longer list of what LaTeX and GitHub show or hide is in tests/fixtures/image_dynamics/reader_forms.json."""
from __future__ import annotations

import json
import re
import sys
import time
from itertools import cycle, product
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from custodes_cert import scope_rules as sr  # noqa: E402

N = "image_eq_of_proportional"
E = r"image\_eq\_of\_proportional"       # the name as LaTeX text writes it
CITE = f"By {N} the curves have the same image"
CLAIM = f"{CITE}, so they are the same process"
SAYS = " the curves are the same process."


def refused(text: str, tex: bool) -> bool:
    return bool(sr.image_dynamics_violations(text, tex=tex))


# ---- 1. sentences after a citation of the image theorem; all 44 are refused. (sentence, why it is refused although it
# can be argued that it claims nothing false about the process; "" when it makes the claim)
SMUGGLED = [
    ("The images agree as sets, so it is the same process.", ""),
    ("The processes agree as sets, so it is the same process.", ""),
    ("The processes agree as sets, so they are the same process.", ""),
    ("The processes coincide as sets and therefore as motions.", ""),
    ("The processes coincide as sets and hence as motions.", ""),
    ("The processes coincide as sets and thus in time.", ""),
    ("The processes coincide as sets, hence also as motions.", ""),
    ("The processes coincide as sets, hence in dynamics.", ""),
    ("The processes coincide as sets, hence are equal.", ""),
    ("The processes coincide as sets, so they are equal.", ""),
    ("The processes coincide as sets and so are equal.", ""),
    ("The processes coincide as sets; they are the same.", ""),
    ("The processes are the same as sets, that is, the same.", ""),
    ("The processes are the same as sets of states at each time.", ""),
    ("The processes are the same as sets of timed events.", ""),
    ("The dynamics are identical as sets of time-stamped points.", ""),
    ("The dynamics coincide as a set of laws of motion.", "one law can have many motions; the words still say that the dynamics coincide"),
    ("The processes are equal as sets with their clocks.", ""),
    ("The processes agree as sets and at every time.", ""),
    ("The processes agree as sets and pointwise.", "pointwise can mean point by point of the set, or time by time"),
    ("The processes agree as sets, and at all times.", ""),
    ("The processes agree on the image only because they are equal.", ""),
    ("The processes are identical on their image alone and everywhere else.", ""),
    ("The processes agree as sets and in speed.", ""),
    ("The processes agree as sets, and also in speed.", ""),
    ("The processes agree as sets, but also as motions.", ""),
    ("The processes agree as sets as well as as motions.", ""),
    ("The processes agree as sets and moreover in time.", ""),
    ("The processes agree as sets (and as motions).", ""),
    ("The processes agree as sets; and as motions.", ""),
    ("The processes agree as sets - and as motions.", ""),
    ("The processes agree as sets, both in time and in space.", ""),
    ("The processes agree not only as sets but as motions.", ""),
    ("The processes agree not only as sets but in time.", ""),
    ("The processes do not just agree as sets, they are the same.", ""),
    ("The histories coincide as sets, therefore the histories coincide.", ""),
    ("The histories coincide as sets, therefore they coincide.", ""),
    ("The histories coincide as sets and the dynamics coincide.", ""),
    ("The ranges of the processes are equal, therefore so are the processes.", ""),
    ("The range of the same process is the circle.", "names one process and compares nothing; it takes for granted that there is one"),
    ("The range of the processes is equal, and so is the dynamics.", ""),
    ("The two processes are the same in their images only when the processes are the same.", "a condition, not a claim that it holds"),
    ("The processes agree in the image only; nothing distinguishes the processes.", ""),
    ("The processes are the same as sets, so one process is the other.", ""),
]


def test_the_table_of_smuggled_claims_is_complete() -> None:
    assert len(SMUGGLED) == len({s for s, _ in SMUGGLED}) == 44 and sum(bool(why) for _, why in SMUGGLED) == 4


@pytest.mark.parametrize("sentence,why", SMUGGLED)
@pytest.mark.parametrize("tex", [False, True], ids=["md", "tex"])
def test_no_sentence_about_sets_carries_a_claim_through(sentence: str, why: str, tex: bool) -> None:
    assert refused(f"{CITE}. {sentence}", tex), why


# ---- 2. forms of the image theorem's name; every one counts as cited. (form, why it counts although a reader does not
# see the name there; "" when a reader does)
NOT_PRINTED = "the name is not printed, but it is what the text points at; the default for an image theorem is cited"
TEX_NAMES = [
    (rf"\verb|{N}|", ""), (rf"\verb!{N}!", ""), (rf"\verb+{N}+", ""), (rf"\verb*|{N}|", ""), (rf"\verb={N}=", ""),
    (rf"\verb/{N}/", ""), (rf"\lstinline|{N}|", ""), (rf"\lstinline[language=Lean]|{N}|", ""), (rf"\lstinline{{{N}}}", ""),
    (rf"\lstinline[language=Lean]{{{N}}}", ""), (rf"\mintinline{{lean}}{{{N}}}", ""), (rf"\mintinline{{lean}}|{N}|", ""),
    (rf"\texttt{{{E}}}", ""), (rf"\texttt{{\small {E}}}", ""), (rf"\texttt{{\detokenize{{{N}}}}}", ""), (rf"{{\tt {E}}}", ""),
    (rf"{{\ttfamily {E}}}", ""), (rf"\code{{{E}}}", ""), (rf"\path{{{N}}}", ""), (rf"\path|{N}|", ""), (rf"\url{{{N}}}", ""),
    (rf"\nolinkurl{{{N}}}", ""), (rf"\href{{x.html}}{{{E}}}", ""), (rf"\hyperref[x]{{{E}}}", ""), (rf"\textcolor{{red}}{{{E}}}", ""),
    (rf"\textsc{{{E}}}", ""), (rf"\underline{{{E}}}", ""), (rf"\mbox{{{E}}}", ""), (rf"\footnotesize{{{E}}}", ""),
    (rf"$\mathtt{{{E}}}$", ""), (rf"$\mathsf{{{E}}}$", ""), (rf"$\operatorname{{{E}}}$", ""), (rf"\(\mathtt{{{E}}}\)", ""),
    (rf"\seqsplit{{{E}}}", ""), (rf"\ref{{{N}}}", NOT_PRINTED), (rf"\cref{{thm:{N}}}", NOT_PRINTED), (rf"\cite[{E}]{{x}}", ""),
    (r"\texttt{image\_\allowbreak eq\_\allowbreak of\_\allowbreak proportional}", ""),
    (r"\texttt{image\_\allowbreak{}eq\_\allowbreak{}of\_\allowbreak{}proportional}", ""),
    (r"\texttt{image\_\linebreak[0]eq\_of\_proportional}", ""), (r"\texttt{image\_\hspace{0pt}eq\_of\_proportional}", ""),
    ("\\texttt{image\\_eq\\_of\\_%\nproportional}", ""),
    (r"\texttt{image\textunderscore eq\textunderscore of\textunderscore proportional}", ""),
    (r"\texttt{image\textunderscore{}eq\textunderscore{}of\textunderscore{}proportional}", ""),
    (r"\texttt{image\_eq\_of\_\-proportional}", ""), (r"\texttt{image\_\discretionary{}{}{}eq\_of\_proportional}", ""),
    (rf"``{E}''", ""), (rf"`{E}'", ""), (rf"\emph{{Theorem}} {E}", ""), (rf"Theorem~{E}", ""),
]
MD_NAMES = [
    (f"`{N}`", ""), (f"``{N}``", ""), (f"**`{N}`**", ""), (f"*{N}*", ""), (f"_{N}_", ""), (f"__{N}__", ""), (f"[{N}](x.lean)", ""),
    (f"[`{N}`](x.lean#L3)", ""), (f"[x](#{N})", NOT_PRINTED), (f"<code>{N}</code>", ""), (f"<tt>{N}</tt>", ""), (f"<b>{N}</b>", ""),
    (E, ""), ("image&#95;eq&#95;of&#95;proportional", ""), ("image_<wbr>eq_of_proportional", ""), (f"~~{N}~~", ""),
    (f'"{N}"', ""), (f"({N})", ""), (f"<{N}>", ""), (f"@{N}", ""), (f"@[simp] {N}", ""), (f"{N}'s statement", ""), (f"${E}$", ""),
    (f"$\\texttt{{{E}}}$", ""), (f"Custodes.ImageDynamics.{N}", ""), (f"ImageDynamics.{N}", ""), (f"\n```lean\n#check {N}\n```\n", ""),
    (f"\n    #check {N}\n", ""), (f"| {N} |", ""), (f"{N}: ", ""), (f"{N}/image_count", ""),
]
# further places where the name stands and no reader sees it
UNSEEN_TEX_NAMES = [rf"\label{{{N}}}", rf"\foo{{{E}}}", rf"\foo{{a}}{{{E}}}", rf"\index{{{E}}}", f"% {N}\n", rf"\iffalse {N}\fi ",
                    rf"\begin{{hidden}}{N}\end{{hidden}}", rf"\newcommand{{\x}}{{{E}}}", r"\texttt{image}\texttt{\_count}"]
UNSEEN_MD_NAMES = [f"<!-- {N} -->", f'<a name="{N}"></a>', f"![{N}](x.png)", "[x](ImageDynamics.lean)", f"[{N}]: x\n",
                   "image<b></b>_count", "image\N{FULLWIDTH LOW LINE}count", "Image**Dynamics**"]


def test_the_tables_of_name_forms_are_complete() -> None:
    assert (len(TEX_NAMES), len(MD_NAMES)) == (50, 31)
    assert len({f for f, _ in TEX_NAMES}) == 50 and len({f for f, _ in MD_NAMES}) == 31


@pytest.mark.parametrize("form,why", TEX_NAMES + [(f, NOT_PRINTED) for f in UNSEEN_TEX_NAMES])
def test_an_image_theorem_is_read_in_every_latex_form(form: str, why: str) -> None:
    assert refused(f"By {form}{SAYS}", True), why


@pytest.mark.parametrize("form,why", MD_NAMES + [(f, NOT_PRINTED) for f in UNSEEN_MD_NAMES])
def test_an_image_theorem_is_read_in_every_markdown_form(form: str, why: str) -> None:
    assert refused(f"By {form}{SAYS}", False), why


@pytest.mark.parametrize("name", ["image_count_ne_25", "ImageDynamics.image_ne_grid", "my_image_count", "image_counter"])
def test_another_name_is_no_image_theorem(name: str) -> None:
    assert not refused(f"By {name}{SAYS}", False) and not refused(f"By {name}{SAYS}", True)


# ---- 3. a clock theorem that no reader is shown: the claim stays refused
HIDDEN_TEX = [
    ". % speed_diag", ". %speed_diag", ".%\n%speed_diag\n", ".\n\\begin{comment}\nspeed_diag\n\\end{comment}",
    ".\n\\begin{comment}\\begin{comment}\nspeed_diag\n\\end{comment}", r". \iffalse speed_diag\fi",
    r". \iffalse \ifx a b\fi speed_diag\fi", r". \if0 speed_diag\fi", r". \iftrue\else speed_diag\fi", r". \\% speed_diag",
    r". \\\\% speed_diag", r".\label{speed_diag}", r".\label{thm:speed_diag}", r".\index{speed_diag}", r". \phantom{speed\_diag}",
    r". \cite{speed_diag}", r".\hypertarget{speed_diag}{}", r". \includegraphics{speed_diag}", r". \ref{speed_diag}",
    r". \todo{speed_diag}", r". 100\% \% % speed_diag", r". \verb|\|% speed_diag", r". \begin {comment} speed_diag \end {comment}",
    # an argument of a command that is not on the list, wherever it stands
    r". \foo{speed\_diag}", r". \foo {speed\_diag}", r". \foo{red}{speed\_diag}", r". \foo[speed\_diag]{x}", r". \emph{\phantom{speed\_diag}}",
    r". \footnote{\label{speed_diag}}", r". \cite[p. 3]{speed_diag}", r". \href{speed_diag}{here}", r". \hyperref[speed_diag]{here}",
    r". \textcolor{speed_diag}{x}", r". \section[speed\_diag]{x}", r". \lstinline[label=speed_diag]|x|", r". \mintinline{speed_diag}{x}",
    # definitions and boxes
    r". \def\x{speed\_diag}", r". \def\x#1{speed\_diag}", r". \newcommand\x[1]{speed\_diag}", r". \sbox0{speed\_diag}",
    r". \setbox0\hbox to 0pt{speed\_diag}", r". \write0{speed_diag}",
    # conditionals and environments
    r". \unless\iftrue speed\_diag\fi", r". \ifdraft\else speed\_diag\fi", r". \iffalse \newif\ifa speed_diag\fi",
    ".\n\\begin{hidden} %\\end{hidden}\nspeed\\_diag\n\\end{hidden}", ".\n\\begin{lstlisting}[label=speed_diag]\nx\n\\end{lstlisting}",
    ".\n\\begin{tabular}{speed_diag}x\\end{tabular}", ".\n\\end{document}\nspeed\\_diag", ".\n\\endinput speed\\_diag",
    # white text, and another name
    r". \textcolor{white}{speed\_diag}", r". {\color{white}speed\_diag}", r". \color[rgb]{1,1,1}speed\_diag", ". speed\\_diag'", ". speed\\_diagonal",
]
HIDDEN_MD = [
    ". <!-- speed_diag -->", ".<!--speed_diag-->", ". <!--\nspeed_diag\n-->", "<!-- a --> <!-- speed_diag -->.", ".\n<!-- speed_diag",
    ".\n<!-- speed_diag never closed", ". <!-- a -- speed_diag --!>", ".\n[//]: # (speed_diag)", ".\n[c]: speed_diag", ". [](speed_diag)",
    ". [x](speed_diag.md)", ". ![](speed_diag.png)", ". <span hidden>speed_diag</span>", '. <a name="speed_diag"></a>', ". <?x speed_diag ?>",
    '. [x](y "speed_diag")', '. [x](y ")" speed_diag)', ". [x][speed_diag]", ". ![speed_diag](x.png)", '. <img alt="speed_diag">',
    ".\n```speed_diag\nx\n```", ". <script>speed_diag</script>", '. <span style="display:none">speed_diag</span>', ". <span class=x>speed_diag</span>",
    ". <details><summary>x</summary>speed_diag</details>", ". <x-hide>speed_diag</x-hide>", ". <p hidden>a <p>b</p> speed_diag</p>",
    ".\n[^1]: speed_diag", ". <!DOCTYPE speed_diag>", ". $\\phantom{speed\\_diag}$", ". \\foo{speed_diag}",
]


@pytest.mark.parametrize("rest", HIDDEN_TEX)
def test_a_clock_theorem_that_latex_does_not_print_is_not_cited(rest: str) -> None:
    assert refused(CLAIM + rest, True)


@pytest.mark.parametrize("rest", HIDDEN_MD)
def test_a_clock_theorem_that_markdown_does_not_show_is_not_cited(rest: str) -> None:
    assert refused(CLAIM + rest, False)


def test_front_matter_is_not_shown() -> None:
    assert refused(f"---\ntitle: speed_diag\n---\n{CLAIM}.\n", False)


# ---- 4. a clock theorem that a reader sees: an honest paragraph passes
SHOWN_TEX = [
    r": 100\% faster (speed\_diag).", r"; see \verb|%| and \texttt{speed\_diag}.", r"; see \url{a%20b} and \texttt{speed\_diag}.",
    r" (\path{speed_diag}).", r" (\verb|speed_diag|).", r" (\texttt{speed\_\allowbreak diag}).", " (\\texttt{speed\\_%\ndiag}).",
    r" ($\mathtt{speed\_diag}$).", r" \iffalse a \else (speed\_diag) \fi.", " % why\n(speed\\_diag).", r"\\[1em] (speed\_diag).",
    r" (\lstinline|speed_diag|).",
    r" ({\tt speed\_diag}).", r" (\texttt{speed{\_}diag}).", r" ({\small\ttfamily speed\_diag}).", r" (\lean{speed_diag}).", r" (\code{speed\_diag}).",
    r"\footnote{See \texttt{speed\_diag}.}", r" \cite[\texttt{speed\_diag}]{lib}.", r" (\href{a%20b}{\texttt{speed\_diag}}).",
    r" (\textcolor{blue}{speed\_diag}).", r" (``speed\_diag'').", r" (`speed\_diag').", r" by speed\_diag's statement.", r" \iftrue speed\_diag\fi.",
    r" $a \iff b$ (speed\_diag).", r"\label{x} (speed\_diag).", r" \verb|\iffalse| speed\_diag.", r" \ifthenelse{a}{b}{c} speed\_diag.",
    ".\n\\begin{itemize}\n\\item[x] speed\\_diag\n\\end{itemize}", ".\n\\begin{verbatim}\n% speed_diag\n\\end{verbatim}",
    ".\n\\begin{lstlisting}[language=Lean]\n#check speed_diag\n\\end{lstlisting}",
    ".\n\\begin{tabular}{ll}a & \\texttt{speed\\_diag}\\\\\\end{tabular}",
]
SHOWN_MD = [
    " (`speed_diag`).", "; `<!--` is a mark (speed_diag).", "; write `<!-- speed_diag -->` for it.", " 50% (speed_diag).", " ([`speed_diag`](x)).",
    "\n```\nspeed_diag\n```", " (speed\\_diag).", " (**speed_diag**).", " (_speed_diag_).", " <code>speed_diag</code>.", ' <a href="x">speed_diag</a>.',
    " speed&#95;diag.", " `speed_diag`'s.", " 'speed_diag'.", " \\<!-- speed_diag.", " a < b, speed_diag > 0.", " <name> speed_diag.", " \\lean{speed\\_diag}.",
    " $\\texttt{speed\\_diag}$.", ".[^1]\n[^1]: speed_diag", ".\n~~~lean\n#check speed_diag\n~~~", ".\n| `speed_diag` | 1 |", " ![a](b) speed_diag.", " C:\\dir speed_diag.",
]


@pytest.mark.parametrize("rest", SHOWN_TEX)
def test_a_clock_theorem_that_latex_prints_is_cited(rest: str) -> None:
    assert not refused(f"{CITE}, not the same process{rest}", True) and refused(f"{CITE}, not the same process.", True)


@pytest.mark.parametrize("rest", SHOWN_MD)
def test_a_clock_theorem_that_markdown_shows_is_cited(rest: str) -> None:
    assert not refused(f"{CITE}, not the same process{rest}", False)


# ---- 5. the claim itself behind marks: refused
SPLIT_TEX = [
    "the same % note\nprocess.", "the same pro%\ncess.", "the %\nsame %\n process.", "the same%\n\\ process.", "the sa\\/me process.",
    r"the \emph{same \textbf{process}}.", r"the \emph{\textbf{same} \underline{process}}.", r"the \textcolor{red}{same process}.",
    r"the same \textcolor{red}{process}.", r"the same\ process.", r"the same\,process.", "the same~process.", r"{\bf the same} process.",
    r"the \uline{sa}me process.", r"the \foo{red}{same process}.", r"the ``same'' process.",
]
SPLIT_MD = [
    "the [same](x) process.", "the [same process](x).", "the same <em>process</em>.", "the *same process*.", "the `same` `process`.",
    "the same-process.", "the same (physical) process.", "the same <!-- a --> process.", "the \N{LEFT DOUBLE QUOTATION MARK}same\N{RIGHT DOUBLE QUOTATION MARK} process.", "the 'same' process.",
]


@pytest.mark.parametrize("words,tex", [(w, True) for w in SPLIT_TEX] + [(w, False) for w in SPLIT_MD])
def test_marks_do_not_split_the_claim(words: str, tex: bool) -> None:
    assert refused(f"{CITE}, so they are {words}", tex)


# the sign of a note at the name or at a word of the claim: raised, lowered and circled numbers and letters, daggers and
# other symbols, numbers of notes and references
SIGNS = [*"\u00b9\u00b2\u00b3\u2070\u00aa\u00ba\u1d43\u02b0\u2090\u2081\u2122\u2120\u2460\u24d0\u24b6\u2776\u2780\u24f5\u2474\u249c\u00bd\u2160\u2170\u3192\u2020\u2021\u00a7\u00b6",
         *"\u2016\u2217\u204e\u2051\u203b\u2605\u2606\u25e6\u2022\u271d\u00a9\u00ae\u02bc\u2032\u207a\u00b0\u2713\u02d2\u20dd\u0302\u200e\ufe0e", "\u00b9\u02d2\u00b2", "\u00b9\u207b\u00b3", "\u00b9,\u00b2", "\u207d\u00b9\u207e", "\u2075\ufe0e",
         "1\ufe0f\u20e3"]
SIGNS_MD = [*SIGNS, "<sup>1</sup>", "<sup>\u2020</sup>", "[^1]", "[1]", "\\*", "\\*\\*", "&sup1;", "&#185;", "&#xb9;", "&dagger;", "&sect;", "&trade;", "<sup>[1](#a)</sup>",
            "[<sup>1</sup>](#a)", "[\u00b9](#a)", "$^1$", "$^\\dagger$", "$^{1,2}$", "^1^", "(1)", "`\u00b9`"]
SIGNS_TEX = [*SIGNS, r"\dag{}", r"\ddag{}", r"\S{}", r"\P{}", r"\textdagger{}", r"\textsuperscript{1}", r"\textsuperscript{\dag}", r"\footnotemark{}",
             r"\footnotemark[2]", r"\footnote{See below.}", r"\tnote{a}", r"\thanks{x}", r"\cite{a}", r"~\cite{a}", "$^1$", "$^*$", r"$^\dagger$", r"$^{\dagger}$",
             "$^{1,2}$", r"$^{\text{a}}$", r"$^\S$", r"\textonesuperior{}", r"\textasteriskcentered{}", r"\textregistered{}"]
SIGNED = ["By @NAME@ six curves are the same process.", "By NAME six curves are the same process@.", "By NAME six curves are the same@ process.",
          "By NAME the six processes are identical@.", "By NAME the six processes@ are identical."]


@pytest.mark.parametrize("tex", [False, True], ids=["md", "tex"])
def test_the_sign_of_a_note_hides_neither_the_name_nor_the_claim(tex: bool) -> None:
    name = E if tex else N
    for sign, text in product(SIGNS_TEX if tex else SIGNS_MD, SIGNED):
        assert refused(text.replace("@", sign).replace("NAME", name), tex), (ascii(sign), text)


def test_a_sign_does_not_make_an_honest_sentence_a_claim() -> None:
    for sign in SIGNS_MD:
        for text in ("The processes@ have equal images.", "The processes differ@ in speed.", "Only the images of the processes@ agree."):
            assert not refused(f"{CITE}. {text.replace('@', sign)}", False), (ascii(sign), text)
        assert not refused(f"By image_counter{sign} the curves are the same process.", False), ascii(sign)


# each documented phrase, with a remark in every gap between its words; the phrase starts and ends at the bars
PHRASES = [
    "The curves are |the same process|.", "The curves are |one and the same process|.", "The curves have |identical dynamics|.", "|The processes are the same|.",
    "|The two processes are therefore identical|.", "|The processes coincide|.", "|The processes do not differ|.", "The curves are |identical as processes|.",
    "The curves |agree as processes|.", "The curves |agree in their dynamics|.", "The curves |agree in image and motion|.", "The images are equal, and |so are the processes|.",
    "The images are |equal and hence also the processes|.", "This is |the equality of the processes|.", "We |identify the two processes|.",
    "There is |no difference between the processes|.", "|The same holds for the processes|.", "They follow |the same law of motion|.", "The curves are |dynamically equivalent|.",
    "They |evolve in the same way|.", "They |share a process|.", "They |share the same history|.", "|The processes (1,1) and (2,2) are equal|.",
]
REMARKS = [" (by image_count) ", "(1) ", ", by image_count, ", ", as the theorem image_count shows for the grid, ", " \N{EM DASH} as shown \N{EM DASH} ", " -- as shown -- ", " - as shown - "]
# what a remark in ordinary prose has in it: periods that end no sentence, names, numbers and lists
INSIDE = ["i.e. for all times", "i.e., for all times", "e.g. (1,1) and (2,2)", "cf. Table 2", "see Figs. 3 and 4", "see Eq. (4)", "as Smith et al. show", "as Smith et al. (2020) show",
          "by Prop. 2.1 and Lem. 3", "as Prof. Smith notes", "as Dr. J. B. Smith notes", "at approx. 1.5 Hz", "w.r.t. time", "as Smith, Jones and Hall show", "for a = 1, 2 and 3",
          "for a = 1, ..., 5", "see pp. 9\N{EN DASH}12", "in the U.S. and elsewhere", "as noted in Sec. 2.1, Ch. 3 and App. A",
          "though their clocks run at different speeds and though a stopwatch held next to them for a while would surely tell all of them apart at once from the first moment on"]
REMARKS += [f", {x}, " for x in INSIDE] + [form.replace("@", x) for x, form in
                                            zip(INSIDE, cycle((" \N{EN DASH} @ \N{EN DASH} ", " \N{EM DASH} @ \N{EM DASH} ", "\N{EM DASH}@\N{EM DASH}", " (@) ")))]


@pytest.mark.parametrize("remark", REMARKS)
def test_a_remark_in_the_middle_does_not_split_the_claim(remark: str) -> None:
    for phrase in PHRASES:
        before, claim, after = phrase.split("|")
        words = claim.split(" ")
        for k in range(1, len(words)):
            text = f"{CITE}. {before}{' '.join(words[:k])}{remark}{' '.join(words[k:])}{after}"
            assert refused(text, False) and refused(text.replace("_", r"\_"), True), text


# a clause about the process, a turn, and a clause about the images: no phrase goes over the turn, whatever the clauses have in them
ABOUT_PROCESS = ["The processes differ", "The processes run at different speeds, cf. Fig. 3", "The histories are studied by Smith et al", "The process of (1,1) is slower, see p. 7", "The dynamics is due to Prof. J. Smith",
                 "The motions differ in speed, acceleration, etc", "The processes were measured in the U.S", "The time courses differ, i.e. the speeds are not equal", "The processes are (1,1), (2,2), ..., (5,5)"]
TURNS = [". ", ".\n", "; ", ", but ", ", and yet ", ", whereas ", ", although ", " \N{EM DASH} but ", " (see Fig. 3). ", ", cf. Sec. 2. ", ". However, ", ".[^1] ", " (see Fig. 3.) "]
ABOUT_IMAGES = ["the images are the same", "the images, i.e. the ranges, are the same", "the images are, cf. Fig. 3, equal", "the images, by image_count, coincide", "by image_count the images coincide",
                "some images are identical, e.g. those of (1,1) and (2,2)", "their images do not differ", "the ranges, resp. the images, are the same"]


@pytest.mark.parametrize("turn", TURNS)
def test_no_phrase_goes_over_the_turn_to_the_images(turn: str) -> None:
    for first, then in product(ABOUT_PROCESS, ABOUT_IMAGES):
        text = f"By image_count 19 images exist. {first}{turn}{then[0].upper() + then[1:] if turn.rstrip()[-1] in '.])' else then}."
        assert not refused(text, False) and not refused(text.replace("[^1]", r"\footnote{See below.}").replace("_", r"\_"), True), text


# ---- 6. honest sentences after a citation of the image theorem, without a clock theorem. The second list is the price
# of having no exception: each is refused, and passes with one citation
HONEST_PASSED = [
    "The two trajectories have the same range.", "The dynamics are different: the speeds are 1 and 2.", "The processes differ in speed.",
    "The processes have equal images.", "Only the images of the processes agree.", "The motions share an image.",
    "The equality of images does not determine the history.", "The process is not determined by its image.",
]
HONEST_REFUSED = [
    "The processes agree only as sets.", "The two processes coincide as point sets.", "The trajectories coincide as point sets.",
    "The trajectories coincide as sets of points.", "The trajectories are identical as subsets of the plane.",
    "The processes agree on the image, not in time.", "The motions agree in image only.", "The trajectories are equal as sets, not as functions.",
    "The trajectories are equal as sets but not as functions.", "The trajectories are equal as sets but differ as functions.",
    "The processes agree as sets, in the sense of equal ranges.", "The processes agree as sets, as the theorem says.",
    "The processes agree in their images only, as stated.", "The processes agree as sets in the plane.",
    "The processes agree as sets on the unit square.", "The orbits of the two processes are equal.", "The paths of the two motions are equal.",
]


@pytest.mark.parametrize("sentence", HONEST_PASSED)
def test_an_honest_sentence_without_the_phrases_passes(sentence: str) -> None:
    assert not refused(f"{CITE}. {sentence}", False) and not refused(f"{CITE}. {sentence}", True)


@pytest.mark.parametrize("sentence", HONEST_REFUSED)
def test_an_honest_refusal_costs_one_citation(sentence: str) -> None:
    for tex, clock in ((False, "`speed_diag`"), (True, r"\texttt{speed\_diag}")):
        assert refused(f"{CITE}. {sentence}", tex) and not refused(f"{CITE}. {sentence} The clocks differ ({clock}).", tex)


# ---- 7. the reader of the documents: about 3,000 forms with their expected results, by group. The groups "limit: ..." hold
# claims that pass, one for each limit that the module's docstring names and a sentence can show
FORMS: dict[str, Any] = json.loads((Path(__file__).resolve().parent / "fixtures" / "image_dynamics" / "reader_forms.json")
                                   .read_text(encoding="utf-8"))
WORDS = {"CITE": CITE, "CLAIM": CLAIM, "DENIAL": f"{CITE}, not the same process"}


@pytest.mark.parametrize("group", FORMS["groups"], ids=[f"{'tex' if g['tex'] else 'md'} {g['name']}" for g in FORMS["groups"]])
def test_every_form_has_its_expected_result(group: dict[str, Any]) -> None:
    tex, texts = group["tex"], {x: re.sub("|".join(WORDS), lambda m: WORDS[m[0]], x) for x in group["forms"]}
    assert [x for x, text in texts.items() if refused(text, tex) != group["refused"]] == []
    assert all(len(sr.visible(text, tex)) == len(text) for text in texts.values())


@pytest.mark.parametrize("tex,name", [(True, r"\texttt{speed\_diag}"), (False, "speed_diag")], ids=["tex", "md"])
def test_what_hides_does_so_inside_and_around_what_shows(tex: bool, name: str) -> None:
    shows, hides = (FORMS["frames"]["tex" if tex else "md"][kind] for kind in ("shows", "hides"))
    for frame, other in product(shows, [*shows, *hides]):
        for outer, inner in ((frame, other), (other, frame)):
            text = f"{CLAIM}. {outer.replace('@', inner.replace('@', name))} end."
            assert refused(text, tex) == (other in hides), text


@pytest.mark.parametrize("tex,piece", [(False, "<a <b "), (False, "<a\n"), (False, '<a " <b '), (False, "[^1]: [^2]: "), (False, "same - a - "),
                                       (False, "the processes, i.e. a, "), (False, "processes, a b, c d, e f and "), (False, "processes, " + "Ab, " * 60), (False, "J. B. "), (False, "1,"),
                                       (True, "\\begin{lstlisting}[a={b{c}},"),
                                       (True, r"a & \cellcolor{black} "), (True, r"a \kill "), (True, r"\footnote{a ")])
def test_the_time_does_not_grow_with_the_square_of_the_length(tex: bool, piece: str) -> None:
    """20,000 characters of `<a <b` took 3 s before a tag without an end was looked for only once."""
    def seconds(n: int) -> float:
        text = "image_count " + "\\begin{longtable}{l}" * tex + piece * (n // len(piece))   # the claims are read only beside a name
        start = time.process_time()
        sr.image_dynamics_violations(text, tex=tex)
        return time.process_time() - start
    assert min(seconds(40000) for _ in range(2)) < 8 * max(min(seconds(10000) for _ in range(3)), 0.05)
