"""Scope rules for theorems of the Lean library that no certificate states (gates/g8_family_scope.toml,
`[[library_family]]`; run by gates/famscope_check.py over the same documents as the arrow-base-scope rule).

`image-not-dynamics` (v0.1.9 step 0d). The image theorems of lean/Custodes/Dynamics/ImageDynamics.lean say that two
curves run through the same set of points. They say nothing about time: `(cos t, sin t)` and `(cos 2t, sin 2t)` have
one image and different speeds. A paragraph (blank-line separated) that cites an image-equality theorem and speaks of
the same process, dynamics, trajectory or history must also cite a clock theorem of the module (`speed_diag`,
`accel_diag`, `curve_ne_...`), which states what differs. There is no exception for a sentence that denies the sameness
or that speaks of sets of points only ("the processes agree as sets"): it passes in the same way, by citing the clock
theorem. That costs an honest document a citation; an exception would let a claim about the process through.

The rule is there for the slips of an author who writes in good faith. It is no defense against an author who hides a text on
purpose: LaTeX and HTML have no end of ways to do that, and only the usual ones are read. The limits are named at the end.

The two kinds of name are read in opposite ways. An image theorem counts as cited wherever its name stands: in a comment,
a label, a path, an argument or the name of any command, also with emphasis, a joint, a comment or a command that prints
nothing inside the name, with a blank or a line break after one of its underscores, with the sign of a note at it (a
raised number or letter, a dagger or another symbol, which makes no other word of it), or in capital letters; the words
about the process are read in the same way, also around a remark in brackets, and around one between two commas or two
dashes. Such a remark has at most 300 characters. A period in it does not end the sentence after an abbreviation of the
lists at `_NO_END` ("i.e.", "cf.", "et al.", "Fig. 3", "Prof. J. Smith"), before a word in small letters and inside a
number; a remark between commas may hold a list of names or numbers ("as Smith, Jones and Hall show"). No phrase goes on
over a turn to the images ("the processes differ, but the images are the same").

A clock theorem counts as cited only where a reader is shown to see it. The default is not visible: what shows a text is
in the closed lists below, and a text that can be read in two ways is read in the way that hides more.

LaTeX shows plain text, the arguments in `SHOWN_ARGS`, `VERBATIM_ARGS` and `CITE_NOTES`, and the content of the
environments in `SHOWN_ENVS` and `VERBATIM_ENVS`; the signs, fonts, sizes and spaces in `BARE` hide nothing. It does
not show
- what belongs to any other command: the star, [...], (...) and groups that follow it, a text as in |a|, +a+ or !a!, and
  where a group is missing (one is due, or as many as the document's own definition says) the next command with its
  arguments or the next letter; the rest of a group or environment (a formula is none) that opens with such a command,
  which may be a declaration; the rest of a group after \\cmd<...>, and in the text of the document after a command with
  an @ in its name; any other environment;
- a listed command or environment that the document defines itself, also by \\csname. A command of one argument keeps its
  place if \\newcommand, \\renewcommand, \\providecommand, \\DeclareRobustCommand or \\def defines it by a text that shows
  `#1`, an environment if \\newtheorem declares it;
- in its group, what follows a command of the document whose own text hides what comes after it (a color, an open box,
  half a conditional), that is a font, or whose arguments are not groups and options; the same for such a command, a color
  that is not dark or a command in `FADES` in an argument of a command that is not listed, as in \\lowercase{\\color{white}},
  unless `LOCAL` names it, and for one that \\csname, \\csuse, \\UseName or \\@nameuse calls by its name;
- everything after a hook (\\AtBeginDocument, \\AddToHook, \\everypar and the like) with such a text, and after a
  definition that gives such a text to a command that LaTeX may use itself: one in `BARE` or `_INNER`, one with an @ in its
  name, or one that the document changes and has not defined before; the parts in `_BUILT` (footnotes, headings, lists,
  links and all other things that LaTeX builds) once a command of `_INNER` or with an @ in its name is defined by a text
  that does not show all its arguments;
- options; the content of a list, box, listing, caption, table or theorem that has, there or for the whole document, a
  setting that is not in `OPTIONS`; every caption if the document has a \\DeclareCaption...; links if the document sets a
  link color that is not dark, links to files also if it sets colorlinks and no color for them; what stands on the line
  of \\begin{lstlisting}, \\begin{Verbatim} or \\begin{minted};
- a footnote in a box, a formula, a table or a float, which LaTeX loses: one that is not in plain text or in `NOTES_IN`;
  a figure or table in multicols; \\lstinline in the label of an \\item; the heading of a \\paragraph or \\subparagraph
  if an unlisted command or environment or a color that is not dark follows before any text, as LaTeX typesets it with
  that text;
- comments, definitions, what stands before \\begin{document} or after its end, and every branch of a conditional except
  the one that \\iftrue or \\iffalse selects; everything before a \\fi without its \\if, and everything after a
  conditional that leaves its group;
- text in a color that is not dark, and text in a box or on a page that is not light (`SHADES` and the document's own
  colors); a table in which a cell, a row or a column gets a color that is not light, before or after the text, and what
  stands in a table before a \\kill, \\endhead or \\endfoot; what follows a \\fontsize below 4 or a command in `FADES` in
  its group;
- a subscript in a formula, and everything after a ^^ or a command in `CODES`, such as \\catcode.

Markdown, read as GitHub shows it, shows plain text, code spans and blocks, link texts, footnotes that the shown text
refers to (below), the elements in `SHOWN_TAGS` whose attributes are in `SHOWN_ATTRS` or only align the text, and
formulas and LaTeX commands with an argument by the lists for LaTeX. It does not show comments, tags, link targets, link
definitions and labels, image descriptions, struck-out text, table cells beyond the header, the word after a code fence,
a fenced formula or diagram, front matter, and text after a character that turns the direction of writing; any other
element up to the tag that closes it, or without such a tag up to the end of the document if it is one of `_CLOSED` or
has an attribute with a value, `hidden` or `popover`, where a closing tag counts only if it is certain that a browser
follows it; nor what other dialects hide: {#a}, {.a}, {: a}, {{a}}, {% a %}, {% comment %}a{% endcomment %}, %%a%%.
A footnote is shown if its label has no blank and no second definition, and if a shown text, or a footnote that is shown,
calls it where the mark can be nothing else: not before a ( or [, not in an address, in code or in an indented line, and not
in a block of HTML. None is shown if a comment or an element that is not shown goes on to the end of the document, where the
page has its footnotes.

What the rule does not see (it is a floor for documents, not a proof about them):
- a claim split over two paragraphs (a list item after a blank line is one) or over two sentences ("Take the two
  processes. They are the same."), and a theorem cited without its name ("by the image theorem");
- a claim in words outside the lists below ("the curves are one process", "the processes are not different", "they evolve the
  same way", "they have a history in common", "as processes, the curves are the same"), with signs in place of words
  ("process A = process B"), or with more inside the phrase than a remark in brackets and one between two commas or two
  dashes: other words ("the processes are in fact the same"), or more than six of them between the noun and the verb;
- a claim around a remark that is longer, that holds a semicolon between dashes, a comma that belongs to no list ("in vol. 2,
  no. 3"), a sentence of its own, or an abbreviation outside the lists before a capital letter or a number ("vgl. Table 2");
- a paragraph that cites a clock theorem and still claims the sameness;
- a name or phrase that a macro builds or prints, that is written with character codes or look-alike letters, that has a
  command with an argument, a stretchable space or a command with an @ inside the name, or a phrase with a mark inside one
  word and, at another place, a % or a command that puts two words together on the page;
- a clock theorem that the typesetting makes invisible or moves in another form than the ones above: in white or on a
  background of its own color by a command that the document names anew (\\let, \\csname) or defines, by an option of
  listings, minted or Verbatim (basicstyle, commentstyle, firstline and the like) with more than two pairs of braces inside
  each other, by a \\kill, a float inside multicols or a box that a command of the document's own makes, by a heading alone in a
  group;
- text hidden by other means than the ones above, for example by a declaration of a style file that stands within a
  text, by a style sheet, by the settings of a package that are not named here, by its place outside the page or under
  other text, or by an error: malformed HTML, a document that LaTeX does not accept.
An honest clock citation in a form outside the lists is refused; the name in plain text, in \\texttt or in a code span
passes where none of the points above hides it.

The reach of the rule ends here: it reads the wordings and notations that stand in the table of
tests/fixtures/image_dynamics/reader_forms.json outside its groups "limit: ...", and any other wording, notation or name
between the noun and the claim may hide a claim, which is a limit of the rule and no statement that the claim is right;
examples are a colon ("the processes c: R -> R^2 are the same"), a single round bracket ("the processes a) and b) are the
same"), initials that are also words ("the processes, as J. An shows, are the same"), the three sentences "the processes,
like their images, which we compared above, are the same", "the motions although started at different points are the same"
and "the curves are the same, although drawn as images, process", which pass, and the honest "the motion is periodic and the
image is the same", which is refused until it cites a clock theorem.


`structure-not-meaning` (v0.1.9 step 13a). The theorems of lean/Custodes/Semiotics/Readings.lean, Semiotics/Histories.lean and
Games/Signaling.lean are about stated tables of relabelings and stated games. None of them says what a sign or a message means.
A paragraph that names one of the declared theorems (`STRUCTURE_THEOREMS`) or one of the three modules and holds a phrase of the
closed list `_MEANING` is refused, unless a reader is shown the denial in the same paragraph, in this fixed wording: "does not
say what the sign means" or "do not say what the signs mean", with one to six words between "what" and the verb and no
conjunction, comma or other verb of a short list among them. The names, the phrases and the denial are found by the reader of
`image-not-dynamics`: a name and a phrase count wherever they stand, the denial only where `visible` shows it.

This rule, too, is there for the slips of an author who writes in good faith, and it is no defense against one who hides a text.
What it does not see:
- a claim in words outside the list ("each community takes the slogan for a promise", "is understood as", "signifies"), over two
  paragraphs, or without the name of a theorem or a module;
- a denial followed by the claim: a paragraph that holds the fixed wording passes whole;
- a text that the typesetting hides in a way that `visible` does not know.
An honest paragraph with one of the phrases ("this means that no reading fits all three") is refused until it holds the denial
or says it in other words. "by means of", "by no means" and the noun in "means of" are not among the phrases, nor is "mean" for
an average.
"""
from __future__ import annotations

import html
import re
import unicodedata
from bisect import bisect_right
from collections import Counter
from collections.abc import Iterable, Iterator
from functools import lru_cache
from typing import NamedTuple

# rule name -> the function of this module that applies it (a literal: tools/audit/feature_audit.py reads it)
RULES = {"image-not-dynamics": "image_dynamics_violations", "structure-not-meaning": "structure_meaning_violations"}

# The theorems of ImageDynamics the rule reads by name; `[[library_family]]` declares the same two lists.
IMAGE_THEOREMS = ("image_eq_of_proportional", "image_eq_iff_grid", "image_count")
CLOCK_THEOREMS = ("speed_diag", "accel_diag", "curve_ne_diag", "curve_ne_11_22")

# library family -> the theorems that `structure-not-meaning` reads by name; `[[library_family]]` declares the same lists.
STRUCTURE_THEOREMS: dict[str, tuple[str, ...]] = {
    "semiotics_readings": ("hol_reads", "no_global_of_loop", "global_of_trivial", "scale_iff", "perm_slogan",
                           "perm_loop_with_reading"),
    "semiotics_histories": ("hol_loop", "agree_iff_loop_one", "alike_iff", "same_steps_other_order", "histories_one_reading"),
    "semiotics_signaling": ("pooling_exists", "state_free_sender_unheard", "common_table", "conflict_table",
                            "common_equilibria", "conflict_no_separating", "deception_gain", "babbling_says_nothing"),
}

# an image-equality theorem, or the module as a whole (`ImageDynamics`, ImageDynamics.lean), not another theorem of it
_CITES_IMAGE = re.compile(rf"(?<![A-Za-z0-9_])(?:{'|'.join(IMAGE_THEOREMS)})(?![A-Za-z0-9_])"
                          r"|(?<![A-Za-z0-9_])ImageDynamics(?![A-Za-z0-9_])(?!\.(?!lean\b)[A-Za-z_])", re.IGNORECASE)
# `speed_diag'` would be another Lean name; a closing quotation mark and the genitive 's are not part of the name
_CLOCK = rf"(?:{'|'.join(CLOCK_THEOREMS)})"
_CITES_CLOCK = re.compile(rf"(?<![A-Za-z0-9_]){_CLOCK}(?![A-Za-z0-9_])(?!'(?!'|s\b))|(?<=[`']){_CLOCK}(?=')")

_SAME = r"(?:same|identical|equal|equivalent|indistinguishable|single|common)"
_NOUN = (r"(?:process(?:es)?|dynamics|dynamical\s+systems?|trajector(?:y|ies)|histor(?:y|ies)|motions?|evolutions?"
         r"|time[\s-]+courses?)")
# words that may stand between "same" and the noun ("the same underlying process"); one that turns to another
# subject ("the same image of two processes", "the same image but different dynamics") ends the phrase
_STOP = (r"(?:of|under|from|for|by|with|without|in|on|at|as|to|but|not|no|nor|yet|while|whereas|although|though|despite"
         r"|different|distinct|other|another|differing|unequal|whose|which|that|does|do|is|are|have|has)")
_WORD = rf"(?!{_STOP}\b)[A-Za-z][\w'-]*"
# what counts as one word inside a phrase: also a number, a formula and a remark in brackets
_ROUNDS = r"\((?:[^()]|\([^()]*\)){0,80}\)"
_PIECE = rf"(?:[^\s.,;:!?()|&]|[.,:](?=[^\s.,;:!?()|&])|{_ROUNDS})+"
_TERM = rf"(?!{_STOP}\b){_PIECE}"
_IN_LIST = rf"(?:(?![A-Za-z]){_PIECE}|[A-Za-z]),(?=\s+(?:(?:and|or)\s+)?(?:[^\sA-Za-z]|[A-Za-z]\b))"   # (1,1), (2,2) and (3,3)
# "but the images", "whereas their ranges": from here on a sentence speaks of the images, and no phrase about the process goes on
_POINTS = r"(?:images?|ranges?|point\s+sets?|points?|pictures?|shapes?)"
_TURN = rf"(?:(?:and\s+)?(?:but|yet|whereas|while|although|though|still|however|nevertheless))(?!\s+not\b),?\s+(?:[^\s.,;:!?()|&]+,?\s+){{0,4}}?{_POINTS}\b"
_MORE = rf"(?:\s+(?!{_POINTS}\b){_WORD}){{1,3}}?"
_LIST_OF = rf"(?:of|in|on|at|for|from|by|with)\b{_MORE}(?:,{_MORE}){{1,6}},?\s+(?:and|or){_MORE}(?=\s)"   # "of Smith, Jones and Hall"
_ITEM = rf"(?!{_TURN})(?:{_LIST_OF}|(?:{_IN_LIST}\s+){{0,40}}{_PIECE})"   # a piece, or a list of such things with its last one
_INSIDE = rf"(?:[^.,;:!?()|&]|[.,:](?=[^\s.,;:!?()|&])|{_ROUNDS})"
_TO_IMAGES = re.compile(_TURN, re.IGNORECASE)
_IMAGES_NEXT = re.compile(rf"\s*(?:the|their|its|both|all|some)\s+(?:{_WORD}\s+){{0,2}}?{_POINTS}\b", re.IGNORECASE)
_ASIDE = rf",{_INSIDE}{{1,300}},"                                   # a remark between commas
_SAME_NOUN = re.compile(rf"\b{_SAME}(?:\s+{_TERM}){{0,3}}[\s\u2013\u2014-]+\(?{_NOUN}\b", re.IGNORECASE)
# "the processes (1,1) and (2,2) are the same", "their dynamics, as shown, coincide", "the trajectories were identical in time"
_IS = (r"(?:are|is|was|were|be|been|being|remain(?:s|ed)?|stay(?:s|ed)?|becomes?|became|seem(?:s|ed)?|appear(?:s|ed)?"
       r"|look(?:s|ed)?|prove(?:s|d)?)")
_AGREE = r"(?:coincid(?:e|es|ed|ing)|agree(?:s|d|ing)?|match(?:es|ed|ing)?|equals(?=\s+(?:the|that|those)\b))"
_NOT_DIFFER = r"(?:not|cannot|never|nowhere|[a-z]+n['\u2019]t)\s+differ"
_NOUN_SAME = re.compile(rf"\b{_NOUN}\b(?:\s+{_ITEM}){{0,6}}?(?:{_ASIDE}|,)?\s+(?:{_IS}(?:\s+{_TERM}|{_ASIDE}){{0,5}}?"
                        rf"(?:\s+as)?(?:\s+the)?\s+(?:{_SAME}|shared|identified)\b|{_AGREE}\b|(?:[a-z]+\s+)?{_NOT_DIFFER}\b)",
                        re.IGNORECASE)
# "they are identical as processes", "equal as sets and as motions", "the same in their dynamics", "agree in image and motion"
_AS_NOUN = re.compile(rf"\b(?:{_SAME}|{_AGREE}|{_NOT_DIFFER})(?:(?:,?\s+(?:only|both))?(?:\s+as(?:\s+{_WORD}){{1,3}}?)?\s+as"
                      rf"(?:\s+{_TERM}){{0,2}}\s+{_NOUN}|\s+in\s+(?:their|its)(?:\s+{_TERM}){{0,2}}\s+{_NOUN}"
                      rf"|(?:,?\s+both)?\s+in(?:\s+{_WORD}\s+and(?:\s+in)?)?\s+(?:dynamics|motion|evolution|history))\b",
                      re.IGNORECASE)
# "the images of the two processes are equal" speaks of the images: such a phrase is left out before _NOUN_SAME reads
_OF_NOUN = re.compile(rf"\b{_POINTS}(?:\s+and\s+others)?\s+of(?:\s+{_WORD}){{0,3}}\s+{_NOUN}\b",
                      re.IGNORECASE)
# "the images are equal, and so are the processes", "hence also the processes", "and the processes (1,1) and (2,2) too"
_ALSO = r"(?:also|likewise|even|therefore|thus|hence|with\s+(?:them|it))"
_NAMES = rf"(?:\s+(?:{_IN_LIST}|(?![A-Za-z]){_PIECE}|and|or|[A-Za-z]\b)){{0,5}}"
_IN_SENTENCE = r"(?:[^.;!?]|\.(?=[^\s.,;:!?]))"                       # "at 1.5 Hz" goes on after its period
_SO = re.compile(rf"\bso\s+(?:are|is|was|were|do|does|did)(?:\s+{_TERM}){{0,4}}\s+{_NOUN}\b"
                 rf"|\b(?:{_SAME}|{_AGREE})\b{_IN_SENTENCE}{{0,60}}?\s(?:and|hence|thus|so|therefore)\s+"
                 rf"(?:{_ALSO}(?:\s+{_TERM}){{0,3}}\s+{_NOUN}{_NAMES}|(?:{_TERM}\s+){{1,4}}?{_NOUN}{_NAMES}(?:\s+(?:are|is|do|does))?,?\s+(?:too|also|as\s+well))"
                 r"(?=\s*(?:[.,;:!?)]|$))", re.IGNORECASE)
# "the equality of the processes", "we identify the motions", "no difference between the dynamics", "the same holds for the
# history"; "the same law of motion"; "dynamically equivalent"; "they evolve in the same way"
_IN_WORDS = re.compile(rf"\b(?:(?:equality|identity|sameness|equivalence|coincidence|agreement)\s+(?:of|between)"
                       rf"|identif(?:y|ies|ied|ying)|no\s+(?:{_WORD}\s+)?difference\s+(?:between|in|of)"
                       r"|same\s+(?:(?:also|then|thus|therefore|hence)\s+)?(?:holds|goes|applies"
                       rf"|(?:is|are)\s+(?:{_WORD}\s+)?true)(?:\s+{_WORD})?\s+(?:of|for|to|with))(?:\s+{_TERM}){{0,4}}\s+{_NOUN}\b"
                       r"|\bsame\s+(?:laws?|equations?)\s+of\s+(?:motion|evolution)\b"
                       rf"|\bdynamically\s+(?:the\s+)?{_SAME}\b|\b{_SAME}(?:\s+{_TERM}){{0,2}}\s+dynamically\b"
                       rf"|\b(?:evolv|mov)(?:e|es|ed|ing)\s+(?:in\s+(?:{_WORD}\s+)?the\s+same\s+(?:way|manner)|identically|alike)\b",
                       re.IGNORECASE)
# "they share a process", "sharing their dynamics"
_SHARE = re.compile(rf"\b(?:share|shares|shared|sharing)\s+(?:(?:a|an|one|the|their|its|all)\s+){{0,2}}{_NOUN}\b", re.IGNORECASE)
# a remark in the middle of any of these phrases: in brackets, or between two commas or two dashes. After "the same, by
# image_count, the ..." a new phrase starts
_BRACKETED = re.compile(r"\s*\((?:[^()]|\([^()]*\)){0,300}\)|\s*\[[^\[\]]{0,300}\]")
_DASH = r"(?:[\u2013\u2014]|-{2,3}|(?<=\s)-(?=\s))"
# ", yet the images, by image_count, ...": what stands between these commas is no remark, but what the sentence speaks of
_OTHER = rf"(?!,\s(?:and|so)\s(?:(?:the|their|its|both|all)\s)?(?:{_WORD}\s)?{_POINTS}\s?,|,[^,]*\b{_POINTS},\swhich\b)"
_REMARKS = (re.compile(rf"(?=({_OTHER}{_ASIDE}|{_DASH}{_IN_SENTENCE}{{1,300}}?{_DASH}))"),
            # with a list of names or numbers in it: ", as Smith, Jones and Hall show,", ", for a = 1, 2 and 3,"
            re.compile(rf"(?=(,{_INSIDE}{{1,300}}(?:,(?=\s(?:(?:and|or)\s)?(?:[^\sa-z]|[a-z]\b)){_INSIDE}{{1,300}}){{1,12}},))"),
            # with another dash in it: "\u2014 see pp. 9\u201312 \u2014"
            re.compile(rf"(?=((?<=\s)(?P<dash>[\u2013\u2014]|-{{1,3}})(?=\s){_IN_SENTENCE}{{1,300}}?(?<=\s)(?P=dash)(?=\s)))"),
            re.compile(rf"(?=((?P<dash>\u2014|(?<!-)---(?!-)){_IN_SENTENCE}{{1,300}}?(?P=dash)(?!-)))"))
# a comma or a dash between the noun and the claim: "the same, as processes"; "the same, not only as sets but as processes";
# "are, as processes, the same", "are, dynamically, the same"; "two processes, which are the same", "two processes, both the
# same", "the process, the same for all curves"; "the processes, their clocks and speeds are the same"
_AS = rf"(?:(?:as|in\s+(?:their|its))\s+(?:{_WORD}\s+){{0,2}}{_NOUN}|dynamically)"
_SET_OFF = re.compile(rf"\b(?:{_SAME}|{_AGREE})(?:,|\s?{_DASH})\s?{_AS}(?=\s*(?:[.,;:!?)\u2013\u2014]|$))"
                      rf"|\b(?:{_SAME}|{_AGREE}),?(?:\s+(?:both|not\s+(?:only|just|merely)))?\s+as(?:\s+{_WORD}){{1,3}}?,?\s+(?:and|but)(?:\s+(?:also|even))?"
                      rf"\s+as\s+(?:{_WORD}\s+){{0,2}}{_NOUN}(?=\s*(?:[.;:!?)\u2013\u2014]|,(?!\s+(?:they|the|their|it|its|these|each|one|both)\b)|$))"
                      rf"|\b{_IS},?\s+{_AS},?\s+(?:the\s+)?{_SAME}\b"
                      rf"|\b{_NOUN}{_NAMES}(?:,|\s?{_DASH})\s?(?:(?:(?:both|all)\s+of\s+)?which\s+(?:{_AGREE}|(?:are|were|remain|stay)(?:\s+{_TERM}){{0,3}}?"
                      rf"\s+(?:the\s+)?{_SAME})|(?:(?:both|all|each)\s+(?:of\s+them\s+)?(?:{_IS}\s+)?)?(?:the\s+)?{_SAME}"
                      rf"(?=\s*(?:[.,;:!?)\u2013\u2014]|$)|\s+(?:for|in)\s+(?:both|all|each|every)\b))\b"
                      rf"|\b{_NOUN}(?:,{_MORE}){{1,4}},?\s+(?:and|or){_MORE}\s+(?:{_AGREE}|{_IS}(?:\s+{_TERM}){{0,3}}?\s+(?:the\s+)?{_SAME})\b", re.IGNORECASE)
_ANEW = re.compile(r"\s*(?:(?:and|or)\s+)?(?:the|a|an|its|their|both|these|those|this|that|all|each|two|it|they|we)\b", re.IGNORECASE)

# ---- what a reader is shown: closed lists, everything else is hidden

# command -> (number of braced arguments, the one that is printed)
SHOWN_ARGS: dict[str, tuple[int, int]] = {
    **dict.fromkeys(("emph", "textit", "textbf", "texttt", "textsf", "textrm", "textsc", "textsl", "textup", "textmd",
                     "textnormal", "text", "underline", "uline", "mbox", "fbox", "seqsplit", "detokenize",
                     "lean", "code",   # the two macros of this project's papers, both \texttt
                     "mathtt", "mathrm", "mathsf", "mathit", "mathbf", "mathnormal", "operatorname",
                     "footnote", "footnotetext", "caption", "part", "chapter", "section", "subsection", "subsubsection",
                     "paragraph", "subparagraph"), (1, 0)),
    "textcolor": (2, 1), "colorbox": (2, 1), "href": (2, 1), "parbox": (2, 1), "multicolumn": (3, 2), "hyperref": (1, 0)}
VERBATIM_ARGS = ("verb", "lstinline", "mintinline", "path", "url", "nolinkurl")   # printed letter by letter
CITE_NOTES = ("cite", "citep", "citet", "parencite", "textcite")   # the notes in [...] are printed, the key is not
# environment -> number of braced arguments after \begin{...}, which are not printed
SHOWN_ENVS: dict[str, int] = {
    **dict.fromkeys("document abstract itemize enumerate description quote quotation center flushleft flushright figure table"
                    " small footnotesize sloppypar samepage landscape titlepage tcolorbox".split(), 0),
    **dict.fromkeys("theorem lemma proposition corollary definition remark example proof axiom question claim conjecture fact"
                    " observation assumption notation principle problem exercise case".split(), 0),
    **dict.fromkeys("equation align gather multline eqnarray displaymath aligned split cases".split(), 0),
    **dict.fromkeys(("tabular", "array", "longtable", "minipage", "multicols"), 1), "tabularx": 2, "xltabular": 2}
VERBATIM_ENVS: dict[str, int] = {"verbatim": 0, "Verbatim": 0, "lstlisting": 0, "minted": 1}
# setting of a list, box, listing or caption -> what its value may be: "any" (it does not touch the content), "plain"
# (words, the commands of `BARE`, a dark color; also the columns of a table), "dark" or "light" (a color)
OPTIONS: dict[str, str] = {
    **dict.fromkeys(("leftmargin", "rightmargin", "itemsep", "topsep", "partopsep", "parsep", "labelsep", "labelwidth",
                     "labelindent", "itemindent", "listparindent", "nosep", "noitemsep", "align", "start", "resume",
                     "boxrule", "arc", "left", "right", "top", "bottom", "boxsep", "width", "breakable", "enhanced",
                     "sharp corners", "before skip", "after skip", "language", "numbers", "numbersep", "frame", "breaklines",
                     "breakatwhitespace", "columns", "keepspaces", "showstringspaces", "tabsize", "xleftmargin",
                     "xrightmargin", "aboveskip", "belowskip", "captionpos", "linenos", "autogobble", "fontsize",
                     "basicstyle", "keywordstyle", "commentstyle", "stringstyle", "identifierstyle", "font", "labelfont",
                     "textfont", "justification", "singlelinecheck", "skip", "position", "margin"), "plain"),
    **dict.fromkeys(("label", "ref", "caption", "title", "name", "colframe", "coltitle", "colbacktitle", "fonttitle"), "any"),
    "coltext": "dark", "colback": "light", "backgroundcolor": "light", "bgcolor": "light"}
# color -> how light it is, from 0 (black) to 1 (white); dark is at most DARK, light at least LIGHT
SHADES: dict[str, float] = {
    "black": 0.0, "blue": 0.07, "violet": 0.14, "purple": 0.18, "red": 0.21, "darkgray": 0.25, "magenta": 0.28, "teal": 0.39,
    "olive": 0.46, "gray": 0.5, "brown": 0.53, "orange": 0.57, "green": 0.72, "lightgray": 0.75, "cyan": 0.79, "pink": 0.8,
    "lime": 0.87, "yellow": 0.93, "white": 1.0}
DARK, LIGHT = 0.6, 0.8
SHOWN_TAGS = frozenset("a abbr b big blockquote body br center cite code dd dfn div dl dt em figcaption figure h1 h2 h3 h4 h5"
                       " h6 hr html i img ins kbd li main mark ol p pre q samp section small span strong sub sup table tbody"
                       " td tfoot th thead tr tt u ul var wbr".split())
SHOWN_ATTRS = frozenset("align alt border cellpadding cellspacing cite colspan data-latex-placement dir height href id lang"
                        " name rel rowspan scope src start target title type valign width".split())   # and ALIGNS
ALIGNS = re.compile(r"""\s*style\s*=\s*(["'])\s*text-align\s*:\s*(?:left|right|center|justify)\s*;?\s*\1""", re.I)

# commands that print a sign, and all commands without an argument that hide nothing: a group after one is plain text
_SIGNS = {**dict.fromkeys(("dots", "ldots", "cdots", "cdot", "to", "colon", "bullet", "textbullet", "rightarrow", "Rightarrow",
                           "implies", "iff", "LaTeX", "TeX", "S", "P", "textbackslash", "textasciitilde", "checkmark", "today"),
                          "="), "textendash": "\u2013", "textemdash": "\u2014"}
BARE = frozenset((*_SIGNS, *("tt ttfamily rm rmfamily sf sffamily bf bfseries md mdseries it itshape sl slshape sc scshape em"
                              " upshape normalfont selectfont tiny scriptsize footnotesize small normalsize large Large LARGE"
                              " huge Huge normalcolor item par noindent indent centering raggedright raggedleft"
                              " arraybackslash quad qquad enspace thinspace space nobreakspace xspace newline newpage"
                              " clearpage cleardoublepage smallskip medskip bigskip hfill vfill strut null hline toprule"
                              " midrule bottomrule addlinespace endfirsthead endhead endfoot endlastfoot protect relax sloppy"
                              " displaystyle textstyle phantomsection"
                              " leavevmode newblock begingroup endgroup bgroup egroup maketitle tableofcontents appendix linewidth"
                              " textwidth columnwidth hsize itemsep parskip parindent parsep topsep tabcolsep").split()))
# commands that print nothing or a number -> number of arguments
_SILENT = {**dict.fromkeys(("label", "ref", "eqref", "pageref", "autoref", "nameref", "cref", "Cref", "index", "vspace", "hspace",
                            "includegraphics", "pagestyle", "thispagestyle", "refstepcounter", "stepcounter"), 1),
           **dict.fromkeys(("setlength", "addtolength", "setcounter", "addtocounter"), 2)}
_TAKES = {**{w: n for w, (n, _) in SHOWN_ARGS.items()}, **dict.fromkeys((*VERBATIM_ARGS, *CITE_NOTES), 1), "mintinline": 2, **_SILENT}
# shown apart from the word before them
_APART = frozenset(("footnote", "footnotetext", "caption", "part", "chapter", "section", "subsection", "subsubsection",
                    "paragraph", "subparagraph", "parbox", "multicolumn", "colorbox", *CITE_NOTES, *_SILENT))
# primitives whose group follows after other tokens: \hbox to 0pt{...}, \def\x#1{...}, \foreach \x in {...}{...}
_EATS = frozenset("hbox vbox vtop setbox sbox savebox write special message def edef gdef xdef toks everypar halign valign"
                  " uppercase lowercase foreach".split())
_GROUPS = {"endgroup": "begingroup", "egroup": "bgroup"}
_LAST = frozenset(("endinput", "enddocument", "stop", "bye", "@@end"))   # nothing after one of these is typeset
# commands after which a text in the same group may not be seen or not be read
FADES = frozenset("transparent nullfont rowcolors blendcolors maskcolors pgfsetcolor pgfsetfillcolor pgfsetfillopacity usefont"
                  " fontfamily fontencoding fontspec addfontfeature addfontfeatures ExplSyntaxOn SaveVerb".split())
# unlisted commands that typeset an argument on its own, so that a color in it does not go on after it, or do not typeset it
LOCAL = frozenset("makebox framebox fcolorbox raisebox rotatebox scalebox resizebox reflectbox adjustbox tcbox marginpar multirow"
                  " makecell thead shortstack centerline textsuperscript textsubscript ensuremath smash phantom hphantom vphantom"
                  " rlap llap sout hyperlink title subtitle author date thanks institute fancyhead fancyfoot lhead chead rhead"
                  " lfoot cfoot rfoot node tikz titleformat endcsname".split())
# what a footnote can stand in; LaTeX loses one in a box, a float, a table or a formula
NOTES_IN = frozenset(("emph textit textbf texttt textsf textrm textsc textsl textup textmd textnormal lean code textcolor href"
                      " hyperref section subsection subsubsection paragraph subparagraph document abstract itemize enumerate"
                      " description quote quotation center flushleft flushright small footnotesize sloppypar samepage theorem"
                      " lemma proposition corollary definition remark example proof axiom question claim conjecture fact"
                      " observation assumption notation principle problem exercise case minipage tcolorbox").split())
_BY_NAMES = frozenset(("csname", "csuse", "UseName", "@nameuse"))   # these execute the command that is named in their argument
# after one of these any character can mean, and any text can show, something else
CODES = ("catcode", "special", "output", "shipout", "aftergroup", "afterassignment", "directlua", "latelua", "luaexec", "pdfliteral",
         "pdfextension", "pdfrender", "pdfcolorstack", "pdfsetmatrix", "pdfmapline", "pdfmapfile", "pdfobj", "pdfannot", "pdfoutline",
         "pdfstartlink", "pdfximage", "pdfxform")
_ENV_ARGS = {**SHOWN_ENVS, **VERBATIM_ENVS}
# what LaTeX typesets through commands of its own with an argument, which a document can define anew
_BUILT = frozenset((*_APART, *VERBATIM_ARGS, "href", "hyperref", *_ENV_ARGS)) - {"document"}
_MATH_ENVS = frozenset("equation align gather multline eqnarray displaymath aligned split cases array".split())
_KEYED = frozenset(("itemize", "enumerate", "description", "tcolorbox", *VERBATIM_ENVS))   # their options are settings
# a command that makes such settings for the whole document -> where they apply
_SETS = {"setlist": ("itemize", "enumerate", "description"), "fvset": ("Verbatim",), "captionsetup": ("caption",),
         **dict.fromkeys(("tcbset", "tcbsetforeverylayer"), ("tcolorbox",)),
         **dict.fromkeys(("lstset", "lstdefinelanguage"), ("lstlisting", "lstinline")),
         **dict.fromkeys(("setminted", "setmintedinline", "usemintedstyle"), ("minted", "mintinline")),
         "newcolumntype": ("tabular", "array", "longtable", "tabularx", "xltabular"),
         "newtheoremstyle": ("theorem", "lemma", "proposition", "corollary", "definition", "remark", "example", "axiom",
                             "question", "claim", "conjecture", "fact", "observation", "assumption", "notation", "principle",
                             "problem", "exercise", "case")}
_WORDS_IN = {"newcolumntype": 2, "newtheoremstyle": 4}   # in the first groups of these stand words, not settings
_GROUNDS = frozenset(("cellcolor", "rowcolor", "columncolor"))   # each colors a whole cell, also what stands before it there

NOTHING = "\u2060"   # stands for each character that shows nothing; _plain() drops it, so what it splits is one word
_INVISIBLE = re.compile("[\u00ad\u200b\u200c\u200d\u2060\ufeff]")
_TURNS = re.compile("[\u202a-\u202e\u2066-\u2069]")   # from here to the end of the paragraph the order can be another one
_GAP = re.compile(r"\n[ \t]*(?:\n[ \t]*)+")           # what separates paragraphs
_PARAGRAPH_END = re.compile(r"\n[ \t]*\n|\Z")
_B = rf"[ \t{NOTHING}]*(?:\n[ \t{NOTHING}]*)?"         # blanks as LaTeX skips them after a command
_BLANKS = re.compile(_B)
# commands that print nothing and do not separate two letters; `{}`, a number or an option after one belongs to it
_JOIN = re.compile(r"\\(?:(?:allowbreak|nolinebreak|linebreak|nobreak|nopagebreak|pagebreak)(?![A-Za-z@])(?:\s*\[[^\]\n]*\])?"
                   r"|discretionary(?:\s*\{[^{}]{0,3}\}){3}|hspace\*?\s*\{\s*[+-]?0*(?:\.0+)?\s*[a-z]+\s*\}"
                   r"|(?:hskip|kern)\s*0*(?:\.0+)?\s*(?:pt|em|ex|cm|mm|in)|penalty\s*-?\d+)(?:\{\}|[ \t]*\n?[ \t]*(?!\s))")
_PRINTS = re.compile(rf"\\text(underscore|quotesingle)(?![A-Za-z@])(?:\{{\}}|{_B})")
_ENTITY = re.compile(r"&(?:#\d{1,7}|#[xX][0-9a-fA-F]{1,6}|[A-Za-z][A-Za-z0-9]*);")

Span = tuple[int, int]


class _Page:
    """A document and what stands at each place of it: in `out` the character a reader sees there, a blank where words
    are kept apart, or NOTHING; in `hidden` whether something hides the place. Marks are only ever added to `hidden`, so
    a place that one reading hides stays hidden whatever else is read there."""

    def __init__(self, text: str) -> None:
        self.t, self.n = text, len(text)
        self.out, self.hidden = list(text), bytearray(len(text))

    def hide(self, a: int, b: int) -> None:
        b = min(b, self.n)
        if a < b:
            self.hidden[a:b] = b"\1" * (b - a)

    def mark(self, a: int, b: int, shows: str = "") -> None:
        """The characters from a to b are marks: together they show nothing, or the character `shows`."""
        if a < b:
            self.out[a:b] = shows.ljust(b - a, NOTHING)

    def turned(self) -> None:
        """Hides what follows a character that turns the direction of writing, up to the end of the paragraph."""
        s = "".join(self.out)
        for m in _TURNS.finditer(s):
            self.hide(m.start(), _end(_PARAGRAPH_END, s, m.start()))

    def shown(self) -> str:
        return "".join(NOTHING if h else c for c, h in zip(self.out, self.hidden))


def _end(what: re.Pattern[str], text: str, at: int) -> int:
    """Where the first match from `at` on starts, else the end of the text."""
    m = what.search(text, at)
    return m.start() if m else len(text)


# ---- LaTeX

_END_NAME = re.compile(r"\\endcsname\s*=?\s*")
_BODY = re.compile(r"\\begin\s*\{document\}")
_NOT_COND = frozenset("iff ifthenelse iftoggle ifbool ifstrequal ifstrempty ifdefempty ifblank ifdef ifundef ifcsdef".split())
_PRIMITIVE = frozenset("if ifcat ifnum ifdim ifodd ifvmode ifhmode ifmmode ifinner ifvoid ifhbox ifvbox ifx ifeof iftrue iffalse"
                       " ifcase ifdefined ifcsname iffontchar unless".split())
_NEW_TRUTH = re.compile(r"\\(?:let|[egx]?def|(?:re)?newcommand)\s*\{?\s*\\if(?:true|false)(?![A-Za-z@])")
# commands that can hide what follows them, or that say what follows them is
_ACTING = FADES | _EATS | _PRIMITIVE | _LAST | _BY_NAMES | frozenset((
    *CODES, *_GROUNDS, "color", "pagecolor", "fontsize", "fi", "else", "or", "begin", "end"))
_LEX = re.compile(r"\\(?P<word>[A-Za-z@]+)|\\.|%[^\n]*(?:\n[ \t]*)?|[{}]", re.S)
_SKIM = re.compile(r"\\([A-Za-z@]+)|\\.|%[^\n]*|[{}]", re.S)
_LET = re.compile(r"\s*\\(?:[A-Za-z@]+|.)\s*=?\s*(?:\\(?:[A-Za-z@]+|.))?")
_NAME = re.compile(r"\s*\\[A-Za-z@]+")
_ENV_NAME = re.compile(r"\s*\{([^{}]*)\}")
_OPTION = r"(?:[ \t]*\[(?:\{(?:[^{}]|\{(?:[^{}]|\{[^{}]*\})*\})*\}|\[[^\[\]]*\]|[^\[\]{}])*\])?"
_IN_ARGUMENT = re.compile(rf"\*?{_OPTION}\s*")
_TOKEN = re.compile(rf"\\(?P<be>begin|end){_B}\{{(?P<env>[^{{}}]*)\}}|\\(?P<word>[A-Za-z@]+)|\\.|[{{}}]|\$\$?", re.S)
_BRACKETS = re.compile(r"\\.|[\[\]{}]|\n[ \t]*\n", re.S)
_OTHER_ARGUMENT = re.compile(rf"{_B}\*|\([^()\n]*\)(?={_B}[\[({{])|{_B}(?:#\d)+(?={_B}\{{)")
_ROUND = re.compile(r"\((?:[^()]|\([^()]*\))*?\)")
_HAS_ARGUMENT = re.compile(r"\*?(?:\[|[ \t]*\{)")
_OVERLAY = re.compile(r"<[^<>\n]*>")
_COMMAND = re.compile(r"\\([A-Za-z@]+)\*?")
_COMMA = re.compile(r",(?![^{}]*\})")
_NEW_LINE = re.compile("\n")
_CODE = re.compile(rf"\\(?:{'|'.join(CODES)})(?![A-Za-z@])(?!\s*\{{\s*papersize)|\^\^")
_HOOK = re.compile(r"\\(?:At(?:Begin|EndPreamble)[A-Za-z]*|(?:After|Before)[A-Z][A-Za-z]*|AddToHook[A-Za-z]*"
                   r"|every(?:par|math|display|[hv]box|cr))(?![A-Za-z@])\s*=?")
_SET_COLOR = re.compile(r"\\color\s*\{([^{}]*)\}")
_LINK_COLOR = re.compile(r"(?<![A-Za-z])(?:all|url|link|cite|file|menu|run)colors?\s*=\s*\{?\s*([^,{}\[\]]*)")
_FILE_COLOR = re.compile(r"(?<![A-Za-z])(?:all|file)colors?\s*=")
_COLORED_LINKS = re.compile(r"colorlinks(?!\s*=\s*\{?\s*false)")
_FILE = re.compile(r"\s*(?:(?:run|file):|[^:#][^:]*\Z)")   # a target of \href that is a file, not an address
_NEW_COLOR = re.compile(r"\\(definecolor|providecolor|colorlet)(?:\s*\[[^\]]*\])?\s*\{([^{}]*)\}(?:\s*\[[^\]]*\])?\s*\{([^{}]*)\}"
                        r"(?:\s*\{([^{}]*)\})?|\\(?:definecolor|providecolor|preparecolor|xdefinecolor)[a-z]*")
# a command that defines, and the name after it: \newcommand{\x}, \def\x, \newenvironment{x}, \csdef{x}
_DEFINES = re.compile(rf"\\(?P<how>[A-Za-z@]+(?:_\w+:\w*)?)\*?(?={_B}(?:\[(?:[^\[\]]|\[[^\[\]]*\])*\]{_B})?(?P<open>\{{?){_B}"
                      rf"(?P<sign>\\?)(?P<name>[A-Za-z@]+|_)\*?{_B}(?P<shut>\}}?))")
_DEFINER = re.compile(r"def|let|new|provide|declare|patch|appto|preto|addto(?:@|$)|command|cmd|environ|theorem|comment|version$|tcolorbox"
                      r"|mdframed|titleformat|^(?:cs|tl)_|^font$", re.I)
_NO_DEFINER = re.compile(r"^newtheorem$|style$|color(?!box)|counter$|cnt$|^new(?:block|length|box|savebox)$", re.I)
_TELLS = frozenset(("newcommand", "renewcommand", "providecommand", "DeclareRobustCommand", "def"))   # see `_own_commands`
_NAMED = r"(?:def|command|commandx|cmd|let(?:cs)?|let(?:ltx)?macro|copy|appto|preto|addto|addto@macro|font(?:family|face)?)$"
_TAKES_NAME, _BEFORE_NAME = re.compile(_NAMED, re.I), re.compile(_NAMED + r"|^(?:re)?new|^(?:provide|declare)", re.I)
_FONT = re.compile(r"(?:|new|DeclareFixed|(?:re)?new(?:font)?|setfont|providefont)(?:font|Font|family|face)$")   # \x is a font then
# commands before a name that does nothing there, and those that give a command that exists another text
_NAMING = re.compile(r"(?:let|[egx]?def|g?appto|g?preto|g@addto@macro|addto|font|(?:re)?new(?:robust)?(?:command|cmd)x?"
                     r"|provide(?:robust)?(?:command|cmd)x?|DeclareRobustCommand|newfont(?:family|face)?|new(?:if|toks|dimen|skip|box"
                     r"|count|length|savebox)|x?(?:appto|preto|patch)cmd|(?:New|Renew|Provide|Declare)(?:Expandable)?DocumentCommand)$")
_CHANGES = re.compile(r"renew|(?:cs)?g?(?:appto|preto)$|x?(?:appto|preto|patch)cmd|g@addto@macro$|addto$", re.I)
# commands whose arguments are the text of a definition
_STORES = re.compile(r"(?:re)?new|provide|declare|x?(?:appto|preto|patch)cmd$|g?(?:appto|preto)$|addto$|g@addto@macro$"
                     r"|.*(?:def|let)$", re.I)
# LaTeX uses these itself
_INNER = frozenset(("descriptionlabel", "makelabel", "UrlFont", "UrlLeft", "UrlRight", "footnoterule", "figurename", "tablename"))
_HOOKED = re.compile(r"\\AddToHook[A-Za-z]*\s*\{(?:cmd|env)/([A-Za-z@]+)")
_BY_NAME = re.compile(r"(?:\s|\*|\\expandafter(?![A-Za-z@]))*\\csname\s*([A-Za-z@]+)")   # after a command that defines
# between the name and the text of a command that the document defines: the number of its arguments, their kinds or marks
_HEAD = re.compile(rf"(?:{_B}\[(?P<count>\d)\](?P<default>{_B}\[[^\[\]]*\])?{_B}|{_B}(?P<marks>(?:#\d)+){NOTHING}*|{_B})\{{")
_KINDS = re.compile(rf"{_B}\{{(?:[mos+\s]|O\{{[^{{}}]*\}})*\}}{_B}\{{")
_LIKE = re.compile(rf"{_B}=?{_B}(\\(?:[A-Za-z@]+|.)|[^\\])", re.S)


def _lightness(model: str, spec: str) -> float | None:
    """How light a color is that is given by numbers, in the models that are read here."""
    parts: list[float] = []
    if model == "HTML" and re.fullmatch(r"[0-9A-Fa-f]{6}", spec):
        parts = [int(spec[k:k + 2], 16) / 255 for k in (0, 2, 4)]
    elif model in ("rgb", "RGB", "gray") and re.fullmatch(r"(?:\s*(?:\d+\.?\d*|\.\d+)\s*(?:,|$))+", spec):
        parts = [float(x) / (255 if model == "RGB" else 1) for x in spec.split(",")] * (3 if model == "gray" else 1)
    return sum(w * x for w, x in zip((0.2126, 0.7152, 0.0722), parts)) if len(parts) == 3 and max(parts) <= 1 else None


def _shows_all(shown: str, count: int) -> bool:
    return all(f"#{k}" in shown for k in range(1, count + 1))


class _Latex(_Page):
    """What LaTeX typesets. `loose` is for Markdown outside a formula, where only a command with an argument is one and
    `%` is a character; `formula` for the inside of a formula. `known` hands down the colors and the commands defined
    anew of the document that the text is a part of."""

    def __init__(self, text: str, known: _Latex | None = None, loose: bool = False, formula: bool = False) -> None:
        super().__init__(text)
        self.source, self.loose = text, loose
        self.letters: dict[int, tuple[int, int, int]] = {}   # what is printed letter by letter -> its text and its end
        self.branches = 0                                     # conditionals around a place whose main branch is typeset
        self.notes: list[Span] = []                           # the texts of footnotes
        self.columns = 0                                      # where the last \\begin{multicols} ends
        self.tables: list[Span] = []                          # the tables around a place, as far as they are not hidden
        self.heading = 0, 0                                   # the last \\paragraph{...}, as long as no text follows it
        self.boxed = bytearray(b"\1" * self.n if formula else self.n)   # the places that lose a footnote
        self.truth: bool = known.truth if known else _NEW_TRUTH.search(text) is None
        if not loose:
            self._lex()
            self.t = "".join(self.out)
            self.out = [" " if c == "~" else c for c in self.out]
        self.close: dict[int, Span] = {}     # start of a group, formula or environment -> start and end of what closes it
        self.brackets: dict[int, int] = {}   # start of [...] -> the position after it
        self.words = {m["word"] for m in _TOKEN.finditer(self.t)}
        self._pairs()
        self.shades: dict[str, float] = known.shades if known else dict(SHADES)
        self.anew: set[str] = known.anew if known else set()   # what the document defines itself, but for what still shows
        self.fades: set[str] = known.fades if known else set()   # its commands after which a text may not be seen
        self.counts: dict[str, int] = known.counts if known else {}   # its commands -> number of their arguments
        self.named: dict[int, str] = {}      # place of a name in a definition, where it does nothing -> the command before it
        self.leaks: set[int] = set()         # arguments of unlisted commands: a color in one can go on after it
        m = _BODY.search(self.t)
        self.body = self.n if known else m.start() if m else 0   # where the text of the document starts
        self._names()
        if known is None:
            self._own_colors()
            self._own_settings()
            self._own_commands()
        if formula:
            self._subscripts(-1, self.n)
        self._read()
        self.turned()

    # ---- first pass: comments, conditionals, text printed letter by letter; the marks go to `out`

    def _lex(self) -> None:
        """Drops each character that is no text and holds no command: comments, the branches of conditionals that are
        not typeset, text printed letter by letter (its places go to `letters`)."""
        s = self.t
        truth = self.truth   # \iftrue and \iffalse have their own meaning
        inside: list[bool] = []                # for each open group whether it is, or is in, the argument of a command
        last, i = -1, 0                        # `last`: the end of a command or argument that an argument may follow
        while (m := _LEX.search(s, i)) is not None:
            a, i = m.span()
            w = m["word"] or ""
            if m[0][0] == "%":
                self.mark(a, i)
            elif m[0] == "{":
                inside.append(any(inside[-1:]) or last >= 0 and _IN_ARGUMENT.fullmatch(s, last, a) is not None)
                last = -1
            elif m[0] == "}":
                last = i if inside and inside.pop() else -1
            elif w in ("let", "newif"):
                k = (_LET if w == "let" else _NAME).match(s, i)
                i = k.end() if k else i
            elif w in ("fi", "else", "or", "unless") or w.startswith("if") and w not in _NOT_COND:
                i = self._conditional(w, a, i, truth)
            elif w in ("begin", "end"):
                i, last = self._raw_environment(a, i) if w == "begin" else i, -1
            elif (w in VERBATIM_ARGS or w == "href") and (p := self._letters(w, i, any(inside[-1:]))):
                grouped = w != "verb" and s[p[0] - 1] == "{"
                self.mark(p[0] - (not grouped), p[1] if grouped else p[2])
                i, last = p[1] if grouped else p[2], -1
                inside += [True] * grouped
                if w != "href":
                    self.letters[a] = p
            elif w:
                last = -1 if w in BARE else i

    def _conditional(self, w: str, a: int, i: int, truth: bool) -> int:
        """Reads the word `w` of a conditional from a to i; returns where to go on. A \\fi without its \\if, and one that
        leaves the group of its \\if, belong to a conditional under another name: what that hides is not known."""
        if w == "fi" or w == "iftrue" and truth:
            if w == "fi" and not self.branches:
                self.hide(0, i)
            self.branches = max(self.branches + (1 if w == "iftrue" else -1), 0)
            self.mark(a, i)
            return i
        if w in ("else", "or") and not self.branches:
            return i
        k = _NAME.match(self.t, i) if w == "unless" else None
        b, end, leaves = self._skip(k.end() if k else i, w == "iffalse" and truth)
        if w == "iffalse" and truth or w in ("else", "or"):
            self.branches += (end == "else") - (w != "iffalse")
        elif not end and w not in _PRIMITIVE and "@" not in w:
            return i   # no conditional, but a command of the document with such a name
        self.mark(a, b, " ")
        if leaves:
            self.hide(a, self.n)
        return b

    def _skip(self, i: int, other: bool) -> tuple[int, str, bool]:
        """Skips from i as TeX does, which reads comments and conditionals but no \\verb: the position after the \\fi (or
        with `other` after the \\else) that ends it, its name, and whether a group around i ends before it; without one
        the end of the text and ""."""
        depth, groups, new, leaves = 0, 0, False, False
        for m in _SKIM.finditer(self.t, i) if self.t.find("\\fi", i) >= 0 else ():
            w = m[1] or ""
            if not depth and (w == "fi" or other and w == "else"):
                return m.end(), w, leaves
            depth += (w.startswith("if") and w not in _NOT_COND and not new) - (w == "fi")
            groups += (m[0] == "{") - (m[0] == "}")
            leaves = leaves or groups < 0
            new = w == "newif"
        return self.n, "", False

    def _raw_environment(self, a: int, i: int) -> int:
        """Drops the content of an environment that is printed or skipped letter by letter, whose \\begin stands at a and
        whose name follows at i; returns where to go on."""
        m = _ENV_NAME.match(self.t, i)
        name = m[1].rstrip("*") if m else ""
        raw = name in ("comment", "filecontents")
        if m is None or not raw and name not in VERBATIM_ENVS:
            return i
        i, end = m.end(), rf"\\end[ \t]*\{{{re.escape(m[1])}\}}"
        e = re.compile(rf"(?m)^{end}[ \t]*$").search(self.t, i) if raw else None   # one with a line of its own first
        e = e or re.compile(end).search(self.t, i)
        if not raw and name != "verbatim":
            h = re.compile(_OPTION + r"(?:[ \t]*\{[^{}]*\})" * VERBATIM_ENVS[name]).match(self.t, i)
            i = h.end() if h else i
        b, after = e.span() if e else (self.n, self.n)
        self.letters[a] = (i, b, after)
        self.mark(i, b)
        return max(i, b)

    def _letters(self, w: str, i: int, inside: bool) -> tuple[int, int, int] | None:
        """For a command that prints its text letter by letter and ends at i: where that text starts and ends, and what
        follows. Within an argument LaTeX has read the text before, so there a `%`, brace or command in it is one."""
        s = self.t
        head = r"\*?[ \t]*" if w == "verb" else _OPTION + (r"[ \t]*\{[^{}\n]*\}" if w == "mintinline" else "")
        m = re.compile(head).match(s, i)
        i = m.end() if m else i
        g = re.compile(r"\s*\{").match(s, i) if w != "verb" else None
        a = b = -1
        if g:
            depth, a = 1, g.end()
            for e in re.compile(r"[{}]|\n[ \t]*\n").finditer(s, a):
                depth += {"{": 1, "}": -1}.get(e[0], -self.n)
                if depth < 1:
                    b = e.start() if depth == 0 else -1
                    break
        elif s[i:i + 1] and (s[i] in "|!+/\"@=:;,.?^-" or w == "verb" and not s[i].isalnum() and not s[i].isspace()):
            a, b = i + 1, s.find(s[i], i + 1)
            b = -1 if "\n" in s[a:b] else b
        return None if b < 0 or inside and re.search(r"[%\\{}]", s[a:b]) else (a, b, b + 1)

    # ---- second pass: which marks belong together

    def _pairs(self) -> None:
        groups: dict[int, int] = {}
        open_: list[int] = []
        for m in _TOKEN.finditer(self.t):
            if m[0] == "{":
                open_.append(m.start())
            elif m[0] == "}" and open_:
                groups[open_.pop()] = m.start()
        ends = set(groups.values())
        stack: list[tuple[int, str]] = []   # the groups (those that end), environments and formulas around a place

        def shut(k: int, a: int, b: int) -> None:
            for start, _ in stack[k + 1:]:
                self.close[start] = a, a
            self.close[stack[k][0]] = a, b
            del stack[k:]

        for m in _TOKEN.finditer(self.t):
            i, j, what = m.start(), m.end(), m[0]
            top = stack[-1][1] if stack else ""
            if m["be"] == "begin" or what == "{" and i in groups or m["word"] in _GROUPS.values():
                stack.append((i, f"\\{m['env']}" if m["be"] else m["word"] or what))
            elif m["be"] or what == "}" and i in ends or m["word"] in _GROUPS:
                k = len(stack) - 1
                want = f"\\{m['env']}" if m["be"] else _GROUPS.get(m["word"], "{")
                while k >= 0 and stack[k][1] != want and stack[k][1] != "{":
                    k -= 1
                if k >= 0 and stack[k][1] == want:
                    shut(k, i, j)
            elif what == "$" and top == "$" or what == "$$" and top in ("$", "$$"):
                shut(len(stack) - 1, i, i + len(top))
                stack += [(i + 1, "$")] * (what != top)
            elif what in ("$", "$$") and top != "$$":
                stack.append((i, what))
        for start, _ in stack:
            self.close[start] = self.n, self.n
        marks: list[int] = []   # open brackets, and -1 for an open group
        for m in _BRACKETS.finditer(self.t):
            if m[0] in "[{":
                marks.append(m.start() if m[0] == "[" else -1)
            elif m[0] == "]" and marks and marks[-1] >= 0:
                self.brackets[marks.pop()] = m.end()
            elif m[0] == "}" or m[0][0] == "\n":
                while marks and marks[-1] >= 0:
                    marks.pop()
                del marks[len(marks) - (m[0] == "}"):]

    def _blank(self, i: int, end: int) -> int:
        m = _BLANKS.match(self.t, i, end)
        return m.end() if m else i

    def _arguments(self, i: int, end: int, most: int = 0) -> tuple[list[Span], list[Span], int]:
        """The [...] and {...} that follow a command at i (their contents) up to `most` groups, and the position after
        them. A star, `(...)` before another one and the parameter text `#1` of a definition belong to them."""
        opts: list[Span] = []
        args: list[Span] = []
        while not most or len(args) < most:
            j = self._blank(i, end)
            c = self.t[j:j + 1] if j < end else ""
            if c == "{":
                k = min(self.close.get(j, (end, end))[0], end)
                args.append((j + 1, k))
                i = min(k + 1, end)
            elif c == "[" and j < self.brackets.get(j, 0) <= end:
                i = self.brackets[j]
                opts.append((j + 1, i - 1))
            elif m := _OTHER_ARGUMENT.match(self.t, i, end):
                i = m.end()
            else:
                break
        return opts, args, i

    # ---- what the document sets itself: colors, settings and definitions

    def _shade(self, name: str) -> float | None:
        """How light the color `name` is, also a mixture such as `red!70!black`; None for one that is not known."""
        parts = [x.strip() for x in name.replace(NOTHING, "").split("!")]
        shade = self.shades.get(parts[0])
        for share, other in zip(parts[1::2], [*parts[2::2], "white"]):
            by = self.shades.get(other)
            if shade is None or by is None or not re.fullmatch(r"\d{1,2}(?:\.\d+)?|100", share):
                return None
            shade = by + (shade - by) * float(share) / 100
        return shade

    def _is(self, kind: str, name: str) -> bool:
        """Whether the color `name` is "dark" or "light"."""
        shade = self._shade(name)
        return shade is not None and (shade <= DARK if kind == "dark" else shade >= LIGHT)

    def _own_colors(self) -> None:
        own: dict[str, float | None] = {}
        for m in _NEW_COLOR.finditer(self.t):
            if not m[1]:   # another way to define colors: none is known
                self.shades.clear()
                return
            name = m[2].strip()
            shade = self._shade(m[3]) if m[1] == "colorlet" else _lightness(m[3].strip(), (m[4] or "").strip())
            own[name] = shade if own.get(name, shade) == shade else None   # a color with two meanings is not known
            self.shades.pop(name, None)
            if (now := own[name]) is not None:
                self.shades[name] = now

    def _plain_setting(self, text: str) -> bool:
        """Whether a setting holds only words, commands of `BARE` and dark colors."""
        rest = _SET_COLOR.sub(lambda m: "" if self._is("dark", m[1]) else m[0], text)
        return "=" not in rest and {m[1] for m in _COMMAND.finditer(rest)} <= BARE

    def _harmless(self, options: str) -> bool:
        """Whether every entry of an option list is in `OPTIONS` with a value of its kind."""
        for entry in _COMMA.split(options.replace(NOTHING, "")):
            key, _, value = (" ".join(x.split()) for x in entry.partition("="))
            kind = OPTIONS.get(key, "") if key else "any"
            color = _SET_COLOR.fullmatch(value)
            if kind in ("dark", "light"):
                ok = self._is(kind, color[1] if color else value)
            else:
                ok = kind == "any" or kind == "plain" and self._plain_setting(value)
            if not ok:
                return False
        return True

    def _own_settings(self) -> None:
        """What the document sets in a way that can hide its content goes to `anew`."""
        for m in re.finditer(rf"\\({'|'.join(_SETS)})(?![A-Za-z@])", self.t):
            check = self._plain_setting if m[1] in _WORDS_IN else self._harmless
            _, args, _ = self._arguments(m.end(), self.n, _WORDS_IN.get(m[1], 1))
            if not args or not all(check(self.t[a:b]) for a, b in args):
                self.anew |= set(_SETS[m[1]])
        if "\\DeclareCaption" in self.t:
            self.anew.add("caption")
        if not all(self._is("dark", m[1]) for m in _LINK_COLOR.finditer(self.t)):
            self.anew |= {"href", "hyperref", "url", "nolinkurl", *CITE_NOTES}
        if _COLORED_LINKS.search(self.t) and not _FILE_COLOR.search(self.t):   # hyperref prints links to files in cyan then
            self.anew.add("href to a file")

    def _names(self) -> None:
        """Finds the names in definitions, each of which does nothing at its place."""
        for m in _DEFINES.finditer(self.t):
            if m["sign"] and _NAMING.match(m["how"]):
                self.named[m.start("sign")] = m["how"]
                if m["how"] == "let" and (k := _LIKE.match(self.t, m.end("shut"))):
                    self.named[k.start(1)] = "let"

    def _own_commands(self) -> None:
        """Each listed command and environment that the document defines goes to `anew`, except a command of one argument
        whose text shows `#1` and a group after it, and an environment declared by \\newtheorem; each command goes to
        `fades` whose own text hides what follows it, or whose arguments have another form than groups and options."""
        t = self.t
        named = set(_HOOKED.findall(t))
        texts: list[tuple[str, str]] = []    # commands that have to show `#1`, or an underscore
        again: list[tuple[int, str]] = []    # the place and the text of each definition of a command that LaTeX may use itself
        first: set[str] = set()              # the commands that the document has defined so far
        others: list[tuple[str, str]] = []   # every command and its text, and under the name "" the texts of hooks
        past = 0
        for m in _HOOK.finditer(t):
            if m.start() >= past:   # one inside another is read with that one
                for a, past in self._arguments(m.end(), self.n)[1]:
                    others.append(("", t[a:past]))
        for m in _DEFINES.finditer(t):
            how, name, j = m["how"], m["name"], m.end("shut")
            if not _DEFINER.search(how) or _NO_DEFINER.search(how) or how in BARE:
                continue
            if name in ("csname", "expandafter"):   # \expandafter\def\csname x\endcsname
                named |= {x[1] for x in (_BY_NAME.match(t, m.start("sign")),) if x}
                continue
            # {x} or {\x}, or \x, which before a group is a name only after a command that takes a name so
            if not (m["shut"] if m["open"] else m["sign"] and (t[j:j + 1] != "{" or _BEFORE_NAME.search(how))):
                continue
            k = (_LIKE if how.endswith("let") else _KINDS if "Document" in how else _HEAD).match(t, j)
            text = "" if k is None else k[1] if how.endswith("let") else t[k.end():self.close.get(k.end() - 1, (0, 0))[0]]
            text = f"\\{text}" if how.endswith("letcs") else text
            count = 0
            if k is not None:
                count = (self.counts.get(k[1][1:], 0) if k.re is _LIKE else k[0].count("m") if k.re is _KINDS
                         else int(k["count"] or 0) - bool(k["default"]) + len(k["marks"] or "") // 2)
                self.counts[name] = max(count, self.counts.get(name, 0), 0 if _TAKES_NAME.search(how) else 1)
            if name == "_" or (k and SHOWN_ARGS.get(name) == (1, 0) and how in _TELLS and not k["default"]
                               and "1" in (k["count"], (k["marks"] or "")[1:])):
                texts.append((name, text))
            else:
                self.anew |= {name, name.removeprefix("end")}
            if _TAKES_NAME.search(how):
                self.fades |= {name} if k is None or _FONT.match(how) else set()
                others.append((name, text))
                inner = "@" in name or name in _INNER
                if (inner or name in BARE or _CHANGES.match(how) and name not in first) and text != "\\color":
                    again.append((m.start(), text))
                if inner and (k is None or how == "let" or not _shows_all(self._alone(text), count)):
                    self.anew |= _BUILT
                first.add(name)
        self.anew |= {x for name in named for x in (name, name.removeprefix("end"))}
        self.fades |= named
        lost = {""}
        while lost:   # a definition can use another command of the document
            lost = {name for name, text in texts if name not in self.anew
                    and not re.search("_.*x$" if name == "_" else "#1.*x$", self._alone(text + "{x}"), re.S)}
            self.anew |= lost
            others.reverse()   # so that a chain of definitions needs few rounds in either order
            new = {name for name, text in others if name not in self.fades and self._alone(text + "{} x")[-1:] != "x"}
            self.fades |= new
            lost |= new
        found = True
        while found:   # a command without an argument whose text ends with one that takes what follows
            others.reverse()
            found = False
            for name, text in others:
                if self.counts.get(name) == 0 and self._alone(text + " x")[-1:] != "x":
                    self.counts[name], found = 1, True
        if "" in self.fades:   # a hook works from its place on
            self.hide(_end(_HOOK, t, 0), self.n)
        for at, text in again:
            if self._alone(text + "{} x")[-1:] != "x":
                self.hide(at, self.n)
                break

    def _alone(self, text: str) -> str:
        """What is shown of a text of this document that stands alone."""
        return _Latex(text, self).shown().replace(NOTHING, "")

    # ---- third pass: what each command and environment shows

    def _read(self) -> None:
        t, at, past = self.t, 0, 0
        # around a place: where each ends, 1 as long as it showed nothing, and where a declaration in it ends
        groups = [[self.n, 0, self.n]]
        for m in _TOKEN.finditer(t):
            i, j = m.span()
            if i < past:   # in the options and arguments of an environment
                continue
            if groups[-1][1] and any(c > " " and c != NOTHING and not h for c, h in zip(self.out[at:i], self.hidden[at:i])):
                groups[-1][1] = 0
            while len(groups) > 1 and i >= groups[-1][0]:
                opening = groups.pop()[1]
                groups[-1][1] &= opening
            at, end = j, groups[-1][0]
            if m["be"] == "begin":
                name = m["env"].replace(NOTHING, "")
                at = past = self._environment(name, i, j, end)
                b = min(self.close[i][0], end)
                groups.append([b, int(name != "document" and name.rstrip("*") not in _MATH_ENVS), b])
            elif m["be"]:
                self.mark(i, j, " ")
                if m["env"] == "document":
                    self.hide(i, self.n)
            elif m["word"] in _GROUPS.values() and not self.loose:
                self.mark(i, j)
                groups.append([min(self.close[i][0], end), 1, min(self.close[i][0], end)])
            elif m["word"] in _BY_NAMES:
                self._by_name(m["word"], i, j, groups[-1])
            elif i in self.named and self.named[i] not in self.anew:
                self.mark(i, j)
            elif m["word"]:
                reach = groups[-1][2]
                groups += [[b, 1, reach if a - 1 in self.leaks else b] for a, b in reversed(self._command(m["word"], i, j, groups[-1]))]
            elif m[0][0] == "\\":
                self._escaped(i, end)
            elif not self.loose:
                if self.out[i] != " ":
                    self.mark(i, j)
                k = i if i in self.close else i + 1
                if m[0] != "}" and k in self.close and k < j:
                    if m[0] != "{":
                        self._subscripts(k, self.close[k][0])
                        self._box(k, self.close[k][0])
                    b = min(self.close[k][0], end)
                    groups.append([b, int(m[0] == "{"), groups[-1][2] if k in self.leaks else b])
        self.hide(_end(_CODE, t, 0), self.n)
        for a, b in self.notes:
            if self.boxed[a - 1]:   # at its opening brace: a footnote in it is lost as well
                self.hide(a, b)

    def _box(self, a: int, b: int) -> None:
        if a < b:
            self.boxed[a:b] = b"\1" * (b - a)

    def _recolor(self, i: int) -> None:
        """Hides the heading of a \\paragraph if no text stands between it and i, where something not known, or a color,
        begins: LaTeX typesets such a heading only with the first text after it, in the color and the box of that text."""
        a, b = self.heading
        if a < b and not any(c > " " and c != NOTHING and not h for c, h in zip(self.out[b:i], self.hidden[b:i])):
            self.hide(a, b)
        self.heading = 0, 0

    def _table(self, i: int, whole: bool) -> None:
        """Hides the tables around i, or only what stands in them before i."""
        around = [(a, b, b if whole else i) for a, b in self.tables if b > i]
        for a, _, j in around:
            self.hide(a, j)
        self.tables = [(j, b) for _, b, j in around]

    def _environment(self, name: str, i: int, j: int, end: int) -> int:
        """Reads the \\begin{name} from i to j and hides what is not shown of it; returns where to go on."""
        a, b = (min(x, end) for x in self.close[i])
        self.mark(i, j, " ")
        base, start = name.rstrip("*"), j
        groups = _ENV_ARGS.get(base, -1) + (name == "tabular*")
        ok = base in _ENV_ARGS and base not in self.anew and not (name in ("figure", "table") and i < self.columns)
        while ok:
            k = self._blank(j, a)
            c = self.t[k:k + 1] if k < a else ""
            if c == "[" and k < self.brackets.get(k, 0) <= a:
                j = self.brackets[k]
                ok = base not in _KEYED or self._harmless(self.t[k + 1:j - 1])
            elif c == "{" and groups:
                groups -= 1
                j = min(self.close.get(k, (a, a))[0] + 1, a)
                ok = self._plain_setting(self.t[k + 1:j - 1])
            else:
                ok = not _OVERLAY.match(self.t, k, a)
                break
        if ok and base in VERBATIM_ENVS:
            at, last, _ = self.letters.get(i, (a, a, a))
            if base != "verbatim":   # the text starts on the next line
                at = self.source.find("\n", at, last) if "\n" in self.source[at:last] else last
            self.out[at:last] = self.source[at:last]
        self.hide(start, j if ok else b)
        if not ok:
            self._recolor(i)
        if name == "document":
            self.hide(0, i)
        if base == "multicols":
            self.columns = max(self.columns, a)
        if base in _SETS["newcolumntype"]:
            self.tables.append((j, a))
        if base in _MATH_ENVS:
            self._subscripts(j, a)
        if base not in NOTES_IN:
            self._box(j, a)
        return j

    def _by_name(self, w: str, i: int, j: int, group: list[int]) -> None:
        """Reads \\csname x\\endcsname, \\csuse{x} and the like: hides the name and, unless it is the one in a definition, what
        belongs to a command that is not listed, or the rest of the group if \\x can be a command that hides what follows."""
        t, end = self.t, group[0]
        if w == "csname":
            m = _END_NAME.search(t, j, end)
            name, after = (t[j:m.start()], m.end()) if m else ("", end)
        else:
            _, args, after = self._arguments(j, end, 1)
            name = t[slice(*args[0])] if args else ""
        self.mark(i, j, " ")
        self.hide(j, after)
        known, part, _ = name.replace(NOTHING, "").strip().partition("#")
        if i in self.named and self.named[i] not in self.anew:
            if t.startswith("\\csname", after):   # \let\csname a\endcsname\csname b\endcsname
                self.named[after] = self.named[i]
        elif not known or "\\" in name or any(x.startswith(known) if part else x == known for x in _ACTING | self.fades):
            self.hide(j, group[2])
            self._table(i, True)
        else:
            self._unlisted("", after, group, True)

    def _command(self, w: str, i: int, j: int, group: list[int]) -> list[Span]:
        """Reads the command `w` from i to j; `group` is the innermost group around it. Returns the [...] after it."""
        t, end, own = self.t, group[0], w in self.anew
        if self.loose and not _HAS_ARGUMENT.match(t, j):
            return []
        if not own and (m := _PRINTS.match(t, i) or _JOIN.match(t, i, end)):
            self.mark(i, m.end(), {"underscore": "_", "quotesingle": "'"}[m[1]] if m.re is _PRINTS else "")
            return []
        self.mark(i, j, " " if own else _SIGNS.get(w, " "))
        if f"end{w}" in self.words and w != "input":   # \comment ... \endcomment
            self.hide(j, t.find(f"\\end{w}", j, end))
        if w in ("kill", "endhead", "endfoot"):   # what stands before one of these is on no page, or on another one
            self._table(i, False)
        opts, args, after = self._arguments(j, end, 1)
        first = t[slice(*args[0])].strip() if args and not opts and not own else ""
        if w in _LAST or w == "pagecolor" and not self._is("light", first):
            self.hide(0 if w == "pagecolor" else i, self.n)
        elif _OVERLAY.match(t, j) or self._acts(w, first) or not own and "@" in w.strip("@") and i >= self.body:
            self.hide(j, group[2])
            self._recolor(i)
            if w in _GROUNDS or w in self.fades:
                self._table(i, True)
        elif w in _GROUNDS or w in ("color", "pagecolor", "fontsize"):
            self.hide(j, after)
            opts += args[1:]
        elif w in BARE and not own:
            group[1] &= w not in ("item", "par")
            if w == "item" and (k := self._blank(j, end)) in self.brackets:   # its label is a box, where listings fail
                self._box(k, self.brackets[k])
                for m in re.compile(r"\\lstinline").finditer(t, k, self.brackets[k]):
                    self.hide(m.start(), self.letters.get(m.start(), (0, 0, 0))[2])
            return []
        elif w in _EATS or w == "tikz" and not args:
            after = j
            while after < end and t[after] != (";" if w == "tikz" else "{"):   # \tikz \node at (0,0) {...} node {...};
                after = self.close[after][0] + 1 if after in self.close and t[after] == "{" else after + 1
            if w in ("uppercase", "lowercase"):
                self.leaks.add(after)
            if w != "tikz":
                known = "\\bgroup" not in t[j:after]
                after = self._arguments(self.close.get(after, (end, end))[0] + 1, end)[2] if known else group[2]
            self.hide(j, after)
            self._recolor(i)
        elif own or w not in _TAKES or not self._listed(w, i, j, end):
            self._unlisted(w, j, group, own or w not in _TAKES)
        return opts

    def _acts(self, w: str, first: str) -> bool:
        """Whether `w` with the first argument `first` can hide what follows in its group."""
        if w == "fontsize":
            return not re.fullmatch(r"(?:[4-9]|[1-9]\d)(?:\.\d*)?(?:pt)?", first)
        return (w in FADES or w in self.fades or w == "color" and not self._is("dark", first)
                or w in _GROUNDS and not self._is("light", first))

    def _listed(self, w: str, i: int, j: int, end: int) -> bool:
        """Hides what a listed command does not print; False when it has too few arguments."""
        t = self.t
        opts, args, after = self._arguments(j, end, _TAKES[w])
        parts: list[Span] = []
        if i in self.letters:
            a, b, after = self.letters[i]
            self.out[a:b] = self.source[a:b]
            if all(self._harmless(t[c:d]) for c, d in opts if d < a):
                parts = [(a, b)]
        elif w in VERBATIM_ARGS and not self.loose:   # its text does not end
            after = end
        elif len(args) < _TAKES[w]:
            return False
        elif w in CITE_NOTES:
            parts = opts
        elif (w == "textcolor" and (opts or not self._is("dark", t[slice(*args[0])])) or w == "hyperref" and not opts
              or w == "multicolumn" and not self._plain_setting(t[slice(*args[1])])
              or w == "href" and "href to a file" in self.anew and _FILE.match(self.source[slice(*args[0])])):
            pass
        elif w in VERBATIM_ARGS:
            parts = args[-1:] if all(self._harmless(t[c:d]) for c, d in opts) else []
        elif w not in _SILENT and (w != "colorbox" or not opts and self._is("light", t[slice(*args[0])])):
            parts = [args[SHOWN_ARGS[w][1]]]
        if w in ("footnote", "footnotetext"):
            self.notes += parts
        elif w in ("paragraph", "subparagraph") and parts:
            self.heading = parts[0]
        gap = " " if w in _APART else ""
        self.mark(i, j, gap)
        for a, b in parts:
            if w not in NOTES_IN:
                self._box(a, b)
            self.hide(j, a)
            self.mark(b, b + 1, gap)
            j = b + 1
        self.hide(j, after)
        return True

    def _unlisted(self, w: str, j: int, group: list[int], unknown: bool) -> None:
        """Hides what may belong to a command that is not listed (`unknown`), or to a listed one with too few groups."""
        end = group[0]
        opts, args, after = self._arguments(j, end)
        if unknown and not self.loose and self.t[after:after + 1] in ("|", "+", "!"):   # \cmd{a}|b|
            after = max(self.t.find(self.t[after], after + 1, min(end, _end(_NEW_LINE, self.t, after))) + 1, after)
        self.hide(j, after)
        self._recolor(j)
        leaks = unknown and (w not in LOCAL or w in self.anew) and not _STORES.match(w)
        self.leaks |= {a - 1 for a, _ in (*opts, *args)} if leaks else set()
        if unknown and group[1] and not _DEFINER.search(w):
            self.hide(j, end)
        missing = 0 if self.loose else (self.counts.get(w, 1) if unknown else _TAKES[w]) - len(args)
        while missing > 0:
            k = self._blank(after, end)
            m = _COMMAND.match(self.t, k, end)
            missing -= 1
            if m and m[1] not in ("begin", "end", "item", "par"):
                opts, args, after = self._arguments(m.end(), end)
                after = after if m[1] != "bgroup" else end
                missing -= 0 if unknown else len(args)   # \setlength\x{1pt}
                self.leaks |= {a - 1 for a, _ in (*opts, *args)} if leaks else set()
            elif k < end and self.t[k] not in "\\$&":
                m = _ROUND.match(self.t, k, end)
                after = m.end() if m else k + 1
            self.hide(k, after)

    def _escaped(self, i: int, end: int) -> None:
        c = self.t[i + 1]
        if self.loose:
            return
        self.mark(i, i + 2, "" if c in "-/" else c if c in "_%&#$" and c not in self.anew else " ")
        if c == "\\":
            k = self._blank(i + 2 + (self.t[i + 2:i + 3] == "*"), end)
            self.hide(k, min(self.brackets.get(k, 0), end))
        elif c in "([":
            k = self.t.find("\\)" if c == "(" else "\\]", i, end)
            self._subscripts(i, k if k >= 0 else end)
            self._box(i, k if k >= 0 else end)

    def _subscripts(self, a: int, b: int) -> None:
        """In a formula `_` makes a subscript, only `\\_` is the character."""
        while (a := self.t.find("_", a + 1, b)) >= 0:
            if self.t[a - 1:a] != "\\":
                self.out[a] = " "


# ---- Markdown

_NOTE_HEAD = r"\[\^[^\] \t\r\n]+\]:"   # how a footnote starts, with its label
_LEAD = rf"(?:[ \t>]|(?:[-*+]|\d+[.)])(?=[ \t])|{_NOTE_HEAD})*"   # the marks of quotes, lists and notes before the text of a line
_MARGIN, _LISTED = re.compile(_LEAD), re.compile(r"[^\s>]")
_LINE = re.compile(r"[^\n]*\n|[^\n]+")
_FENCE = re.compile(rf"(?P<lead>{_LEAD})(?P<marks>`{{3,}}|~{{3,}})(?P<word>[^\n]*)")
_RENDERED = frozenset(("math", "mermaid", "geojson", "topojson", "stl"))   # fenced, but not shown as code
_HTML_LINE = re.compile(rf"{_LEAD}(?=<[A-Za-z/!?])")
# how a block of HTML starts -> what is in its last line; all others end at a blank line
_HTML_ENDS = [(re.compile(a, re.I), re.compile(b, re.I)) for a, b in (
    (r"<(?:pre|script|style|textarea)(?=[\s>]|$)", r"</(?:pre|script|style|textarea)>"), ("<!--", "-->"), (r"<\?", r"\?>"),
    (r"<!\[CDATA\[", r"\]\]>"), ("<![a-z]", ">"), ("", r"^\s*$"))]
# a line that starts a block of the last kind: with one of these tags, or with a tag alone on it, but not in a paragraph
_BLOCK_TAG = re.compile(r"</?(?:address|article|aside|base|basefont|blockquote|body|caption|center|col|colgroup|dd|details|dialog"
                        r"|dir|div|dl|dt|fieldset|figcaption|figure|footer|form|frame|frameset|h[1-6]|head|header|hr|html|iframe"
                        r"|legend|li|link|main|menu|menuitem|nav|noframes|ol|optgroup|option|p|param|search|section|source"
                        r"|summary|table|tbody|td|tfoot|th|thead|title|tr|track|ul)(?=[\s>]|/>|$)"
                        r"|(?P<alone><[a-z][a-z0-9-]*(?:\s+[a-z_:][a-z0-9_:.-]*(?:\s*=\s*(?:\"[^\"]*\"|'[^']*'"
                        r"|[^\s\"'=<>`]+))?)*\s*/?>\s*$"
                        r"|</[a-z][a-z0-9-]*\s*>\s*$)", re.I)
_ESCAPED = re.compile(r"\\[!-/:-@\[-`{-~]")
_CODE_MARK = re.compile(_ESCAPED.pattern + r"|`+|<[A-Za-z/!?]")
_SPAN = r"(?<!`)(?P<ticks>`+)(?!`)(?:(?!\n[ \t]*\n).)*?(?<!`)(?P=ticks)(?!`)"
_SPANS, _SPANS_OR_TAGS = re.compile(_SPAN, re.S), re.compile(rf"\\.|<!--.*?-->|<[^<>]*>|{_SPAN}", re.S)
_INDENTED = re.compile(r"\n[ \t]*\n(?:(?: {4}|[ ]{0,3}\t)[^\n]*(?:\n|\Z))+")
_NO_TEXT = re.compile(r"<!--|<\?|<!\[CDATA\[|<!|</(?![A-Za-z])")   # comments and the like
_NO_TEXT_ENDS = {"<?": re.compile(r"\?>"), "<![CDATA[": re.compile(r"\]\]>")}
_COMMENT_ENDS = re.compile(r"--(?P<early>!?)>")   # browsers end a comment at `--!>` too, others do not: it hides up to `-->`
_ANY_END = re.compile(">")
_INTERRUPTS = re.compile(r"[ \t]*(?:[-+*>#|=:<]|\d+[.)]|`{3}|~{3})")   # what can end a paragraph without a blank line
_TAG = re.compile(r"<(/?)([A-Za-z][^\s/<>]*)")
_TAG_END = re.compile(r"((?:\"[^\"]*\"|'[^']*'|[^\"'>\n]|\n(?![ \t]*\n))*)>")
_ATTRIBUTE = re.compile(r"\s+([A-Za-z_:@][\w:.@-]*)(?:\s*=\s*(?:\"[^\"]*\"|'[^']*'|[^\s\"'=<>`]+))?")
_ATTRIBUTES = re.compile(rf"(?:{_ATTRIBUTE.pattern})*\s*/?")
_VOID = frozenset("area br embed hr img input param source track wbr".split())
_SEPARATES = frozenset("br hr p div li td th tr table ul ol dl dt dd blockquote pre h1 h2 h3 h4 h5 h6 section".split())
# elements whose content is not a plain text: a tag in one of them closes nothing outside, and without its end it goes on
_CLOSED = frozenset("applet audio canvas datalist del details dialog head iframe marquee math meter noembed noframes noscript"
                    " object option progress rp s script select strike style svg template textarea title video xmp".split())
# elements that a browser closes from anywhere in the same cell; it passes over the closing tag of another in one of them ...
_BLOCKS = frozenset("address article aside center dd details dialog dir div dl dt fieldset figcaption figure footer header hgroup"
                    " main menu nav p pre search section summary table tbody td tfoot th thead tr".split())
# ... or of these, of which Markdown makes some itself
_SPECIAL = _BLOCKS | frozenset("applet blockquote body button form h1 h2 h3 h4 h5 h6 head html iframe li listing marquee noembed"
                               " noframes noscript object ol script select style template textarea title ul xmp".split())
_MADE = frozenset("blockquote em li ol strong ul".split())
_WHOLE = frozenset(("body", "html", "frameset", "plaintext"))   # what one of these hides can be the whole document
_TARGET = re.compile(r"\(\s*(?:<[^<>\n]*>|(?:\\.|[^()\\\s]|\((?:\\.|[^()\\\s])*\))*)"
                     r"(?:\s+(?:\"(?:\\.|[^\"\\])*\"|'(?:\\.|[^'\\])*'|\((?:\\.|[^()\\])*\)))?\s*\)", re.S)
_NO_GAP = r"(?!\n[ \t]*\n)"
_ESC = r"\\(?:[^\n]|(?=\n))"   # a backslash with the character it belongs to
_LINK_DEF = re.compile(rf"(?m)^{_LEAD}\*?(?!{_NOTE_HEAD})\[(?:{_ESC}|[^\[\]\\])+\]:(?:[ \t]*\n[ \t>]*)?"
                       rf"(?:[ \t]*(?:<(?:{_ESC}|[^<>\n\\])*>|\S+))?(?:[ \t]*(?:\n[ \t>]*)?(?:"
                       rf"\"(?:{_ESC}|{_NO_GAP}[^\"\\])*\"|'(?:{_ESC}|{_NO_GAP}[^'\\])*'|\((?:{_ESC}|{_NO_GAP}[^()\\])*\)))?[^\n]*")
_NOTE_MARK = re.compile(r"\[\^([^\] \t\r\n]+)\]:?")
_NEXT_NOTE = re.compile(rf"(?: {{0,3}}(?:>|[-*+](?= )))* {{0,3}}{_NOTE_HEAD}")   # a line that is no part of the note before it
_GOES_ON = re.compile(r"[ \t]*(?: {4}|\t)")                                # a line that can be one after a blank line
_DEFINED = re.compile(r"\[([^\[\]]*)\]:")
_ADDRESS = re.compile(r"(?:www\.|://)[^\s<]*", re.IGNORECASE)
_FORMULA = re.compile(r"\$\$([^$]+)\$\$|\$(?![\s$])([^$]*[^\s$])\$|\$([^\s$])\$")
_DEFINES_HERE = re.compile(r"\\(?:(?:re|provide)?newcommand|[egx]?def|let|providecommand|(?:define|provide)color|colorlet)(?![A-Za-z])")
_TILDES, _PARTS = re.compile("~+"), re.compile(r"[*~\[\]\n]|(?<![A-Za-z0-9])_|_(?![A-Za-z0-9])")
_DIALECT = re.compile(r"\{%-?\s*comment.*?endcomment\s*-?%\}|\{\{.*?\}\}|\{%.*?%\}|\{[#.:][^{}\n]*\}|%%[^\n]*?%%", re.S)
_FRONT = re.compile(r"(---|\+\+\+)[ \t]*\n.*?\n(?:\1|\.\.\.)[ \t]*(?:\n|\Z)", re.S)
_BAR = re.compile(r"(?<!\\)\|")
_UNDER_HEADER = re.compile(r"[ \t>]*\|?[ \t]*:?-+:?[ \t]*(?:\|[ \t]*:?-+:?[ \t]*)*\|?[ \t]*\n?")


def _keeps(margin: str, line: str) -> bool:
    """Whether a line goes on in the list or quotation of a line that starts with `margin`."""
    return line.startswith(margin) or not line.strip() and ">" not in margin


def _partners(text: str, pair: str, skip: str) -> dict[int, int]:
    """For each bracket that opens the position after the one that closes it in the same paragraph; `skip` is a pattern
    of texts whose brackets do not count."""
    found: dict[int, int] = {}
    open_: list[int] = []
    for m in re.compile(rf"{skip}|[{re.escape(pair)}]|\n[ \t]*\n", re.S).finditer(text):
        if m[0] == pair[0]:
            open_.append(m.start())
        elif m[0] == pair[1] and open_:
            found[open_.pop()] = m.end()
        elif m[0][0] == "\n":
            open_.clear()
    return found


def _matching(text: str, name: str, at: int) -> int:
    """Where the tag starts that closes an element `name` whose content starts at `at`."""
    depth = 1
    for m in re.compile(rf"<(/?){name}\b", re.I).finditer(text, at):
        depth += -1 if m[1] else 1
        if not depth:
            return m.start()
    return len(text)


class _Markdown(_Page):
    """What a rendered Markdown document shows. Every mark that can hide a text is looked for on its own, in the text
    without the code that is certain, and all of them count: which one starts first can then not matter."""

    def __init__(self, text: str) -> None:
        super().__init__(text)
        self.nested: list[Span] = []   # fenced blocks in lists, quotes and HTML, as they read if nothing else ends them
        # for each place a number for the block of HTML that its line is in, where Markdown has no meaning: below 0 if that
        # is not certain, and 0 for none
        self.raw = [0] * self.n
        self.cell = [0] * self.n       # a number for the cell of a table that a place is in, 0 for none
        self.plain = bytearray(self.n)  # the lines in which each character is certainly in code or not, and none in HTML
        self.endless = False            # a comment or an element that is not shown goes on to the end of the page
        self.rest, self.blocks = self._code()
        self._links()
        self._tables()
        self._tags()
        self._latex()
        self._marks()
        self._notes()

    def _code(self) -> tuple[str, str]:
        """The text with NOTHING in place of the code in which no mark can count: fenced blocks that start at the margin
        and code spans within a line. Once it is open whether a line is code, no later block is certain. After a tag or a
        code span that goes on in the next line, a span is certain if it is one with and without a look at the tags.
        The second text has NOTHING only in place of the blocks, for the marks at the start of a line: what they start is
        settled before a code span or an escape is read."""
        t, rest, blocks, front = self.t, list(self.t), list(self.t), _FRONT.match(self.t)
        self.hide(0, front.end() if front else 0)
        kinds: list[re.Pattern[str]] = []      # what ends the blocks of HTML that can be around a line, the likely one first
        block, margin = 0, ""                  # as in `raw`, and how the lines of that block start
        sure, tidy, fence, rendered = not (front and re.search("```|~~~", front[0])), True, "", False
        inner = ("", 0)                        # a fence that is not certain, and where its content starts
        lines = bytearray(self.n)              # the lines after such a tag or span
        free = True                            # no paragraph can go on in the line
        for line in _LINE.finditer(t, front.end() if front else 0):
            (a, b), s = line.span(), line[0]
            f = _FENCE.match(s)
            if block and not _keeps(margin, s):   # the list or quotation around the block ends here
                block, margin = -a - 1, ""
            if not fence and (h := _HTML_LINE.match(s)):
                at, tidy = h.end(), False
                kind = next(end for start, end in _HTML_ENDS if start.match(s, at))
                tag = _BLOCK_TAG.match(s, at) if kind is _HTML_ENDS[-1][1] else None
                if not block and (tag or kind is not _HTML_ENDS[-1][1]):
                    certain = "\t" not in s[:at] and "    " not in s[:at] and (
                        free or not s[:at].strip(" >") and not (tag and tag["alone"]))
                    block, margin, kinds = (a + at + 1) * (1 if certain else -1), _LISTED.sub(" ", s[:at]), []
                kinds += [kind] * (kind not in kinds)
            self.raw[a:b] = [block] * (b - a)
            free = not s.strip()
            if fence:
                if f and len(f["lead"]) < 4 and not f["lead"].strip(" ") and f["marks"].startswith(fence) and not f["word"].strip():
                    fence = ""
                    self.mark(a, b, " ")
                elif rendered:
                    self.hide(a, b)
                rest[a:b] = blocks[a:b] = re.sub("[^\n]", NOTHING, s)
                continue
            if f and not ("`" in f["marks"] and "`" in f["word"]):
                self.mark(a + f.start("marks"), a + f.end(), " ")
                self.hide(a + f.start("word"), a + f.end())
                word = f["word"].strip()
                rendered = word.split(" ")[0].lower() in _RENDERED or word[:1] == "{" and "=" in word
                sure = sure and not kinds and not f["lead"]
                if sure:
                    fence = f["marks"]
                    rest[a:b] = blocks[a:b] = re.sub("[^\n]", NOTHING, s)
                elif rendered:
                    self.hide(b, _end(re.compile(r"(?m)^[ \t>]*(?:```|~~~)"), t, b))
                if inner[0] and f["marks"].startswith(inner[0]) and not word:
                    self.nested.append((inner[1], a))
                    inner = "", 0
                elif not sure and not inner[0]:
                    inner = f["marks"], b
            elif not kinds:
                tidy = free or tidy and self._spans(a, b, rest)
                lines[a:b] = (b"\0" if tidy else b"\1") * (b - a)
                lead = _MARGIN.match(s)
                if tidy and sure and lead and "\t" not in lead[0] and "    " not in lead[0]:   # else it can be indented code
                    self.plain[a:b] = b"\1" * (b - a)
            if kinds:
                left = [k for k in kinds if not k.search(s)]
                if not left:
                    tidy, block = free, 0
                elif left[0] is not kinds[0]:   # the likely block ends, one that can have started in it goes on
                    block = -a - 1
                kinds = left
        if inner[0]:
            self.nested.append((inner[1], self.n))
        text = "".join(rest)
        spans, within = set[Span](), bytearray(self.n)
        for m in _SPANS.finditer(text):
            spans.add(m.span())
            within[m.start():m.end()] = b"\1" * len(m[0])
        for m in _SPANS_OR_TAGS.finditer(text):
            (a, b), k = m.span(), len(m["ticks"] or "")
            if not lines[a] or not (_ESCAPED.match(m[0]) and not within[a] or k and (a, b) in spans
                                    and not re.search(r"[|$\n]", t[max(a - 1, 0):b])):
                continue
            self.mark(a, a + (k or 1))
            self.mark(b - k, b)
            rest[a:b] = NOTHING * (b - a)
        return "".join(rest), "".join(blocks)

    def _spans(self, i: int, end: int, rest: list[str]) -> bool:
        """Drops the code spans and escaped characters of a line from `rest`; False from where a reading is open."""
        t = self.t
        while m := _CODE_MARK.search(t, i, end):
            a, i = m.span()
            if m[0][0] == "\\":
                self.mark(a, a + 1)
            elif m[0][0] == "<":
                return False
            else:
                k = re.compile(rf"(?<!`)`{{{i - a}}}(?!`)").search(t, i, end)
                if k is None or re.search(r"[|$]", t[max(a - 1, 0):k.start()]):
                    return False
                self.mark(a, i)
                self.mark(k.start(), k.end())
                i = k.end()
            rest[a:i] = NOTHING * (i - a)
        return True

    def _links(self) -> None:
        t = self.rest
        ways = (r"\\.", rf"\\.|{_SPAN}|<[^<>]*>", r"\\.|\"[^\"]*\"")
        square, round_ = ([_partners(t, pair, skip) for skip in ways] for pair in ("[]", "()"))
        for m in re.finditer(r"\](?=[(\[])|!(?=\[)", t):   # a target, or the description of an image
            i = m.end()
            e = _TARGET.match(t, i)
            self.hide(m.start() + (m[0] == "]"), max([e.end() if e else i, *(p.get(i, i) for p in (round_ if t[i] == "(" else square))]))
        for m in (*_LINK_DEF.finditer(t), *_LINK_DEF.finditer(self.blocks)):
            self.hide(*m.span())

    def _tables(self) -> None:
        """Hides the cells of a table beyond those of its header, and numbers its cells."""
        width, header = 0, ""
        before: list[int] = []   # where the cells of the line before start and end
        for m in _LINE.finditer(self.rest):
            s = m[0]
            bars = [k.start() for k in _BAR.finditer(s)]
            if bars and _MARGIN.fullmatch(s, 0, bars[0]):   # the bar before the first cell
                del bars[0]
            cells = len(bars) + (not bars or bool(s[bars[-1] + 1:].strip()))
            here = [m.start(), *(m.start() + k + 1 for k in bars), m.end()]
            if not s.strip() or self.raw[m.start()] > 0:
                width, cells = 0, 0
            elif width:
                self.hide(m.start() + bars[width - 1] if len(bars) >= width else m.end(), m.end())
            elif "|" in header + s and _UNDER_HEADER.fullmatch(s) and header == f"{cells}":
                width = cells
            for a, b in (*zip(before, before[1:]), *zip(here, here[1:])) if width else ():
                self.cell[a:b] = [a + 1] * (b - a)
            header, before = f"{cells}" if cells else "", here

    def _quoted(self) -> str:
        """The text with blanks for the `>` that continue a quotation from the line before: they end no tag."""
        t, out, open_, block = self.rest, list(self.rest), 0, 0
        for m in _LINE.finditer(t):
            lead = _MARGIN.match(t, m.start(), m.end())
            marks = [i for i in range(m.start(), lead.end() if lead else m.start()) if t[i] == ">"]
            for i in marks[:open_]:
                out[i] = " "
            if not (block == self.raw[m.start()] > 0):   # in a block of HTML the marks after its margin are text
                open_ = max(open_, len(marks)) if m[0].strip() else 0
            block = self.raw[m.start()]
        return "".join(out)

    def _tags(self) -> None:
        """Hides comments, tags, and the elements that are not shown up to the tag that closes them, else to the end. In
        doubt whether a tag is one, an opening tag counts and a closing one does not."""
        t = self._quoted()
        doubt = bytearray(self.hidden)   # where a tag may be code, or is a part of a link, of another tag or of nothing
        for a, b in (*self.nested, *(m.span() for x in (_SPANS, _SPANS_OR_TAGS, re.compile(r"\\."), _INDENTED)
                                     for m in x.finditer(t) if m[0][0] != "<")):
            doubt[a:b] = b"\1" * (b - a)
        # the comments and elements of _CLOSED by the place where their content starts -> where they start and end; a tag
        # in one closes nothing outside, and an element that starts in one ends with it
        zones: dict[int, Span] = {0: (0, self.n)}
        zone = [0] * self.n
        comments: set[int] = set()
        for m in _NO_TEXT.finditer(t):
            a, j = m.span()
            most = self.n if self.raw[a] or m[0] == "<!--" else _end(_PARAGRAPH_END, t, a)
            ends = (_NO_TEXT_ENDS.get(m[0], _ANY_END), *([_ANY_END] if most < self.n else []))
            if m[0] == "<!--":
                end = next((e.end() for e in _COMMENT_ENDS.finditer(t, j) if not e["early"]), 0)
            else:
                end = next((e.end() for x in ends if (e := x.search(t, j, most))), 0)
            if not end and most < self.n:   # a text with such characters
                continue
            b, sure = self._reach(a, end or self.n)
            self.hide(a, b)
            self.endless |= not end
            # for some readers a comment ends sooner: at `<!-->` or `--!>`, and outside a block of HTML at any `--`
            if m[0] == "<!--" and sure and not re.search("^-?>|--!>" if self.raw[a] > 0 else "^-?>|--|-$", t[j:max(j, b - 3)]):
                zones[j], zone[j:b] = (a, b), [j] * (b - j)
                comments.add(j)
            else:
                doubt[j:b] = b"\1" * (b - j)
        open_: dict[str, list[int]] = {}   # name -> where the elements start that are open
        inside: dict[str, list[int]] = {"": [], "table": []}   # the same for all of _SPECIAL, and for tables
        hiding: dict[int, int] = {}        # start of an element that is not shown -> its end
        unclosed: set[int] = set()         # the ones of them that nothing has closed
        last = t.rfind(">")                # no tag after it has an end
        for m in _TAG.finditer(t):
            i, name, rest = m.start(), m[2].lower(), _TAG_END.match(t, m.end()) if m.end() <= last else None
            stack, z = open_.setdefault(name, []), zone[i]
            if z in comments and not doubt[zones[z][0]]:
                continue
            if rest is None:   # no end, or a quotation mark that is not closed: how far the tag goes is open
                b = self.n if self.raw[i] or i > last else _end(_PARAGRAPH_END, t, i)
                if self.raw[i] or i < last and ">" in t[i:b]:
                    self.hide(*((0, self.n) if name in _WHOLE else (i, b)))
                    self.endless |= self.raw[i] != 0
                continue
            j, whole = self._reach(i, rest.end())
            if m[1]:
                while stack and zones[zone[stack[-1]]][1] <= i:
                    stack.pop()
                if stack and zone[stack[-1]] == z:
                    start = stack[-1]
                    sure = whole and not doubt[i] and not rest[1].strip() and self._closes(name, start, i, t, inside)
                    if start in hiding:
                        hiding[start] = j if sure else max(j, hiding[start])
                        unclosed -= {start} if sure else set()
                    for starts in (stack, *inside.values()) if sure else ():
                        while starts and starts[-1] >= start:
                            starts.pop()
                    if not sure and name in _CLOSED:   # which elements are still open is not known: nothing closes it now
                        stack.pop()
            elif name not in _VOID:
                stack.append(i)
                for key in inside:
                    inside[key] += [i] * (name == key or not key and name in _SPECIAL)
                if name in _CLOSED:
                    b = _matching(t, name, j)
                    zones[j], zone[j:b] = (i, b), [j] * (b - j)
                sound = _ATTRIBUTES.fullmatch(rest[1]) is not None
                names = {x[1].lower() for x in _ATTRIBUTE.finditer(rest[1]) if not ALIGNS.fullmatch(x[0])}
                plain = sound and names <= SHOWN_ATTRS
                if name in _WHOLE and not (plain and name in SHOWN_TAGS):
                    self.hide(0, self.n)
                if name in _CLOSED or (sound or self.raw[i]) and ("=" in rest[1] or not sound or names & {"hidden", "popover"}):
                    # as long as nothing closes it; in a drawing <path d="..."/> has no content
                    drawn = rest[1][-1:] == "/" and name not in _CLOSED | SHOWN_TAGS | _SPECIAL and name != "font"
                    hiding[i] = zones[z][1] if drawn and not doubt[zones[z][0]] else self.n
                    unclosed.add(i)
                elif name not in SHOWN_TAGS or not plain:   # an address in <...> is no tag
                    hiding[i] = j if sound or not re.fullmatch("[a-z][a-z0-9-]*", name) else _end(_PARAGRAPH_END, t, j)
                if name in SHOWN_TAGS and plain:
                    hiding.pop(i, None)
            self.mark(i, j, " " if name in _SEPARATES else "")
            self.hide(i + 1, j)
            doubt[i + 1:j] = b"\1" * (j - i - 1)
        for i, j in hiding.items():
            self.hide(i + 1, j)
            self.endless |= i in unclosed and j == self.n

    def _reach(self, a: int, b: int) -> tuple[int, bool]:
        """How far a comment or a tag goes that starts at a and seems to end at b, and whether that is certain. If its
        block of HTML ends before b, it goes on: the mark at b is a text then. Outside of one it can be no mark at all."""
        whole = self.raw[a] in (0, self.raw[b - 1])
        if whole and self.raw[a] < 0:   # a list or quotation can start in the line of a
            k = self.rest.rfind("\n", 0, a) + 1
            lead = _MARGIN.match(self.rest, k, a)
            whole = lead is None or all(_keeps(_LISTED.sub(" ", lead[0]), x) for x in self.rest[k:b].split("\n")[1:])
        self.endless |= not whole
        return b if whole else self.n, whole and (self.raw[a] > 0 or not re.search(r"[|$\n]", self.rest[a:b]))

    def _closes(self, name: str, start: int, i: int, t: str, inside: dict[str, list[int]]) -> bool:
        """Whether it is certain that the closing tag at i ends the element `name` that starts at `start`."""
        raw, here = self.raw[start], self.raw[i]
        if self.cell[i] not in (0, self.cell[start]) or max(inside["table"], default=-1) > start or name == "form":
            return False   # what is open in a form stays in it
        if name in _BLOCKS or raw == here > 0 and name in ("blockquote", "ol", "ul"):
            return True
        lines = t[start:i].split("\n")
        return max(inside[""], default=-1) in range(-1, start + 1) and raw == here and (
            raw > 0 or all(x.strip() and not _INTERRUPTS.match(x) for x in lines[1:])
            and not (name in _MADE and (name not in ("em", "strong") or re.search("[*_]", t[start:i]))))

    def _latex(self) -> None:
        t = self.rest
        known = _Latex(t, loose=True) if _DEFINES_HERE.search(t) else None
        for a, b in _paragraphs(t):
            text = t[a:b]
            if "\\" in text:
                self._take(a, _Latex(text, known, loose=True))
            for m in _FORMULA.finditer(text):
                k = m.lastindex or 0
                self._take(a + m.start(k), _Latex(m[k], known, formula=True))

    def _take(self, a: int, page: _Latex) -> None:
        for k, (old, new, h) in enumerate(zip(page.source, page.out, page.hidden), a):
            if old != new:
                self.out[k] = new
            self.hidden[k] |= h

    def _marks(self) -> None:
        t = self.rest
        for m in re.finditer(_ESCAPED.pattern + r"|\\\n|[\[\]]", t):
            if self.out[m.start()] == m[0][0]:   # else a formula has read it
                self.mark(m.start(), m.start() + 1, " " if m[0][-1] == "\n" else "")
        for m in _ENTITY.finditer(t):
            c = html.unescape(m[0])
            if c != m[0]:
                self.mark(m.start(), m.end(), c[:1])
        for m in _DIALECT.finditer(t):
            self.hide(*m.span())
        for a, b in _paragraphs(t):
            self._struck(t, a, b)
        self.turned()

    def _struck(self, t: str, a: int, b: int) -> None:
        """Hides the struck-out texts of a paragraph. Two marks belong together for each reader if they have one length,
        stand at a word, a blank or a sign as the CommonMark rules for emphasis ask, and nothing between them can part them;
        else a mark that can end such a text ends the first one that is open."""
        open_: list[tuple[int, int, bool]] = []   # start and length of the marks that can open one, and whether they do
        for m in _TILDES.finditer(t, a, b):
            i, j = m.span()
            old, new = t[i - 1:i] if i > a else " ", t[j:j + 1] if j < b else " "
            word = old.isalnum(), new.isalnum()
            if open_ and not old.isspace():
                k, size, opens = open_[-1]
                pair = opens and size == j - i < 3 and (word[0] or not word[1]) and not _PARTS.search(t, k + size, i)
                self.hide(k if pair else open_[0][0], j)
                if pair:
                    open_.pop()
                    continue
            if not new.isspace():
                open_.append((i, j - i, word[1] or not word[0]))

    def _notes(self) -> None:
        """Hides the marks of footnotes, and each footnote that is not certainly shown. It is if no other definition has its
        label and a shown text calls it, where the mark can be nothing else."""
        parts: list[tuple[int, str]] = []   # where a note starts, with its label, and where none from before goes on, with ""
        free = True                         # after a blank line
        for line in _LINE.finditer(self.blocks):
            s, a, lead = line[0], line.start(), _MARGIN.match(line[0])
            if not parts or _NEXT_NOTE.match(s) or free and s.strip() and not _GOES_ON.match(s):
                parts.append((a, ""))
            for m in _NOTE_MARK.finditer(s, 0, lead.end() if lead else 0):
                parts.append((a + m.start(), m[1].casefold()))
                self.hide(a + m.start(), a + m.end())
            free = not s.strip()
        defined = Counter(re.sub(r"[\s>]", "", m[1]).casefold() for m in _DEFINED.finditer(self.blocks))
        place = {label: k for k, (_, label) in enumerate(parts) if defined["^" + label.replace(">", "")] == 1}
        starts = [i for i, _ in parts]
        none = bytearray(self.hidden)       # where no mark calls a note
        for m in _ADDRESS.finditer(self.rest):
            none[m.start():m.end()] = b"\1" * len(m[0])
        calls: list[set[int]] = [set() for _ in parts]
        for m in _NOTE_MARK.finditer(self.rest):
            i, label, after = m.start(), m[1].casefold(), m.end(1) + 1
            if (self.plain[i] and not none[i] and label in place and NOTHING not in label
                    and self.rest[after:after + 1] not in ("(", "[")):
                calls[bisect_right(starts, i) - 1].add(place[label])
            self.hide(*m.span())
        called, shown = set[int](), set[int]()
        todo = [k for k, (_, label) in enumerate(parts) if not label]
        while todo:   # a note in another one is shown with it only, and what a hidden one calls stays hidden
            k = todo.pop()
            shown.add(k)
            called |= calls[k] if not self.endless else set()   # the page has the notes at its end
            todo += [j for j in calls[k] | {k + 1} if j in called and j - 1 in shown and j not in shown]
        for k, (i, label) in enumerate(parts):
            if k not in shown:
                self.hide(i, starts[k + 1] if k + 1 < len(parts) else self.n)


def _paragraphs(text: str) -> Iterator[Span]:
    at = 0
    for m in _GAP.finditer(text):
        yield at, m.start()
        at = m.end()
    yield at, len(text)


def visible(text: str, tex: bool) -> str:
    """What a reader of the typeset (`tex`) or rendered Markdown document is shown, by the closed lists above. Each
    character keeps its place: one that shows nothing becomes NOTHING, or a blank where it keeps two words apart."""
    return (_Latex(text) if tex else _Markdown(text)).shown()


# ---- the rule

# what can stand between two words or letters: a comment or a tag, or in a comment or a tag its own marks ...
_COMMENTS = re.compile(r"<!--.*?-->|</?[A-Za-z][^<>]*>", re.S)
_COMMENTS_EARLY = re.compile(r"<!--.*?--!?>|</?[A-Za-z][^<>]*>", re.S)   # the same where a comment ends as in a browser
_COMMENT_MARKS = re.compile(r"<!--|--!?>|</?[A-Za-z][\w-]*|[<>]")
_TEX_COMMENT = re.compile(r"(?<!\\)%[^\n]*\n[ \t]*")
# ... raised signs, numbers of notes, and the brackets and the target of a link
_RAISED = re.compile(r"<su[bp]>[^<>]*</su[bp]>")
_NOTES = re.compile(r"\[\^?[^\]\s]+\](?![(\[])|\$?\^(?:\{[^{}]*\}|\w)\$?|\$_(?:\{[^{}]*\}|\w)\$")
_LINK_MARKS = re.compile(r"\]\([^()\n]*\)|\]\[[^\[\]\n]*\]|[\[\]]")
# ... a note with its text, of which the page has only a sign at this place
_TEX_NOTES = re.compile(r"\\(?:[A-Za-z]*note[a-z]*|thanks|marginpar|todo)(?![A-Za-z@])\s*(?:\[[^\[\]]*\])?"
                        r"(?:\s*\{(?:[^{}]|\{(?:[^{}]|\{[^{}]*\})*\}){0,1000}\})?")
# ... commands that print nothing or a number with their arguments, a space, an empty formula
_NO_PRINT = re.compile("|".join(rf"\\(?:{'|'.join(w for w, k in _SILENT.items() if k == n)})(?![A-Za-z@])\*?(?:\s*\[[^\[\]]*\])?"
                                rf"(?:\s*\{{[^{{}}]*\}}){{{n}}}" for n in (1, 2))
                       + r"|\\(?:hskip|kern)\s*[+-]?[\d.]+\s*[a-z]{2}\s?|\$\s+\$")
_BACKSLASH = re.compile(r"\\(?=[A-Za-z])")   # in a path (Dynamics\ImageDynamics.lean), or the name is that of a command
# an underscore, a blank, a sign; everything else is a mark: joints, commands, braces, emphasis, quotes, the start of a line
_MARK = re.compile(r"(?P<under>\\_|\\textunderscore(?![A-Za-z@])(?:\{\}|[ \t]*\n?[ \t]*)|\\string\s*\\?_"
                   r"|\\(?:char|symbol)\s*\{?\s*(?:`\\?_|95 ?|\"5F ?|'137 ?)\s*\}?)"
                   r"|(?P<blank>\\\\\*?(?:[ \t]*\[[^\]\n]*\])?|\\[^A-Za-z@/-]|~)"
                   rf"|(?P<sign>\\(?:{'|'.join(_SIGNS)})(?![A-Za-z@]))|{_JOIN.pattern}|\\[A-Za-z@]+\*?[ \t]*\n?[ \t]*|\\[-/]"
                   r"|[{}`*$\"\u201c\u201d\u2018]|(?<![A-Za-z0-9_])['\u2019]+|['\u2019]+(?![A-Za-z0-9])"
                   r"|%[ \t]*\n[ \t]*|^\s*(?:>|%+|//|#)+\s?", re.M)
_SHOWS = {"under": "_", "blank": " ", "sign": "="}
_EMPHASIS = re.compile(r"(?<![A-Za-z0-9])_+(?=[A-Za-z])|(?<=[A-Za-z])_+(?![A-Za-z0-9_])")
# signs of notes that are neither a number nor a symbol for Unicode; a digit in the box of a key; some signs in a row
_NOTE_MARKS = "\u2020\u2021\u00a7\u00b6\u2016\u2022\u2023\u203b\u2032\u2033\u2034\u2042\u204e\u2051\u2055\u205c\u2217\u2225\u22c6"
_SIGN = "\ue000"
_NOT_ASCII = re.compile("[0-9#*]\ufe0f?\u20e3|[^\\x00-\\x7f]")
_SIGNS_IN_A_ROW = re.compile(f"{_SIGN}(?:[,\\s]*{_SIGN})*")
_KEYS = (*IMAGE_THEOREMS, *("ImageDynamics same identical equal equivalent indistinguishable single common process processes"
                            " dynamics dynamical system systems trajectory trajectories history histories motion motions"
                            " evolution evolutions time course courses coincide coincides agree agrees differ share shares"
                            " shared sharing so are is was were do does did not be been being remain remains remained stay stays"
                            " stayed coincided coinciding agreed agreeing become becomes became seem seems appear appears look"
                            " looks prove proves match matches equals cannot never too also likewise hence thus therefore"
                            " equality identity sameness equivalence coincidence agreement identify identifies identified"
                            " difference dynamically holds true evolve evolves move moves way manner of image images range"
                            " ranges point points set sets picture pictures shape shapes").split())


def _key(words: Iterable[str]) -> re.Pattern[str]:
    """One of the words with marks between its letters, and after an underscore also with a blank or the end of a line."""
    return re.compile(rf"(?<![A-Za-z0-9_])(?:{'|'.join(f'{NOTHING}*'.join(k) for k in sorted(words, key=len, reverse=True))})"
                      .replace(f"_{NOTHING}*", rf"_[\s{NOTHING}]*") + r"(?![A-Za-z0-9_])", re.IGNORECASE)


_KEY = _key(_KEYS)
_SPLIT = re.compile(rf"\w{NOTHING}+\w|_[\s{NOTHING}]+\w")   # only here _KEY changes something


# A period that ends no sentence is left out before the phrases are read. In the text as written: before a word in small letters.
_BEFORE_SMALL = re.compile(r"(?<=[A-Za-z])\.(?=(?:\\@|[}*_])*(?:\s|~|\\[ ,])+[a-z]{2,}(?:-[a-z]+)*(?:[\s~,;:)\u2013\u2014]|--|\.[\s,]|$))")
# In a reading of it: before a comma; after what always goes on ("cf.", "vs."); after what a number, a letter, a label or the
# name of a theorem follows ("Fig. 3"); after "et al." and "etc." where the sentence goes on. Titles and the first letters of a
# name ("Prof. J. Smith") are left out with it, but no letter before a word that starts a sentence ("at A. The").
_GOES_ON_AFTER = r"(?i:(?:i\.\s?e|e\.\s?g)\b(?:\.,?)?|viz\.,?|(?:cf|vs|ca|esp|incl|w\.\s?r\.\s?t|a\.\s?k\.\s?a)\.)"
_COUNTED = (r"(?i:figs?|eqs?|eqns?|secs?|sects?|refs?|thms?|lems?|props?|cors?|defs?|rems?|exs?|tabs?|chs?|chaps?|apps?|vols?|pp?"
            r"|nos?|nr|algs?|approx|resp|jan|feb|mar|apr|jun|jul|aug|sept?|oct|nov|dec)")
_COUNT = rf"(?:[^\sA-Za-z.]|[a-z]|[A-Z]\b|[IVXLC]+\b|[A-Z][a-z]{{1,4}}\.\s?[\d(]|{_DASH})"
_STARTS = (r"(?:The|An?|Its?|They|Their|We|Our|This|That|These|Those|There|Then|Thus|Both|Each|All|Every|Any|Some|No|Not|None|In|On"
           r"|At|By|For|From|With|To|As|If|But|And|Or|So|Hence|Since|While|When|Where|Whereas|Here|Now|One|Two|Three|Let|Take|See|What"
           r"|Which|How|Only|Also|Yet|Still|However|Nevertheless|Although|Though|Moreover|Therefore|Again|After|Before|Because|Finally"
           r"|First|Second|Next|Such|Other|Another|Images?|Ranges?|Curves?|Points?|Process(?:es)?|Equal|Same|Proof|Theorem|Section"
           r"|Figure|Table)\b")
_NO_END = re.compile(
    rf"(?<![\w.])(?P<on>{_GOES_ON_AFTER})|(?<![\w.])(?P<count>{_COUNTED})\.(?=\s?{_COUNT})"
    rf"|(?<![\w.])(?P<al>(?i:al))\.(?=\s?(?!{_STARTS})[^\s.])|(?<![\w.])(?P<etc>(?i:etc))\.(?=\s?(?:[(\[]|{_DASH}))|\.(?=\s?,)"
    rf"|(?<![\w.])(?i:profs?|drs?|mrs?|st)\.\s?|(?<!\w)[A-Z]\.[\s-]?(?=(?:[A-Z]\.[\s-]?){{0,3}}(?!{_STARTS})[A-Z][a-z])")
# and one that ends a sentence, before the mark of a note, a label or a closing bracket: "differ.[^1] The", "(see Fig. 3.) The"
_ENDS = re.compile(rf"\.(?=(?:\[\^[^\]\s]*\]|\\(?:footnote(?:mark)?|label|index|cite[a-z]*)(?:\[[^\]]*\])?(?:\{{(?:[^{{}}]|\{{[^{{}}]*\}})*\}})?)+\s+{_STARTS})"
                   rf"|\.\)(?=\s+{_STARTS})")
# notation whose signs would end a phrase, and the word it is read as: a range ("1..5"), a half-open interval ("[0, 1)", "(0, 1]"),
# what stands between two bars ("|t| < 1"), an ampersand before a name ("Smith & Jones")
_NOTATION = ((re.compile(r"(?<=\w)\.{2,3}(?=\w)"), "="),
             (re.compile(r"\[[^\[\]()\n]{1,40}\)|\((?=[^\[\]()\n]*,)[^\[\]()\n]{1,40}\]"), "="),
             (re.compile(r"\|(?=\S)[^|\n]{1,30}(?<=\S)\|"), "="),
             (re.compile(r"(?<=\w) & (?=[A-Z])"), " and "))
_AND_SO_ON = re.compile(r",\s*\.{2,}\s*,?\s*")   # "1, 2, ..., 5"
_ETC = re.compile(r",?\s+etc\b(?!\.)", re.IGNORECASE)   # "speeds, periods, etc. are"


def _is_sign(c: str) -> bool:
    """Whether a character is a sign and no letter of a word: a number or letter that is raised, lowered or in a circle, a
    symbol, a mark of a note. NFKC would make a letter or a digit of many of them, and so another word of the word before."""
    return (c in _NOTE_MARKS or unicodedata.category(c) in ("No", "Nl", "Lm", "So", "Sk", "Mn", "Me", "Cf")
            or unicodedata.decomposition(c).startswith(("<super>", "<sub>")))


def _unmarked(para: str) -> Iterator[str]:
    """A paragraph with NOTHING for each of its marks and with the arguments of every command, and entities as characters;
    with its signs as the letters they stand for, and without them."""
    written = _BEFORE_SMALL.sub("", _ENTITY.sub(lambda m: html.unescape(m[0]), para))
    unsigned = _NOT_ASCII.sub(lambda m: _SIGN if len(m[0]) > 1 or _is_sign(m[0]) else m[0], written)
    for s in dict.fromkeys((written, _SIGNS_IN_A_ROW.sub(NOTHING, unsigned))):
        s = unicodedata.normalize("NFKC", _INVISIBLE.sub(NOTHING, s))
        yield _MARK.sub(lambda m: _SHOWS.get(m.lastgroup or "", NOTHING), s)


def _joined(unmarked: Iterable[str], key: re.Pattern[str]) -> set[str]:
    """The readings of such texts, with whitespace collapsed. A mark can separate two words or stand in one: one reading takes
    each for nothing, another for a blank, both but within the names and words of the rule, which are those of `key`
    (`the {s}ame{process}` is `the same process`)."""
    ways: set[str] = set()
    for s in unmarked:
        if _SPLIT.search(s):
            s = key.sub(lambda m: re.sub(rf"[\s{NOTHING}]", "", m[0]), s)
        ways |= {re.sub(r"\s+", " ", _EMPHASIS.sub("", s.replace(NOTHING, gap))).strip() for gap in ("", " ")}
    return ways


def _phrase(t: str) -> bool:
    """Whether one of the phrases above stands in a text, but for `_SAME_NOUN` and `_SET_OFF`."""
    return bool(_NOUN_SAME.search(_OF_NOUN.sub("images", t)) or _AS_NOUN.search(t) or _SO.search(t) or _SHARE.search(t)
                or _IN_WORDS.search(t))


_phrase_near = lru_cache(maxsize=4096)(_phrase)   # for the short texts around a remark, which most readings of a paragraph share


def _sentences(s: str) -> str:
    """A reading of a paragraph without the periods that end no sentence, except for those inside a word or a number, and
    with a word in place of each notation of `_NOTATION`."""
    for notation, word in _NOTATION:
        s = notation.sub(word, s)
    s = _NO_END.sub(lambda m: re.sub(r"[.,\s]", "", m[m.lastgroup]) if m.lastgroup else "", _AND_SO_ON.sub(", =, ", s))
    return _ETC.sub(" and others", s)


def _claims(s: str) -> bool:
    """Whether a paragraph, as `_sentences` gives it, speaks of the same process, dynamics, trajectory or history. A phrase is
    read as it is written, without what stands in brackets, and without one remark between two commas or dashes."""
    for t in dict.fromkeys((s, _BRACKETED.sub("", s))):
        if _SAME_NOUN.search(t) or _phrase(t) or _SET_OFF.search(_OF_NOUN.sub("images", t)):
            return True
        for a, b in {m.span(1) for remark in _REMARKS for m in remark.finditer(t)}:
            if t[a] == "," and (_TO_IMAGES.search(t, a, b) or _IMAGES_NEXT.match(t, b)):
                continue   # no remark: another clause, which speaks of the images
            # what stands around the remark, from a whole word on and long enough for each phrase
            start = 0 if a < 300 else t.find(" ", a - 300, a) + 1 or a - 300
            around = f"{t[start:a].rstrip()} {t[b:b + 300].lstrip()}" + "|" * (b + 300 < len(t))
            if _phrase_near(around) or not _ANEW.match(t, b) and _SAME_NOUN.search(around):
                return True
    return False


def _cites_clock(seen: str) -> bool:
    """Whether a paragraph names a clock theorem; `seen` is the paragraph as `visible` gives it."""
    return bool(_CITES_CLOCK.search(_EMPHASIS.sub("", _INVISIBLE.sub("", seen).replace("*", ""))))


class _Paragraph(NamedTuple):
    """What the rules read of a paragraph of a document."""
    number: int
    line: int
    shown: str                 # as `visible` gives it
    ways: frozenset[str]       # its readings, as written and as shown, where no mark stands inside a word: alike for all rules
    split: frozenset[str]      # the other texts of `_unmarked`; `_joined` makes their readings with the names of one rule


@lru_cache(maxsize=1)   # all rules read one document before the next, and this is the long part of each
def _read_paragraphs(text: str, tex: bool) -> tuple[_Paragraph, ...]:
    """The paragraphs of a document. `tex` says that it is LaTeX, else it is read as Markdown."""
    text = re.sub(r"\r\n?", "\n", text)
    page = _Latex(text) if tex else _Markdown(text)
    shown, marked = page.shown(), "".join(page.out)
    out: list[_Paragraph] = []
    for k, (a, b) in enumerate(((a, b) for a, b in _paragraphs(text) if text[a:b].strip()), 1):
        # the paragraph as written, with and without each kind of thing between words, without the marks of the page, as shown
        para = text[a:b]
        ends = [(m.start(), m.end(), ". | " if m[0] == "." else ").") for m in _ENDS.finditer(para)]
        def parted(s: str) -> str:   # each of the texts is as long as the paragraph
            for i, j, end in reversed(ends):
                s = s[:i] + end + s[j:]
            return s
        texts = {parted(para)}
        for kinds in ((_RAISED,), (_NOTES,), (_LINK_MARKS,), (_TEX_COMMENT,) if tex else (_COMMENTS, _COMMENTS_EARLY, _COMMENT_MARKS),
                      (_TEX_NOTES,) if tex else (), (_NO_PRINT,) if tex else (), (_BACKSLASH,)):
            more = {kind.sub(NOTHING, x) for kind in kinds for x in texts}
            if _COMMENT_MARKS in kinds:   # also as for a reader that ends no comment at `--!>`: there only the `>` is a mark
                more |= {_COMMENT_MARKS.sub(lambda m: "--!" + NOTHING if m[0] == "--!>" else NOTHING, x) for x in texts}
            texts |= more
        unmarked = frozenset(s for x in texts | {parted(marked[a:b]), parted(shown[a:b])} for s in _unmarked(x))
        line = text.count("\n", 0, a) + len(para) - len(para.lstrip("\n")) + 1
        split = frozenset(filter(_SPLIT.search, unmarked))
        out.append(_Paragraph(k, line, shown[a:b], frozenset(_joined(unmarked - split, _KEY)), split))
    return tuple(out)


def image_dynamics_violations(text: str, tex: bool = False) -> list[str]:
    """One message per paragraph that cites an image-equality theorem of ImageDynamics, speaks of the same process,
    dynamics, trajectory or history and cites no clock theorem where a reader sees it, each starting with the rule's
    name `image-not-dynamics`. `tex` says that the document is LaTeX, else it is read as Markdown."""
    out: list[str] = []
    for p in _read_paragraphs(text, tex):
        ways = p.ways | _joined(p.split, _KEY)
        if any(map(_CITES_IMAGE.search, ways)) and not _cites_clock(p.shown) and any(map(_claims, set(map(_sentences, ways)))):
            out.append(f"image-not-dynamics: paragraph {p.number} (line {p.line}) cites an image theorem of ImageDynamics for the "
                       "same process, dynamics, trajectory or history without a clock theorem that a reader sees "
                       f"({', '.join(CLOCK_THEOREMS)}); equal images do not make equal dynamics. A sentence that denies the "
                       "sameness, or that speaks of sets of points only, passes once it cites one of these theorems in "
                       "plain text or as code")
    return out


# ---- structure-not-meaning

# a declared theorem, or a module by its name with its folder or its ending: the bare words are plain English
_STRUCTURE = (rf"(?:{'|'.join(n for names in STRUCTURE_THEOREMS.values() for n in names)}"
              r"|Semiotics[./](?:Readings|Histories)|Games[./]Signaling|(?:Readings|Histories|Signaling)\.lean)")
_CITES_STRUCTURE = re.compile(rf"(?<![A-Za-z0-9_]){_STRUCTURE}(?![A-Za-z0-9_])", re.IGNORECASE)
# the same without blanks, marks and underscores: where this does not stand in a text, no reading of it names one
_STRUCTURE_LETTERS = re.compile(_STRUCTURE.replace("_", ""), re.IGNORECASE)
_BETWEEN = re.compile(rf"[\s_{NOTHING}]+")
# the closed list of phrases about meaning
_MEANING = re.compile(
    r"(?<!\bby )(?<!\bby no )(?<!\bby all )(?<!\bby any )\bmeans\b(?! of\b(?! course\b))"
    r"|\bmean (?:that|what|something|anything|nothing|everything|different|one|the (?:same|opposite))\b"
    r"|\bmeant\b|\bmeaning(?:s|ful|less)?\b"
    r"|\bwhat (?:[^\s.;:!?]+ ){1,8}?underst(?:ands?|ood)\b", re.IGNORECASE)
_NO_SUBJECT = (r"(?:and|or|but|nor|so|yet|that|which|who|because|since|as|if|when|while|though|although|is|are|was|were|be|does|do"
               r"|did|has|have|had|means?)")
_DENIES_MEANING = re.compile(rf"\b(?:does|do) not say what(?: (?!{_NO_SUBJECT}(?![\w-]))[^\s.,;:!?()]+){{1,6}} means?(?![\w-])",
                             re.IGNORECASE)
_STRUCTURE_KEY = _key((*(n for names in STRUCTURE_THEOREMS.values() for n in names),
                       *("Semiotics Readings Histories Games Signaling lean means mean meant meaning meanings meaningful"
                         " meaningless understand understands understood does do not say what").split()))


def structure_meaning_violations(text: str, tex: bool = False) -> list[str]:
    """One message per paragraph that names a declared theorem or the module of `semiotics_readings`, `semiotics_histories` or
    `semiotics_signaling`, holds a phrase about meaning and does not show the denial in its fixed wording, each starting with
    the rule's name `structure-not-meaning`. `tex` says that the document is LaTeX, else it is read as Markdown."""
    out: list[str] = []
    for p in _read_paragraphs(text, tex):
        if not (any(map(_CITES_STRUCTURE.search, p.ways)) or any(_STRUCTURE_LETTERS.search(_BETWEEN.sub("", s)) for s in p.split)):
            continue   # no reading names a theorem or a module; most paragraphs end here, before the long part
        ways = p.ways | _joined(p.split, _STRUCTURE_KEY)
        if (any(map(_CITES_STRUCTURE.search, ways)) and any(map(_MEANING.search, ways))
                and not any(map(_DENIES_MEANING.search, _joined(_unmarked(p.shown), _STRUCTURE_KEY)))):
            out.append(f"structure-not-meaning: paragraph {p.number} (line {p.line}) cites a theorem of Semiotics.Readings, "
                       "Semiotics.Histories or Games.Signaling and speaks of meaning; these theorems are about stated tables and "
                       "stated games, and none says what a sign or a message means. The paragraph passes once a reader sees in it "
                       "that the theorem \"does not say what ... means\"")
    return out
