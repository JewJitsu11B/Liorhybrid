"""Build a LaTeX paper's PDF and its Markdown edition, figures included.

    python tools/tex2md.py --paper fm17        build and convert one paper declared in tools/tex2md.toml
    python tools/tex2md.py --paper fm17 --md-only    convert only (still compiles in a scratch copy, for the aux file)

tools/doc_stats.py calls it with --config tools/doc_stats.toml for a draft whose stats passages it rewrote.

The PDF is compiled in a scratch copy of the source folder, so no build output lands in the repository.
After the PDF is written, tools/drafts.py register-built files a copy under docs/drafts/ when the source carries
the DRAFT stamp (a released edition carries none and is left alone).
Document housekeeping (docs/plans/DOC_HOUSEKEEPING.md) runs on every build: a source that loads docstatus gets
status.tex from docs/manual/status.toml and \\DocBuildStatus counted from its own final log (tools/docs_build.py);
then the status refresh (proposal mode), tools/docs_lint.py and the page recap and figure checks print a summary.
The Markdown edition is produced by pandoc from a preprocessed copy of the source:
- the paper's own macros (\\lean, \\code, \\sect, \\exhibit, \\sub, \\pullquote, filecard) become plain LaTeX;
- page references become links to the section that holds the label, since Markdown has no pages;
- \\ref and \\cite take the numbers the compiled PDF used (from its .aux), and the bibliography is the .bbl's;
- each TikZ figure file is compiled on its own (standalone class, same preamble) and rendered to PNG;
- each full-page poster (a page with \\thispagestyle{empty} drawn as an overlay) is the PDF page itself, as an image.
Every substitution is counted and checked; an unresolved label, an unmatched poster count, a leftover
placeholder or an em dash is an error, not a warning.

Exit codes: 0 built, 1 conversion check failed, 2 setup error (a tool or file missing).
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from gates.common import toml_loads  # noqa: E402


class SetupError(Exception):
    """A tool or input the build needs is missing."""


class CheckError(Exception):
    """The conversion produced something it must not."""


def run(cmd: list[str], cwd: Path, what: str) -> None:
    r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, errors="replace", check=False)
    if r.returncode != 0:
        raise CheckError(f"{what} failed ({' '.join(cmd[:2])}): {(r.stdout + r.stderr).strip()[-600:]}")


def need(tool: str) -> str:
    p = shutil.which(tool)
    if p is None:
        raise SetupError(f"{tool} is not installed")
    return p


def pandoc_path() -> str:
    """CUSTODES_PANDOC, else pandoc on PATH, else the pandoc of the project's Sage env (tools/sage/install.sh:
    $CUSTODIET_HOME/sage-env, pinned by tools/sage/sage-linux-64.lock). The Sage env is the one pandoc
    tools/setup_env.sh provides; a battery's PATH has no other (v0.1.8.1 battery: docstats failed on it)."""
    env = os.environ.get("CUSTODES_PANDOC")
    if env:
        if not Path(env).exists():
            raise SetupError(f"CUSTODES_PANDOC={env} does not exist")
        return env
    p = shutil.which("pandoc")
    if p is not None:
        return p
    home = Path(os.environ.get("CUSTODIET_HOME") or Path.home() / ".local" / "share" / "custodiet")
    sage = home / "sage-env" / "bin" / "pandoc"
    if sage.is_file() and os.access(sage, os.X_OK):
        return str(sage)
    raise SetupError(f"pandoc is not installed: not on PATH and not at {sage}; run bash tools/sage/install.sh "
                     "(or set CUSTODES_PANDOC)")


# ---------------------------------------------------------------------------------------------- parsing helpers
def group(s: str, i: int) -> int:
    """Index just past the balanced {...} or [...] group starting at s[i]."""
    open_, close = s[i], {"{": "}", "[": "]"}[s[i]]
    depth = 0
    j = i
    while j < len(s):
        c = s[j]
        if c == "\\":
            j += 2
            continue
        if c == open_:
            depth += 1
        elif c == close:
            depth -= 1
            if depth == 0:
                return j + 1
        j += 1
    raise CheckError(f"unbalanced group at offset {i}: {s[i:i + 60]!r}")


def args_at(s: str, i: int, n: int, optional: bool = False) -> tuple[list[str], int]:
    """Read an optional [..] then n {..} arguments starting at s[i]; return their bodies and the end index."""
    out: list[str] = []
    if optional and i < len(s) and s[i] == "[":
        e = group(s, i)
        i = e
    for _ in range(n):
        while i < len(s) and s[i] in " \t\n":
            i += 1
        if i >= len(s) or s[i] != "{":
            raise CheckError(f"expected an argument at offset {i}: {s[i:i + 60]!r}")
        e = group(s, i)
        out.append(s[i + 1:e - 1])
        i = e
    return out, i


def replace_macro(s: str, name: str, n: int, fn: Callable[[list[str]], str],
                  optional: bool = False) -> tuple[str, int]:
    """Replace every \\name{..}x n (not \\nameX) with fn(args)."""
    pat = re.compile(r"\\" + name + r"(?![A-Za-z@])")
    out: list[str] = []
    pos = 0
    count = 0
    for m in list(pat.finditer(s)):
        if m.start() < pos:
            continue
        a, e = args_at(s, m.end(), n, optional)
        out.append(s[pos:m.start()])
        out.append(fn(a))
        pos = e
        count += 1
    out.append(s[pos:])
    return "".join(out), count


def strip_comments(s: str) -> str:
    return "\n".join(re.sub(r"(?<!\\)%.*$", "", line) for line in s.split("\n"))


def gfm_slug(title: str) -> str:
    t = re.sub(r"[`*_$\\]", "", title).strip().lower()
    t = re.sub(r"[^\w\- ]", "", t)
    return t.replace(" ", "-")


# ---------------------------------------------------------------------------------------------- build
def uses_docstatus(work: Path, main: str) -> bool:
    """True when the main source loads the docstatus package (tools/tex/docstatus.sty)."""
    t = strip_comments((work / main).read_text(encoding="utf-8", errors="replace"))
    return re.search(r"\\usepackage(?:\[[^\]]*\])?\{[^}]*\bdocstatus\b[^}]*\}", t) is not None


def _docs_build() -> Any:
    """tools/docs_build.py, loaded by path (tools/ is not a package)."""
    import importlib.util
    name = "custodes_docs_build"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, ROOT / "tools" / "docs_build.py")
    if spec is None or spec.loader is None:
        raise SetupError("tools/docs_build.py cannot be loaded")
    mod = sys.modules[name] = importlib.util.module_from_spec(spec)   # dataclasses look their module up here
    spec.loader.exec_module(mod)
    return mod


HOUSEKEEPING: list[str] = []


def build_pdf(src: Path, main: str, engine: str, bib: bool, work: Path) -> Path:
    shutil.copytree(src, work, dirs_exist_ok=True)
    stem = main[:-4]
    eng = need(engine)
    cmd = [eng, "-interaction=nonstopmode", "-halt-on-error", main]
    docstatus = uses_docstatus(work, main)
    if docstatus:
        # status.tex from the registry and docstatus.sty, into the scratch copy only (docs/plans/DOC_HOUSEKEEPING.md)
        r = subprocess.run([sys.executable, str(ROOT / "tools" / "docs_status.py"), "--root", str(ROOT), "tex",
                            "--out", str(work)], capture_output=True, text=True, errors="replace", check=False)
        if r.returncode != 0:
            raise CheckError(f"tools/docs_status.py tex: {(r.stdout + r.stderr).strip()}")
    run(cmd, work, f"{engine} pass 1")
    if bib:
        run([need("bibtex"), stem], work, "bibtex")
        run(cmd, work, f"{engine} pass 2")
    run(cmd, work, f"{engine} final pass")
    if docstatus:
        # \DocBuildStatus: counted from the final log, printed by one more pass, until the two agree
        db = _docs_build()
        try:
            counts = db.fixed_point(work, stem, lambda: run(cmd, work, f"{engine} count pass"))
        except db.SetupError as e:
            raise CheckError(f"\\DocBuildStatus: {e}") from e
        HOUSEKEEPING.append(f"\\DocBuildStatus from the final log: {counts.as_dict()}")
    log = (work / f"{stem}.log").read_text(encoding="utf-8", errors="replace")
    for bad in ("There were undefined references", "Citation `", "Reference `"):
        if bad in log:
            raise CheckError(f"{main}: the build reports {bad!r}; the PDF has a broken reference")
    return work / f"{stem}.pdf"


def aux_maps(aux: Path) -> tuple[dict[str, str], dict[str, str]]:
    labels: dict[str, str] = {}
    cites: dict[str, str] = {}
    if not aux.exists():
        return labels, cites
    t = aux.read_text(encoding="utf-8", errors="replace")
    for m in re.finditer(r"\\newlabel\{([^}]*)\}\{\{([^}]*)\}", t):
        labels[m.group(1)] = m.group(2)
    for m in re.finditer(r"\\bibcite\{([^}]*)\}\{([^}]*)\}", t):
        cites[m.group(1)] = m.group(2)
    return labels, cites


# ---------------------------------------------------------------------------------------------- figures
STANDALONE_DROP = [
    r"\\usepackage(\[[^\]]*\])?\{geometry\}", r"\\usepackage(\[[^\]]*\])?\{fancyhdr\}", r"\\pagestyle\{[^}]*\}",
    r"\\fancy(head|foot|hf)(\[[^\]]*\])?\{.*\}", r"\\renewcommand\{\\headrulewidth\}\{[^}]*\}",
]


def standalone_preamble(preamble: str, width: str) -> str:
    p = re.sub(r"\\documentclass(\[[^\]]*\])?\{[^}]*\}",
               lambda _m: "\\documentclass[border=6pt,varwidth=" + width + "]{standalone}", preamble, count=1)
    for name in ("AddToShipoutPictureBG", "AddToShipoutPicture", "fancypagestyle"):
        while True:
            m = re.search(r"\\" + name + r"\*?(?![A-Za-z])", p)
            if m is None:
                break
            nargs = 2 if name == "fancypagestyle" else 1
            _, e = args_at(p, m.end(), nargs)
            p = p[:m.start()] + p[e:]
    for pat in STANDALONE_DROP:
        p = re.sub(pat, "", p)
    return p


def render_fig(work: Path, preamble: str, body: str, engine: str, out_png: Path, dpi: int) -> None:
    d = Path(tempfile.mkdtemp(prefix="fig_", dir=work))
    (d / "f.tex").write_text(preamble + "\n\\begin{document}\n" + body + "\n\\end{document}\n", encoding="utf-8")
    env_cmd = [need(engine), "-interaction=nonstopmode", "-halt-on-error", "f.tex"]
    r = subprocess.run(env_cmd, cwd=d, capture_output=True, text=True, errors="replace", check=False,
                       env={**os.environ, "TEXINPUTS": f"{work}{os.pathsep}"})
    if r.returncode != 0:
        raise CheckError(f"figure {out_png.name} did not compile: {(r.stdout + r.stderr).strip()[-500:]}")
    run([need("pdftocairo"), "-png", "-r", str(dpi), "-singlefile", "f.pdf", str(out_png.with_suffix(""))], d,
        f"rendering {out_png.name}")


def render_page(pdf: Path, page: int, out_jpg: Path, dpi: int) -> None:
    run([need("pdftocairo"), "-jpeg", "-jpegopt", "quality=85", "-r", str(dpi), "-f", str(page), "-l", str(page),
         "-singlefile", str(pdf), str(out_jpg.with_suffix(""))], pdf.parent, f"rendering page {page}")


def poster_pages(pdf: Path, marker: str) -> list[int]:
    """Pages whose text lacks the running-header marker: the full-page posters."""
    r = subprocess.run([need("pdfinfo"), str(pdf)], capture_output=True, text=True, check=True)
    m = re.search(r"^Pages:\s+(\d+)", r.stdout, re.M)
    if m is None:
        raise CheckError("pdfinfo gave no page count")
    out: list[int] = []
    for p in range(1, int(m.group(1)) + 1):
        t = subprocess.run([need("pdftotext"), "-f", str(p), "-l", str(p), str(pdf), "-"], capture_output=True,
                           text=True, check=True).stdout
        if marker not in t:
            out.append(p)
    return out


# ---------------------------------------------------------------------------------------------- conversion
def code_text(raw: str, detok: bool) -> str:
    if detok:
        return raw
    t = raw
    for a, b in (("\\textbackslash{}", "\\"), ("\\textbackslash ", "\\"), ("\\textbackslash", "\\"), ("\\_", "_"),
                 ("\\#", "#"), ("\\&", "&"), ("\\{", "{"), ("\\}", "}"), ("\\%", "%"), ("\\$", "$"),
                 ("\\ldots", "..."), ("\\textasciitilde{}", "~"), ("~", " ")):
        t = t.replace(a, b)
    return t


def tabular_cols(spec: str) -> int:
    s = re.sub(r"[@!<>]\{(?:[^{}]|\{[^{}]*\})*\}", "", spec)
    s = re.sub(r"[pmbw]\{[^}]*\}", "c", s)
    s = re.sub(r"\*\{(\d+)\}\{([^}]*)\}", lambda m: m.group(2) * int(m.group(1)), s)
    return sum(1 for ch in s if ch in "lcrXc")


def convert(cfg: dict[str, Any], work: Path, pdf: Path, out_md: Path, figdir: Path, figrel: str) -> list[str]:
    main = cfg["main"]
    src_text = (work / main).read_text(encoding="utf-8")
    text = strip_comments(src_text)

    # inline \input{sec_*.tex} and other non-figure inputs
    def inline(m: re.Match[str]) -> str:
        name = m.group(1)
        if name == "glyphtounicode":
            return ""
        f = work / (name if name.endswith(".tex") else name + ".tex")
        if Path(name).stem.startswith(cfg.get("fig_prefix", "fig_")):
            return m.group(0)
        if not f.exists():
            raise SetupError(f"\\input{{{name}}}: {f} not found")
        return strip_comments(f.read_text(encoding="utf-8"))
    text = re.sub(r"\\input\{([^}]*)\}", inline, text)

    pre, _, rest = text.partition("\\begin{document}")
    body, _, _ = rest.partition("\\end{document}")
    labels, cites = aux_maps(work / (main[:-4] + ".aux"))
    notes: list[str] = []
    store: dict[str, str] = {}

    def token(kind: str, val: str) -> str:
        k = f"ZZ{kind}{len(store):04d}ZZ"
        store[k] = val
        return k

    # posters: \thispagestyle{empty} ... \newpage blocks that draw a page overlay
    posters = cfg.get("poster_marker")
    figdir.mkdir(parents=True, exist_ok=True)
    stem = cfg["id"]
    if posters:
        blocks = list(re.finditer(r"(?:\\afterpage\{)?\\thispagestyle\{empty\}.*?(?:\\newpage|\\clearpage\})", body, re.S))
        pages = poster_pages(pdf, posters)
        if len(blocks) != len(pages):
            raise CheckError(f"{len(blocks)} poster blocks in the source but {len(pages)} pages without the "
                             f"running header {posters!r}: {pages}")
        for k, (b, pg) in enumerate(reversed(list(zip(blocks, pages)))):
            n = len(blocks) - k
            img = figdir / f"{stem}_page{pg:02d}.jpg"
            render_page(pdf, pg, img, int(cfg.get("poster_dpi", 100)))
            body = body[:b.start()] + f"\n\n\\includegraphics{{{figrel}/{img.name}}}\n\n" + body[b.end():]
            notes.append(f"poster {n}: PDF page {pg}")
    # figure files
    fig_jobs: list[tuple[str, Path]] = []

    def fig(m: re.Match[str]) -> str:
        name = Path(m.group(1)).stem
        png = figdir / f"{stem}_{name}.png"
        fig_jobs.append(((work / (name + ".tex")).read_text(encoding="utf-8"), png))
        return f"\\includegraphics{{{figrel}/{png.name}}}"
    body = re.sub(r"\\resizebox\{[^}]*\}\{!\}\{\\input\{([^}]*)\}\}", fig, body)
    body = re.sub(r"\\input\{([^}]*)\}", fig, body)
    if fig_jobs:
        sp = standalone_preamble(pre, cfg.get("fig_width", "17cm"))
        engine: str = cfg["engine"]
        dpi = int(cfg.get("fig_dpi", 200))

        def job(j: tuple[str, Path]) -> None:
            render_fig(work, sp, j[0], engine, j[1], dpi)
        with cf.ThreadPoolExecutor(max_workers=6) as ex:
            list(ex.map(job, fig_jobs))
        notes.append(f"{len(fig_jobs)} figure(s) rendered")
    # figure numbers into captions
    def number_fig(m: re.Match[str]) -> str:
        env = m.group(0)
        lm = re.search(r"\\label\{([^}]*)\}", env)
        if lm is None or lm.group(1) not in labels:
            return env
        return env.replace("\\caption{", f"\\caption{{Figure {labels[lm.group(1)]}. ", 1)
    body = re.sub(r"\\begin\{figure\}.*?\\end\{figure\}", number_fig, body, flags=re.S)

    # bibliography from the .bbl, numbered as in the PDF
    bbl = work / (main[:-4] + ".bbl")
    if bbl.exists() and "\\bibliography{" in body:
        items: list[str] = []
        bt = bbl.read_text(encoding="utf-8", errors="replace")
        for m in re.finditer(r"\\bibitem(?:\[[^\]]*\])?\{([^}]*)\}(.*?)(?=\\bibitem|\\end\{thebibliography\})", bt, re.S):
            key, entry = m.group(1), m.group(2)
            entry = re.sub(r"\\BIBentry\w*\{[^}]*\}|\\BIBdecl|\\newblock", " ", entry)
            items.append(f"{{[}}{cites.get(key, '?')}{{]}}~{entry.strip()}\\par\n")
        body = re.sub(r"\{\\footnotesize\\renewcommand\{\\section\}\[2\]\{[^\n]*?\\bibliography\{[^}]*\}(?:\\par)?\}",
                      lambda _m: "\\section*{References}\n" + "".join(items), body)
        if "\\bibliography{" in body:
            raise CheckError("the \\bibliography command was not replaced")
        notes.append(f"{len(items)} references")

    # page references -> section links (resolved after pandoc, by heading order)
    body = re.sub(r"\\phantomsection\\addcontentsline\{toc\}\{part\}\{([^}]*)\}", r"\\section*{\1}", body)
    body = re.sub(r"\{\\LARGE\\bfseries [^}]*\}\\par\\vspace\{2pt\}", "", body)
    # errata editions (tools/errata.py): a corrected passage keeps its text, marked with a link to its
    # appendix entry; its location label stays a label, so the appendix's page reference links back
    body, _ = replace_macro(body, "errloc", 1, lambda a: f"\\phantomsection\\label{{errloc:{a[0]}}}")
    body = body.replace("\\protect\\erratum", "\\erratum")
    body, nerr = replace_macro(body, "erratum", 2,
                               lambda a: f"\\textbf{{\\hyperlink{{erratum-{a[0]}}}{{[errata: {a[0]}]}}}} {a[1]}")
    if nerr:
        notes.append(f"{nerr} errata passage(s)")
    body, _ = replace_macro(body, "sect", 1, lambda a: f"\\subsection*{{{a[0]}}}")
    body, nex = replace_macro(body, "exhibit", 2, lambda a: f"\\section*{{Exhibit {a[0]}: {a[1]}}}")
    body, _ = replace_macro(body, "sub", 1, lambda a: f"\\subsection*{{{a[0]}}}")
    heads = list(re.finditer(r"\\(?:sub)*section\*\{", body))
    label_head: dict[str, int] = {}
    for m in re.finditer(r"\\label\{([^}]*)\}", body):
        idx = sum(1 for h in heads if h.start() < m.start()) - 1
        label_head[m.group(1)] = idx
    prefs: dict[str, tuple[str, str, str | None]] = {}

    def pref(m: re.Match[str]) -> str:
        word, a, b = m.group(1), m.group(2), m.group(3)
        for lab in (a, b):
            if lab is not None and lab not in label_head:
                raise CheckError(f"\\pageref{{{lab}}}: no heading precedes the label")
        k = token("PREF", "")
        prefs[k] = (word or "", a, b)
        return k
    body = re.sub(r"(pages?)?~?\s*\\pageref\{([^}]*)\}(?:--\\pageref\{([^}]*)\})?", pref, body)
    body = re.sub(r"\\ref\{([^}]*)\}", lambda m: labels.get(m.group(1), "??"), body)
    body = re.sub(r"\\cite\{([^}]*)\}",
                  lambda m: "[" + ", ".join(cites.get(k.strip(), "?") for k in m.group(1).split(",")) + "]", body)
    body = re.sub(r"\\(phantomsection|label\{[^}]*\})", "", body)

    # code
    body, _ = replace_macro(body, "lean", 1, lambda a: token("CODE", a[0].strip()))
    body, _ = replace_macro(body, "code", 1, lambda a: token("CODE", code_text(a[0], False)))
    # boxes and quotes
    body, _ = replace_macro(body, "pullquote", 1, lambda a: f"\\begin{{quote}}\\textbf{{{a[0]}}}\\end{{quote}}")
    body = re.sub(r"\\begin\{filecard\}\{([^}]*)\}", r"\\textbf{\1}\\par ", body)
    body = body.replace("\\end{filecard}", "")
    body = re.sub(r"\\begin\{tcolorbox\}(\[[^\]]*\])?", "", body).replace("\\end{tcolorbox}", "")
    body = re.sub(r"\\begin\{multicols\}\{\d+\}", "", body).replace("\\end{multicols}", "")
    body = re.sub(r"\\tableofcontents", "", body)
    # glyph macros
    for k, v in cfg.get("glyphs", {}).items():
        body = re.sub(r"\\" + k + r"(?![A-Za-z])\s*", v, body)
    body = re.sub(r"\\[td]frac(?![A-Za-z])", r"\\frac", body)
    # tables: tabularx / xltabular -> longtable with plain columns
    out_parts: list[str] = []
    pos = 0
    for m in re.finditer(r"\\begin\{(xltabular|tabularx)\}", body):
        if m.start() < pos:
            continue
        _, e = args_at(body, m.end(), 1)
        spec, e2 = args_at(body, e, 1)
        out_parts.append(body[pos:m.start()])
        out_parts.append("\\begin{longtable}{" + "l" * tabular_cols(spec[0]) + "}")
        pos = e2
    out_parts.append(body[pos:])
    body = "".join(out_parts)
    body = re.sub(r"\\end\{(xltabular|tabularx)\}", r"\\end{longtable}", body)
    body = re.sub(r"\\endfirsthead.*?\\endhead", r"\\endhead", body, flags=re.S)
    body = body.replace("\\\\*", "\\\\")
    body = re.sub(r"\\begin\{tabular\}\{((?:[^{}]|\{(?:[^{}]|\{[^{}]*\})*\})*)\}",
                  lambda m: "\\begin{tabular}{" + "l" * tabular_cols(m.group(1)) + "}", body)
    # graphics: other included images, downscaled copies
    def graphic(m: re.Match[str]) -> str:
        path = m.group(2)
        if path.startswith(figrel + "/"):
            return f"\\includegraphics{{{path}}}"
        srcf = work / path
        if not srcf.exists():
            raise SetupError(f"\\includegraphics{{{path}}}: not found")
        dst = figdir / f"{stem}_{srcf.stem}.jpg"
        shutil.copy(srcf, dst)
        return f"\\includegraphics{{{figrel}/{dst.name}}}"
    body = re.sub(r"\\includegraphics(\[[^\]]*\])?\{([^}]*)\}", graphic, body)

    doc = "\\documentclass{article}\n\\begin{document}\n" + body + "\n\\end{document}\n"
    (work / "_md_input.tex").write_text(doc, encoding="utf-8")
    r = subprocess.run([pandoc_path(), "_md_input.tex", "-f", "latex", "-t", "gfm-tex_math_gfm+tex_math_dollars",
                        "--wrap=none", "-o", "_md_output.md"], cwd=work, capture_output=True, text=True, check=False)
    if r.returncode != 0:
        raise CheckError(f"pandoc failed: {r.stderr.strip()[-600:]}")
    md = (work / "_md_output.md").read_text(encoding="utf-8")
    md = md.replace("\u00a0", " ")  # non-breaking spaces: plain in Markdown, and stable heading anchors

    # headings in order -> anchors
    md_heads = [h.group(2).strip() for h in re.finditer(r"^(#+) (.+)$", md, re.M)]
    if len(md_heads) != len(heads):
        raise CheckError(f"{len(heads)} headings in the source but {len(md_heads)} in the Markdown")

    def link(i: int) -> str:
        t = md_heads[i]
        return f"[{t}](#{gfm_slug(t)})"
    for tok, (word, la, lb) in prefs.items():
        ia, ib = label_head[la], (label_head[lb] if lb else None)
        if ib is None or ib == ia:
            txt = ("section " if word else "") + link(ia)
        else:
            txt = f"sections {link(ia)} to {link(ib)}"
        md = md.replace(tok, txt)
    for tok, val in store.items():
        if tok in md:
            md = md.replace(tok, f"`{val}`" if "CODE" in tok else val)
    md = re.sub(r"^\s*</?div[^>]*>\s*$", "", md, flags=re.M)
    md = re.sub(r"!\[image\]\(([^)]*_page(\d+)\.jpg)\)",
                lambda m: f"![Poster: page {int(m.group(2))} of the PDF edition]({m.group(1)})", md)
    md = re.sub(r"\n{3,}", "\n\n", md).strip() + "\n"
    header = cfg.get("md_header")
    if header:
        md = header.strip() + "\n\n" + md
    # checks
    left = re.findall(r"ZZ(?:CODE|PREF)\d{4}ZZ", md)
    if left:
        raise CheckError(f"{len(left)} placeholder(s) survived the conversion: {left[:3]}")
    if "\u2014" in md:
        raise CheckError("the Markdown contains an em dash")
    if "??" in md:
        raise CheckError("an unresolved \\ref (??) in the Markdown")
    out_md.write_text(md, encoding="utf-8")
    notes.append(f"{len(md_heads)} headings, {len(prefs)} page references linked, {nex} exhibits")
    return notes


def housekeeping(src: Path, pdf: Path) -> list[str]:
    """Every build: the status refresh in proposal mode, the lint, the recap and figure checks (docs/plans/
    DOC_HOUSEKEEPING.md). Reported, never fatal here; tools/drafts.py check is the gate."""
    tools = ROOT / "tools"
    jobs = [("status", [sys.executable, str(tools / "docs_status.py"), "--root", str(ROOT), "refresh"]),
            ("lint", [sys.executable, str(tools / "docs_lint.py"), str(src), "--quiet"]),
            ("recaps", [sys.executable, str(tools / "docs_recaps.py"), str(src), "--pdf", str(pdf)]),
            ("figures", [sys.executable, str(tools / "figures_check.py"), "--root", str(ROOT)])]
    out: list[str] = []
    for name, argv in jobs:
        r = subprocess.run(argv, capture_output=True, text=True, errors="replace", check=False)
        lines = [ln for ln in (r.stdout + r.stderr).strip().splitlines() if ln.strip()]
        if name == "status":
            out.extend(f"  {ln}" for ln in lines if ln.startswith("PROPOSE"))
        if name == "recaps":
            out.extend(f"  {ln}" for ln in lines if ln.startswith("FLAG"))
        if name == "figures":
            out.extend(f"  {ln}" for ln in lines if ln.startswith("REFUSED"))
        out.append(f"{name}: {lines[-1] if lines else f'no output (exit {r.returncode})'}")
    return out


def file_draft(tex: Path, pdf: Path) -> str:
    """Post-build step: a DRAFT-stamped source's PDF is filed under docs/drafts/ (tools/drafts.py register-built);
    an unstamped source, such as a released edition, is left alone."""
    r = subprocess.run([sys.executable, str(ROOT / "tools" / "drafts.py"), "register-built", str(tex), "--pdf",
                        str(pdf)], capture_output=True, text=True, errors="replace", check=False)
    if r.returncode != 0:
        raise CheckError(f"tools/drafts.py register-built: {(r.stdout + r.stderr).strip()}")
    return r.stdout.strip()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("--paper", required=True, help="id of a [[paper]] in the config (default tools/tex2md.toml)")
    ap.add_argument("--config", type=Path, default=ROOT / "tools" / "tex2md.toml")
    ap.add_argument("--md-only", action="store_true", help="leave the committed PDF alone; write only the Markdown")
    a = ap.parse_args(argv)
    papers: list[dict[str, Any]] = toml_loads(a.config.read_text(encoding="utf-8")).get("paper", [])
    cfgs: dict[str, dict[str, Any]] = {p["id"]: p for p in papers}
    if a.paper not in cfgs:
        print(f"setup error: no [[paper]] with id {a.paper!r} in {a.config}")
        return 2
    cfg: dict[str, Any] = cfgs[a.paper]
    try:
        with tempfile.TemporaryDirectory(prefix=f"tex2md_{a.paper}_") as td:
            work = Path(td) / "src"
            pdf = build_pdf(ROOT / cfg["src"], cfg["main"], cfg["engine"], bool(cfg.get("bib", False)), work)
            out_md: Path = ROOT / str(cfg["md"])
            figdir: Path = ROOT / str(cfg["figs"])
            figrel = os.path.relpath(figdir, out_md.parent).replace(os.sep, "/")
            for old in figdir.glob(f"{cfg['id']}_*"):
                old.unlink()
            notes = convert(cfg, work, pdf, out_md, figdir, figrel)
            HOUSEKEEPING.extend(housekeeping(ROOT / cfg["src"], pdf))
            if not a.md_only:
                shutil.copy(pdf, ROOT / cfg["pdf"])
                notes.append(f"PDF written: {cfg['pdf']}")
                notes.append(file_draft(ROOT / cfg["src"] / cfg["main"], ROOT / cfg["pdf"]))
    except SetupError as e:
        print(f"setup error: {e}")
        return 2
    except CheckError as e:
        print(f"error: {e}")
        return 1
    print(f"tex2md {a.paper}: {cfg['md']} ({'; '.join(notes)})")
    print("housekeeping summary (docs/plans/DOC_HOUSEKEEPING.md):")
    for line in HOUSEKEEPING:
        print(f"  {line}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
