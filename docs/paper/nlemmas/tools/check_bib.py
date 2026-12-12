"""Check references.bib against the paper (PAPER_STANDARD.md §2 item 5 and §9).

Usage: python3 tools/check_bib.py            (from docs/paper/nlemmas)

1. Every .bib entry has the fields its type needs (the rule of docs/paper_standard/check_refs.py).
2. The .bib has exactly as many entries as the printed reference list in src/paper.py, in the same order,
   and entry k agrees with printed item [k] on year, DOI (if any) and title words.
3. In the body text, citations [n] first appear in the order 1, 2, 3, ... (IEEE numbering by first citation),
   and every printed entry is cited at least once.
Prints PASS/FAIL counts and exits 1 on any failure.
"""
import os
import re
import sys

from pybtex.database import parse_file

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
REQUIRED: dict[str, list[str]] = {
    "article": ["author", "title", "journal", "volume", "pages", "year"],
    "inproceedings": ["author", "title", "booktitle", "pages", "year"],
    "incollection": ["author", "title", "booktitle", "publisher", "pages", "year"],
    "book": ["author", "title", "publisher", "address", "year"],
}
ok = fail = 0


def check(cond: bool, msg: str) -> None:
    global ok, fail
    if cond:
        ok += 1
    else:
        fail += 1
        print("FAIL", msg)


def words(t: str) -> set[str]:
    for a_, b_ in (('{\\"U}', "Ü"), ('{\\"u}', "ü"), ('{\\"A}', "Ä"), ('\\"u', "ü"), ("\\'e", "é")):
        t = t.replace(a_, b_)
    t = re.sub(r"[{}]", "", t)
    return {w for w in re.findall(r"[A-Za-zÀ-ÿ]{4,}", t.lower())}


db = parse_file(os.path.join(ROOT, "references.bib"))
entries = list(db.entries.items())
for key, e in entries:
    need = REQUIRED.get(e.type, ["title", "year"])
    have = {f.lower() for f in e.fields} | ({"author"} if "author" in e.persons else set())
    check(all(f in have for f in need), f"{key}: missing {[f for f in need if f not in have]}")

src = open(os.path.join(ROOT, "src", "paper.py"), encoding="utf-8").read()
a = src.index('S.append(P("References", "h1"))')
b = src.index("# ============================================================ Appendix A")
printed = re.findall(r'^\s*"\[(\d+)\] (.*)",\s*$', src[a:b], flags=re.M)
check(len(printed) == len(entries), f"{len(printed)} printed references but {len(entries)} .bib entries")
for k, ((num, text), (key, e)) in enumerate(zip(printed, entries), 1):
    check(int(num) == k, f"printed item {num} is in position {k}")
    check(e.fields.get("year", "") in text, f"[{k}] {key}: year {e.fields.get('year')} not in printed text")
    doi = e.fields.get("doi")
    check(doi is None or doi in text, f"[{k}] {key}: DOI {doi} not in printed text")
    check(("doi:" in text) == (doi is not None), f"[{k}] {key}: DOI present in one of .bib / printed list only")
    tw = words(e.fields.get("title", ""))
    check(len(tw) == 0 or len(tw & words(text)) >= 0.8 * len(tw), f"[{k}] {key}: title does not match printed text")

# citations in the body: [n] or [n, m] preceded by a space, '(' or the opening quote of a source string (not code indices like x[1]); skip intervals [0, 1]
body = src[:a] + src[b:]
first: list[int] = []
for m in re.finditer(r"(?<=[\s(\"])\[(\d+(?:,\s*\d+)*)\]", body):
    for n in (int(x) for x in m.group(1).split(",")):
        if 1 <= n <= len(printed) and n not in first and not m.group(1).startswith("0"):
            first.append(n)
check(first == sorted(first), f"first-citation order is {first}, not increasing")
missing = [n for n in range(1, len(printed) + 1) if n not in first]
check(not missing, f"printed but never cited: {missing}")
print(f"first-citation order: {first}")
print(f"PASS {ok} / FAIL {fail}")
sys.exit(1 if fail else 0)
