"""Check a bibliography for IEEE numeric style (PAPER_STANDARD.md, Section 2 item 5).

Usage: python3 check_refs.py references.bib [paper.tex ...]

Checks: every entry has the fields its type needs. Journal articles and conference papers
without a DOI get a warning, not a failure: older journals (e.g. Amer. Econ. Rev. before 2000) have none.
With .tex files: every \\cite key exists, and the IEEE number of each source (its order of
first citation) is printed. Requires pybtex (pip install pybtex).
"""
import re
import sys

from pybtex.database import parse_file

REQUIRED = {
    "article": ["author", "title", "journal", "volume", "pages", "year"],
    "inproceedings": ["author", "title", "booktitle", "pages", "year"],
    "book": ["author", "title", "publisher", "address", "year"],
}

args = sys.argv[1:] or ["references.bib"]
db = parse_file(args[0])
ok = fail = 0
for key, e in db.entries.items():
    need = REQUIRED.get(e.type, ["title", "year"])
    have = set(f.lower() for f in e.fields) | ({"author"} if "author" in e.persons else set())
    missing = [f for f in need if f not in have]
    if missing:
        print(f"FAIL {key}: missing {', '.join(missing)}")
        fail += 1
    else:
        print(f"PASS {key}")
        ok += 1
    if "doi" not in have and e.type in ("article", "inproceedings"):
        print(f"  warn {key}: no DOI")

order = []
for t in args[1:]:
    for grp in re.findall(r"\\cite[a-z]*\*?(?:\[[^\]]*\])?\{([^}]*)\}", open(t).read()):
        for k in (k.strip() for k in grp.split(",")):
            if k not in order:
                order.append(k)
for n, k in enumerate(order, 1):
    if k in db.entries:
        print(f"PASS [{n}] {k}")
        ok += 1
    else:
        print(f"FAIL [{n}] {k}: cited but not in the .bib file")
        fail += 1
print(f"PASS {ok} / FAIL {fail}")
sys.exit(1 if fail else 0)
