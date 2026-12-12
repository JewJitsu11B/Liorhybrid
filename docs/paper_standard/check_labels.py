"""Check that every key in a .bib file equals the label BibTeX's alpha/amsalpha style generates for it.

Usage: python3 check_labels.py [references.bib] [paper.tex ...]
With .tex files it also checks that every \\cite key is in the .bib file (BibTeX itself drops uncited entries).
Requires pybtex (pip install pybtex), whose alpha label style is a port of alpha.bst.
"""
import re
import sys

from pybtex.database import parse_file
from pybtex.style.labels.alpha import LabelStyle

args = sys.argv[1:] or ["references.bib"]
bib, texs = args[0], args[1:]
db = parse_file(bib)
entries = list(db.entries.values())
labels = list(LabelStyle().format_labels(entries))
ok = fail = 0
for e, lab in zip(entries, labels):
    good = e.key == lab
    ok += good
    fail += not good
    print(("PASS" if good else "FAIL"), f"{e.key} -> {lab}")
if texs:
    cited = set()
    for t in texs:
        for grp in re.findall(r"\\cite[a-z]*\*?(?:\[[^\]]*\])?\{([^}]*)\}", open(t).read()):
            cited |= {k.strip() for k in grp.split(",")}
    keys = set(db.entries)
    for k in sorted(cited - keys):
        print("FAIL cited but not in bib:", k)
        fail += 1
print(f"PASS {ok} / FAIL {fail}")
sys.exit(1 if fail else 0)
