"""Navigation check on a built FM PDF (rev. 19): per page, the reading-path footnotes and the footer.
Findings: self-loop (a note's next page is its own page), duplicate notes of one path on a page, and a note that
disagrees with the footer on the same page (footer = the path's next stop after this page). Exit 2 on findings.
Usage: python3 navcheck.py FM.pdf"""
import re
import subprocess
import sys
pdf = sys.argv[1]
m = re.search(r"Pages:\s+(\d+)", subprocess.run(["pdfinfo", pdf], capture_output=True, text=True).stdout)
if m is None:
    sys.exit(f"navcheck: no page count for {pdf}")
n = int(m.group(1))
bad: list[str] = []
for p in range(1, n + 1):
    t = subprocess.run(["pdftotext", "-f", str(p), "-l", str(p), "-layout", pdf, "-"], capture_output=True, text=True).stdout
    flat = re.sub(r"\s+", " ", t)
    notes = re.findall(r"(?:Next for ([A-Z]): (?:p\. ?(\d+)|(below) on this page)|End of path ([A-Z])\.)", flat)
    foot = re.search(r"Paths: (.*?)Page \d+ of", flat) or re.search(r"Reading paths \(optional.*?\): (.*?)Page \d+ of", flat)
    fmap: dict[str, int | None] = {}
    if foot:
        for L, rest in re.findall(r"\b([MCPGRS]) (?:[A-Za-z ()]*?)(end|p\. ?\d+)", foot.group(1)):
            fmap.setdefault(L, None if rest == "end" else int(re.sub(r"\D", "", rest)))
    seen: dict[str, list[int | None]] = {}
    for nl, np_, below, el in notes:
        L = nl or el; nxt = int(np_) if np_ else None
        if below:
            continue                      # the next stop follows on this page: never a self-loop
        seen.setdefault(L, []).append(nxt)
        if nxt == p:
            bad.append(f"p{p}: path {L} self-loop (next p. {p})")
        if L in fmap and fmap[L] != nxt and nxt != p:
            fv = fmap[L]
            bad.append(f"p{p}: path {L} note says {f'p. {nxt}' if nxt else 'end'}, footer says {f'p. {fv}' if fv else 'end'}")
    for L, v in seen.items():
        if len(v) > 1:
            bad.append(f"p{p}: path {L} has {len(v)} notes on one page that leave it")
print(f"pages {n}, findings {len(bad)}")
for b in bad: print("  " + b)
sys.exit(2 if bad else 0)
