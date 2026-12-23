"""Frame and draw for study E1 (ANALYSIS_PLAN_E1.md, Sections 1 and 3).

list  SET SUB OUT      every archived comment of r/SUB matching the search set (gaza or israel) in the study window; stops on any failure
draw  SET RAW_P RAW_I SEEN KEY ITEMS SEED   apply the inclusion rules, draw 1,000 per frame, write opaque items and the private key

All outputs hold third-party text or identifiers and stay out of every repository. Counts and digests go to stdout.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import random
import re
import sys
import time
import urllib.parse
from collections import Counter
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from scrape import author_hash, get  # noqa: E402

LO, HI = 1735689600, 1796083200          # 2025-01-01 and 2026-12-01, UTC
TERMS = {"gaza": ("Gaza",), "israel": ("Israel", "Zionism", "Zionist", "Zionists", "Zio", "Zios")}
WORD = {"gaza": re.compile(r"\bgaza\b", re.I), "israel": re.compile(r"\b(israel|zionism|zionists?|zios?)\b", re.I)}
EXACT = re.compile(r"\b(israel|zionism|zios)\b", re.I)
API = "https://arctic-shift.photon-reddit.com/api/comments/search?"
N = 1000


def listing(sub: str, term: str, fetch: Callable[[str], bytes], lo: int = LO, hi: int = HI, pause: float = 1.0) -> Iterator[dict[str, Any]]:
    """Pages overlap by one second and are de-duplicated by id, so no comment is lost at a page edge."""
    seen: set[str] = set()
    cur = lo
    while True:
        q = {"subreddit": sub, "body": term, "limit": "100", "after": str(cur - 1), "before": str(hi), "sort": "asc"}
        d = json.loads(fetch(API + urllib.parse.urlencode(q)))
        if not isinstance(d.get("data"), list):
            raise RuntimeError(f"r/{sub}: no data at {cur}: {d.get('error')}")
        rows: list[dict[str, Any]] = d["data"]
        new = [r for r in rows if r["id"] not in seen]
        if not new:
            if len(rows) >= 100:
                raise RuntimeError(f"r/{sub}: a full page of known comments at {cur}")
            return
        for r in new:
            seen.add(r["id"])
            name = r.get("author") or ""
            if lo <= int(r["created_utc"]) < hi:
                yield {"id": r["id"], "sub": sub, "time": int(r["created_utc"]), "text": r.get("body") or "",
                       "author": "" if name in ("", "[deleted]") else author_hash(name), "auto": name == "AutoModerator"}
        cur = int(rows[-1]["created_utc"])
        time.sleep(pause)


def half_month(t: int) -> str:
    d = dt.datetime.fromtimestamp(t, dt.UTC)
    return f"{d:%Y-%m}-{1 if d.day < 16 else 2}"


def norm(t: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"https?://\S+", "", t)).strip().lower()


def frame(rows: list[dict[str, Any]], seen: set[str], word: re.Pattern[str]) -> tuple[list[dict[str, Any]], dict[str, int]]:
    log = {"listed": len(rows), "no_word": 0, "automoderator": 0, "coded_before": 0}
    kept: list[dict[str, Any]] = []
    for r in rows:
        if not word.search(r["text"]):
            log["no_word"] += 1
        elif r["auto"]:
            log["automoderator"] += 1
        elif r["id"] in seen:
            log["coded_before"] += 1
        else:
            kept.append(r)
    kept.sort(key=lambda r: str(r["id"]))
    log["frame"] = len(kept)
    return kept, log


def draw(which: str, raw_p: str, raw_i: str, seen_path: str, key_path: str, items_path: str, seed: int) -> dict[str, Any]:
    rng = random.Random(seed)
    seen = set(json.loads(Path(seen_path).read_text()))
    out: dict[str, Any] = {"set": which, "seed": seed}
    key: list[dict[str, Any]] = []
    items: list[dict[str, str]] = []
    used: set[str] = set()
    for name, path in (("P", raw_p), ("I", raw_i)):
        fr, log = frame([json.loads(x) for x in Path(path).read_text().split("\n") if x.strip()], seen, WORD[which])
        out[name] = {**log, "ids_sha256": hashlib.sha256("\n".join(r["id"] for r in fr).encode()).hexdigest(),
                     "authors": len({r["author"] for r in fr}), "exact": sum(bool(EXACT.search(r["text"])) for r in fr),
                     "israel": sum(bool(re.search(r"\bisrael\b", r["text"], re.I)) for r in fr), "author_counts": dict(Counter(r["author"] for r in fr if r["author"])), "distinct_texts": len({norm(r["text"]) for r in fr}),
                     "strata": dict(sorted(Counter(half_month(r["time"]) for r in fr).items()))}
        for r in rng.sample(fr, N):
            i = f"x{rng.getrandbits(32):08x}"
            while i in used:
                i = f"x{rng.getrandbits(32):08x}"
            used.add(i)
            key.append({"id": i, "frame": name, "src_id": r["id"], "stratum": half_month(r["time"]), "author": r["author"],
                        "terms": sorted({m.lower() for m in re.findall(r"[a-z]+", r["text"], re.I) if WORD[which].fullmatch(m)}),
                        "exact": bool(EXACT.search(r["text"])), "israel": bool(re.search(r"\bisrael\b", r["text"], re.I)), "text_sha": hashlib.sha256(norm(r["text"]).encode()).hexdigest()})
            items.append({"id": i, "text": r["text"]})
    rng.shuffle(items)
    Path(key_path).write_text("\n".join(json.dumps(r) for r in key) + "\n")
    Path(items_path).write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in items) + "\n")
    return out


def main() -> int:
    if sys.argv[1] == "list":
        which, sub, path = sys.argv[2:5]
        tmp = Path(path + ".part")
        seen: set[str] = set()
        per_term: dict[str, int] = {}
        with tmp.open("w") as f:
            for term in TERMS[which]:
                per_term[term] = 0
                for r in listing(sub, term, get):
                    per_term[term] += 1
                    if r["id"] not in seen:
                        seen.add(r["id"])
                        f.write(json.dumps(r, ensure_ascii=False) + "\n")
        tmp.rename(path)          # the final name exists only for a complete listing
        print(f"r/{sub} {which}: complete, {len(seen)} comments, returned per term {per_term}")
        return 0
    if sys.argv[1] == "draw":
        which, raw_p, raw_i, seen_path, key, items, seed = sys.argv[2:9]
        res = draw(which, raw_p, raw_i, seen_path, key, items, int(seed))
        Path(key + ".sizes").write_text(json.dumps(res) + "\n")          # holds author hashes: private
        print(json.dumps({k: {a: b for a, b in v.items() if a != "author_counts"} if isinstance(v, dict) else v for k, v in res.items()}, indent=1))
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
