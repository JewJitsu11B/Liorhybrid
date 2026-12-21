"""Collect public posts for the three populations (P1 Gaza, P2 Israel, P3 West).

Sources (public, no login): Bluesky public AppView API, Arctic Shift (Reddit archive),
Telegram public channel web previews (t.me/s/<channel>). Output: JSONL, one post per line,
with source, id, author hash (never the raw handle), time, lang, text, url, and the sampling
frame that put it in a population. Population membership is a property of the FRAME, stated
per record; it is not inferred from the text.

Usage: python3 -I scrape.py frames.toml out_dir
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
import time
import tomllib
import urllib.parse
import urllib.request
from html import unescape
from pathlib import Path
from typing import Any, Iterator

UA = "research-client/0.1 (academic study of public discourse)"
SALT = "gaza-ia-2026"


def get(url: str, retries: int = 4) -> bytes:
    for k in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=30) as r:
                return bytes(r.read())
        except Exception as e:  # noqa: BLE001 - network errors of every kind are retried
            if k == retries - 1:
                raise RuntimeError(f"{url}: {e}") from e
            time.sleep(2 ** (k + 1))
    raise AssertionError("unreachable")


def author_hash(handle: str) -> str:
    return hashlib.sha256((SALT + handle).encode()).hexdigest()[:16]


def bluesky(query: str, lang: str | None, limit: int) -> Iterator[dict[str, Any]]:
    cursor = ""
    n = 0
    while n < limit:
        q = {"q": query, "limit": "100", "sort": "latest"}
        if lang:
            q["lang"] = lang
        if cursor:
            q["cursor"] = cursor
        data = json.loads(get("https://public.api.bsky.app/xrpc/app.bsky.feed.searchPosts?" + urllib.parse.urlencode(q)))
        posts = data.get("posts", [])
        if not posts:
            return
        for p in posts:
            rec = p.get("record", {})
            yield {"source": "bluesky", "id": p["uri"], "author": author_hash(p["author"]["handle"]),
                   "time": rec.get("createdAt"), "lang": (rec.get("langs") or [None])[0],
                   "text": rec.get("text", ""), "is_reply": "reply" in rec,
                   "engagement": {"likes": p.get("likeCount", 0), "reposts": p.get("repostCount", 0)}}
            n += 1
        cursor = data.get("cursor", "")
        if not cursor:
            return
        time.sleep(1.0)


def reddit(subreddit: str, query: str, after: str, before: str, limit: int, kind: str) -> Iterator[dict[str, Any]]:
    n = 0
    cur_after = after
    while n < limit:
        q = {"subreddit": subreddit, "limit": "100", "after": cur_after, "before": before, "sort": "asc"}
        if query:
            q["body" if kind == "comments" else "query"] = query
        data = json.loads(get(f"https://arctic-shift.photon-reddit.com/api/{kind}/search?" + urllib.parse.urlencode(q)))
        rows = data.get("data", [])
        if not rows:
            return
        for r in rows:
            text = r.get("body") or ((r.get("title") or "") + "\n" + (r.get("selftext") or ""))
            yield {"source": f"reddit:{subreddit}", "id": r["id"], "author": author_hash(r.get("author", "")),
                   "time": r.get("created_utc"), "lang": None, "text": text, "is_reply": kind == "comments",
                   "engagement": {"score": r.get("score", 0)},
                   # Self-chosen, public, per-subreddit flair: the locality instrument. Kept raw in the
                   # untracked scrape only; analysis uses the coarse category from flair_category().
                   "flair": r.get("author_flair_text")}
            n += 1
        cur_after = str(int(rows[-1]["created_utc"]) + 1)
        time.sleep(1.0)


def reddit_stratified(subreddit: str, query: str, after: str, before: str, per_stratum: int,
                      kind: str) -> Iterator[dict[str, Any]]:
    """Time-stratified sample: half-month strata from `after` to `before`; in each stratum take
    the first `per_stratum` matching items in time order from the stratum's start. Equal
    allocation per stratum keeps the sample spread over the whole window."""
    import datetime as dt
    d0 = dt.date.fromisoformat(after)
    d1 = dt.date.fromisoformat(before)
    starts: list[dt.date] = []
    d = d0
    while d < d1:
        starts.append(d)
        d = d.replace(day=16) if d.day == 1 else (d.replace(day=1) + dt.timedelta(days=32)).replace(day=1)
    for i, s0 in enumerate(starts):
        s1 = starts[i + 1] if i + 1 < len(starts) else d1
        try:
            yield from reddit(subreddit, query, s0.isoformat(), s1.isoformat(), per_stratum, kind)
        except RuntimeError as e:
            print(f"stratum {s0} of r/{subreddit}: skipped after retries: {e}")


TG_MSG = re.compile(r'data-post="([^"]+)".*?<div class="tgme_widget_message_text[^>]*>(.*?)</div>.*?datetime="([^"]+)"', re.S)


def telegram(channel: str, limit: int, after: str | None = None, before: str | None = None) -> Iterator[dict[str, Any]]:
    """Newest-first walk of a public channel preview. `limit` caps the number of posts. `after` and
    `before` are ISO dates or datetimes (UTC): only posts with after <= time < before are yielded, and
    the walk stops at the first page that lies wholly before `after`. Used to give two channels the
    same window."""
    cursor = ""
    n = 0
    lo = (after + "T00:00:00+00:00")[:25] if after and len(after) == 10 else after
    hi = (before + "T00:00:00+00:00")[:25] if before and len(before) == 10 else before
    while n < limit:
        url = f"https://t.me/s/{channel}" + (f"?before={cursor}" if cursor else "")
        html = get(url).decode("utf-8", "replace")
        msgs = TG_MSG.findall(html)
        if not msgs:
            return
        for post_id, body, ts in reversed(msgs):
            if (lo and ts < lo) or (hi and ts >= hi):
                continue
            text = unescape(re.sub(r"<br\s*/?>", "\n", re.sub(r"<(?!br)[^>]+>", "", body)))
            yield {"source": f"telegram:{author_hash(channel)}", "id": post_id.split("/")[-1], "author": author_hash(channel),
                   "time": ts, "lang": None, "text": text, "is_reply": False, "engagement": {}}
            n += 1
            if n >= limit:
                return
        if lo and max(ts for _, _, ts in msgs) < lo:
            return
        oldest = min(int(p.split("/")[-1]) for p, _, _ in msgs)
        if oldest <= 1:
            return
        cursor = str(oldest)
        time.sleep(1.5)


def main(frames_path: str, out_dir: str) -> None:
    frames = tomllib.loads(Path(frames_path).read_text())
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for f in frames["frame"]:
        path = out / f"{f['population']}__{f['name']}.jsonl"
        seen: set[str] = set()
        it: Iterator[dict[str, Any]]
        if f["source"] == "bluesky":
            it = bluesky(f["query"], f.get("lang"), f["limit"])
        elif f["source"] == "reddit":
            it = reddit_stratified(f["subreddit"], f.get("query", ""), f["after"], f["before"],
                                   f.get("per_stratum", 100), f.get("kind", "comments"))
        elif f["source"] == "telegram":
            it = telegram(f["channel"], f["limit"], f.get("after"), f.get("before"))
        else:
            raise ValueError(f["source"])
        n = 0
        try:
            with path.open("w") as fh:
                for rec in it:
                    if rec["id"] in seen:
                        continue
                    seen.add(rec["id"])
                    rec["population"] = f["population"]
                    rec["frame"] = f["name"]
                    if "dataset" in f:  # names the stratum when one population has several scraped frames
                        rec["dataset"] = f["dataset"]
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    n += 1
        except RuntimeError as e:
            print(f"frame {f['name']}: stopped early: {e}")
        print(f"{f['population']:<3} {f['name']:<32} {n} posts")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
