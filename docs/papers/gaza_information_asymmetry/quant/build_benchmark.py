"""Convert two published datasets to the scrape JSONL format for the HF/open-data benchmark.

B-P3: wdj1995 geotagged reply tweets, profile country in {US, UK, CA, AU, IE, NZ} (English
      originals), <=5 per handle, time-stratified random draw (equal per month).
B-P2: GramGrin Hebrew Telegram channels (Israeli right/mainstream commentators), random draw
      stratified by channel x month.
Usage: python3 -I build_benchmark.py <wdj_dir> <gramgrin_dir> <out_dir> <n_per_pop>
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import random
import sys
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import openpyxl

SALT = "gaza-ia-2026"
SEED = 20261220
WEST = {"United States", "United Kingdom", "Canada", "Australia", "Ireland", "New Zealand",
        "USA", "UK", "US", "GBR", "CAN", "AUS", "IRL", "NZL"}


def ah(x: str) -> str:
    return hashlib.sha256((SALT + x).encode()).hexdigest()[:16]


def stratified(rows: list[dict[str, Any]], key: str, n: int, rng: random.Random) -> list[dict[str, Any]]:
    by: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by[r[key]].append(r)
    per = max(1, n // len(by))
    out: list[dict[str, Any]] = []
    for k in sorted(by):
        out += rng.sample(by[k], min(per, len(by[k])))
    return out


def wdj(d: Path, n: int, rng: random.Random) -> list[dict[str, Any]]:
    wb = openpyxl.load_workbook(d / "geotagged-tweets-99526.xlsx", read_only=True)
    ws = wb.active
    if ws is None:
        raise ValueError("workbook has no active sheet")
    it = ws.iter_rows(values_only=True)
    hdr = [str(h) for h in next(it)]
    ix = {h: i for i, h in enumerate(hdr)}
    tcol = "Translate_to_English"
    rows: list[dict[str, Any]] = []
    per_user: dict[str, int] = defaultdict(int)
    for v in it:
        c = str(v[ix["new_country"]] or "") if "new_country" in ix else ""
        a3 = str(v[ix["ISO_alpha3"]] or "") if "ISO_alpha3" in ix else ""
        if c not in WEST and a3 not in WEST:
            continue
        url = str(v[ix["Tweet_URL"]] or "")
        handle = url.split("/")[3] if url.count("/") >= 4 else url
        per_user[handle] += 1
        if per_user[handle] > 5:
            continue
        ts = str(v[ix["Timestamp"]] or "")
        txt = str(v[ix[tcol]] or "")
        rows.append({"source": "x:wdj1995", "id": ah(url), "author": ah(handle), "time": ts, "month": ts[:7],
                     "lang": "en", "text": txt, "is_reply": True, "engagement": {}})
    print("wdj1995 western rows after per-user cap:", len(rows), "header:", hdr)
    s = stratified(rows, "month", n, rng)
    for r in s:
        r.update(population="P3", frame="hf_wdj1995_western", dataset="open:wdj1995")
    return s


def gramgrin(d: Path, n: int, rng: random.Random) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for z in sorted(d.glob("*.zip")):
        with zipfile.ZipFile(z) as zf:
            for name in zf.namelist():
                if not name.lower().endswith(".csv"):
                    continue
                raw = zf.read(name).decode("utf-8-sig", "replace")
                for r in csv.DictReader(io.StringIO(raw)):
                    txt = (r.get("text") or r.get("message") or "").strip()
                    ch = r.get("channel") or name.split("/")[-1].split("_")[0]
                    date = (r.get("date") or "")[:10]
                    if not txt:
                        continue
                    rows.append({"source": "telegram:gramgrin", "id": ah(f"{ch}/{r.get('msg_id') or r.get('id')}"),
                                 "author": ah(ch), "time": date, "stratum": f"{ch}|{date[:7]}", "lang": "he",
                                 "text": txt, "is_reply": False, "engagement": {}})
    print("gramgrin rows:", len(rows), "channels:", len({r['author'] for r in rows}))
    s = stratified(rows, "stratum", n, rng)
    for r in s:
        r.update(population="P2", frame="hf_gramgrin_telegram", dataset="open:gramgrin")
    return s


if __name__ == "__main__":
    rng = random.Random(SEED)
    out = Path(sys.argv[3]); out.mkdir(parents=True, exist_ok=True)
    n = int(sys.argv[4])
    for name, rs in [("P3__hf_wdj1995_western", wdj(Path(sys.argv[1]), n, rng)),
                     ("P2__hf_gramgrin_telegram", gramgrin(Path(sys.argv[2]), n, rng))]:
        (out / f"{name}.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rs) + "\n")
        print(name, len(rs))
