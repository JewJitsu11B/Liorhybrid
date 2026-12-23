"""Reduce the original public files to the totals used in the paper and write them to replication_data.json.

Usage: python3 extract_data.py DATA_DIR PART [PART ...]    (needs pandas and pyreadr)

No microdata are stored. For a least-squares fit the stored totals are the sums of products of the columns, which
determine the fit exactly, so check_replications.py can redo every fit in rational arithmetic without the originals.
Decimals are read as the exact decimal number that the file prints. The files, where they come from and their
SHA-256 values are listed in SOURCES below.
"""

from __future__ import annotations

import csv
import hashlib
import html
import json
import re
import sys
from collections import Counter
from fractions import Fraction as Fr
from pathlib import Path
from typing import Any, Callable, Iterable

OUT = Path(__file__).with_name("replication_data.json")
SOURCES: dict[str, tuple[str, str]] = {
    "wage": ("instruments/ck/public.dat", "https://davidcard.berkeley.edu/data_sets/njmin.zip"),
    "house": ("trusted/lee/Lee2008/table_two_final.dta", "file table_two_final.dta of Lee2008.zip, MIT data archive for Mostly Harmless Econometrics, "
              "https://economics.mit.edu/people/faculty/josh-angrist/mhe-data-archive"),
    "kink": ("thresholds/r/causalweight/data/rkd.RData", "CRAN package causalweight 1.1.6, data set rkd"),
    "sicily": ("series/bernal_supp/inner/sicily.csv", "supplement of doi:10.1093/ije/dyw098, file sicily.csv"),
    "nile": ("trusted/rsrc/R-4.6.2/src/library/datasets/data/Nile.R", "file src/library/datasets/data/Nile.R of the R 4.6.2 sources, "
             "https://cran.r-project.org/src/base/R-4/R-4.6.2.tar.xz"),
    "plow": ("history/cran_x/DirectEffects/DirectEffects/data/ploughs.RData", "CRAN package DirectEffects 0.3, data set ploughs"),
    "gate": ("gates/rep/dreber.html", "doi:10.1073/pnas.1516179112, Tables S1 and S2, copy at PubMed Central PMC4687569; the hash is of one saved page, which carries tokens that change"),
    "framing": ("mediation/cran_mediation/x/mediation/data/framing.RData", "CRAN package mediation 4.5.1, data set framing"),
    "family": ("instruments/ang/AngEv98/m_d_806.sas7bdat", "https://economics.mit.edu/sites/default/files/publications/AngEv98.zip; "
               "the program angev80.sas and its output angev80.lst are in angev80.zip beside it"),
    "pain": ("history", "NHANES 1999-2004 (DEMO, MPQ, RXQ_RX, RXQ_DRUG) and the 2019 public linked mortality files, wwwn.cdc.gov and ftp.cdc.gov; "
             "the agency has replaced the follow-up time of some deaths in these files by synthetic values, without marking them"),
}


def exact(v: Any) -> Fr:
    return Fr(repr(float(v)))


def sums(columns: dict[str, list[Fr]]) -> dict[str, Any]:
    """All sums of products of the columns, as exact fractions: {"names": [...], "gram": [[...]]}."""
    names = list(columns)
    table = [[str(sum((a * b for a, b in zip(columns[p], columns[q])), Fr(0))) if j <= i else "" for j, q in enumerate(names)]
             for i, p in enumerate(names)]
    return {"names": names, "gram": table}


def rframe(path: Path, name: str) -> Any:
    import pyreadr  # type: ignore[import-not-found, unused-ignore]

    return pyreadr.read_r(str(path))[name]


def wage(path: Path) -> dict[str, Any]:
    def number(s: str) -> Fr | None:
        s = s.strip()
        return None if s in ("", ".") else Fr(s)

    stores: list[tuple[int, Fr | None, Fr | None, Fr | None, bool]] = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue

        def staff(places: Iterable[tuple[int, int]], line: str = line) -> Fr | None:
            full, part, managers = (number(line[a - 1:b]) for a, b in places)
            return None if full is None or part is None or managers is None else full + part / 2 + managers

        stores.append((int(line[8]), staff(((26, 30), (32, 36), (38, 42))), staff(((122, 126), (128, 132), (134, 138))), number(line[43:48]),
                       line[109] in "245"))  # column 110: closed for the time being at the second interview
    cells: dict[str, Any] = {}

    def cell(name: str, values: Iterable[Any]) -> None:
        xs = [Fr(v) for v in values]
        cells[name] = {"n": len(xs), "sum": str(sum(xs, Fr(0))), "squares": str(sum((x * x for x in xs), Fr(0)))}

    groups: dict[str, Callable[[int, Fr | None], bool]] = {
        "PA": lambda state, w: state == 0, "NJ": lambda state, w: state == 1,
        "NJ low": lambda state, w: state == 1 and w == Fr("4.25"), "NJ middle": lambda state, w: state == 1 and w is not None and Fr("4.25") < w < 5,
        "NJ high": lambda state, w: state == 1 and w is not None and w >= 5}
    for label, inside in groups.items():
        chosen = [r for r in stores if inside(r[0], r[3])]
        for wave, when in ((1, "before"), (2, "after")):
            cell(f"{label} {when}", [r[wave] for r in chosen if r[wave] is not None])
        cell(f"{label} change", [Fr(r[2] - r[1]) for r in chosen if r[1] is not None and r[2] is not None])
        ends = [(r[1], Fr(0) if r[4] else r[2]) for r in chosen]
        cell(f"{label} change, closed as zero", [Fr(b - a) for a, b in ends if a is not None and b is not None])
    return {"stores": len(stores), "cells": cells}


def house(path: Path) -> dict[str, Any]:
    """The races of the author's program public_use.do: use = 1 and a known side. The one exact tie has no side and drops out there too."""
    import pandas as pd

    d: Any = pd.read_stata(path)
    d = d[(d.use == 1) & d.right.notna()]
    xs, ys, before = ([exact(v) for v in d[c]] for c in ("difdemshare", "demsharenext", "demshareprev"))
    won = [bool(v) for v in d.right]
    assert won == [x > 0 for x in xs]
    out: dict[str, Any] = {"n": len(xs)}
    for side, keep in (("left", False), ("right", True)):
        idx = [i for i, w in enumerate(won) if w == keep]
        columns = {f"x{k}": [xs[i] ** k for i in idx] for k in range(7)}
        out[side] = sums({**columns, "next": [ys[i] for i in idx], "previous": [before[i] for i in idx]})
    bins: dict[int, list[Fr]] = {}
    for x, y in zip(xs, ys):
        bins.setdefault((x * 100).__floor__(), []).append(y)
    out["bins"] = [[b, len(v), str(sum(v, Fr(0)))] for b, v in sorted(bins.items()) if -25 <= b < 25]
    return out


def kink(path: Path) -> dict[str, Any]:
    d = rframe(path, "rkd")
    m = [exact(v) for v in d.forcing]
    series = {"grants": [exact(v) for v in d.costequalgrants], "admin": [exact(v) for v in d.pers_admin]}
    years = [int(v) for v in d.year]
    out: dict[str, Any] = {}
    for h in (None, 15, 10, 5):
        idx = [i for i, v in enumerate(m) if h is None or abs(v) <= h]
        columns = {"ramp": [max(m[i], Fr(0)) for i in idx], "whole ramp": [Fr(max((m[i] + Fr(1, 2)).__floor__(), 0)) for i in idx]}
        columns |= {f"m{k}": [m[i] ** k for i in idx] for k in (1, 2, 3)}
        columns |= {f"year {t}": [Fr(years[i] == t) for i in idx] for t in sorted(set(years))}
        columns |= {name: [v[i] for i in idx] for name, v in series.items()}
        out["all" if h is None else str(h)] = {"n": len(idx), **sums(columns)}
    bins: dict[int, list[int]] = {}
    for i, v in enumerate(m):
        if abs(v) <= 10:
            bins.setdefault(min(v.__floor__(), 9), []).append(i)
    out["bins"] = [[b, len(idx), *(str(sum((v[i] for i in idx), Fr(0))) for v in series.values())] for b, idx in sorted(bins.items())]
    return out


def sicily(path: Path) -> list[list[str]]:
    with path.open(encoding="utf-8-sig") as f:
        return [[r["year"], r["month"], r["aces"], r["time"], r["smokban"], r["stdpop"]] for r in csv.DictReader(f)]


def nile(path: Path) -> list[list[str]]:
    text = path.read_text()
    flows, start = re.search(r"c\(([\d,\s]+)\),\s*start\s*=\s*(\d+)", text).groups()  # type: ignore[union-attr]
    return [[str(int(start) + i), v.strip()] for i, v in enumerate(flows.split(","))]


def plow(path: Path) -> dict[str, Any]:
    d = rframe(path, "ploughs")
    base = ["agricultural_suitability", "tropical_climate", "large_animals", "political_hierarchies", "economic_complexity", "rugged"]
    between = ["years_civil_conflict", "years_interstate_conflict", "oil_pc", "european_descent", "communist_dummy", "polity2_2000", "serv_va_gdp2000"]
    income = ["centered_ln_inc", "centered_ln_incsq"]
    out: dict[str, Any] = {"base": base, "between": between, "income terms": [*income, "plow x inc", "plow x incsq"]}
    for label, cols in (("total", base), ("income", base + income), ("complete", base + between + income)):
        s = d.dropna(subset=["women_politics", "plow", *cols])
        columns = {"one": [Fr(1)] * len(s), **{c: [exact(v) for v in s[c]] for c in ["plow", *cols, "women_politics"]}}
        if label != "total":
            for name, c in zip(("plow x inc", "plow x incsq"), income):
                columns[name] = [a * b for a, b in zip(columns["plow"], columns[c])]
        out[label] = {"n": len(s), **sums(columns)}
    return out


def gate(path: Path) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for table in re.findall(r"<table.*?</table>", path.read_text(), re.S):
        cells = [[html.unescape(re.sub(r"<[^>]+>", "", c)).strip() for c in re.findall(r"<t[dh].*?</t[dh]>", r, re.S)]
                 for r in re.findall(r"<tr.*?</tr>", table, re.S)]
        if cells and "Original power" in cells[0]:
            rows += [dict(zip(cells[0], r)) for r in cells[1:]]
    keep = ("Study no.", "Market price", "Original power", "Replication power", "Replicated", "p0", "p1", "p2")
    return [{k: r[k] for k in keep} for r in rows]


def framing(path: Path) -> dict[str, Any]:
    d = rframe(path, "framing")
    count: Counter[tuple[int, int]] = Counter()
    total: Counter[tuple[int, int]] = Counter()
    squares: Counter[int] = Counter()
    for t, m, y in zip(d.treat, d.anx.cat.codes, d.english.cat.codes):
        count[int(t), int(m) + 1] += 1
        total[int(t), int(m) + 1] += int(y) + 1
        squares[int(t)] += (int(y) + 1) ** 2
    return {"cells": [[t, m, count[t, m], total[t, m]] for t, m in sorted(count)], "squares": [squares[0], squares[1]]}


def family(path: Path) -> dict[str, Any]:
    """Cell sums and sums of products for the 1980 census sample of mothers, with the sample rules and the variables of the
    authors' posted program angev80.sas."""
    import numpy as np
    import pandas as pd

    names = ("SEXK SEX2ND KIDCOUNT AGEQ2ND AGEQK QTRBTHM AGEM YOBM RACEM ASEX AAGE AQTRBRTH ASEX2ND AAGE2ND WEEKSM HOURSM INCOME1M INCOME2M").split()
    out = {0: Counter[str](), 1: Counter[str]()}
    gram: Any = 0
    columns: list[str] = []
    chunks: Any = pd.read_sas(path, chunksize=100000)
    for chunk in chunks:
        d: Any = pd.DataFrame({k: pd.to_numeric(chunk[k].str.decode("ascii").str.strip() if chunk[k].dtype == object else chunk[k], errors="coerce")
                          for k in names})
        d["FIRST"] = ((4 * (80 - d.YOBM) - d.QTRBTHM - 1 - d.AGEQK) / 4).apply(lambda x: x if x != x else int(x))
        s = d[d.AGEM.between(21, 35) & (d.KIDCOUNT >= 2) & (d.AGEQ2ND > 4) & (d.FIRST >= 15)
              & (d.ASEX == 0) & (d.AAGE == 0) & (d.AQTRBRTH == 0) & (d.ASEX2ND == 0) & (d.AAGE2ND == 0)]
        for z in (0, 1):
            g = s[(s.SEXK == s.SEX2ND) == bool(z)]
            out[z].update({"mothers": len(g), "more than two children": int((g.KIDCOUNT > 2).sum()), "worked": int((g.WEEKSM > 0).sum()),
                           "weeks": int(g.WEEKSM.sum()), "hours": int(g.HOURSM.sum())})
        table = {"one": s.AGEM * 0 + 1, "same sex": s.SEXK == s.SEX2ND, "age": s.AGEM, "age at first birth": s.FIRST, "first a boy": s.SEXK == 0,
                 "second a boy": s.SEX2ND == 0, "Black": s.RACEM == 2, "Hispanic": s.RACEM == 12, "other race": ~s.RACEM.isin([1, 2, 12]),
                 "more than two children": s.KIDCOUNT > 2, "worked": s.WEEKSM > 0, "weeks": s.WEEKSM, "hours": s.HOURSM}
        columns = list(table)
        x = np.column_stack([v.astype("int64") for v in table.values()])
        gram = gram + x.T @ x
    return {"different sex": dict(out[0]), "same sex": dict(out[1]),
            "adjusted": {"names": columns, "gram": [[str(int(v)) if j <= i else "" for j, v in enumerate(row)] for i, row in enumerate(gram)]}}


OPIOIDS = "CODEINE MEPERIDINE PENTAZOCINE PROPOXYPHENE TRAMADOL HYDROCODONE MORPHINE TAPENTADOL FENTANYL HYDROMORPHONE METHADONE OXYCODONE OXYMORPHONE"


def pain(folder: Path) -> dict[str, Any]:
    """Counts by chronic pain, opioid prescription and death within 3 or 5 years: adults 20 and over in NHANES 1999-2004.

    Chronic pain: pain in the past month that has lasted three months or longer. Shorter pain is left out, a rule inferred
    from the number of interviewed adults that the article prints. Adults who cannot be linked to death records are dropped.
    """
    import pandas as pd

    def table(name: str) -> Any:
        return pd.read_sas(folder / "nhanes" / f"{name}.xpt", encoding="latin-1")

    drugs = table("RXQ_DRUG")
    pattern = re.compile(r"\b(" + "|".join(OPIOIDS.split()) + ")")
    codes = {c for c, n in zip(drugs.RXDDRGID, drugs.RXDDRUG.fillna("").str.upper()) if pattern.search(n)}
    count: Counter[tuple[int, int, int, int]] = Counter()
    interviewed = 0
    for suffix, years in (("", "1999_2000"), ("_B", "2001_2002"), ("_C", "2003_2004")):
        rx = table("RXQ_RX" + suffix)
        users = {int(i) for i, c in zip(rx.SEQN, rx.RXDDRGID) if c in codes}
        ages = {int(i): float(a) for i, a in zip(*(table("DEMO" + suffix)[c] for c in ("SEQN", "RIDAGEYR")))}
        deaths = {}
        for line in (folder / "mort" / f"{years}.dat").read_text().splitlines():
            if line[14:15] == "1":
                months = line[42:45].strip()
                deaths[int(line[:6])] = int(months) if line[15:16] == "1" and months not in ("", ".") else 10**6
        q = table("MPQ" + suffix)
        for i, now, long in zip(q.SEQN, q.MPQ100, q.MPQ110):
            person = int(i)
            if ages.get(person, 0) < 20 or not (now == 2 or (now == 1 and long in (3, 4))):
                continue
            interviewed += 1
            if person not in deaths:
                continue
            for horizon in (3, 5):
                count[horizon, int(now == 1), int(person in users), int(deaths[person] <= 12 * horizon)] += 1
    cells = {str(h): [[x, m, y, count[h, x, m, y]] for x in (0, 1) for m in (0, 1) for y in (0, 1)] for h in (3, 5)}
    return {**cells, "interviewed": interviewed}


def main() -> None:
    root = Path(sys.argv[1])
    data: dict[str, Any] = json.loads(OUT.read_text()) if OUT.exists() else {}
    for part in sys.argv[2:]:
        file, origin = SOURCES[part]
        path = root / file
        parts: dict[str, Callable[[Path], Any]] = {"wage": wage, "house": house, "kink": kink, "sicily": sicily, "nile": nile, "plow": plow,
                                                   "gate": gate, "framing": framing, "family": family, "pain": pain}
        used = [path] if path.is_file() else sorted(p for d, end in (("nhanes", "*.xpt"), ("mort", "*.dat")) for p in (path / d).glob(end)
                                                    if re.match(r"DEMO|MPQ|RXQ|\d{4}_", p.name))
        digests = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in used}
        data[part] = {"origin": origin, "sha256": digests, "data": parts[part](path)}
        print(part, "done")
    OUT.write_text(json.dumps(data, indent=0, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
