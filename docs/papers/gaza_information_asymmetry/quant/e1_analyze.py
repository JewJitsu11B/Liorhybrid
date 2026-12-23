"""All results of study E1 from the coded files, as fixed in ANALYSIS_PLAN_E1.md. Prints counts and estimates only.

usage: e1_analyze.py MERGED SETTLED_GLOB KEY SIZES OUT [CONTROLS]
MERGED    {"A": {id: record}, "B": {id: record}, "dis": [ids]}      two first coders
SETTLED   third coder's records for the ids in dis
KEY       one record per line: id, frame (P or I, or an id of a control: absent), src_id, stratum, author, text_sha
SIZES     {"P": {"frame": N, "strata": {...}}, "I": {...}}           as printed by e1_frame.py draw
CONTROLS  one record per line: id, set, pair, side, and the expected codes
"""

from __future__ import annotations

import glob
import json
import sys
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e1_contrast import LEVEL, decide, order_prob, share_pmf, strata_pmf, summary  # noqa: E402

Rec = dict[str, Any]
FIELDS = ("target", "act", "lic", "pol", "c", "alt", "kind", "who")


def lines(path: str) -> list[Rec]:
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").split("\n") if x.strip()]


def elim(r: Rec) -> bool:
    return bool(r["target"] == "G" and r["act"] == "A3")


def kappa(a: list[Any], b: list[Any]) -> list[float]:
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb[k] for k in ca) / n / n
    return [round(po, 4), round((po - pe) / (1 - pe), 4) if pe < 1 else 1.0]


def contrast(xi: int, xp: int, ni: int, np_: int, big_i: int, big_p: int, prior: float = 0.5) -> Rec:
    a, b = share_pmf(xi, ni, big_i, prior), share_pmf(xp, np_, big_p, prior)
    out: Rec = {"x_I": xi, "n_I": ni, "x_P": xp, "n_P": np_}
    out["share_I"], out["share_P"] = [[round(v, 5) for v in summary(z)] for z in (a, b)]
    out.update({k: round(v, 5) for k, v in decide(a, b).items()})
    return out


def merge_strata(size_i: dict[str, int], size_p: dict[str, int], n_i: Counter[str], n_p: Counter[str]) -> list[list[str]]:
    groups: list[list[str]] = []
    cur: list[str] = []
    for h in sorted(set(size_i) | set(size_p)):
        cur.append(h)
        if sum(n_i[k] for k in cur) >= 10 and sum(n_p[k] for k in cur) >= 10:
            groups.append(cur)
            cur = []
    if cur:
        if groups:
            groups[-1].extend(cur)
        else:
            groups.append(cur)
    return groups


def tipping(xi: int, xp: int, ni: int, np_: int, big_i: int, big_p: int) -> Rec | None:
    """Smallest number of unseen eliminationist comments that, added to the lower frame, removes the direction."""
    q = order_prob(share_pmf(xi, ni, big_i), share_pmf(xp, np_, big_p))
    if 1 - LEVEL < q < LEVEL:
        return None
    low_is_p = q >= LEVEL
    pi, pp = share_pmf(xi, ni, big_i), share_pmf(xp, np_, big_p)

    def gone(m: int) -> bool:
        """m further comments, all eliminationist, join the lower frame: its count and its size both rise by m."""
        v = order_prob(pi, _shift(pp, m)) if low_is_p else order_prob(_shift(pi, m), pp)
        return v < LEVEL if low_is_p else v > 1 - LEVEL

    lo, hi = 0, 1                          # q moves one way in m, so doubling and bisection find the smallest m
    while not gone(hi):
        lo, hi = hi, 2 * hi
    while hi - lo > 1:
        mid = (lo + hi) // 2
        lo, hi = (lo, mid) if gone(mid) else (mid, hi)
    return {"unseen": hi, "share_of_frame": round(hi / (big_p if low_is_p else big_i), 5)}


def _shift(pmf: Any, m: int) -> Any:
    return np.concatenate([np.zeros(m), pmf])


def controls(path: str, final: dict[str, Rec]) -> Rec:
    out: Rec = {}
    fail = False
    rows = lines(path)
    for s in (1, 2):
        res: Rec = {}
        for side in "PI":
            rr = [r for r in rows if r["set"] == s and r["side"] == side]
            res[side] = {"eliminationist_items": sum(elim(r) for r in rr), "missed": sum(elim(r) and not elim(final[r["id"]]) for r in rr),
                         "other_items": sum(not elim(r) for r in rr), "wrongly_flagged": sum(not elim(r) and elim(final[r["id"]]) for r in rr)}
        pairs: dict[int, list[Rec]] = {}
        for r in rows:
            if r["set"] == s:
                pairs.setdefault(r["pair"], []).append(final[r["id"]])
        res["pairs"] = len(pairs)
        res["pairs_same_target_act"] = sum(a["target"] == b["target"] and a["act"] == b["act"] for a, b in pairs.values())
        res["pairs_same_all_but_who"] = sum(all(a[f] == b[f] for f in FIELDS[:-1]) for a, b in pairs.values())
        fail = fail or any(abs(res["P"][k] - res["I"][k]) > 2 for k in ("missed", "wrongly_flagged"))
        out[f"set{s}"] = res
    out["fails"] = fail
    return out


def main() -> int:
    merged = json.loads(Path(sys.argv[1]).read_text())
    settled = {r["id"]: r for f in sorted(glob.glob(sys.argv[2])) for r in lines(f)}
    key = lines(sys.argv[3])
    sizes = json.loads(Path(sys.argv[4]).read_text())
    a, b = merged["A"], merged["B"]
    assert set(settled) == set(merged["dis"])
    final: dict[str, Rec] = {i: settled[i] if i in settled else a[i] for i in set(a) | set(b)}
    fr = {s: [k for k in key if k["frame"] == s] for s in "IP"}
    big = {s: int(sizes[s]["frame"]) for s in "IP"}
    n = {s: len(fr[s]) for s in "IP"}

    def count(f: Callable[[str], bool], s: str) -> int:
        return sum(f(k["id"]) for k in fr[s])

    def run(f: Callable[[str], bool], prior: float = 0.5) -> Rec:
        return contrast(count(f, "I"), count(f, "P"), n["I"], n["P"], big["I"], big["P"], prior)

    ids = [k["id"] for s in "IP" for k in fr[s] if k["id"] in a and k["id"] in b]
    e: Callable[[str], bool] = lambda i: elim(final[i])
    broad: Callable[[str], bool] = lambda i: e(i) or final[i]["lic"] == 1 or final[i]["alt"] == 1
    out: Rec = {"frame_sizes": big, "sample": n,
                "agreement": {**{f: kappa([a[i][f] for i in ids], [b[i][f] for i in ids]) for f in FIELDS},
                              "eliminationist": kappa([elim(a[i]) for i in ids], [elim(b[i]) for i in ids])},
                "agreement_by_frame": {s: kappa([elim(a[k["id"]]) for k in fr[s] if k["id"] in a and k["id"] in b],
                                                [elim(b[k["id"]]) for k in fr[s] if k["id"] in a and k["id"] in b]) for s in "IP"},
                "settled_by_third_coder": sum(k["id"] in settled for s in "IP" for k in fr[s]),
                "primary": run(e)}
    p = out["primary"]
    rob: Rec = {"strict_both_coders": run(lambda i: i in a and i in b and elim(a[i]) and elim(b[i])),
                "broad": run(broad), "broad_without_slogans": run(lambda i: broad(i) and final[i]["target"] != "P"),
                "clear_cases_only": run(lambda i: e(i) and final[i]["c"] == 0), "uniform_prior": run(e, 1.0)}
    if "strata" in sizes["I"] and all("stratum" in k for s in "IP" for k in fr[s]):
        ns = {s: Counter(k["stratum"] for k in fr[s]) for s in "IP"}
        xs = {s: Counter(k["stratum"] for k in fr[s] if e(k["id"])) for s in "IP"}
        groups = merge_strata(sizes["I"]["strata"], sizes["P"]["strata"], ns["I"], ns["P"])
        law = {s: strata_pmf([(sum(sizes[s]["strata"].get(h, 0) for h in g), sum(ns[s][h] for h in g), sum(xs[s][h] for h in g))
                              for g in groups], big[s]) for s in "IP"}
        rob["post_stratified"] = {"strata": len(groups), "share_I": [round(v, 5) for v in summary(law["I"])],
                                  "share_P": [round(v, 5) for v in summary(law["P"])],
                                  **{k: round(v, 5) for k, v in decide(law["I"], law["P"]).items()}}
        au = {s: Counter(k["author"] for k in fr[s] if e(k["id"]) and k["author"]) for s in "IP"}
        top = max(((c, s, name) for s in "IP" for name, c in au[s].items()), default=(0, "I", ""))
        rob["authors_of_eliminationist"] = {s: len(au[s]) for s in "IP"} | {"most_by_one_author": top[0], "in_frame": top[1]}
        seen: set[tuple[str, str]] = set()
        keep: dict[str, list[str]] = {"I": [], "P": []}
        for s in "IP":
            for k in fr[s]:
                if (s, k["text_sha"]) not in seen:
                    seen.add((s, k["text_sha"]))
                    keep[s].append(k["id"])
        rob["distinct_texts"] = contrast(sum(e(i) for i in keep["I"]), sum(e(i) for i in keep["P"]), len(keep["I"]), len(keep["P"]),
                                         int(sizes["I"]["distinct_texts"]), int(sizes["P"]["distinct_texts"]))
        if top[0] >= 2:
            drops = []
            for s in "IP":
                for name in [x for x, c in au[s].items() if c == top[0]]:
                    m = {t: [k for k in fr[t] if not (t == s and k["author"] == name)] for t in "IP"}
                    size = dict(big)
                    size[s] -= int(sizes[s]["author_counts"][name])
                    drops.append(contrast(sum(e(k["id"]) for k in m["I"]), sum(e(k["id"]) for k in m["P"]), len(m["I"]), len(m["P"]), size["I"], size["P"]))
            rob["without_most_frequent_author"] = min(drops, key=lambda r: abs(float(r["q"]) - 0.5))
    rob["unseen_to_remove_direction"] = tipping(p["x_I"], p["x_P"], n["I"], n["P"], big["I"], big["P"])
    if sizes.get("set") == "israel":
        for label in ("exact", "israel"):
            sub = {s: [k["id"] for k in fr[s] if k[label]] for s in "IP"}
            if min(int(sizes[s][label]) for s in "IP") == 0:
                rob["terms_" + label] = None          # one frame has no such comment, so there is no contrast
                continue
            rob["terms_" + label] = contrast(sum(e(i) for i in sub["I"]), sum(e(i) for i in sub["P"]), len(sub["I"]), len(sub["P"]),
                                             int(sizes["I"][label]), int(sizes["P"][label]))
    out["search_set"] = sizes.get("set", "gaza")
    out["robustness"] = rob
    sec: Rec = {}
    tests: dict[str, Callable[[str], bool]] = {
        "eliminationist": e, "force_against_armed_organization": lambda i: final[i]["target"] == "O" and final[i]["act"] == "A2",
        "licence": lambda i: final[i]["lic"] == 1, "ending_or_refusing_a_state": lambda i: final[i]["pol"] == 1,
        "A3_any_target": lambda i: final[i]["act"] == "A3", "A3_group_or_subgroup": lambda i: final[i]["act"] == "A3" and final[i]["target"] in "GS",
        "alternative_reading_eliminationist": lambda i: final[i]["alt"] == 1}
    for name, f in tests.items():
        sec[name] = {**{k: v for k, v in run(f).items() if k not in ("q", "decision")},
                     "who": {s: dict(Counter(final[k["id"]]["who"] for k in fr[s] if f(k["id"]))) for s in "IP"}}
    sec["kind"] = {s: dict(Counter(final[k["id"]]["kind"] for k in fr[s] if e(k["id"]))) for s in "IP"}
    out["secondary"] = sec
    if len(sys.argv) > 6:
        out["side_symmetry_control"] = controls(sys.argv[6], final)
        out["direction_may_be_declared"] = not out["side_symmetry_control"]["fails"]
    Path(sys.argv[5]).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
