"""Filter, classify (zero-shot NLI, multilingual) and estimate theme prevalence per population.

Stages
  filter   raw/*.jsonl -> clean.jsonl   (inclusion criteria IC1-IC5, logged with counts)
  classify clean.jsonl -> scored.jsonl  (entailment probability per theme T1-T6)
  sample   scored.jsonl -> validation.jsonl (stratified random sample for hand coding)
  estimate scored.jsonl + validation_coded.jsonl -> results.json
           (Rogan-Gladen correction for classifier error, bootstrap 95% CIs)

Run with python3 -I from a scratch directory; data files are untrusted input.
"""
from __future__ import annotations

import datetime
import hashlib
import itertools
import json
import math
import random
import re
import sys
from pathlib import Path
from typing import Any

THEMES: dict[str, str] = {
    "T1": "This text is about material living conditions such as food, water, shelter, displacement, or captivity.",
    "T2": "This text blames or demands accountability from a political or military leadership.",
    "T3": "This text praises armed struggle, fighters, martyrdom, or military sacrifice.",
    "T4": "This text condemns or dehumanizes an entire people, religion, or nation as a whole.",
    "T5": "This text expresses hope for coexistence, peace between peoples, or ordinary everyday life.",
    "T6": "This text questions someone's right or standing to speak about the conflict.",
}
BOTS = {"AutoModerator", "[deleted]", ""}
SALT = "gaza-ia-2026"  # must match scrape.py
BOT_HASHES = {hashlib.sha256((SALT + b).encode()).hexdigest()[:16] for b in BOTS}
MIN_WORDS = 6
SEED = 20261220


def load(path: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def norm(t: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"https?://\S+", "", t)).strip().lower()


def filter_stage(raw_dir: str, out: str) -> None:
    """IC1 text present and not removed; IC2 >= MIN_WORDS words; IC3 not a known bot;
    IC4 not an exact duplicate (normalized text); IC5 at most 20 posts per author per frame (user-generated sources only)."""
    log: dict[str, dict[str, int]] = {}
    seen: set[str] = set()
    kept: list[dict[str, Any]] = []
    for f in sorted(Path(raw_dir).glob("*.jsonl")):
        per_author: dict[str, int] = {}
        c = {"raw": 0, "IC1": 0, "IC2": 0, "IC3": 0, "IC4": 0, "IC5": 0, "kept": 0}
        for r in load(f):
            c["raw"] += 1
            t = (r.get("text") or "").strip()
            if not t or t in ("[removed]", "[deleted]"):
                c["IC1"] += 1; continue
            if len(norm(t).split()) < MIN_WORDS:
                c["IC2"] += 1; continue
            r.setdefault("dataset", "scrape")
            if r.get("author") in BOT_HASHES:
                c["IC3"] += 1; continue
            h = hashlib.sha256(norm(t).encode()).hexdigest()
            if h in seen:
                c["IC4"] += 1; continue
            seen.add(h)
            a = r["author"]
            if str(r.get("source", "")).startswith("telegram:"):
                # Broadcast channel: one author by construction, so IC5 does not apply. Dependence is
                # handled at estimation by clustering on channel x ISO week (block bootstrap).
                y, w, _ = datetime.date.fromisoformat(str(r["time"])[:10]).isocalendar()
                r["cluster"] = f"{a}|{y}-W{w:02d}"
            else:
                per_author[a] = per_author.get(a, 0) + 1
                if per_author[a] > 20:
                    c["IC5"] += 1; continue
                r["cluster"] = a
            r["text_hash"] = h
            kept.append(r)
            c["kept"] += 1
        log[f.stem] = c
    Path(out).write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in kept) + "\n")
    Path(out).with_suffix(".log.json").write_text(json.dumps(log, indent=1))
    print(json.dumps(log, indent=1))


STANCE: dict[str, str] = {
    "S_pal": "This text supports the Palestinian side.",
    "S_isr": "This text supports the Israeli side.",
}


def classify_stage(inp: str, out: str, model: str, batch: int = 32) -> None:
    """Multi-label zero-shot NLI: for each (text, hypothesis) pair, P(entail) from a softmax over
    the entailment and contradiction logits (neutral dropped), the standard multi-label rule."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    torch.set_num_threads(4)
    tok = AutoTokenizer.from_pretrained(model)
    m = AutoModelForSequenceClassification.from_pretrained(model).eval()
    lab = {v.lower(): k for k, v in m.config.id2label.items()}
    ie, ic = lab["entailment"], lab["contradiction"]
    rows = load(Path(inp))
    hyps = {**THEMES, **STANCE}
    with torch.no_grad():
        for key, h in hyps.items():
            for i in range(0, len(rows), batch):
                chunk = rows[i:i + batch]
                enc = tok([r["text"][:1200] for r in chunk], [h] * len(chunk), truncation="only_first",
                          max_length=192, padding=True, return_tensors="pt")
                lo = m(**enc).logits
                p = torch.softmax(lo[:, [ie, ic]], dim=1)[:, 0]
                for r, v in zip(chunk, p.tolist()):
                    r.setdefault("scores", {})[key] = round(float(v), 4)
            print("done", key, flush=True)
    Path(out).write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n")


def sample_stage(inp: str, out: str, per_pop: int) -> None:
    rng = random.Random(SEED)
    rows = load(Path(inp))
    by: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by.setdefault(r["population"] + "|" + r["dataset"], []).append(r)
    pick: list[dict[str, Any]] = []
    for k in sorted(by):
        pick += rng.sample(by[k], min(per_pop, len(by[k])))
    Path(out).write_text("\n".join(json.dumps({"id": r["id"], "stratum": k, "text": r["text"][:1500]}, ensure_ascii=False)
                                   for k in sorted(by) for r in pick if (r["population"] + "|" + r["dataset"]) == k) + "\n")


def rogan_gladen(p_obs: float, se: float, sp: float) -> float:
    """Unclipped Rogan-Gladen estimate (p_obs + sp - 1) / (se + sp - 1); nan if se + sp <= 1.
    Values outside [0, 1] are returned as they are: they signal that the error rates and the
    apparent prevalence are inconsistent, and are reported as inadmissible, never clipped."""
    d = se + sp - 1
    if not d > 0:
        return float("nan")
    return (p_obs + sp - 1) / d


def admissible(x: float) -> bool:
    return x == x and 0.0 <= x <= 1.0


def estimate_stage(scored: str, coded: str, out: str, thr: float = 0.5, B: int = 2000) -> None:
    rng = random.Random(SEED)
    rows = load(Path(scored))
    gold = {g["id"]: g for g in load(Path(coded))}
    res: dict[str, Any] = {"threshold": thr, "themes": {}}
    for t in THEMES:
        val = [(int(r["scores"][t] >= thr), int(gold[r["id"]][t])) for r in rows if r["id"] in gold]
        tp = sum(1 for p, g in val if p and g); fn = sum(1 for p, g in val if not p and g)
        tn = sum(1 for p, g in val if not p and not g); fp = sum(1 for p, g in val if p and not g)
        se = tp / (tp + fn) if tp + fn else float("nan")
        sp = tn / (tn + fp) if tn + fp else float("nan")
        pops: dict[str, Any] = {}
        for pop in sorted({r["population"] + "|" + r["dataset"] for r in rows}):
            # Cluster bootstrap: resample authors, not posts (posts by one author are not independent).
            clusters: dict[str, list[int]] = {}
            for r in rows:
                if r["population"] + "|" + r["dataset"] == pop:
                    clusters.setdefault(r.get("cluster") or r["id"], []).append(int(r["scores"][t] >= thr))
            cl = list(clusters.values())
            xs = [x for c in cl for x in c]
            pobs = sum(xs) / len(xs)
            boots = []
            for _ in range(B):
                bx = [x for _ in cl for x in cl[rng.randrange(len(cl))]]
                bv = [val[rng.randrange(len(val))] for _ in val] if val else []
                btp = sum(1 for p, g in bv if p and g); bfn = sum(1 for p, g in bv if not p and g)
                btn = sum(1 for p, g in bv if not p and not g); bfp = sum(1 for p, g in bv if p and not g)
                bse = btp / (btp + bfn) if btp + bfn else se
                bsp = btn / (btn + bfp) if btn + bfp else sp
                boots.append(rogan_gladen(sum(bx) / len(bx), bse, bsp))
            adm = sorted(b for b in boots if admissible(b))
            frac_inadm = 1 - len(adm) / B
            lo, hi = (adm[int(0.025 * len(adm))], adm[max(0, int(0.975 * len(adm)) - 1)]) if adm else (float("nan"),) * 2
            point = rogan_gladen(pobs, se, sp)
            pops[pop] = {"n": len(xs), "n_clusters": len(cl), "apparent": round(pobs, 4), "corrected_raw": round(point, 4),
                         "admissible": admissible(point),
                         "ci95_admissible_draws": [round(lo, 4), round(hi, 4)],
                         "identified_set_admissible_draws": [round(adm[0], 4), round(adm[-1], 4)] if adm else None,
                         "share_draws_inadmissible": round(frac_inadm, 4)}
        res["themes"][t] = {"validation_n": len(val), "sensitivity": round(se, 3), "specificity": round(sp, 3),
                            "tp_fp_tn_fn": [tp, fp, tn, fn], "populations": pops}
    Path(out).write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps(res, indent=1, ensure_ascii=False))


def divergence_stage(scored: str, coded: str, out: str, thr: float = 0.5, B: int = 2000) -> None:
    """Pairwise divergence between strata on misclassification-corrected theme distributions.

    Measures (bits): D = mean binary JSD over themes (marginals; primary), sqrt(D) (metric),
    the JSD over the 2^K theme configurations (keeps co-occurrence; assumes conditionally
    independent classifier errors across themes; simplex-constrained MLE by EM, with the share of
    draws whose direct inverse was inadmissible reported as a boundary flag), and the profile JSD (composition only).
    Each bootstrap draw resamples the validation set once (se/sp are shared by all strata) and each
    stratum's clusters independently. A stratum's draw is admissible only if every corrected
    quantity lies in [0, 1]. Per pair: plug-in, bias-corrected, percentile 95% CI over jointly
    admissible draws, share inadmissible, and a projection interval for D (exact bounds over the
    Bonferroni box, level 1 - 0.05/(2K) per theme per stratum). For every triple of strata:
    the bootstrap distribution of which stratum is the odd one out under sqrt(D)."""
    from divergence import (bias_corrected, em_joint, jsd, mean_binary_js, mean_binary_js_bounds,
                            metric, outlier_votes, profile_js)
    rng = random.Random(SEED + 1)
    rows = load(Path(scored))
    gold = {g["id"]: g for g in load(Path(coded))}
    themes = list(THEMES)
    K = len(themes)
    val = {t: [(int(r["scores"][t] >= thr), int(gold[r["id"]][t])) for r in rows if r["id"] in gold] for t in themes}

    def sesp(v: list[tuple[int, int]]) -> tuple[float, float]:
        tp = sum(1 for p, g in v if p and g); fn = sum(1 for p, g in v if not p and g)
        tn = sum(1 for p, g in v if not p and not g); fp = sum(1 for p, g in v if p and not g)
        return (tp / (tp + fn) if tp + fn else math.nan, tn / (tn + fp) if tn + fp else math.nan)

    strata: dict[str, dict[str, list[int]]] = {}
    for r in rows:
        cfg = sum(1 << i for i, t in enumerate(themes) if r["scores"][t] >= thr)
        strata.setdefault(r["population"] + "|" + r["dataset"], {}).setdefault(
            r.get("cluster") or r["id"], []).append(cfg)
    cl = {k: list(v.values()) for k, v in strata.items()}
    Est = tuple[list[float], list[float], bool]

    def corrected(clusters: list[list[int]], ss: dict[str, tuple[float, float]]) -> Est | None:
        cfgs = [x for c in clusters for x in c]
        n = len(cfgs)
        ps = [rogan_gladen(sum((x >> i) & 1 for x in cfgs) / n, *ss[t]) for i, t in enumerate(themes)]
        if not all(admissible(p) for p in ps):
            return None
        obs = [0.0] * (2 ** K)
        for x in cfgs:
            obs[x] += 1.0 / n
        joint, direct_ok = em_joint(obs, [ss[t][0] for t in themes], [ss[t][1] for t in themes], tol=1e-9)
        return ps, joint, direct_ok

    point_ss = {t: sesp(val[t]) for t in themes}
    point = {k: corrected(c, point_ss) for k, c in cl.items()}
    draws: dict[str, list[Est | None]] = {k: [] for k in cl}
    n_val = len(next(iter(val.values())))
    for _ in range(B):
        idx = [rng.randrange(n_val) for _ in range(n_val)]
        ss: dict[str, tuple[float, float]] = {}
        for t in themes:
            se, sp = sesp([val[t][i] for i in idx])
            ss[t] = (se if not math.isnan(se) else point_ss[t][0], sp if not math.isnan(sp) else point_ss[t][1])
        for k, c in cl.items():
            draws[k].append(corrected([c[rng.randrange(len(c))] for _ in c], ss))
    lvl = 0.05 / (2 * K)

    def pct(xs: list[float]) -> list[float] | None:
        xs = sorted(xs)
        return [xs[int(0.025 * len(xs))], xs[max(0, math.ceil(0.975 * len(xs)) - 1)]] if xs else None

    def box(k: str) -> list[tuple[float, float]] | None:
        ok = [d[0] for d in draws[k] if d is not None]
        if not ok:
            return None
        res_: list[tuple[float, float]] = []
        for i in range(K):
            xs = sorted(d[i] for d in ok)
            res_.append((xs[int(lvl * len(xs))], xs[max(0, math.ceil((1 - lvl) * len(xs)) - 1)]))
        return res_

    def summary(f: Any, xa: Est | None, xb: Est | None, joint: list[tuple[Est, Est]]) -> dict[str, Any]:
        vals = [v for v in (f(x, y) for x, y in joint) if v is not None and not math.isnan(v)]
        p0 = f(xa, xb) if xa is not None and xb is not None else None
        ok = p0 is not None and not math.isnan(p0)
        return {"point": p0 if ok else None,
                "bias_corrected": bias_corrected(p0, vals) if ok and vals else None,
                "ci95": pct(vals), "n_draws": len(vals)}

    fD = lambda x, y: mean_binary_js(x[0], y[0])  # noqa: E731
    fM = lambda x, y: metric(mean_binary_js(x[0], y[0]))  # noqa: E731
    fJ = lambda x, y: jsd(x[1], y[1])  # noqa: E731
    fP = lambda x, y: profile_js(x[0], y[0])  # noqa: E731
    boxes = {k: box(k) for k in cl}
    res: dict[str, Any] = {"themes": themes, "B": B, "threshold": thr,
                           "validation": {t: {"n": len(val[t]), "se": point_ss[t][0], "sp": point_ss[t][1]} for t in themes},
                           "strata": {k: {"n_posts": sum(len(c) for c in v), "n_clusters": len(v),
                                          "corrected_marginals": point[k][0] if point[k] else None,
                                          "share_draws_inadmissible": round(sum(d is None for d in draws[k]) / B, 4),
                                          "share_draws_joint_boundary_mle": round(sum(d is not None and not d[2] for d in draws[k]) / B, 4),
                                          "joint_direct_inverse_admissible_at_point": point[k][2] if point[k] else None}
                                      for k, v in cl.items()}, "pairs": {}, "triples": {}}
    keys = sorted(cl)
    for i, ka in enumerate(keys):
        for kb in keys[i + 1:]:
            joint = [(x, y) for x, y in zip(draws[ka], draws[kb]) if x is not None and y is not None]
            ba, bb = boxes[ka], boxes[kb]
            proj = mean_binary_js_bounds(ba, bb) if ba and bb else None
            res["pairs"][f"{ka} vs {kb}"] = {
                "share_draws_inadmissible": round(1 - len(joint) / B, 4),
                "D_mean_binary_JSD": summary(fD, point[ka], point[kb], joint),
                "D_projection_interval": list(proj) if proj else None,
                "sqrtD_metric": summary(fM, point[ka], point[kb], joint),
                "JSD_joint_configurations": summary(fJ, point[ka], point[kb], joint),
                "JSD_profile": summary(fP, point[ka], point[kb], joint),
            }
    for a_, b_, c_ in itertools.combinations(keys, 3):
        votes: dict[str, int] = {a_: 0, b_: 0, c_: 0}
        n_ok = 0
        for x, y, z in zip(draws[a_], draws[b_], draws[c_]):
            if x is None or y is None or z is None:
                continue
            n_ok += 1
            o = outlier_votes(fM(x, y), fM(x, z), fM(y, z))
            votes[{"a": a_, "b": b_, "c": c_}[o]] += 1
        res["triples"][" / ".join((a_, b_, c_))] = {
            "n_admissible_draws": n_ok,
            "P_outlier": {k: round(v / n_ok, 4) for k, v in votes.items()} if n_ok else None}
    Path(out).write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    stage = sys.argv[1]
    if stage == "filter":
        filter_stage(sys.argv[2], sys.argv[3])
    elif stage == "classify":
        classify_stage(sys.argv[2], sys.argv[3], sys.argv[4])
    elif stage == "sample":
        sample_stage(sys.argv[2], sys.argv[3], int(sys.argv[4]))
    elif stage == "divergence":
        divergence_stage(sys.argv[2], sys.argv[3], sys.argv[4])
    elif stage == "estimate":
        estimate_stage(sys.argv[2], sys.argv[3], sys.argv[4])
