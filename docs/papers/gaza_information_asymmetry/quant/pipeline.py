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
import json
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


if __name__ == "__main__":
    stage = sys.argv[1]
    if stage == "filter":
        filter_stage(sys.argv[2], sys.argv[3])
    elif stage == "classify":
        classify_stage(sys.argv[2], sys.argv[3], sys.argv[4])
    elif stage == "sample":
        sample_stage(sys.argv[2], sys.argv[3], int(sys.argv[4]))
    elif stage == "estimate":
        estimate_stage(sys.argv[2], sys.argv[3], sys.argv[4])
