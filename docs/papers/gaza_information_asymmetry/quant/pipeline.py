"""Filter, classify (zero-shot NLI, multilingual) and estimate theme prevalence per population.

Stages
  filter        raw/*.jsonl -> filtered.jsonl    inclusion criteria IC1-IC5, logged with counts
  frames        filtered.jsonl -> frames.json    per stratum: posts, clusters, period, language (counts only)
  classify      filtered.jsonl -> scored.jsonl   entailment probability per theme T1-T6 and per stance
  sample        scored.jsonl -> items.jsonl      two-phase sample for blind coding, plus a private key file
  agree         coder_A, coder_B -> agreement    Cohen's kappa per theme and for stance
  adjudication  items, coder_A, coder_B -> file  the disputed fields for the adjudicator
  gold          coders + adjudicator + key -> gold.jsonl
  round-key, round-split, stability   a later coding round under opaque ids: its sampling key, the split into
                newly sampled items and items coded a second time, and the agreement between rounds
  posterior     gold.jsonl -> posterior.json     classifier-free estimates (posterior.py); used for every reported result
  estimate, divergence   scored + gold -> json   misclassification-corrected path (Rogan-Gladen). Kept because it
                documents why the classifier could not be used: its corrected values are inadmissible.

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
from typing import Any, Callable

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
                # Broadcast channel: one author by construction, so IC5 does not apply. The channel-week
                # label is a descriptive cluster (reported in the frames table). The estimator in
                # posterior.py does not use it: it relies on simple random sampling within a cell.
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


RARE = ("T3", "T4", "T5")


def sample_stage(inp: str, out: str, per_cell: int, thr: float = 0.5) -> None:
    """Two-phase validation sample. Within each stratum, two cells: posts predicted positive on any
    rare theme (T3-T5), and the rest. Draw per_cell from each cell (all if fewer), and record the
    inverse inclusion probability N_cell / n_cell as a weight, so weighted se/sp are unbiased for the
    stratum. Writes <out> (coder file: id and text only, shuffled, no stratum and no scores, so
    coders are blind) and <out>.key.jsonl (stratum, cell, weight; never shown to coders)."""
    rng = random.Random(SEED)
    cells: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for r in load(Path(inp)):
        rare = int(any(r["scores"][t] >= thr for t in RARE))
        cells.setdefault((r["population"] + "|" + r["dataset"], rare), []).append(r)
    pick: list[tuple[dict[str, Any], str, int, float]] = []
    for (k, rare), rs in sorted(cells.items()):
        n = min(per_cell, len(rs))
        for r in rng.sample(rs, n):
            pick.append((r, k, rare, len(rs) / n))
    rng.shuffle(pick)
    Path(out).write_text("\n".join(json.dumps({"id": r["id"], "text": r["text"][:1000]}, ensure_ascii=False)
                                   for r, _, _, _ in pick) + "\n")
    Path(out + ".key.jsonl").write_text("\n".join(json.dumps({"id": r["id"], "stratum": k, "rare_cell": rare, "weight": w})
                                                  for r, k, rare, w in pick) + "\n")
    print({f"{k}|rare={c}": (len(v), min(per_cell, len(v))) for (k, c), v in sorted(cells.items())})


STANCES = ("pal", "isr", "both", "neither")
VItem = tuple[list[int], list[int], float]        # classifier predictions, gold codes, sampling weight
Est = tuple[list[float], list[float], bool]       # corrected marginals, corrected joint, direct-inverse flag


def cohen_kappa(x: list[str], y: list[str]) -> float:
    n = len(x)
    cats = sorted(set(x) | set(y))
    po = sum(a == b for a, b in zip(x, y)) / n
    pe = sum((x.count(c) / n) * (y.count(c) / n) for c in cats)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def cohen_kappa_weighted(x: list[str], y: list[str], w: list[float]) -> tuple[float, float]:
    """Design-weighted raw agreement and Cohen's kappa: every item counts with its sampling weight, so
    the pair estimates what the two coders would do on the whole frame rather than on the enriched sample."""
    tot = sum(w)
    po = sum(wi for a, b, wi in zip(x, y, w) if a == b) / tot
    pe = sum((sum(wi for a, wi in zip(x, w) if a == c) / tot) * (sum(wi for b, wi in zip(y, w) if b == c) / tot)
             for c in set(x) | set(y))
    return po, (1.0 if pe == 1 else (po - pe) / (1 - pe))


def agree_stage(coder_a: str, coder_b: str, out: str, key: str = "") -> None:
    """Inter-coder agreement (Cohen's kappa, raw agreement) per theme and for stance, and the
    list of items needing adjudication (any disagreement). With a sampling key, also the
    design-weighted agreement and kappa, overall and per stratum."""
    A = {str(r["id"]): r for r in load(Path(coder_a))}
    Bc = {str(r["id"]): r for r in load(Path(coder_b))}
    ids = sorted(set(A) & set(Bc))
    res: dict[str, Any] = {"n": len(ids), "missing": sorted(set(A) ^ set(Bc))}
    for t in [*THEMES, "stance"]:
        xa = [str(A[i][t]) for i in ids]; xb = [str(Bc[i][t]) for i in ids]
        res[t] = {"kappa": round(cohen_kappa(xa, xb), 3), "agreement": round(sum(a == b for a, b in zip(xa, xb)) / len(ids), 3),
                  "positives_A": sum(v == "1" for v in xa) if t != "stance" else None,
                  "positives_B": sum(v == "1" for v in xb) if t != "stance" else None}
    dis = [i for i in ids if any(str(A[i][t]) != str(Bc[i][t]) for t in [*THEMES, "stance"])]
    res["n_disagreements"] = len(dis)
    if key:
        K = {str(r["id"]): r for r in load(Path(key))}
        if set(ids) - set(K):
            raise ValueError("coded items missing from the sampling key")
        groups: dict[str, list[str]] = {"all strata": ids}
        for i in ids:
            groups.setdefault(str(K[i]["stratum"]), []).append(i)
        res["design_weighted"] = {}
        for name, gi in groups.items():
            w = [float(K[i]["weight"]) for i in gi]
            block: dict[str, Any] = {"n": len(gi)}
            for t in [*THEMES, "stance"]:
                po, kap = cohen_kappa_weighted([str(A[i][t]) for i in gi], [str(Bc[i][t]) for i in gi], w)
                block[t] = {"agreement": round(po, 3), "kappa": round(kap, 3)}
            res["design_weighted"][name] = block
    Path(out).write_text(json.dumps(res, indent=1) + "\n")
    Path(out).with_suffix(".disagreements.jsonl").write_text("\n".join(
        json.dumps({"id": i, "A": {t: A[i][t] for t in [*THEMES, "stance"]}, "B": {t: Bc[i][t] for t in [*THEMES, "stance"]}})
        for i in dis) + "\n")
    print(json.dumps(res, indent=1))


def iso_day(t: Any) -> str:
    """UTC calendar day of a post time given as epoch seconds (Reddit) or as an ISO string (Telegram); '' if absent."""
    if t is None or t == "":
        return ""
    if isinstance(t, (int, float)) or re.fullmatch(r"\d{9,11}(\.\d+)?", str(t)):
        return datetime.datetime.fromtimestamp(float(t), tz=datetime.timezone.utc).date().isoformat()
    m = re.match(r"\d{4}-\d{2}-\d{2}", str(t))
    return m.group(0) if m else ""


def script_of(text: str) -> str:
    """Majority writing system of a text among Latin, Hebrew and Arabic letters ('other' if it has none).
    A description of the frame, not a language identification."""
    n = {"latin": 0, "hebrew": 0, "arabic": 0}
    for ch in text:
        o = ord(ch)
        if 0x0590 <= o <= 0x05FF or 0xFB1D <= o <= 0xFB4F:
            n["hebrew"] += 1
        elif 0x0600 <= o <= 0x06FF or 0x0750 <= o <= 0x077F or 0xFB50 <= o <= 0xFDFF or 0xFE70 <= o <= 0xFEFF:
            n["arabic"] += 1
        elif ch.isascii() and ch.isalpha() or 0x00C0 <= o <= 0x024F:
            n["latin"] += 1
    best = max(n, key=lambda k: n[k])
    return best if n[best] else "other"


def frames_stage(filtered: str, out: str) -> None:
    """Aggregate description of each stratum's filtered frame: posts, clusters, source frames,
    first and last post day (UTC), and writing system. Counts only; no text and no identifiers."""
    agg: dict[str, dict[str, Any]] = {}
    for r in load(Path(filtered)):
        k = r["population"] + "|" + r["dataset"]
        a = agg.setdefault(k, {"posts": 0, "clusters": set(), "frames": {}, "first": "9999", "last": "0000", "lang": {}})
        a["posts"] += 1
        a["clusters"].add(r["cluster"])
        f = str(r.get("frame", "?"))
        a["frames"][f] = a["frames"].get(f, 0) + 1
        day = iso_day(r.get("time"))
        if day:
            a["first"], a["last"] = min(a["first"], day), max(a["last"], day)
            a["dated"] = a.get("dated", 0) + 1
        sc = script_of(str(r.get("text") or ""))
        a["lang"][sc] = a["lang"].get(sc, 0) + 1
    res = {k: {"posts": a["posts"], "clusters": len(a["clusters"]), "frames": dict(sorted(a["frames"].items())),
               "first_day": a["first"] if a.get("dated") else None, "last_day": a["last"] if a.get("dated") else None,
               "posts_with_date": a.get("dated", 0),
               "script": dict(sorted(a["lang"].items(), key=lambda kv: -kv[1]))} for k, a in sorted(agg.items())}
    Path(out).write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))


def adjudication_stage(items: str, coder_a: str, coder_b: str, out: str) -> None:
    """Adjudication input: one line per item with any disagreement, holding the text, the disputed
    fields and both coders' codes and notes for those fields. Which coder appears as coder_1 is drawn
    per item from a seeded generator, so the adjudicator cannot learn to follow one coder."""
    rng = random.Random(SEED + 3)
    text = {r["id"]: r["text"] for r in load(Path(items))}
    A = {r["id"]: r for r in load(Path(coder_a))}
    Bc = {r["id"]: r for r in load(Path(coder_b))}
    rows = []
    for i in sorted(set(A) & set(Bc)):
        disputed = [t for t in [*THEMES, "stance"] if str(A[i][t]) != str(Bc[i][t])]
        if not disputed:
            continue
        first, second = (A[i], Bc[i]) if rng.random() < 0.5 else (Bc[i], A[i])
        rows.append({"id": i, "text": text[i], "disputed": disputed,
                     "coder_1": {t: first[t] for t in disputed}, "coder_2": {t: second[t] for t in disputed},
                     "note_1": first.get("note", ""), "note_2": second.get("note", "")})
    Path(out).write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n")
    print(len(rows), "items need adjudication")


def gold_stage(coder_a: str, coder_b: str, adjudicated: str, key: str, out: str) -> None:
    """Gold labels: agreed codes, with disagreements replaced by the adjudicator's codes, joined to
    the sampling key (stratum, cell, weight)."""
    A = {r["id"]: r for r in load(Path(coder_a))}
    Bc = {r["id"]: r for r in load(Path(coder_b))}
    J = {r["id"]: r for r in load(Path(adjudicated))} if Path(adjudicated).exists() else {}
    K = {r["id"]: r for r in load(Path(key))}
    rows = []
    for i, k in K.items():
        g: dict[str, Any] = {"id": i, "stratum": k["stratum"], "rare_cell": k["rare_cell"], "weight": k["weight"]}
        for t in [*THEMES, "stance"]:
            if str(A[i][t]) == str(Bc[i][t]):
                g[t] = A[i][t]
            elif i in J:
                g[t] = J[i][t]
            else:
                raise ValueError(f"unadjudicated disagreement {i} {t}")
        rows.append(g)
    Path(out).write_text("\n".join(json.dumps(r) for r in rows) + "\n")


def round_key_stage(id_map: str, out: str, *keys: str) -> None:
    """Sampling key for a later coding round whose items carry opaque ids. Joins the id map
    (opaque id -> original id, source label) with the original sampling keys."""
    orig: dict[str, dict[str, Any]] = {}
    for k in keys:
        orig.update({str(r["id"]): r for r in load(Path(k))})
    rows = []
    for r in load(Path(id_map)):
        o = orig[str(r["orig_id"])]
        rows.append({"id": r["id"], "orig_id": r["orig_id"], "source": r["source"],
                     "stratum": o["stratum"], "rare_cell": o["rare_cell"], "weight": o["weight"]})
    Path(out).write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    print(len(rows), "items keyed")


def round_split_stage(gold_round: str, key_round: str, out_new: str, out_recoded: str) -> None:
    """Split the codes of a later round (a gold file or one coder's file) into the newly sampled items
    (appended to the first round's file) and the items coded a second time (used only to measure the
    stability of the coding). Both are written under the original ids."""
    K = {r["id"]: r for r in load(Path(key_round))}
    new: list[dict[str, Any]] = []
    again: list[dict[str, Any]] = []
    for g in load(Path(gold_round)):
        k = K[g["id"]]
        row = {**g, "id": k["orig_id"]}
        (new if str(k["source"]).startswith("new:") else again).append(row)
    Path(out_new).write_text("\n".join(json.dumps(r) for r in new) + "\n")
    Path(out_recoded).write_text("\n".join(json.dumps(r) for r in again) + "\n")
    print(len(new), "new items;", len(again), "coded a second time")


def stability_stage(gold_first: str, gold_again: str, out: str) -> None:
    """Agreement between the gold codes of two rounds on the items coded in both: raw agreement and
    Cohen's kappa per theme and for stance, the number of items whose codes changed at all, and the
    changes counted per stratum, field and direction."""
    first = {str(r["id"]): r for r in load(Path(gold_first))}
    again = {str(r["id"]): r for r in load(Path(gold_again))}
    ids = sorted(set(first) & set(again))
    if len(ids) != len(again):
        raise ValueError("an item coded a second time is missing from the first round")
    res: dict[str, Any] = {"n": len(ids), "by_stratum": {}}
    for s in sorted({first[i]["stratum"] for i in ids}):
        res["by_stratum"][s] = sum(first[i]["stratum"] == s for i in ids)
    for t in [*THEMES, "stance"]:
        xa = [str(first[i][t]) for i in ids]; xb = [str(again[i][t]) for i in ids]
        res[t] = {"agreement": round(sum(a == b for a, b in zip(xa, xb)) / len(ids), 3),
                  "kappa": round(cohen_kappa(xa, xb), 3),
                  "first_round_positive": sum(v == "1" for v in xa) if t != "stance" else None,
                  "second_round_positive": sum(v == "1" for v in xb) if t != "stance" else None,
                  "changed_0_to_1": sum(a == "0" and b == "1" for a, b in zip(xa, xb)) if t != "stance" else None,
                  "changed_1_to_0": sum(a == "1" and b == "0" for a, b in zip(xa, xb)) if t != "stance" else None}
    res["items_with_any_change"] = sum(any(str(first[i][t]) != str(again[i][t]) for t in [*THEMES, "stance"]) for i in ids)
    changes: dict[str, dict[str, int]] = {}
    for i in ids:
        for t in [*THEMES, "stance"]:
            if str(first[i][t]) != str(again[i][t]):
                per = changes.setdefault(str(first[i]["stratum"]), {})
                move = f"{t}: {first[i][t]} to {again[i][t]}"
                per[move] = per.get(move, 0) + 1
    res["changes_by_stratum"] = {s: dict(sorted(c.items())) for s, c in sorted(changes.items())}
    Path(out).write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))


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
    se/sp are estimated within each stratum from its own weighted two-phase validation sample. Each
    bootstrap draw resamples, per stratum, the validation items within sampling cells and the
    stratum's clusters. A stratum's draw is admissible only if every corrected
    quantity lies in [0, 1]. Per pair: plug-in, bias-corrected, percentile 95% CI over jointly
    admissible draws, share inadmissible, and a projection interval for D (exact bounds over the
    Bonferroni box, level 1 - 0.05/(2K) per theme per stratum, so 0.05/(4K) per tail; resolving
    that tail needs B of a few thousand). For every triple of strata:
    the bootstrap distribution of which stratum is the odd one out under sqrt(D)."""
    from divergence import (bias_corrected, em_joint, jsd, mean_binary_js, mean_binary_js_bounds,
                            metric, outlier_votes, profile_js)
    rng = random.Random(SEED + 1)
    rows = load(Path(scored))
    gold = {g["id"]: g for g in load(Path(coded))}
    themes = list(THEMES)
    K = len(themes)
    # Validation items per stratum and sampling cell, carrying predictions, gold codes and weights.
    # se/sp are estimated within each stratum (they need not transport across languages/platforms),
    # weighted by inverse inclusion probability; the bootstrap resamples within cells.
    vcells: dict[str, dict[int, list[VItem]]] = {}
    for r in rows:
        g = gold.get(r["id"])
        if g is None:
            continue
        vcells.setdefault(g["stratum"], {}).setdefault(int(g["rare_cell"]), []).append(
            ([int(r["scores"][t] >= thr) for t in themes], [int(g[t]) for t in themes], float(g["weight"])))

    def sesp_w(items: list[VItem]) -> dict[str, tuple[float, float]]:
        out_: dict[str, tuple[float, float]] = {}
        for i, t in enumerate(themes):
            tp = sum(w for p, g, w in items if p[i] and g[i]); fn = sum(w for p, g, w in items if not p[i] and g[i])
            tn = sum(w for p, g, w in items if not p[i] and not g[i]); fp = sum(w for p, g, w in items if p[i] and not g[i])
            out_[t] = (tp / (tp + fn) if tp + fn else math.nan, tn / (tn + fp) if tn + fp else math.nan)
        return out_

    strata: dict[str, dict[str, list[int]]] = {}
    for r in rows:
        cfg = sum(1 << i for i, t in enumerate(themes) if r["scores"][t] >= thr)
        strata.setdefault(r["population"] + "|" + r["dataset"], {}).setdefault(
            r.get("cluster") or r["id"], []).append(cfg)
    cl = {k: list(v.values()) for k, v in strata.items() if k in vcells}

    def corrected(clusters: list[list[int]], ss: dict[str, tuple[float, float]]) -> Est | None:
        if any(math.isnan(x) for t in themes for x in ss[t]):
            return None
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

    point_ss = {k: sesp_w([it for c in vcells[k].values() for it in c]) for k in cl}
    point = {k: corrected(c, point_ss[k]) for k, c in cl.items()}
    draws: dict[str, list[Est | None]] = {k: [] for k in cl}
    def pct(xs: list[float]) -> list[float] | None:
        xs = sorted(xs)
        return [xs[int(0.025 * len(xs))], xs[max(0, math.ceil(0.975 * len(xs)) - 1)]] if xs else None

    raw: dict[str, list[list[float]]] = {k: [] for k in cl}

    def apparent(clusters: list[list[int]]) -> list[float]:
        cfgs = [x for c in clusters for x in c]
        return [sum((x >> i) & 1 for x in cfgs) / len(cfgs) for i in range(K)]

    for _ in range(B):
        for k, c in cl.items():
            vb = [it for cell in vcells[k].values() for it in (cell[rng.randrange(len(cell))] for _ in cell)]
            ss_b = sesp_w(vb)
            cb = [c[rng.randrange(len(c))] for _ in c]
            raw[k].append([rogan_gladen(q, *ss_b[t]) if not any(math.isnan(v) for v in ss_b[t]) else math.nan
                           for q, t in zip(apparent(cb), themes)])
            draws[k].append(corrected(cb, ss_b))
    prevalence: dict[str, Any] = {}
    for k, c in cl.items():
        app = apparent(c)
        prevalence[k] = {}
        for i, t in enumerate(themes):
            se, sp = point_ss[k][t]
            p0 = rogan_gladen(app[i], se, sp) if not (math.isnan(se) or math.isnan(sp)) else math.nan
            ok = sorted(d[i] for d in raw[k] if admissible(d[i]))
            prevalence[k][t] = {"apparent": round(app[i], 4), "se": se, "sp": sp, "corrected_raw": p0,
                                "admissible": admissible(p0),
                                "ci95_admissible_draws": pct(ok),
                                "share_draws_inadmissible": round(1 - len(ok) / B, 4)}
    lvl = 0.05 / (4 * K)   # per tail: each interval has level 1 - 0.05/(2K); 2K intervals per pair

    def box(k: str) -> list[tuple[float, float]] | None:
        ok = [d[0] for d in draws[k] if d is not None]
        if not ok:
            return None
        res_: list[tuple[float, float]] = []
        for i in range(K):
            xs = sorted(d[i] for d in ok)
            res_.append((xs[int(lvl * len(xs))], xs[max(0, math.ceil((1 - lvl) * len(xs)) - 1)]))
        return res_

    def summary(f: Callable[[Est, Est], float], xa: Est | None, xb: Est | None,
                joint: list[tuple[Est, Est]]) -> dict[str, Any]:
        vals = [v for v in (f(x, y) for x, y in joint) if not math.isnan(v)]
        p0 = f(xa, xb) if xa is not None and xb is not None else math.nan
        if math.isnan(p0):
            return {"point": None, "bias_corrected": None, "ci95": pct(vals), "n_draws": len(vals)}
        return {"point": p0, "bias_corrected": bias_corrected(p0, vals) if vals else None,
                "ci95": pct(vals), "n_draws": len(vals)}

    def fD(x: Est, y: Est) -> float:
        return mean_binary_js(x[0], y[0])

    def fM(x: Est, y: Est) -> float:
        return metric(mean_binary_js(x[0], y[0]))

    def fJ(x: Est, y: Est) -> float:
        return jsd(x[1], y[1])

    def fP(x: Est, y: Est) -> float:
        return profile_js(x[0], y[0])

    def at_point(k: str, j: int) -> Any:
        pk = point[k]
        return pk[j] if pk is not None else None
    boxes = {k: box(k) for k in cl}
    res: dict[str, Any] = {"themes": themes, "B": B, "threshold": thr,
                           "validation": {k: {"n": sum(len(c) for c in vcells[k].values()),
                                              "se_sp": {t: point_ss[k][t] for t in themes}} for k in cl},
                           "strata": {k: {"n_posts": sum(len(c) for c in v), "n_clusters": len(v),
                                          "corrected_marginals": at_point(k, 0),
                                          "share_draws_inadmissible": round(sum(d is None for d in draws[k]) / B, 4),
                                          "share_draws_joint_boundary_mle": round(sum(d is not None and not d[2] for d in draws[k]) / B, 4),
                                          "joint_direct_inverse_admissible_at_point": at_point(k, 2)}
                                      for k, v in cl.items()}, "prevalence": prevalence, "pairs": {}, "triples": {}}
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
    elif stage == "agree":
        agree_stage(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5] if len(sys.argv) > 5 else "")
    elif stage == "gold":
        gold_stage(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5], sys.argv[6])
    elif stage == "frames":
        frames_stage(sys.argv[2], sys.argv[3])
    elif stage == "adjudication":
        adjudication_stage(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5])
    elif stage == "round-key":
        round_key_stage(sys.argv[2], sys.argv[3], *sys.argv[4:])
    elif stage == "round-split":
        round_split_stage(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5])
    elif stage == "stability":
        stability_stage(sys.argv[2], sys.argv[3], sys.argv[4])
    elif stage == "posterior":
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import posterior
        posterior.run(sys.argv[2], sys.argv[3])
    elif stage == "divergence":
        divergence_stage(sys.argv[2], sys.argv[3], sys.argv[4])
    elif stage == "estimate":
        estimate_stage(sys.argv[2], sys.argv[3], sys.argv[4])
