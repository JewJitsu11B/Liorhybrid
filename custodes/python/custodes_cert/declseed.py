"""Seed the declaration ledger from validation already done: signed declaration bundles (custodes.declcert/1).

The run receipts do not record per-module .olean hashes, so they cannot certify a module's declarations by
themselves. The declaration bundles G3 wrote and signed after both kernels accepted a unit can: every row is one
declaration with its Merkle type hash, value hash and dependency keys, under the bundle's toolchain and kernel
pins, and the header records the leanchecker and nanoda verdicts. That is content, not files, so a declaration
certified in one project is certified in every project that exports the same content.

A bundle is imported only if all of these hold, else it is refused with the reason:
- its signature verifies against keys/allowed_signers for custodes.declcert/1 ("bad signature");
- every key recomputes from its rows (declcert.check_bundle);
- its hashes cover what today's cover (declcert.FACTS); there is no translation, since what an earlier scheme left
  out of a hash cannot be read back from it;
- its toolchain and its three kernel pins equal today's ("hash mismatch");
- both kernel verdicts in its header are PASS;
- its policy is today's policy fingerprint, or absent (a bundle written before the ledger: see POLICY_NOTE).

Imported keys are recomputed under today's policy fingerprint, dependencies first, so they equal the keys G3
computes for the same content. Each bundle becomes one `batch` entry (the bundle copied into the Alexandria store
under seeded/, with its signature, and its sha256 recorded) and one `cert` entry per node key not already alive.
Nothing is re-checked."""
from __future__ import annotations

import json
import multiprocessing
import shutil
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import cast

from . import declcert, declledger, sign

POLICY_NOTE = ("a bundle written before the ledger carries no policy field (nanoda's unpermitted_axiom_hard_error was "
               "off then); each of its nodes is mapped to today's policy fingerprint only after the axioms reachable "
               "from it through its dependency keys are checked to be within today's permitted set")

Json = dict[str, object]


@dataclass
class SeedResult:
    imported: list[Path] = field(default_factory=list[Path])
    refused: list[tuple[Path, str]] = field(default_factory=list[tuple[Path, str]])
    new_keys: int = 0
    rows: int = 0
    axiom_ok: int = 0          # nodes (counted per bundle) whose reachable axioms are within the permitted set
    axiom_refused: int = 0     # nodes not seeded: an axiom outside the permitted set is reachable


def translate(path: Path, toolchain: str, pins: Mapping[str, str], policy: str
              ) -> tuple[dict[str, str], dict[str, frozenset[str]]]:
    """Old node key -> today's node key, recomputed from the bundle's rows dependencies first (the dict's insertion
    order puts every node after its dependencies), and old node key -> the axiom declarations reachable from it
    through its dependency keys (itself included), from the bundle's graph alone, with no kernel run."""
    rows: list[Json] = [cast(Json, json.loads(x)) for x in path.read_bytes().splitlines()[1:] if x.strip()]
    nodes: dict[str, list[Json]] = {}
    for r in rows:
        nodes.setdefault(str(r["key"]), []).append(r)
    deps = {k: [str(d) for d in cast(list[object], rs[0]["deps"])] for k, rs in nodes.items()}
    new: dict[str, str] = {}
    axioms: dict[str, frozenset[str]] = {}
    for k0 in nodes:
        stack: list[tuple[str, bool]] = [(k0, False)]
        while stack:
            k, ready = stack.pop()
            if k in new:
                continue
            if k not in nodes:
                # fail closed: a dependency key with no row is never "no axioms found"; it carries a marker that no
                # permitted set contains, so it and everything that depends on it are not seeded
                new[k] = "missing:" + k
                axioms[k] = frozenset({f"<missing dependency {k[:12]}>"})
                continue
            if not ready:
                stack.append((k, True))
                stack.extend((d, False) for d in deps[k] if d not in new and d != k)
                continue
            mem = [(tuple(cast(list[str | int], r["name"])), str(r["kind"]), str(r["type_hash"]),
                    str(r["value_hash"])) for r in nodes[k]]
            ds = [d for d in deps[k] if d != k]
            new[k] = declcert.node_key(mem, toolchain, pins, [new[d] for d in ds], policy)
            own = {declcert.dotted(m[0]) for m in mem if m[1] == "axiom"}
            axioms[k] = frozenset(own.union(*(axioms[d] for d in ds)))
    return new, axioms


def check(path: Path, keys_root: Path, toolchain: str, pins: Mapping[str, str], policy: str
          ) -> tuple[Json, dict[str, set[str]]] | str:
    """The bundle's header and key -> names if it may be imported, else the reason it is refused."""
    v = sign.verify(path, keys_root, declcert.KIND)
    if not v.ok:
        return f"bad signature: {v.reason}"
    got = declcert.check_bundle(path)
    if isinstance(got, str):
        return f"inconsistent: {got}"
    header, keys = got
    if (old := declcert.facts_problem(header)) is not None:
        return old
    if header.get("toolchain") != toolchain:
        return f"hash mismatch: toolchain {header.get('toolchain')!r}, today {toolchain!r}"
    hp = cast(dict[str, object], header.get("pins", {}))
    bad = [p for p in declcert.PIN_NAMES if hp.get(p) != pins.get(p)]
    if bad:
        return f"hash mismatch: {', '.join(bad)} pin differs from today's"
    if header.get("leanchecker") != "PASS" or header.get("nanoda") != "PASS":
        return f"kernel verdicts {header.get('leanchecker')!r}/{header.get('nanoda')!r}, not PASS/PASS"
    pol = header.get("policy")
    if pol is not None and pol != policy:
        return "policy fingerprint differs from today's"
    return header, keys


def seed(bundles: Sequence[Path], alexandria: Path, checkout: Path, keys_root: Path, signing_key: Path,
         toolchain: str, pins: Mapping[str, str], policy: str, permitted: frozenset[str],
         batch: int = 20) -> SeedResult:
    """Import every bundle that passes `check` into the ledger at alexandria/ledger, `batch` bundles per signed
    append. Refused bundles are listed with their reason; nothing is imported from them. Within an imported
    bundle, a node whose reachable axioms are not a subset of `permitted` (today's permitted set) is not seeded:
    it stays uncertified and is checked on demand. That check is what makes the mapping of a pre-ledger bundle to
    today's policy fingerprint a verified fact."""
    res = SeedResult()
    store = alexandria / "ledger"
    pending: list[Json] = []
    count = 0

    def flush() -> None:
        nonlocal pending, count
        if pending:
            declledger.append(store, checkout, keys_root, pending, signing_key)
        pending, count = [], 0

    lg = declledger.open_ledger(store, keys_root, declledger.checkpoints(store, checkout))
    alive: set[str] = {k for k in lg.certs if lg.alive(k)}
    for p in bundles:
        got = check(p, keys_root, toolchain, pins, policy)
        if isinstance(got, str):
            res.refused.append((p, got))
            continue
        header, _ = got
        tr, reach = translate(p, toolchain, pins, policy)
        bad = {k for k, ax in reach.items() if not ax <= permitted}
        res.axiom_ok += len(tr) - len(bad)
        res.axiom_refused += len(bad)
        fresh = [tr[k] for k in tr if k not in bad and not tr[k].startswith("missing:") and tr[k] not in alive]
        fresh = list(dict.fromkeys(fresh))
        res.rows += int(cast(int, header.get("decl_count", 0)))
        res.imported.append(p)
        if not fresh:
            continue
        dst = alexandria / "seeded" / p.name
        if p.resolve() != dst.resolve():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(p, dst)
            shutil.copyfile(sign.sig_path(p), sign.sig_path(dst))
        pending.append({"op": "batch", "file": dst.relative_to(alexandria).as_posix(),
                        "cert": declledger.sha256_file(dst), "seeded_from": str(header.get("run", "?"))})
        # dependency order: translate() filled `tr` dependencies first only per root, so order by the new map's
        # insertion, which puts every node after its dependencies
        pending.extend({"op": "cert", "key": k, "b": "last"} for k in fresh)
        alive.update(fresh)
        res.new_keys += len(fresh)
        count += 1
        if count >= batch:
            flush()
    flush()
    return res


def audit(lg: declledger.Ledger, policy: str) -> list[tuple[str, str]]:
    """Hash-only audit of every certified key (ITERATION_TIME_PLAN P7.1): recompute the keys of each batch file from
    its rows (type and value hashes, dependency keys, toolchain, pins), under the file's own policy or, for a
    pre-ledger bundle, under `policy` (as seeding did), and require every cert entry pointing at that batch to be
    one of them. Returns (key, reason) for every mismatch; no kernel runs. The chain and the signed head were
    verified when `lg` was opened; a file that no longer hashes to its batch entry is left to custodes-decide,
    which refuses its keys wherever one is used."""
    by_batch: dict[int, list[str]] = {}
    for k, (_, b) in lg.certs.items():
        by_batch.setdefault(b, []).append(k)
    tasks: list[tuple[Path, str, str, list[str], str]] = []
    slots: list[list[tuple[str, str]] | int] = []        # in the order of the batches: findings, or the task that has them
    for b, keys in sorted(by_batch.items()):
        if b not in lg.batches:
            slots.append([(k, f"cert entry names line {b}, which is not a batch") for k in keys])
            continue
        rel, want = lg.batches[b]
        slots.append(len(tasks))
        tasks.append((lg.store.parent / rel, rel, want, keys, policy))
    if sum(t[0].stat().st_size for t in tasks if t[0].is_file()) < PARALLEL_BYTES:
        got = [audit_batch(t) for t in tasks]
    else:       # every file is judged by itself, so the files are shared out; a task that dies raises here
        with ProcessPoolExecutor(min(AUDIT_JOBS, len(tasks)), mp_context=multiprocessing.get_context("spawn")) as pool:
            got = list(pool.map(audit_batch, tasks))
    return [x for s in slots for x in (got[s] if isinstance(s, int) else s)]


AUDIT_JOBS = 8
PARALLEL_BYTES = 16_000_000     # less is read faster than processes start


def audit_batch(task: tuple[Path, str, str, list[str], str]) -> list[tuple[str, str]]:
    """audit for the certified `keys` of one batch file."""
    p, rel, want, keys, policy = task
    try:
        if declledger.sha256_file(p) != want:
            return []
    except OSError:
        return []
    got = declcert.check_bundle(p)
    if isinstance(got, str):
        return [(k, f"{rel}: {got}") for k in keys]
    header, recomputed = got
    pol = header.get("policy")
    if pol is None and declcert.facts_problem(header) is not None:
        return []       # seeded under the policy of its day, which the file does not name; no key of today equals one
    if pol is None:
        pins = {str(a): str(v) for a, v in cast(dict[str, object], header["pins"]).items()}
        computed = set(translate(p, str(header["toolchain"]), pins, policy)[0].values())
    else:
        computed = set(recomputed)
    return [(k, f"key does not recompute from {rel}") for k in keys if k not in computed]


def bundles_in(dirs: Iterable[Path]) -> list[Path]:
    return sorted(p for d in dirs if d.is_dir() for p in d.glob("*.jsonl"))
