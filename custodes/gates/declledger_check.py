"""The declaration ledger (custodes.declledger/1), as a gate G0 can test: the code G3 uses
(python/custodes_cert/declledger.py: append, open_ledger, checkpoints, plan; gates/g3_replay.py: node_deps_of,
rewrite_export, judge_copy) on one planted case. What counts is asked of the program custodes-decide, as in G3; no
proof is checked.

Usage: python3 gates/declledger_check.py --case CASE/case.toml

Keys are throwaway keys made in a temporary folder; the ledger, its certificate files and its pin live there too.

    [case]
    kind = "ledger"            # ledger | axioms | equality
    reuse = ["g"]              # names the checking run asks to reuse: each must be reusable, else a finding
    expect_miss = ["f"]        # names that must NOT be reusable (a hit is a finding): "nothing else is re-checked"
    order = "normal"           # normal | dependent_only | dependent_first: how the certified rows were appended
    tamper = "none"            # none | head_sig | entry_edit | truncate | foreign_rebuild | cert_file | unknown_key
    revoke = ["f"]             # revoked after certification
    policy_after = "same"      # same | wider (the checking run permits one more axiom) | soft (hard error off)
    history = "none"           # none | rollback | fork | ahead (the checkpoint against an older or other ledger)
    rewrite = "certified"      # axioms kind: certified | uncertified | definition (what the export rewrite did)
    key_fn = "real"            # equality kind: real | omit_deps (the ledger keyed without dependencies: stale)
    [[certified]]              # name, kind, type_hash, value_hash, deps (and valid, for the equality kind)
    [[changed]]                # name plus the fields that differ in the checking run

Exit 0 when every requested reuse holds and nothing is refused, 1 otherwise (each refusal names its reason)."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # the checkout root, for gates.common
from gates.common import (ALLOWED_AXIOMS, CUSTODES, GATES, GateError, Report, Table, main_wrapper,  # noqa: E402
                          toml_loads)

sys.path.insert(0, str(CUSTODES / "python"))
from custodes_cert import declcert, declledger as dl, sign  # noqa: E402
from gates import g3_replay as g3  # noqa: E402

TOOLCHAIN = "leanprover/lean4:v4.35.0"
PINS = {p: hashlib.sha256(p.encode()).hexdigest() for p in declcert.PIN_NAMES}
EXPORT = GATES / "fixtures" / "declledger" / "_export" / "x.ndjson"
Name = declcert.Name


def name(s: str) -> Name:
    return tuple(s.split("."))


def facts_of(rows: list[Table], changed: list[Table]) -> tuple[dict[Name, declcert.Facts], dict[Name, bool]]:
    over = {str(c["name"]): c for c in changed}
    out: dict[Name, declcert.Facts] = {}
    valid: dict[Name, bool] = {}
    for r in rows:
        r = {**r, **over.get(str(r["name"]), {})}
        if r.get("deleted"):
            continue
        n = name(str(r["name"]))
        out[n] = declcert.Facts(str(r["kind"]), str(r["type_hash"]), str(r["value_hash"]),
                                frozenset(name(str(b)) for b in r.get("block", [str(r["name"])])),
                                frozenset(name(str(d)) for d in r.get("deps", [])))
        valid[n] = bool(r.get("valid", True))
    return out, valid


def policy(which: str) -> str:
    ax: set[str] = set(ALLOWED_AXIOMS)
    if which == "wider":
        ax.add("sorryAx")
    nd: dict[str, object] = dict(g3.NANODA_POLICY)
    if which == "soft":
        nd["unpermitted_axiom_hard_error"] = False
    return dl.policy_fingerprint(sorted(ax), nd, TOOLCHAIN, PINS)


def keys_of(facts: dict[Name, declcert.Facts], pol: str, key_fn: str = "real") -> dict[Name, str]:
    """declcert.compute_keys, or for key_fn = omit_deps a stale key function that leaves out every dependency."""
    if key_fn == "omit_deps":
        bare = {n: declcert.Facts(f.kind, f.type_hash, f.value_hash, f.block, frozenset()) for n, f in facts.items()}
        return declcert.compute_keys(bare, TOOLCHAIN, PINS, pol)
    return declcert.compute_keys(facts, TOOLCHAIN, PINS, pol)


def keygen(d: Path, label: str) -> tuple[Path, str]:
    key = d / label
    r = subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", label, "-f", str(key)],
                       capture_output=True, text=True, timeout=60, stdin=subprocess.DEVNULL, check=False)
    if r.returncode != 0:
        raise GateError(f"ssh-keygen failed: {r.stderr.strip()[-300:]}")
    return key, key.with_suffix(".pub").read_text(encoding="utf-8").strip()


class World:
    """A temporary checkout stand-in with keys/allowed_signers, an Alexandria store, a ledger and a pin."""

    def __init__(self, td: Path, signer: str = "good") -> None:
        kd = td / "k"
        kd.mkdir()
        self.key, pub = keygen(kd, "ledger-fixture")
        self.other, other_pub = keygen(kd, "ledger-other")
        self.root = td / "root"
        (self.root / "keys").mkdir(parents=True)
        allowed = other_pub if signer == "unknown" else pub
        (self.root / "keys" / "allowed_signers").write_text(
            f'ledger@fixture namespaces="{sign.NAMESPACES[dl.KIND]}" {allowed}\n', encoding="utf-8")
        self.alex = td / "alex"
        self.store = self.alex / "ledger"
        self.pin = td / "pin" / "ledger.pin"
        self.n = 0

    def batch(self) -> Table:
        self.n += 1
        p = self.alex / "decls" / f"b{self.n}.jsonl"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(f"certificate file {self.n}\n", encoding="utf-8")
        return {"op": "batch", "file": f"decls/b{self.n}.jsonl", "cert": dl.sha256_file(p)}

    def append(self, entries: list[Table]) -> None:
        dl.append(self.store, self.root, self.root, entries, self.key)

    def certify(self, keys: list[str]) -> None:
        self.append([self.batch(), *({"op": "cert", "key": k, "b": "last"} for k in keys)])

    def open(self) -> dl.Ledger:
        return dl.open_ledger(self.store, self.root, dl.checkpoints(self.store, self.root))


def run_ledger_case(c: Table, cfg: Table, rep: Report, w: World) -> None:
    rows: list[Table] = cfg.get("certified", [])
    old, _ = facts_of(rows, [])
    new, _ = facts_of(rows, cfg.get("changed", []))
    k_old = keys_of(old, policy("same"))
    order = [k for k in dict.fromkeys(k_old.values())]               # dependencies first
    how = str(c.get("order", "normal"))
    deps_old = g3.node_deps_of(old, k_old)
    if how == "dependent_only":                                      # certified without its dependencies
        order = [k for k in order if deps_old[k]]
    elif how == "dependent_first":                                   # dependencies certified on later lines
        order = [k for k in order if deps_old[k]] + [k for k in order if not deps_old[k]]
    if how == "dependent_first":
        for k in order:
            w.certify([k])
    else:
        w.certify(order)
    for r in c.get("revoke", []):
        w.append([{"op": "revoke", "key": k_old[name(str(r))], "reason": "planted: kernel bug found later"}])
    hist = str(c.get("history", "none"))
    if hist in ("rollback", "fork", "ahead"):
        snap = w.store.parent / "snapshot"
        shutil.copytree(w.store, snap)
        pin1 = w.pin.read_bytes()
        extra = next(iter(k_old.values()))
        w.append([{"op": "revoke", "key": extra, "reason": "planted: a later revocation"}])
        if hist == "rollback":                                       # the older signed ledger restored
            shutil.rmtree(w.store)
            shutil.copytree(snap, w.store)
        elif hist == "fork":                                         # same counter, another head
            shutil.rmtree(w.store)
            shutil.copytree(snap, w.store)
            pin_a = w.pin.read_bytes()
            w.pin.write_bytes(pin1)
            other = k_old.get(name("h"), list(k_old.values())[-1])
            w.append([{"op": "revoke", "key": other, "reason": "planted: another branch"}])
            w.pin.write_bytes(pin_a)
        else:                                                        # a normal append; checkpoint one behind
            w.pin.write_bytes(pin1)
    tamper = str(c.get("tamper", "none"))
    lp, hp = w.store / dl.LEDGER, w.store / dl.HEAD
    if tamper == "head_sig":                     # a forged head: edited after signing, its checkpoint forged to match
        h = json.loads(hp.read_text(encoding="utf-8"))
        h["date"] = "2026-01-01T00:00:00Z"
        hp.write_text(json.dumps(h, sort_keys=True, separators=(",", ":")), encoding="utf-8")
        forged = dl.parse_head(hp.read_bytes())
        w.pin.write_bytes(json.dumps(dl.Checkpoint(forged.counter, forged.count, forged.last, forged.head_id(),
                                                   "").doc(w.store), sort_keys=True, separators=(",", ":")).encode())
    elif tamper == "entry_edit":                                     # one entry altered: a revocation rewritten
        lines = lp.read_bytes().split(b"\n")
        i = next(j for j, ln in enumerate(lines) if b'"op":"revoke"' in ln)
        o = json.loads(lines[i])
        o["key"] = "0" * 64                                          # the revocation now names no real key
        lines[i] = json.dumps(o, sort_keys=True, separators=(",", ":")).encode()
        lp.write_bytes(b"\n".join(lines))
    elif tamper == "truncate":                                       # the chain cut short: the revocation dropped
        lines = lp.read_bytes().split(b"\n")[:-1]
        lp.write_bytes(b"".join(x + b"\n" for x in lines[:-1]))
    elif tamper == "foreign_rebuild":                                # truncated, rebuilt and re-signed by a foreign key
        lines = lp.read_bytes().split(b"\n")[:2]
        lp.write_bytes(b"\n".join(lines) + b"\n")
        head = dl.Head(1, 2, dl.sha256_bytes(lines[1]), dl.GENESIS, "2026-12-18T00:00:00Z")
        hp.write_bytes(json.dumps(head.doc(), sort_keys=True, separators=(",", ":")).encode())
        sign.sign(hp, w.other, dl.KIND)
        w.pin.write_bytes(json.dumps(dl.Checkpoint(1, 2, head.last, head.head_id(), "").doc(w.store),
                                     sort_keys=True, separators=(",", ":")).encode())
    elif tamper == "cert_file":                                      # the certificate file changed after recording
        (w.alex / "decls" / "b1.jsonl").write_text("altered certificate\n", encoding="utf-8")
    try:
        lg = w.open()
    except dl.LedgerError as e:
        rep.fail(f"ledger refused: {e}")
        return
    k_new = keys_of(new, policy(str(c.get("policy_after", "same"))))
    p = dl.plan(lg, g3.node_deps_of(new, k_new))
    for f in p.findings:
        rep.fail(f"ledger: {f}")
    for r in c.get("reuse", []):
        k = k_new[name(str(r))]
        if k not in p.hits:
            rep.fail(f"{r} is not reusable: {p.misses.get(k, 'unknown')}")
    for r in c.get("expect_miss", []):
        if k_new[name(str(r))] in p.hits:
            rep.fail(f"{r} reused although it must be re-checked")
    rep.note(f"{len(p.hits)} node(s) reusable, {len(p.misses)} to check in full; head counter {lg.head.counter}")


def run_axioms_case(c: Table, rep: Report, td: Path) -> None:
    """Step 1's exclusion of temporary axioms: only certified theorems, by exact name and type."""
    if not EXPORT.is_file():
        raise GateError(f"fixture export {EXPORT} missing (gates/fixtures/declledger/_build/build_export.py)")
    facts = g3.declcert_facts(EXPORT)
    keys = declcert.compute_keys(facts, TOOLCHAIN, PINS, policy("same"))
    thm = sorted((n for n, f in facts.items() if f.kind == "thm"), key=json.dumps)[0]
    dfn = sorted((n for n, f in facts.items() if f.kind == "def"), key=json.dumps)[0]
    how = str(c.get("rewrite", "certified"))
    rw = td / "rewritten.ndjson"
    if how == "definition":
        tbl: dict[int, Name] = {0: ()}
        out: list[str] = []
        for ln in EXPORT.read_text(encoding="utf-8").splitlines(keepends=True):
            if ln.startswith('{"in"'):
                o: Table = json.loads(ln)
                s = o["str"] if "str" in o else o["num"]
                tbl[o["in"]] = tbl[s["pre"]] + ((s["str"],) if "str" in o else (s["i"],))
            if ln.startswith('{"def"') and tbl[json.loads(ln)["def"]["name"]] == dfn:
                b: Table = json.loads(ln)["def"]
                ln = json.dumps({"axiom": {"name": b["name"], "levelParams": b["levelParams"], "type": b["type"],
                                           "isUnsafe": False}}, separators=(",", ":")) + "\n"
            out.append(ln)
        rw.write_text("".join(out), encoding="utf-8")
        hits = set(keys.values())
    else:
        g3.rewrite_export(EXPORT, rw, {thm})
        hits = set(keys.values()) if how == "certified" else set(keys.values()) - {keys[thm]}
    intact = "0" * 64
    plan = [f"F {intact} {intact}", *(f"N {i} 0 0 0" if k in hits else "N - 0 - 0"
                                      for i, k in enumerate(dict.fromkeys(keys.values()), 1))]
    done = g3.judge_copy("the copy", rep, g3.scan_export(rw)["axioms"], plan, EXPORT, rw, facts, keys)
    rep.note(f"{len(done.axioms)} certified theorem(s) accepted as temporary axioms")


def equal_verdicts(cold: dict[Name, str], incremental: dict[Name, str]) -> list[str]:
    """Incremental equals cold: the same per-declaration verdicts. Each difference is a finding."""
    return [f"incremental differs from cold: {'.'.join(map(str, n))}: incremental {incremental.get(n)}, cold "
            f"{cold.get(n)}" for n in sorted(set(cold) | set(incremental), key=json.dumps)
            if cold.get(n) != incremental.get(n)]


def run_equality_case(c: Table, cfg: Table, rep: Report, w: World) -> None:
    """N2: a cold run checks every declaration of the edited closure (verdict = whether the kernel accepts it, the
    row's `valid`); an incremental run takes the ledger's verdict (certified: PASS) for every reusable node and
    checks the rest. The ledger was filed by `key_fn`; the verdicts must be equal."""
    rows: list[Table] = cfg.get("certified", [])
    old, _ = facts_of(rows, [])
    new, valid = facts_of(rows, cfg.get("changed", []))
    fn = str(c.get("key_fn", "real"))
    pol = policy("same")
    k_old = keys_of(old, pol, fn)
    w.certify(list(dict.fromkeys(k_old.values())))
    lg = w.open()
    k_new = keys_of(new, pol, fn)
    p = dl.plan(lg, g3.node_deps_of(new, k_new) if fn == "real" else {k: set() for k in dict.fromkeys(k_new.values())})
    cold = {n: ("PASS" if valid[n] else "FAIL") for n in new}
    incremental = {n: ("PASS" if k_new[n] in p.hits else cold[n]) for n in new}
    for f in equal_verdicts(cold, incremental):
        rep.fail(f)
    rep.note(f"{len(new)} declarations; {sum(1 for n in new if k_new[n] in p.hits)} reused, "
             f"{sum(1 for n in new if k_new[n] not in p.hits)} checked")


def run_case(case: Path) -> Report:
    cfg = toml_loads(case.read_text(encoding="utf-8"))
    c: Table = cfg.get("case", {})
    rep = Report("DECLLEDGER")
    with tempfile.TemporaryDirectory(prefix="declledger-case-") as tds:
        td = Path(tds)
        w = World(td, "unknown" if c.get("tamper") == "unknown_key" else "good")
        import os
        old_pin = os.environ.get(dl.PIN_ENV)
        os.environ[dl.PIN_ENV] = str(w.pin)
        try:
            kind = str(c.get("kind", "ledger"))
            if kind == "axioms":
                run_axioms_case(c, rep, td)
            elif kind == "equality":
                run_equality_case(c, cfg, rep, w)
            else:
                if c.get("tamper") == "unknown_key":
                    try:
                        run_ledger_case(c, cfg, rep, w)
                    except dl.LedgerError as e:       # the append itself refuses a head it cannot verify
                        rep.fail(f"ledger refused: {e}")
                else:
                    run_ledger_case(c, cfg, rep, w)
        finally:
            if old_pin is None:
                os.environ.pop(dl.PIN_ENV, None)
            else:
                os.environ[dl.PIN_ENV] = old_pin
    return rep


def gate() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", required=True)
    a = ap.parse_args()
    return run_case(Path(a.case).resolve()).finish()


if __name__ == "__main__":
    main_wrapper("DECLLEDGER", gate)
