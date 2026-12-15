"""G5: certificate acceptance and corruption suite.

Target section:
    [certs]
    dirs = ["python/examples"]   # relative to root; every *.json in them is a certificate
    mutate = true                # run the corruption suite on each accepted certificate
    generate = { seed = 1, count = 8 }   # also: seeded random systems (custodes_cert.gen), cycling
                                         # pivoted det / singular / inverse / unique_solve

1. Every certificate must be ACCEPTed by the kernel runner (custodes_cert.run): decide +kernel on
   the emitted file, `result` audited to {propext, Classical.choice, Quot.sound}.
2. Corruptions of each accepted certificate must not be accepted:
   * value corruptions (result / witness / input entry changed, sha256 re-sealed) must reach the
     kernel and be REJECTed by it — an ERROR here means something other than the kernel caught it,
     which does not test the certificate;
   * structural corruptions (stale sha256, wrong schema, unknown spec_id, relabelled spec_id,
     non-canonical rational, float, dropped row) must be refused before the kernel (ERROR).
Zero certificates is a REJECT (fail-closed)."""
from __future__ import annotations

import copy
import json
import sys
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, cast

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # the checkout root, for gates.common
from gates.common import CUSTODES, GateError, Report, Table, load_target, main_wrapper  # noqa: E402

sys.path.insert(0, str(CUSTODES / "python"))
from custodes_cert import gen, run as crun, schema, specs  # noqa: E402

GEN_CYCLE = [("Q.det", "nonsingular_pivot"), ("Q.singular", "singular"),
             ("Q.inverse", "nonsingular"), ("Q.unique_solve", "nonsingular")]


def generated(seed: int, count: int) -> list[tuple[str, Table]]:
    """Seeded random certificates: (name, cert)."""
    import random
    out: list[tuple[str, Table]] = []
    for i in range(count):
        spec_id, kind = GEN_CYCLE[i % len(GEN_CYCLE)]
        rng = random.Random(seed * 1_000_003 + i)
        n = 3 + i % 4
        A = gen.rand_matrix(rng, n, kind)
        args: tuple[object, ...] = (A, gen.rand_vector(rng, n)) if spec_id == "Q.unique_solve" else (A,)
        out.append((f"gen{i}-{spec_id}-n{n}", specs.produce(spec_id, *args)))
    return out

# Which data keys hold result / witness / input, per spec.
ROLES = {
    "Q.unique_solve": {"result": "x", "witness": "B", "input": "A"},
    "Q.inverse": {"result": "B", "input": "A"},
    "Q.det": {"result": "d", "witness": "U", "input": "A"},
    "Q.posdef": {"witness": "L", "result": "dv", "input": "A"},
    "Q.nullity": {"result": "N", "witness": "R", "input": "A"},
    "QI.unitary": {"input": "A"},
    "QI.posdef": {"witness": "L", "result": "dv", "input": "A"},
    "QI.spin": {"result": "L", "input": "M"},
    "Fin.monoid": {"input": "T"},
    "Q.singular": {"witness": "x", "input": "A"},
}


def _str_pair(v: object) -> bool:
    """A Gaussian-rational scalar: a list of two strings [re, im]."""
    if not isinstance(v, list):
        return False
    items = cast("list[object]", v)   # a list, checked just above; its entries are checked here
    return len(items) == 2 and all(isinstance(s, str) for s in items)


def _bump(v: Any) -> str | list[Any]:   # v: a JSON leaf of a certificate (json gives Any)
    """Change one scalar: a rational string, a [re, im] pair, or an int table entry."""
    if isinstance(v, str):
        return schema.enc_q(schema.dec_q(v) + 1)
    if _str_pair(v):
        return [schema.enc_q(schema.dec_q(v[0]) + 1), v[1]]
    raise TypeError


def _first_path(val: Any) -> list[int] | None:   # val: a JSON value of a certificate
    """Path to the first scalar (prefer a nonzero one) in a value."""
    if isinstance(val, (str,)) or _str_pair(val):
        return []
    for i, x in enumerate(val):
        p = _first_path(x)
        if p is not None:
            return [i] + p
    return None


def _set(obj: Any, path: list[int], f: Callable[[Any], Any]) -> Any:   # JSON values in, JSON out
    if not path:
        return f(obj)
    obj[path[0]] = _set(obj[path[0]], path[1:], f)
    return obj


def reseal(c: Table) -> Table:
    c["sha256"] = schema.digest(c)
    return c


def value_mutations(cert: Table) -> list[tuple[str, Table]]:
    out: list[tuple[str, Table]] = []
    for role, key in ROLES.get(cert["spec_id"], {}).items():
        c = copy.deepcopy(cert)
        if cert["spec_id"] == "Q.singular" and role == "input":
            # change A[0][j] where x[j] != 0: then (A x)[0] = x[j] != 0, so the claim is false. (A
            # change in a column x does not touch leaves A x = 0: a still-true certificate.)
            x = [schema.dec_q(v) for v in c["data"]["x"]]
            j = next(k for k, v in enumerate(x) if v != 0)
            c["data"]["A"][0][j] = _bump(c["data"]["A"][0][j])
        elif cert["spec_id"] == "Q.singular" and role == "witness":
            # x[j] + 1 changes A x by column j of A: pick a nonzero column, so A x' != 0. (If A = 0,
            # every nonzero x is a correct witness; only x = 0, below, is a false one.)
            A = [[schema.dec_q(v) for v in r] for r in c["data"]["A"]]
            col = next((k for k in range(len(A)) if any(r[k] != 0 for r in A)), None)
            if col is None:
                continue
            c["data"]["x"][col] = _bump(c["data"]["x"][col])
        elif cert["spec_id"] == "Fin.monoid":
            e, T = c["data"]["e"], c["data"]["T"]
            n = len(T)
            j = 1 % n
            T[e][j] = (T[e][j] + 1) % n          # breaks the unit law at (e, j)
        else:
            p = _first_path(c["data"][key])
            if p is None:
                continue
            c["data"][key] = _set(c["data"][key], p, _bump)
        out.append((f"{role}:{key}", reseal(c)))
    if cert["spec_id"] == "Q.singular":         # the zero vector satisfies A x = 0 for every A
        c = copy.deepcopy(cert)
        c["data"]["x"] = ["0"] * len(c["data"]["x"])
        out.append(("witness:x-zero", reseal(c)))
    sw = cert["data"].get("swaps")
    if cert["spec_id"] == "Q.det" and sw:
        n = len(cert["data"]["A"])
        c = copy.deepcopy(cert)                 # drop the last row swap
        if len(sw) > 1:
            c["data"]["swaps"] = sw[:-1]
        else:
            del c["data"]["swaps"]
        out.append(("witness:swaps-dropped", reseal(c)))
        i, j = sw[-1]
        alt = next((k for k in range(i + 1, n) if k != j), None)
        if alt is not None:                     # the last swap moved to another row
            c = copy.deepcopy(cert)
            c["data"]["swaps"] = sw[:-1] + [[i, alt]]
            out.append(("witness:swaps-redirected", reseal(c)))
    return out


def structural_mutations(cert: Table) -> list[tuple[str, Table]]:
    out: list[tuple[str, Table]] = []
    c = copy.deepcopy(cert)
    c["data"] = copy.deepcopy(value_mutations(cert)[0][1]["data"]) if value_mutations(cert) else c["data"]
    if c["data"] != cert["data"]:
        out.append(("stale-sha256", c))
    c = copy.deepcopy(cert); c["schema"] = "custodes.cert/0"; out.append(("schema-version", reseal(c)))
    c = copy.deepcopy(cert); c["spec_id"] = "Q.nosuch"; out.append(("unknown-spec", reseal(c)))
    other = "Fin.monoid" if cert["spec_id"] != "Fin.monoid" else "Q.inverse"
    c = copy.deepcopy(cert); c["spec_id"] = other; out.append(("relabelled-spec", reseal(c)))
    key = ROLES.get(cert["spec_id"], {}).get("input")
    if key and cert["field"] in ("Q", "QI"):
        c = copy.deepcopy(cert)
        p = _first_path(c["data"][key])
        if p is not None:
            c["data"][key] = _set(c["data"][key], p,
                                  lambda v: "2/4" if isinstance(v, str) else ["2/4", v[1]])
            out.append(("non-canonical-rational", reseal(c)))
            c = copy.deepcopy(cert)
            c["data"][key] = _set(c["data"][key], p, lambda v: 0.5 if isinstance(v, str) else [0.5, v[1]])
            out.append(("float", reseal(c)))
        c = copy.deepcopy(cert)
        if isinstance(c["data"][key], list) and len(c["data"][key]) > 1:
            c["data"][key] = c["data"][key][:-1]
            out.append(("dropped-row", reseal(c)))
    return out


# (kind, name, certificate, expected verdict)
Job = tuple[str, str, Table, str]


def run_job(j: Job) -> tuple[Job, Table]:
    return j, crun.run_cert(j[2])


def gate() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True)
    a = ap.parse_args()
    t = load_target(a.target)
    cfg = t.cfg.get("certs")
    if not cfg:
        raise GateError("target has no [certs] section")
    files = sorted(p for d in cfg.get("dirs", []) for p in (t.root / d).glob("*.json"))
    rep = Report("G5")
    g = cfg.get("generate")
    if not files and not g:
        rep.fail("no certificates found; nothing was checked")
        return rep.finish()
    certs: list[tuple[Path, Table]] = []
    for f in files:
        try:
            certs.append((f, json.loads(f.read_text())))
        except Exception as e:
            rep.fail(f"{f.name}: unreadable JSON ({e})")

    named = [(f.name, c) for f, c in certs]
    if g:
        try:
            named += generated(int(g["seed"]), int(g["count"]))
        except Exception as e:
            raise GateError(f"generating certificates failed: {type(e).__name__}: {e}") from e
    jobs: list[Job] = [("base", name, c, "ACCEPT") for name, c in named]
    with ThreadPoolExecutor(max_workers=4) as ex:
        base = list(ex.map(run_job, jobs))
    accepted: list[tuple[str, Table]] = []
    for (_kind, name, c, _want), v in base:
        if v["verdict"] != "ACCEPT":
            rep.fail(f"{name}: {v['verdict']} — {v.get('reason', '')[:300]}")
        else:
            accepted.append((name, c))
            rep.note(f"{name}: ACCEPT ({c['spec_id']}, axioms {v.get('axioms')})")

    if cfg.get("mutate", False):
        mjobs: list[Job] = []
        for name, c in accepted:
            mjobs += [("value", f"{name}/{lbl}", m, "REJECT") for lbl, m in value_mutations(c)]
            mjobs += [("struct", f"{name}/{lbl}", m, "ERROR") for lbl, m in structural_mutations(c)]
        with ThreadPoolExecutor(max_workers=4) as ex:
            res = list(ex.map(run_job, mjobs))
        caught = 0
        for (_kind, name, c, want), v in res:
            got = v["verdict"]
            if got == "ACCEPT":
                rep.fail(f"corruption ACCEPTED: {name}")
            elif got != want:
                rep.fail(f"corruption {name}: {got}, expected {want} (caught for the wrong reason): "
                         f"{v.get('reason', '')[:200]}")
            else:
                caught += 1
        rep.note(f"corruptions: {caught}/{len(res)} caught as expected")
    return rep.finish()


if __name__ == "__main__":
    main_wrapper("G5", gate)
