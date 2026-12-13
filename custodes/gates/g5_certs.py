"""G5: certificate acceptance and corruption suite.

Target section:
    [certs]
    dirs = ["python/examples"]   # relative to root; every *.json in them is a certificate
    mutate = true                # run the corruption suite on each accepted certificate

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
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CUSTODES, GateError, Report, load_target, main_wrapper  # noqa: E402

sys.path.insert(0, str(CUSTODES / "python"))
from custodes_cert import run as crun, schema  # noqa: E402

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
}


def _bump(v):
    """Change one scalar: a rational string, a [re, im] pair, or an int table entry."""
    if isinstance(v, str):
        return schema.enc_q(schema.dec_q(v) + 1)
    if isinstance(v, list) and len(v) == 2 and all(isinstance(s, str) for s in v):
        return [schema.enc_q(schema.dec_q(v[0]) + 1), v[1]]
    raise TypeError


def _first_path(val):
    """Path to the first scalar (prefer a nonzero one) in a value."""
    if isinstance(val, (str,)) or (isinstance(val, list) and len(val) == 2 and all(isinstance(s, str) for s in val)):
        return []
    for i, x in enumerate(val):
        p = _first_path(x)
        if p is not None:
            return [i] + p
    return None


def _set(obj, path, f):
    if not path:
        return f(obj)
    obj[path[0]] = _set(obj[path[0]], path[1:], f)
    return obj


def reseal(c):
    c["sha256"] = schema.digest(c)
    return c


def value_mutations(cert):
    out = []
    for role, key in ROLES.get(cert["spec_id"], {}).items():
        c = copy.deepcopy(cert)
        if cert["spec_id"] == "Fin.monoid":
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
    return out


def structural_mutations(cert):
    out = []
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
    if not files:
        rep.fail("no certificates found; nothing was checked")
        return rep.finish()
    certs = []
    for f in files:
        try:
            certs.append((f, json.loads(f.read_text())))
        except Exception as e:
            rep.fail(f"{f.name}: unreadable JSON ({e})")

    jobs = [("base", f.name, c, "ACCEPT") for f, c in certs]
    with ThreadPoolExecutor(max_workers=4) as ex:
        base = list(ex.map(lambda j: (j, crun.run_cert(j[2])), jobs))
    accepted = []
    for (kind, name, c, want), v in base:
        if v["verdict"] != "ACCEPT":
            rep.fail(f"{name}: {v['verdict']} — {v.get('reason', '')[:300]}")
        else:
            accepted.append((name, c))
            rep.note(f"{name}: ACCEPT ({c['spec_id']}, axioms {v.get('axioms')})")

    if cfg.get("mutate", False):
        mjobs = []
        for name, c in accepted:
            mjobs += [("value", f"{name}/{lbl}", m, "REJECT") for lbl, m in value_mutations(c)]
            mjobs += [("struct", f"{name}/{lbl}", m, "ERROR") for lbl, m in structural_mutations(c)]
        with ThreadPoolExecutor(max_workers=4) as ex:
            res = list(ex.map(lambda j: (j, crun.run_cert(j[2])), mjobs))
        caught = 0
        for (kind, name, c, want), v in res:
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
