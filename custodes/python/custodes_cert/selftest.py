"""Full-system A/B self-test of an installed Custodiet Scientiam.

Run it right after installing (pip cannot run code during the install itself):

    pip install custodiet-scientiam && custodiet selftest
    python -m custodes_cert.selftest            # the same, without the Rust launcher

What it does, and reports in plain English (custodiet-selftest-report.md, bottom line first):

1. Install checks: the `custodiet` command runs, the `custodes` alias exists, the Python package imports.
2. A side: the 11 known-correct example certificates shipped inside this package.
   B side: about 750 corrupted copies of them in seven families (integrity, numeric, type, encoding, shape,
   schema, semantic). Every B except the naive tamper has its sha256 recomputed, so the fingerprint cannot
   be what catches it.
3. Every certificate goes through every layer available:
     validate  envelope, sha256, then the data against its spec (keys, encodings, shapes, triangularity)
     recheck   independent exact re-check in Rust (advisory; few certificate types so far)
     check     the Lean kernel; runs automatically when a checkout with its Lean project built is found
               (--root, $CUSTODES_ROOT, or upwards from the current directory); otherwise it is skipped
               and the report says why. --kernel forces it, --no-kernel skips it.
4. Every outcome is compared with what the system is designed to do. Anything that is not is listed
   with WHERE (layer, certificate, corruption) and WHY (the tool's own message).

Exit 0: everything behaved as designed. Exit 1: something did not (see the report). Exit 2: setup error.
"""
from __future__ import annotations

import argparse
import copy
import datetime
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path

CERTS = Path(__file__).resolve().parent / "selftest_certs"
LAYERS = ("validate", "recheck", "check")
FAMS = ["integrity", "numeric", "type", "encoding", "shape", "schema", "semantic"]
FAM_DESC = {
    "integrity": "a value changed, fingerprint left stale (naive tamper)",
    "numeric": "a number changed: +1, sign flip, halved",
    "type": "a value's JSON type changed: number, float string, null, bool, nested list",
    "encoding": "non-canonical rational text: 2/4, -0, +1, 1/0, 01, padded, 1/-2",
    "shape": "rows or columns dropped or added, ragged, emptied, transposed",
    "schema": "schema version, field, unknown spec, missing or extra key, no fingerprint",
    "semantic": "well-formed but different claim: rows swapped, fields swapped, spec relabelled",
}


# ---------------------------------------------------------------- corruptions

def _canonical(o):
    return json.dumps(o, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _rehash(c):
    core = {k: c[k] for k in ("schema", "spec_id", "field", "data") if k in c}
    c["sha256"] = hashlib.sha256(_canonical(core).encode()).hexdigest()
    return c


def _enc(x: Fraction) -> str:
    return str(x.numerator) if x.denominator == 1 else f"{x.numerator}/{x.denominator}"


def _leaves(v, path=()):
    if isinstance(v, list):
        for i, x in enumerate(v):
            yield from _leaves(x, path + (i,))
    elif isinstance(v, (str, int)) and not isinstance(v, bool):
        yield path


def _get(v, p):
    for i in p:
        v = v[i]
    return v


def _put(v, p, x):
    for i in p[:-1]:
        v = v[i]
    v[p[-1]] = x


def _num(x):
    return Fraction(x) if isinstance(x, str) else Fraction(int(x))


def _back(orig, f: Fraction):
    return _enc(f) if isinstance(orig, str) else int(f)


def variants(cert):
    """(family, label, corrupted certificate) triples. All but 'integrity' and the missing-sha256 case are rehashed."""
    data = cert["data"]
    keys = list(data)
    out = []

    def mk(fam, label, fn, rehashed=True):
        c = copy.deepcopy(cert)
        try:
            fn(c)
        except (IndexError, KeyError, TypeError, ValueError, ZeroDivisionError):
            return
        if rehashed:
            _rehash(c)
        # `swaps` (Q.det) is an optional list of row swaps: changing it, or dropping it, leaves a well-formed
        # certificate with a different row order. That is a change of claim (semantic), not of form.
        if fam in ("shape", "schema") and (label.startswith("swaps") or "'swaps'" in label):
            fam = "semantic"
        if _canonical(c) != _canonical(cert):
            out.append((fam, label, c))

    def setleaf(c, k, p, f):
        if p == ():
            c["data"][k] = f(c["data"][k])
        else:
            _put(c["data"][k], p, f(_get(c["data"][k], p)))

    k0 = keys[0]
    p0 = next(_leaves(data[k0]), ())
    mk("integrity", f"{k0} +1, sha256 not recomputed",
       lambda c: setleaf(c, k0, p0, lambda x: _back(x, _num(x) + 1)), rehashed=False)

    for k in keys:
        v = data[k]
        if isinstance(v, list):
            ps = list(_leaves(v))
        elif isinstance(v, (str, int)) and not isinstance(v, bool):
            ps = [()]
        else:
            ps = []
        if not ps:
            continue
        first, last = ps[0], ps[-1]
        for p, where in ((first, "first"), (last, "last")):
            mk("numeric", f"{k} {where} entry +1", lambda c, k=k, p=p: setleaf(c, k, p, lambda x: _back(x, _num(x) + 1)))
        nz = next((p for p in ps if _num(_get(v, p) if p else v) != 0), None)
        if nz is not None:
            mk("numeric", f"{k} sign flip of a nonzero entry", lambda c, k=k, p=nz: setleaf(c, k, p, lambda x: _back(x, -_num(x))))
            if isinstance(_get(v, nz) if nz else v, str):
                mk("numeric", f"{k} nonzero entry halved", lambda c, k=k, p=nz: setleaf(c, k, p, lambda x: _back(x, _num(x) / 2)))
        if isinstance(_get(v, first) if first else v, str):
            for lab, f in [("JSON number instead of string", lambda x: float(_num(x)) if _num(x).denominator > 1 else int(_num(x))),
                           ("float string '0.5'", lambda x: "0.5"), ("null", lambda x: None),
                           ("bool true", lambda x: True), ("nested list", lambda x: [x])]:
                mk("type", f"{k}: {lab}", lambda c, k=k, f=f: setleaf(c, k, first, f))
            for lab, f in [("non-lowest-terms '2/4'", lambda x: "2/4"), ("'-0'", lambda x: "-0"), ("'+1'", lambda x: "+1"),
                           ("division by zero '1/0'", lambda x: "1/0"), ("leading zero '01'", lambda x: "01"),
                           ("padded ' 1'", lambda x: " 1"), ("negative denominator '1/-2'", lambda x: "1/-2")]:
                mk("encoding", f"{k}: {lab}", lambda c, k=k, f=f: setleaf(c, k, first, f))
        if isinstance(v, list) and v and isinstance(v[0], list):
            mk("shape", f"{k}: drop last row", lambda c, k=k: c["data"][k].pop())
            mk("shape", f"{k}: drop last column", lambda c, k=k: [r.pop() for r in c["data"][k]])
            mk("shape", f"{k}: extra row", lambda c, k=k: c["data"][k].append(copy.deepcopy(c["data"][k][-1])))
            mk("shape", f"{k}: ragged (one row shortened)", lambda c, k=k: c["data"][k][0].pop())
            mk("shape", f"{k}: empty", lambda c, k=k: c["data"][k].clear())
            if len(v) > 1 and all(isinstance(r, list) and len(r) == len(v) for r in v):
                mk("shape", f"{k}: transposed", lambda c, k=k: c["data"].__setitem__(k, [list(r) for r in zip(*c["data"][k])]))
                mk("semantic", f"{k}: two rows swapped", lambda c, k=k: c["data"][k].__setitem__(slice(0, 2), [c["data"][k][1], c["data"][k][0]]))
        elif isinstance(v, list) and v:
            mk("shape", f"{k}: vector shortened", lambda c, k=k: c["data"][k].pop())
            mk("shape", f"{k}: vector lengthened", lambda c, k=k: c["data"][k].append(copy.deepcopy(c["data"][k][-1])))
            mk("shape", f"{k}: vector emptied", lambda c, k=k: c["data"][k].clear())

    mk("schema", "schema 'custodes.cert/2'", lambda c: c.__setitem__("schema", "custodes.cert/2"))
    mk("schema", "field changed", lambda c: c.__setitem__("field", {"Q": "QI", "QI": "Q", "Fin": "Q"}[c["field"]]))
    mk("schema", "unknown spec_id", lambda c: c.__setitem__("spec_id", c["spec_id"] + "_x"))
    mk("schema", f"missing data key '{keys[-1]}'", lambda c: c["data"].pop(keys[-1]))
    mk("schema", "extra data key 'z'", lambda c: c["data"].__setitem__("z", "1"))
    mk("schema", "missing 'sha256' key", lambda c: c.pop("sha256"), rehashed=False)
    other = {"Q.det": "Q.singular", "Q.singular": "Q.det", "Q.inverse": "Q.unique_solve", "Q.unique_solve": "Q.inverse",
             "Q.posdef": "Q.det", "QI.posdef": "QI.unitary", "QI.unitary": "QI.posdef", "Q.nullity": "Q.singular",
             "QI.spin": "QI.unitary", "Fin.monoid": "Q.det"}.get(cert["spec_id"])
    if other:
        mk("semantic", f"spec_id relabelled to {other}", lambda c: c.__setitem__("spec_id", other))
    mats = [k for k in keys if isinstance(data[k], list) and data[k] and isinstance(data[k][0], list)]
    if len(mats) >= 2 and len(data[mats[0]]) == len(data[mats[1]]):
        a, b = mats[0], mats[1]
        mk("semantic", f"'{a}' and '{b}' swapped", lambda c: c["data"].update({a: c["data"][b], b: c["data"][a]}))
    return out


# Corruptions that still state a TRUE, well-formed claim. Established by the Lean kernel (it accepts them) and
# read by hand; see the report. They count as "should accept". Each entry: (certificate, label prefix, why).
STILL_TRUE = [
    ("inverse", "'A' and 'B' swapped", "B = A^-1 implies A = B^-1, so the swapped claim is also true"),
    ("singular", "A: two rows swapped", "a row swap keeps A singular and x in its kernel"),
    ("unitary", "A: two rows swapped", "a row permutation of a unitary matrix is unitary"),
    ("posdef", "A: two rows swapped", None),  # placeholder, never matches a true claim (kept out below)
]
STILL_TRUE = [t for t in STILL_TRUE if t[2]]

# What `validate` is designed to catch on its own: anything wrong with the FORM of a certificate.
# Wrong numbers in a well-formed certificate are the kernel's job, so validate passing them is by design.
VALIDATE_MUST_CATCH = {"integrity", "type", "encoding", "shape", "schema"}
VALIDATE_EXEMPT = ("transposed",)  # a transposed square matrix keeps its form; only its numbers change


def still_true(cert, label):
    for c, pre, why in STILL_TRUE:
        if c in ("*", cert) and label.startswith(pre):
            return why
    return None


# ---------------------------------------------------------------- running

def _run(exe, root, layer, path):
    args = [exe] + (["--root", root] if root else []) + ["--json", "cert", layer, str(path)]
    try:
        p = subprocess.run(args, capture_output=True, text=True, timeout=900, encoding="utf-8", errors="replace")
    except subprocess.TimeoutExpired:
        return {"exit": 2, "msg": "timeout"}
    except OSError as e:
        return {"exit": 2, "msg": f"cannot run {exe}: {e}"}
    lines = p.stdout.strip().splitlines() or p.stderr.strip().splitlines() or [""]
    msg = lines[-1]
    try:
        j = json.loads(msg)
        msg = j.get("reason") or j.get("verdict") or msg
    except ValueError:
        pass
    return {"exit": p.returncode, "msg": str(msg)[:300]}


def _find_root(given):
    if given:
        return Path(given)
    if os.environ.get("CUSTODES_ROOT"):
        return Path(os.environ["CUSTODES_ROOT"])
    d = Path.cwd().resolve()
    for cand in [d, *d.parents]:
        for c in (cand, cand / "custodes"):
            if (c / "gates").is_dir() and (c / "lean").is_dir():
                return c
    return None


def _kernel_status(root):
    """(usable, reason)."""
    if root is None:
        return False, ("no checkout found (pass --root, set CUSTODES_ROOT, or run from inside a clone of "
                       "custodiet-scientiam); a pip install alone has no Lean project")
    if not (root / "lean").is_dir():
        return False, f"{root} has no lean/ folder"
    lake = shutil.which("lake") or (str(Path.home() / ".elan" / "bin" / "lake") if (Path.home() / ".elan" / "bin").is_dir() else None)
    if not lake:
        return False, "Lean (elan/lake) is not installed"
    if not (root / "lean" / ".lake" / "build").is_dir():
        return False, f"the Lean project in {root / 'lean'} is not built yet (run `lake build` there)"
    return True, f"Lean project found and built at {root / 'lean'}"


def _env_checks(exe):
    rows = []
    def add(name, ok, detail):
        rows.append({"check": name, "ok": ok, "detail": detail})
    try:
        p = subprocess.run([exe, "--help"], capture_output=True, text=True, timeout=60)
        add("custodiet command runs", p.returncode == 0 and "usage: custodiet" in p.stdout, exe)
    except OSError as e:
        add("custodiet command runs", False, str(e))
    alias = shutil.which("custodes") or (Path(exe).with_name("custodes" + Path(exe).suffix).exists() and "next to custodiet")
    add("custodes alias installed", bool(alias), str(alias or "not found"))
    try:
        from importlib.metadata import version
        add("Python package metadata", True, f"custodiet-scientiam {version('custodiet-scientiam')}")
    except Exception as e:  # running from a source checkout
        add("Python package metadata", True, f"not installed as a distribution ({type(e).__name__}); running from source")
    try:
        from . import specs  # noqa: F401
        add("custodes_cert imports", True, str(Path(__file__).parent))
    except Exception as e:
        add("custodes_cert imports", False, repr(e))
    try:
        import flint  # noqa: F401
        add("python-flint (optional, [fast])", True, "present")
    except ImportError:
        add("python-flint (optional, [fast])", True, "not installed; exact arithmetic falls back to fractions")
    from . import pyenv
    ps = pyenv.status()
    add("Python interpreter", True, f"{ps['version']} ({'free-threaded' if ps['free_threaded'] else 'standard'}): {ps['advice']}")
    n = len(list(CERTS.glob("*.json"))) if CERTS.is_dir() else 0
    add("bundled known-correct certificates", n == 11, f"{n} found in {CERTS}")
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(prog="custodiet selftest", description=__doc__.split("\n\n")[0])
    ap.add_argument("--exe", help="the custodiet executable to test (default: the one on PATH)")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--kernel", action="store_true", help="require the Lean kernel layer (error if unavailable)")
    g.add_argument("--no-kernel", action="store_true", help="skip the Lean kernel layer")
    ap.add_argument("--root", help="checkout for the kernel layer (default: $CUSTODES_ROOT, else searched upwards)")
    ap.add_argument("--out", default=".", help="where to write the report (default: current directory)")
    ap.add_argument("--jobs", type=int, default=min(12, os.cpu_count() or 1), help="parallel checks (default: min(12, CPUs))")
    ap.add_argument("--quiet", action="store_true", help="print only the bottom line")
    a = ap.parse_args(argv)

    if not a.quiet:
        from . import pyenv
        pyenv.check(quiet_if_ok=True)  # on 3.13t: explain, and offer a 3.14t environment (asks first)
    exe = a.exe or shutil.which("custodiet") or shutil.which("custodes")
    if not exe:
        print("selftest: no custodiet executable found; pass --exe", file=sys.stderr)
        return 2
    env = _env_checks(exe)
    if not any(r["check"] == "bundled known-correct certificates" and r["ok"] for r in env):
        print(f"selftest: bundled certificates missing from {CERTS}", file=sys.stderr)
        return 2
    root = _find_root(a.root)
    k_ok, k_why = _kernel_status(root)
    if a.no_kernel:
        k_ok, k_why = False, "skipped on request (--no-kernel)"
    elif a.kernel and not k_ok:
        print(f"selftest: --kernel given but the kernel layer is unavailable: {k_why}", file=sys.stderr)
        return 2
    layers = LAYERS if k_ok else LAYERS[:2]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    cases = []
    for f in sorted(CERTS.glob("*.json")):
        cert = json.loads(f.read_text(encoding="utf-8"))
        cases.append((f.stem, cert.get("spec_id", "?"), "A", "original (known correct)", cert))
        for fam, label, c in variants(cert):
            cases.append((f.stem, cert.get("spec_id", "?"), fam, label, c))

    say = (lambda *x: None) if a.quiet else (lambda *x: print(*x, flush=True))
    say(f"custodiet selftest: {len(cases)} certificates, layers: {', '.join(layers)}, {a.jobs} jobs")
    if not k_ok:
        say(f"  kernel layer skipped: {k_why}")
    rootarg = str(root) if (k_ok and root) else None
    t0 = datetime.datetime.now()
    with tempfile.TemporaryDirectory(prefix="custodiet-selftest-") as tmp:
        jobs = []
        for i, (name, spec, fam, label, c) in enumerate(cases):
            p = Path(tmp) / f"{name}__{i:04d}.json"
            p.write_text(json.dumps(c, ensure_ascii=False), encoding="utf-8")
            jobs.append((name, spec, fam, label, p))

        def work(j):
            name, spec, fam, label, p = j
            why = None if fam == "A" else still_true(name, label)
            r = {"cert": name, "spec_id": spec, "family": fam, "label": label,
                 "should_accept": fam == "A" or why is not None, "why_true": why}
            for layer in layers:
                r[layer] = _run(exe, rootarg, layer, p)
            return r

        with ThreadPoolExecutor(max(1, a.jobs)) as ex:
            results = list(ex.map(work, jobs))
    secs = (datetime.datetime.now() - t0).total_seconds()

    summary, problems, by_design = _analyse(results, layers, env)
    summary.update({"kernel": {"ran": k_ok, "why": k_why}, "seconds": round(secs, 1)})
    (out / "custodiet-selftest-results.json").write_text(
        json.dumps({"summary": summary, "environment": env, "problems": problems, "results": results},
                   indent=1, ensure_ascii=False), encoding="utf-8")
    rp = out / "custodiet-selftest-report.md"
    rp.write_text(_report(results, layers, summary, problems, by_design, env, exe), encoding="utf-8")
    print(summary["bottom_line"])
    say(f"report: {rp.resolve()}")
    return 1 if problems else 0


def _refused(r, layer):
    """A real refusal: not the recheck layer's 'no checker for this type'."""
    x = r[layer]
    return x["exit"] != 0 and not (layer == "recheck" and "no Rust re-check" in x["msg"])


def _expect(r, layer):
    """What the layer is designed to do with this certificate: 'accept', 'refuse', or 'any'."""
    if r["should_accept"]:
        if layer == "recheck":
            return "any"  # advisory; reports 'no verdict' for types it does not cover
        return "accept"
    if layer == "check":
        return "refuse"
    if layer == "validate":
        must = r["family"] in VALIDATE_MUST_CATCH and not any(x in r["label"] for x in VALIDATE_EXEMPT)
        return "refuse" if must else "any"
    return "any"


def _analyse(results, layers, env):
    good = [r for r in results if r["should_accept"]]
    bad = [r for r in results if not r["should_accept"]]
    s = {"certificates": len(results), "should_accept": len(good), "should_refuse": len(bad), "layers": {}}
    problems = []
    for e in env:
        if not e["ok"]:
            problems.append({"where": "install", "cert": "", "label": e["check"], "expected": "works",
                             "got": "failed", "why": e["detail"]})
    for l in layers:
        no_verdict = [r for r in results if l == "recheck" and r[l]["exit"] == 2 and "no Rust re-check" in r[l]["msg"]]
        s["layers"][l] = {
            "false_accepts": sum(r[l]["exit"] == 0 for r in bad),
            "false_rejects": sum(r[l]["exit"] != 0 and r not in no_verdict for r in good),
            "no_verdict": len(no_verdict),
            "caught": sum(r[l]["exit"] != 0 for r in bad)}
        for r in results:
            want = _expect(r, l)
            got = "accept" if r[l]["exit"] == 0 else "refuse"
            if want != "any" and want != got:
                problems.append({"where": l, "cert": r["cert"], "label": r["label"], "family": r["family"],
                                 "expected": want, "got": got, "why": r[l]["msg"]})
            if l == "recheck" and r["family"] == "A" and r[l]["exit"] == 1:
                problems.append({"where": l, "cert": r["cert"], "label": r["label"], "family": "A",
                                 "expected": "accept or no verdict", "got": "contradicted", "why": r[l]["msg"]})
    # By-design passes: wrong numbers in well-formed certificates that validate lets through (the kernel's job).
    by_design = [r for r in bad if r["validate"]["exit"] == 0]
    deep = "check" if "check" in layers else "validate"
    L = s["layers"][deep]
    if problems:
        s["bottom_line"] = (f"SELFTEST FAIL: {len(problems)} result(s) did not match the design; "
                            "the report lists where and why.")
    elif deep == "check":
        s["bottom_line"] = (f"SELFTEST PASS: everything behaved as designed. The full check let {L['false_accepts']} of "
                            f"{len(bad)} wrong certificates through and raised {L['false_rejects']} false alarms on "
                            f"{len(good)} correct ones.")
    else:
        s["bottom_line"] = (f"SELFTEST PASS (without the Lean kernel): the install works and every malformed "
                            f"certificate was refused. {len(by_design)} well-formed certificates with wrong numbers "
                            f"passed validate, as designed; only the kernel layer can catch those, and it did not run.")
    s["passed"] = not problems
    return s, problems, by_design


def _report(results, layers, s, problems, by_design, env, exe):
    import platform
    ver = next((e["detail"] for e in env if e["check"] == "Python package metadata"), "")
    good, bad = s["should_accept"], s["should_refuse"]
    kern = "check" in layers
    L = s["layers"]
    w = ["# Custodiet Scientiam self-test report\n",
         f"{ver} | {platform.system()} {platform.machine()} | Python {platform.python_version()} | "
         f"{datetime.date.today().isoformat()} | {s['seconds']} s\n",
         f"Executable tested: `{exe}`\n", "## Bottom line\n", f"**{s['bottom_line']}**\n"]
    if kern:
        w.append(f"- Wrong certificates accepted by the full check: **{L['check']['false_accepts']}** of {bad}.")
        w.append(f"- False alarms on correct certificates: **{L['check']['false_rejects']}** of {good}.")
    else:
        w.append(f"- Lean kernel layer: **not run**. Reason: {s['kernel']['why']}.")
        w.append(f"- Without it, {len(by_design)} certificates with wrong numbers but correct form passed. That is the "
                 "designed split: `validate` checks the form, the kernel checks the mathematics. To test the "
                 "mathematics too, clone the repository, run `lake build` in its `lean/` folder, and rerun "
                 "`custodiet selftest` from inside the clone.")
    w.append(f"- Malformed certificates (bad type, encoding, shape, keys, schema, fingerprint) refused by "
             f"`validate`: {sum(r['validate']['exit'] != 0 for r in results if _expect(r, 'validate') == 'refuse')} of "
             f"{sum(_expect(r, 'validate') == 'refuse' for r in results)}.")
    w.append(f"- Results that did not match the design: **{len(problems)}**.\n")
    w.append("## Where and why things went wrong\n")
    if not problems:
        w.append("Nothing. Every result matched what the system is designed to do.\n")
    else:
        w.append("| where | certificate | corruption | expected | got | why (the tool's message) |\n|---|---|---|---|---|---|")
        for p in problems:
            w.append(f"| {p['where']} | {p['cert']} | {p['label']} | {p['expected']} | {p['got']} | {p['why'][:160].replace('|', '/')} |")
        w.append("")
    w.append("## Install checks\n")
    w.append("| check | result | detail |\n|---|---|---|")
    w += [f"| {e['check']} | {'ok' if e['ok'] else 'FAILED'} | {e['detail']} |" for e in env]
    w.append(f"| Lean kernel layer | {'ran' if kern else 'skipped'} | {s['kernel']['why']} |\n")
    w.append("## What was tested\n")
    nA = sum(r["family"] == "A" for r in results)
    w.append(f"{nA} known-correct certificates and {len(results) - nA} corrupted copies. Except for the naive tamper, "
             "every corrupted copy had its sha256 fingerprint recomputed (anyone can do that), so only a check that "
             "reads the certificate can catch it.\n")
    w.append("| family | what was changed |\n|---|---|")
    w += [f"| {f} | {FAM_DESC[f]} |" for f in FAMS]
    w.append(f"\nGround truth: {good} certificates should be accepted (the originals, plus corruptions that still state "
             f"a true, well-formed claim; listed at the end). The other {bad} should be refused.\n")
    w.append("## False accepts and false rejects, per layer\n")
    w.append("False accept: a wrong certificate got through. False reject: a false alarm on a correct one. "
             "No verdict: the layer has no checker for that certificate type yet.\n")
    w.append("| layer | what it is for | should refuse | false accepts | should accept | false rejects | no verdict |\n"
             "|---|---|---|---|---|---|---|")
    role = {"validate": "form: keys, encodings, shapes, fingerprint", "recheck": "advisory second opinion (Rust)",
            "check": "the mathematics (Lean kernel)"}
    for l in layers:
        w.append(f"| {l} | {role[l]} | {bad} | {L[l]['false_accepts']} | {good} | {L[l]['false_rejects']} | {L[l]['no_verdict']} |")
    w.append("\n`validate` false accepts are wrong numbers in well-formed certificates: by design those are the kernel's job.\n")
    w.append("## Caught, by family\n")
    w.append("| family | corrupted | " + " | ".join(f"caught by {l}" for l in layers) + " |\n|---|---" + "|---" * len(layers) + "|")
    for f in FAMS:
        rs = [r for r in results if r["family"] == f]
        if rs:
            w.append(f"| {f} | {len(rs)} | " + " | ".join(str(sum(_refused(r, l) for r in rs)) for l in layers) + " |")
    w.append("\n`recheck` counts only real refusals; it gives no verdict on certificate types it does not cover yet.")
    w.append("\n## Corruptions that still state something true (counted as should-accept)\n")
    w.append("| certificate | corruption | why it is still true |\n|---|---|---|")
    w += [f"| {r['cert']} | {r['label']} | {r['why_true']} |" for r in results if r["why_true"]]
    w.append("\nEvery verdict for every certificate: custodiet-selftest-results.json\n")
    return "\n".join(w)


if __name__ == "__main__":
    sys.exit(main())
