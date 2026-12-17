"""The committed library of lemma certificates and the user's choice to use it (Sam, 2026-12-17: option A).

    custodiet library status
    custodiet library setup                         ask the first-run question again
    custodiet library fetch SRC [--pinset P] [--network]
    custodiet library remove P
    (python -m custodes_cert.library ...)

Setup choice: pip cannot ask, so the first custodiet command asks once (only with a terminal on stdin and stdout,
never under CI=true or --non-interactive; default N) and stores the answer in ~/.config/custodes/setup.toml
(`library = "declined" | "accepted"`, with the date). CUSTODES_LIBRARY overrides it; unanswered means off.

Layout (library/README.md): `library/<pinset>/{custodes,mathlib,physlib,core}/<module path>.jsonl`, one lemma
certificate (custodes.lemmacert/1) per line sorted by declaration, a detached signature `<file>.sig` beside each
file, and `INDEX.jsonl` (+ `INDEX.jsonl.sig`): one line per module file with its path, count, sha256 and label
(`kernel+replay` when every certificate in it records both kernels' PASS, else `indexed`). `<pinset>` is a short
readable name plus the first 16 hex of the sha256 over (toolchain, Mathlib commit, Physlib commit).

Two places are read: the checkout's `library/` (committed) and the user's library dir ($CUSTODES_LIBRARY_DIR, else
~/.local/share/custodes/library), which only `fetch` writes. The working store stays the Alexandria cache
($CUSTODES_ALEXANDRIA); promotion into `library/` is tools/library_promote.py, from a signed run only.

CUSTODES_LIBRARY=off: nothing is read from either library; every lemma comes from the cache or is certified on
first use. Answers are the same either way (tests/test_alexandria.py checks it on the fixture pin set); only the
time differs. A library entry is used only after its file's signature and sha256 verify, only under its own pin
set, and only if the certificate audits clean against the current pins (lemmacert.audit).

`fetch` takes a local archive path; a URL only with --network (nothing contacts a host by default, and the tests
never do). Every pin set in the archive is verified (each .sig against the checkout's keys/allowed_signers in
namespace custodes.lemmacert/1, each sha256 against INDEX.jsonl, no file outside INDEX.jsonl) before anything is
unpacked; one failure refuses the whole archive."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path, PurePosixPath
from typing import Any

from . import api, lemmacert, schema, sign

INDEX = "INDEX.jsonl"
PACKAGE_DIRS = {"Custodes": "custodes", "Mathlib": "mathlib", "Physlib": "physlib"}   # anything else: core
READS: list[str] = []      # every library file read in this process (tests: nothing when the library is off)


QUESTION = ("Install the pre-validated certificate library? Not recommended for normal use: it exists for the "
            "maintainer and for rapid evaluation by others. Without it every lemma is certified on first use and the "
            "results are identical. [y/N] ")


def setup_path() -> Path:
    return Path(os.environ.get("CUSTODES_CONFIG_DIR", str(Path.home() / ".config" / "custodes"))) / "setup.toml"


def read_setup() -> dict[str, Any]:
    p = setup_path()
    if not p.is_file():
        return {}
    try:
        d = api.toml_loads(p.read_text(encoding="utf-8"))
    except ValueError:
        return {}
    return d


def choice() -> str | None:
    """'accepted', 'declined', or None when the first-run question was never answered."""
    v = read_setup().get("library")
    return str(v) if v in ("accepted", "declined") else None


def enabled() -> bool:
    """CUSTODES_LIBRARY (on/off) wins; else the stored setup answer; unanswered means N (off)."""
    env = os.environ.get("CUSTODES_LIBRARY")
    if env is not None and env.strip():
        return env.strip().lower() != "off"
    return choice() == "accepted"


def _write_setup(answer: str) -> None:
    import datetime
    p = setup_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    keep = [ln for ln in (p.read_text(encoding="utf-8").splitlines() if p.is_file() else [])
            if ln.split("=", 1)[0].strip() not in ("library", "library_date")]
    day = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d")
    p.write_text("\n".join([*keep, f'library = "{answer}"', f'library_date = "{day}"']) + "\n", encoding="utf-8")


def interactive(stdin: Any = None, stdout: Any = None, non_interactive: bool = False) -> bool:
    i, o = stdin or sys.stdin, stdout or sys.stdout
    if non_interactive or os.environ.get("CI", "").strip().lower() in ("true", "1", "yes"):
        return False
    try:
        return bool(i.isatty() and o.isatty())
    except (AttributeError, ValueError):
        return False


def first_run(stdin: Any = None, stdout: Any = None, non_interactive: bool = False, again: bool = False) -> str:
    """Ask once (TTY only, default N) whether to install the pre-validated library; store and return the answer.
    Without a TTY, under CI, or with --non-interactive the answer is N for this run, nothing is asked or stored."""
    i, o = stdin or sys.stdin, stdout or sys.stdout
    stored = choice()
    if stored is not None and not again:
        return stored
    if not interactive(i, o, non_interactive):
        return "declined"
    o.write(QUESTION)
    o.flush()
    line = i.readline()
    ans = "accepted" if line.strip().lower() in ("y", "yes") else "declined"
    _write_setup(ans)
    if ans == "accepted":
        src = read_setup().get("library_source")
        if src:
            r = fetch(str(src), network="://" in str(src))
            o.write(f"library fetch from the configured source: {r['verdict']}\n")
        else:
            o.write("No library source is configured, so nothing was fetched. To install one: "
                    "custodiet library fetch ARCHIVE (a local .tar.gz; a URL needs --network), or set "
                    f'library_source = "..." in {setup_path()}.\n')
    else:
        o.write(f"Declined; stored in {setup_path()}. Ask again with: custodiet library setup\n")
    return ans


def committed_dir() -> Path:
    return api.root() / "library"


def user_dir() -> Path:
    env = os.environ.get("CUSTODES_LIBRARY_DIR")
    return Path(env).expanduser().resolve() if env else Path.home() / ".local" / "share" / "custodes" / "library"


def pinset(pins: dict[str, str]) -> str:
    """Readable name plus the first 16 hex of sha256 over (toolchain, Mathlib commit, Physlib commit)."""
    core = {k: pins.get(k, "absent") for k in ("toolchain", "mathlib", "physlib")}
    h = hashlib.sha256(schema.canonical(core).encode()).hexdigest()[:16]
    tc = core["toolchain"].rsplit(":", 1)[-1]
    return f"lean-{tc}-mathlib-{core['mathlib'][:7]}-{h}"


def module_file(module: str) -> PurePosixPath:
    from .alexindex import package
    top = PACKAGE_DIRS.get(package(module), "core")
    return PurePosixPath(top, *module.split(".")).with_suffix(".jsonl")


def _read(p: Path) -> bytes:
    READS.append(str(p))
    return p.read_bytes()


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


# ------------------------------------------------------------------ verification

def verify_pinset(d: Path, keys_root: Path) -> list[str]:
    """Every reason the pin set folder `d` may not be used; empty when every file verifies."""
    problems: list[str] = []
    ix = d / INDEX
    if not ix.is_file():
        return [f"{d.name}: no {INDEX}"]
    v = lemmacert.verify_sig(ix, keys_root)
    if not v.ok:
        problems.append(f"{d.name}/{INDEX}: {v.reason}")
    listed: set[str] = set()
    for line in _read(ix).decode("utf-8").splitlines():
        if not line.strip():
            continue
        e: dict[str, Any] = json.loads(line)
        rel = str(e.get("file", ""))
        listed.add(rel)
        f = d / rel
        if PurePosixPath(rel).is_absolute() or ".." in PurePosixPath(rel).parts or not f.is_file():
            problems.append(f"{d.name}/{rel}: listed in {INDEX} but missing or outside the pin set")
            continue
        if _sha(_read(f)) != e.get("sha256"):
            problems.append(f"{d.name}/{rel}: sha256 mismatch against {INDEX}")
        sv = lemmacert.verify_sig(f, keys_root)
        if not sv.ok:
            problems.append(f"{d.name}/{rel}: {sv.reason}")
    for f in sorted(d.rglob("*")):
        rel = f.relative_to(d).as_posix()
        if f.is_symlink():
            problems.append(f"{d.name}/{rel}: symbolic link")
        elif f.is_file() and rel not in listed and not rel.endswith(".sig") and rel != INDEX:
            problems.append(f"{d.name}/{rel}: not listed in {INDEX}")
    return problems


def find(decl: str, module: str, env_pins: dict[str, str], keys_root: Path | None = None,
         dirs: list[Path] | None = None) -> tuple[dict[str, Any] | None, str]:
    """(certificate, why) from a library whose pin set equals the environment's, after its files verify. Nothing is
    read when the library is off."""
    if not enabled():
        return None, "library off (CUSTODES_LIBRARY=off)"
    ps = pinset(env_pins)
    kr = keys_root or api.root()
    for base in dirs if dirs is not None else [committed_dir(), user_dir()]:
        d = base / ps
        if not d.is_dir():
            continue
        f = d / module_file(module)
        if not f.is_file():
            continue
        problems = verify_pinset(d, kr)
        if problems:
            return None, "library not used: " + "; ".join(problems[:3])
        for line in _read(f).decode("utf-8").splitlines():
            if line.strip():
                c: dict[str, Any] = json.loads(line)
                cp = c.get("pins")
                own = pinset({str(k): str(v) for k, v in cp.items()}) if schema.is_obj(cp) else None
                if c.get("decl") == decl and own == ps:
                    return c, f"library {d}"
                if c.get("decl") == decl:
                    return None, f"library entry not used: its pin set {own} is not the folder's {ps}"
    return None, f"not in a library for pin set {ps} (certify cold)"


def resolve(decl: str, module: str, statement: dict[str, str], pins: dict[str, str], store: Path,
            keys_root: Path | None, dirs: list[Path] | None = None) -> dict[str, Any]:
    """The library first (when on), then the cache: REUSED with the key, or MISS (certify on first use)."""
    env_pins = {k: v for k, v in pins.items() if k != "closure_sha256"}
    c, why = find(decl, module, env_pins, keys_root, dirs)
    if c is not None:
        reasons = lemmacert.audit(c, pins, statement)
        if not reasons and c.get("reuse_key") == lemmacert.reuse_key(decl, statement, pins):
            return {"verdict": "REUSED", "trust": "kernel+replay", "reuse_key": c["reuse_key"], "source": why}
        why = "library entry not used: " + "; ".join(reasons or ["reuse key differs"])
    r = lemmacert.reuse(decl, statement, pins, store, keys_root)
    r["library"] = why
    if r["verdict"] == "REUSED":
        r["source"] = "cache"
    return r


ANSWER_KEYS = ("decl", "module", "statement", "axioms", "pins", "replay", "reuse_key", "trust")


def answer(decl: str, module: str, statement: dict[str, str], pins: dict[str, str], store: Path,
           keys_root: Path | None, certify: Any, dirs: list[Path] | None = None) -> dict[str, Any]:
    """The lemma's certificate content, whether it came from the library, the cache, or `certify()` (cold, on first
    use, which stores it in the cache). Library on and off give the same answer; only `source` and the time differ."""
    r = resolve(decl, module, statement, pins, store, keys_root, dirs)
    source = str(r.get("source", "certified cold"))
    if r["verdict"] == "REUSED" and source == "cache":
        c: dict[str, Any] = json.loads(lemmacert.cert_path(store, str(r["reuse_key"])).read_text(encoding="utf-8"))
    elif r["verdict"] == "REUSED":
        c2, _ = find(decl, module, {k: v for k, v in pins.items() if k != "closure_sha256"}, keys_root, dirs)
        c = c2 or {}
    else:
        c = certify()
    return {"answer": {k: c.get(k) for k in ANSWER_KEYS}, "source": source}


# ------------------------------------------------------------------ write (promotion) and fetch

def write_pinset(certs: list[dict[str, Any]], out: Path, key: Path) -> Path:
    """Lay out `certs` (all of one pin set) under out/<pinset>/, sign every file and INDEX.jsonl with `key`.
    Only certificates that audit clean (both kernels PASS, key consistent) are written."""
    if lemmacert.KIND not in sign.NAMESPACES:
        raise sign.SignError(f"namespace {lemmacert.NAMESPACE} is not in sign.NAMESPACES yet; not promoting")
    good = [c for c in certs if not lemmacert.audit(c)]
    if not good:
        raise ValueError("no certificate audits clean; nothing to promote")
    sets = {pinset({str(k): str(v) for k, v in c["pins"].items()}) for c in good}
    if len(sets) != 1:
        raise ValueError(f"certificates from {len(sets)} pin sets; promote one pin set at a time")
    d = out / sets.pop()
    by_file: dict[PurePosixPath, list[dict[str, Any]]] = {}
    for c in good:
        by_file.setdefault(module_file(str(c["module"])), []).append(c)
    rows: list[dict[str, Any]] = []
    for rel, cs in sorted(by_file.items()):
        f = d / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text("".join(json.dumps(c, sort_keys=True, ensure_ascii=False) + "\n"
                             for c in sorted(cs, key=lambda x: str(x["decl"]))), encoding="utf-8")
        lemmacert.sign_cert(f, key)
        lab = "kernel+replay" if all(c.get("trust") == "kernel+replay" for c in cs) else "indexed"
        rows.append({"file": rel.as_posix(), "count": len(cs), "sha256": _sha(f.read_bytes()), "label": lab})
    ix = d / INDEX
    ix.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows), encoding="utf-8")
    lemmacert.sign_cert(ix, key)
    return d


def _safe_extract(archive: Path, dest: Path) -> None:
    with tarfile.open(archive) as t:
        for m in t.getmembers():
            p = PurePosixPath(m.name)
            if p.is_absolute() or ".." in p.parts or not (m.isfile() or m.isdir()):
                raise ValueError(f"archive member {m.name!r} refused (absolute, parent path, link or device)")
        if sys.version_info >= (3, 12):
            t.extractall(dest, filter="data")
        else:   # members were screened above
            t.extractall(dest)  # noqa: S202


def fetch(src: str, pinset_name: str | None = None, dest: Path | None = None, keys_root: Path | None = None,
          network: bool = False) -> dict[str, Any]:
    """Verify every pin set in the archive, then unpack into the user's library dir; refuse all on one failure."""
    dest = dest or user_dir()
    kr = keys_root or api.root()
    if not sign.enabled(kr):
        return {"verdict": "REFUSED", "reasons": [f"no {sign.ALLOWED_REL.as_posix()} in {kr}: nothing to verify against"]}
    with tempfile.TemporaryDirectory(prefix="alex-fetch-") as td:
        tdp = Path(td)
        if "://" in src:
            if not network:
                return {"verdict": "REFUSED", "reasons": ["a URL needs --network; fetch contacts no host by default"]}
            arch = tdp / "archive.tar.gz"
            with urllib.request.urlopen(src, timeout=120) as r, open(arch, "wb") as w:   # noqa: S310 (opt-in only)
                shutil.copyfileobj(r, w)
        else:
            arch = Path(src)
        x = tdp / "x"
        x.mkdir()
        try:
            _safe_extract(arch, x)
        except (tarfile.TarError, ValueError, OSError) as e:
            return {"verdict": "REFUSED", "reasons": [f"archive: {e}"]}
        sets = sorted(p for p in x.iterdir() if p.is_dir() and (pinset_name is None or p.name == pinset_name))
        if not sets:
            return {"verdict": "REFUSED", "reasons": ["no pin set in the archive" + (f" named {pinset_name}" if pinset_name else "")]}
        problems = [q for d in sets for q in verify_pinset(d, kr)]
        if problems:
            return {"verdict": "REFUSED", "reasons": problems}
        dest.mkdir(parents=True, exist_ok=True)
        for d in sets:
            if (dest / d.name).exists():
                shutil.rmtree(dest / d.name)
            shutil.copytree(d, dest / d.name)
    return {"verdict": "PASS", "installed": [d.name for d in sets], "into": str(dest)}


def status() -> dict[str, Any]:
    out: dict[str, Any] = {"enabled": enabled(), "setup_answer": choice() or "not asked yet",
                           "setup_file": str(setup_path()), "committed": str(committed_dir()), "user": str(user_dir()),
                           "pinsets": []}
    if not enabled():
        return out
    try:
        out["environment_pinset"] = pinset(lemmacert.env_pins(api.root() / "lean"))
    except OSError as e:
        out["environment_pinset"] = f"unknown ({e})"
    for where, base in (("committed", committed_dir()), ("user", user_dir())):
        for d in sorted(p for p in base.glob("*") if p.is_dir()) if base.is_dir() else []:
            ix = d / INDEX
            n = sum(int(json.loads(l)["count"]) for l in ix.read_text().splitlines() if l.strip()) if ix.is_file() else 0
            out["pinsets"].append({"where": where, "pinset": d.name, "certificates": n})
    return out


def remove(name: str) -> dict[str, Any]:
    """Delete a pin set from the user's library dir (never from the checkout)."""
    d = user_dir() / name
    if PurePosixPath(name).name != name or not d.is_dir():
        return {"verdict": "NOT_FOUND", "reasons": [f"no pin set {name!r} in {user_dir()}"]}
    shutil.rmtree(d)
    return {"verdict": "PASS", "removed": str(d)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="custodiet library", description=(__doc__ or "").split("\n")[0])
    ap.add_argument("--root", help="the custodes checkout")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status")
    sub.add_parser("setup", help="ask the first-run question again")
    fr = sub.add_parser("first-run", help="ask once if never answered (the custodiet binary calls this)")
    fr.add_argument("--non-interactive", action="store_true")
    f = sub.add_parser("fetch")
    f.add_argument("src", help="a local archive (.tar.gz); a URL only with --network")
    f.add_argument("--pinset")
    f.add_argument("--network", action="store_true", help="allow SRC to be a URL (off by default)")
    r = sub.add_parser("remove")
    r.add_argument("pinset")
    a = ap.parse_args(argv)
    if a.root:
        from . import run
        run.CUSTODES = Path(a.root).resolve()
    if a.cmd in ("setup", "first-run"):
        if a.cmd == "setup" and not interactive():
            print("custodiet library setup needs a terminal; or edit " + str(setup_path()))
            return 1
        first_run(non_interactive=getattr(a, "non_interactive", False), again=a.cmd == "setup")
        return 0
    if a.cmd == "status":
        res = status()
        code = 0
    elif a.cmd == "fetch":
        res = fetch(a.src, a.pinset, network=a.network)
        code = 0 if res["verdict"] == "PASS" else 1
    else:
        res = remove(a.pinset)
        code = 0 if res["verdict"] == "PASS" else 1
    print(json.dumps(res, indent=1, ensure_ascii=False))
    return code


if __name__ == "__main__":
    sys.exit(main())
