"""G3: independent replay.

Every declaration the target defines is exported, with its full dependency closure down to the
axioms, in lean4export format (driver `replay/ExportModules.lean`, which unlike `leanexport`'s default
also exports internal and private names). The export is then checked three ways:

1. Python reads the export: every root (declaration defined by the unit) must be present, and the
   axioms in the closure must be ⊆ {propext, Classical.choice, Quot.sound}.
2. `leanchecker --from-export`: Lean's own kernel replays the export into an empty environment
   (catches an environment altered after elaboration, e.g. `debug.skipKernelTC`).
3. `nanoda_bin`: an independent kernel (Rust), permitted axioms = the three above, Nat/String
   literal extensions on. It must report "no typechecker errors", and the number of declarations
   it checked must equal the number in the export.

Target section:
    [replay]
    library = true            # all modules of [lean].libs (project mode)
    certs = true              # every certificate in [certs].dirs, as emitted for the kernel runner
    files = ["a/*.lean"]      # standalone files, each compiled as its own module
    pin_file = "pins.toml"    # test hook (fixtures only): read pins from this file instead of replay/binaries.toml
    [replay.tamper]           # test hook (fixtures only): rewrite one literal in every export
    from = "…"; to = "…"
Before any of that, the binaries G3 runs (lean, leanchecker, nanoda_bin) are hashed and compared with
`replay/binaries.toml` for the host project's toolchain; an unpinned or mismatched binary is a finding and
no unit is replayed.
4. Path B, no exporter: `leanchecker` replays the unit's modules straight from their .olean files (Lean's
   elaborator output), so an exporter bug or an export altered after writing cannot reach this kernel. In
   an ordinary run each module is replayed in default mode (its own constants; imports loaded and trusted).
   leanchecker's default mode expands a name to every module on LEAN_PATH that it prefixes and replays them
   as parallel tasks (LeanChecker.lean, checkOlean), so calling it once per module replayed an aggregate
   module's whole subtree again (`Custodes.Topology.HP2` with its 70 chunks: over 40 GB, 17 December 2026).
   One call now names the unit's top-level prefixes, parallelism is bounded by LEAN_NUM_THREADS, and the
   modules it reports replaying (`--verbose`) must include every module of the unit. In a release run (`--release`, passed by the runner) one `leanchecker --fresh` call
   replays the whole import closure of the unit, Mathlib included (decision 6, 16 December 2026). Every call
   names at least one module (a bare leanchecker replays everything on LEAN_PATH: 42.8 GB on 16 December
   2026), runs with `env -i`, an explicit LEAN_PATH and the pinned toolchain first on PATH, under a memory cap.
Steps 2 and 3 run at the same time, each in its own fresh process; the verdict is the same as running them
one after the other. Every unit gets a timing note (build and export, each kernel, the whole unit), so a
slow unit can be named.
Exit codes: 0 PASS, 1 REJECT, 2 ERROR. A unit that cannot be exported or checked is a finding,
never a pass. A [replay] section that selects nothing is a REJECT."""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # the checkout root, for gates.common
from gates.common import (ALLOWED_AXIOMS, CUSTODES, GATES, GateError, Report, Table,  # noqa: E402
                          lib_modules, load_target, main_wrapper, run, toml_loads)

# A Lean name as lean4export spells it: its components, strings and numbers, outermost first.
Name = tuple[str | int, ...]

_TOOLS: dict[tuple[str, str], str] = {}


def tool(host: Path, name: str) -> str:
    """Path of a toolchain binary for the project at `host` (its lean-toolchain), via elan."""
    key = (str(host), name)
    if key not in _TOOLS:
        r = run(["elan", "which", name], host, 120)
        path = r.stdout.strip()
        if r.returncode != 0 or not path or not Path(path).exists():
            raise GateError(f"{name} not found in the toolchain of {host}: {(r.stdout + r.stderr)[-300:]}")
        _TOOLS[key] = path
    return _TOOLS[key]
DRIVER = GATES / "replay" / "ExportModules.lean"
PINS = GATES / "replay" / "binaries.toml"
PINNED = ("lean", "leanchecker", "nanoda_bin")


def check_pins(host: Path, pin_file: Path, rep: Report) -> bool:
    """Hash every binary G3 runs for `host` and compare with the pins for its toolchain. False on any
    finding (the caller then replays nothing)."""
    tc = (host / "lean-toolchain").read_text(encoding="utf-8").strip()
    pins: Table | None = toml_loads(pin_file.read_text(encoding="utf-8")).get(tc)
    if not isinstance(pins, dict):
        rep.fail(f"no binary pins for toolchain {tc} in {pin_file.name}; G3 runs only pinned checkers")
        return False
    ok = True
    seen: list[str] = []
    for name in PINNED:
        got = hashlib.sha256(Path(tool(host, name)).read_bytes()).hexdigest()
        want = pins.get(name)
        if want is None:
            rep.fail(f"binary not pinned: {name} (toolchain {tc}, sha256 {got})")
            ok = False
        elif got != want:
            rep.fail(f"binary hash mismatch: {name}: sha256 {got}, pinned {want}")
            ok = False
        seen.append(f"{name} {got[:12]}")
    if ok:
        rep.note(f"pinned binaries for {tc}: " + ", ".join(seen))
    return ok
DECL_KINDS = ("def", "thm", "axiom", "opaque", "quot", "inductive")
OLEAN_THREADS = 2           # default mode: replays at once (LEAN_NUM_THREADS); 8.6 GB measured on HP2.Cycle
OLEAN_CAP_DEFAULT = "24G"   # measured peak 15.0 GiB for the 69-module library (IC 4, 17 Dec 2026)
OLEAN_CAP_FRESH = "30G"     # the whole closure, replayed once; not yet measured
OLEAN_TIMEOUT = 7200


def lean_path(host: Path, extra: Path | None) -> str:
    """The LEAN_PATH Lake gives the project at `host`, plus `extra` (a folder of separately compiled modules)."""
    r = run(["lake", "env", "printenv", "LEAN_PATH"], host, 600)
    lp = r.stdout.strip()
    if r.returncode != 0 or not lp:
        raise GateError(f"cannot read LEAN_PATH of {host}: {(r.stdout + r.stderr)[-300:]}")
    return f"{lp}:{extra}" if extra else lp


def top_prefixes(modules: list[str]) -> list[str]:
    """The modules that no other module of the list prefixes (by name components): leanchecker's default mode
    replays every module a target prefixes, so these names cover the whole list, each module once."""
    ms = sorted(set(modules))
    return [m for m in ms if not any(o != m and m.startswith(o + ".") for o in ms)]


def replayed(out: str) -> set[str]:
    """Modules leanchecker --verbose reports replaying."""
    return {ln.split()[1] for ln in out.splitlines() if ln.startswith("replaying ") and len(ln.split()) >= 2}


def leanchecker_olean(host: Path, targets: list[str], lp: str, fresh: bool, cwd: Path) -> tuple[int, str, float]:
    """One leanchecker call on the .olean files of `targets`: (exit code, output, seconds)."""
    if not targets or (fresh and len(targets) != 1):
        raise GateError(f"refusing to run leanchecker on {targets!r} (default mode needs at least one module, "
                        "--fresh exactly one)")
    for module in targets:
        if not re.fullmatch(r"[A-Za-z_][\w.']*", module):
            raise GateError(f"refusing to run leanchecker without valid module names (got {module!r})")
    lc = tool(host, "leanchecker")
    env = {"PATH": f"{Path(lc).parent}:/usr/bin:/bin", "LEAN_PATH": lp, "HOME": str(Path.home()),
           "LANG": "C.UTF-8", "LEAN_NUM_THREADS": str(OLEAN_THREADS)}
    # the memory cap wraps the cleaned environment (systemd-run needs the session's bus; leanchecker gets
    # only PATH, LEAN_PATH, HOME and LANG)
    cmd = ["env", "-i", *[f"{k}={v}" for k, v in env.items()], lc, "--verbose", *(["--fresh"] if fresh else []),
           *targets]
    if shutil.which("systemd-run"):
        cap = OLEAN_CAP_FRESH if fresh else OLEAN_CAP_DEFAULT
        cmd = ["systemd-run", "--user", "--scope", "-q", "-p", f"MemoryMax={cap}", *cmd]
    t0 = time.monotonic()
    try:
        r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=OLEAN_TIMEOUT)
    except subprocess.TimeoutExpired as e:
        raise GateError(f"leanchecker {' '.join(targets)}: timeout after {OLEAN_TIMEOUT}s") from e
    return r.returncode, r.stdout + r.stderr, time.monotonic() - t0


def check_olean(label: str, host: Path, modules: list[str], extra: Path | None, fresh: bool, rep: Report,
                workdir: Path) -> None:
    """Path B: replay `modules` from their .olean files; a rejection names the declaration."""
    lp = lean_path(host, extra)
    if fresh:
        # one root importing every module of the unit, compiled here; --fresh replays its whole closure once
        rd = workdir / "olean_root"
        rd.mkdir(exist_ok=True)
        compile_module(host, "".join(f"import {m}\n" for m in modules), "G3OleanRoot", rd, extra)
        targets = ["G3OleanRoot"]
        lp = f"{lp}:{rd}"
    else:
        targets = top_prefixes(modules)
    rc, out, secs = leanchecker_olean(host, targets, lp, fresh, workdir)
    done = replayed(out)
    mode = ("--fresh, whole closure" if fresh else
            f"default mode, {len(done)} module(s) replayed from {len(targets)} prefix(es), imports trusted, "
            f"LEAN_NUM_THREADS={OLEAN_THREADS}")
    if rc != 0:
        why = (f"killed by signal {-rc} (memory cap or timeout), not a kernel verdict" if rc < 0
               else f"rc {rc}")
        rep.fail(f"{label}: leanchecker (olean) rejects {' '.join(targets)} ({why}, {mode}): {out.strip()[-400:]}")
        return
    missing = sorted(set(modules) - done) if not fresh else ([] if "G3OleanRoot" in done else ["G3OleanRoot"])
    if missing:
        rep.fail(f"{label}: leanchecker (olean) did not replay {len(missing)} module(s) of the unit: "
                 f"{', '.join(missing[:5])}")
        return
    beyond = len(done - set(modules)) if not fresh else 0
    rep.note(f"{label}: leanchecker (olean, {mode}) accepts; {secs:.1f} s"
             + (f"; {beyond} module(s) beyond the unit share its prefixes and were replayed too" if beyond else ""))


def _env_with(extra_path: Path | None) -> str:
    """Shell prefix that appends `extra_path` to the Lake-provided LEAN_PATH."""
    return f'LEAN_PATH="$LEAN_PATH:{extra_path}" ' if extra_path else ""


def export_modules(host: Path, modules: list[str], extra_path: Path | None, out: Path,
                   roots: Path, timeout: int = 7200) -> None:
    cmd = (f'{_env_with(extra_path)}lean --run "{DRIVER}" "{roots}" {" ".join(modules)} > "{out}"')
    r = run(["lake", "env", "sh", "-c", cmd], host, timeout)
    if r.returncode != 0:
        tail = out.read_text(errors="replace")[-1500:] if out.exists() else ""
        raise GateError(f"export of {modules} failed (rc {r.returncode}): {(r.stderr + tail)[-1500:]}")


def scan_export(path: Path) -> dict[str, list[Name]]:
    """Names, declarations and axioms of a lean4export (format 3.x) file."""
    names: dict[int, Name] = {0: ()}
    decls: list[Name] = []
    axioms: list[Name] = []
    with open(path, encoding="utf-8") as f:
        meta: Table = json.loads(next(f))
        ver: str = meta.get("meta", {}).get("format", {}).get("version", "")
        if not ver.startswith("3."):
            raise GateError(f"unsupported export format {ver!r}")
        for line in f:
            if line.startswith('{"in"'):
                o: Table = json.loads(line)
                if "str" in o:
                    names[o["in"]] = names[o["str"]["pre"]] + (o["str"]["str"],)
                else:
                    names[o["in"]] = names[o["num"]["pre"]] + (o["num"]["i"],)
                continue
            if not line.startswith(tuple('{"%s"' % k for k in DECL_KINDS)):
                continue
            o = json.loads(line)
            (kind, body), = o.items()
            if kind == "inductive":
                for part in ("types", "ctors", "recs"):
                    decls += [names[x["name"]] for x in body[part]]
            else:
                decls.append(names[body["name"]])
                if kind == "axiom":
                    axioms.append(names[body["name"]])
    return {"decls": decls, "axioms": axioms}


def dotted(n: Name) -> str:
    return ".".join(str(c) for c in n)


def _timed(cmd: list[str], cwd: Path) -> tuple[subprocess.CompletedProcess[str], float]:
    t0 = time.monotonic()
    r = run(cmd, cwd, 7200)
    return r, time.monotonic() - t0


def check_export(label: str, export: Path, roots_file: Path, rep: Report, workdir: Path,
                 tamper: Table | None, host: Path, prep_s: float = 0.0) -> None:
    t_unit = time.monotonic()
    if tamper:
        src = export.read_text(encoding="utf-8")
        pat = f'"natVal":"{tamper["from"]}"'
        if pat not in src:
            raise GateError(f"{label}: tamper pattern {pat} not in export")
        export.write_text(src.replace(pat, f'"natVal":"{tamper["to"]}"'), encoding="utf-8")

    roots = [tuple(json.loads(l)) for l in roots_file.read_text().splitlines() if l.strip()]
    skipped_file = Path(str(roots_file) + ".skipped")
    if not skipped_file.exists():
        raise GateError(f"{label}: exporter wrote no skipped-roots list")
    skipped = [dotted(tuple(json.loads(l))) for l in skipped_file.read_text().splitlines() if l.strip()]
    if not roots:
        rep.fail(f"{label}: no declarations to replay")
        return
    info = scan_export(export)
    present = set(info["decls"])
    missing = [r for r in roots if r not in present]
    if missing:
        rep.fail(f"{label}: {len(missing)} roots missing from export, e.g. {dotted(missing[0])}")
    bad_ax = sorted({dotted(a) for a in info["axioms"]} - ALLOWED_AXIOMS)
    if bad_ax:
        rep.fail(f"{label}: non-standard axioms in the closure: {', '.join(bad_ax)}")

    # Lean's kernel in a fresh environment, and the independent kernel, at the same time: two separate
    # processes reading the same finished export, so neither can see or affect the other.
    cfg = workdir / "nanoda.json"
    cfg.write_text(json.dumps({
        "export_file_path": str(export), "use_stdin": False,
        "permitted_axioms": sorted(ALLOWED_AXIOMS), "unpermitted_axiom_hard_error": False,
        "nat_extension": True, "string_extension": True, "print_success_message": True}))
    lc_cmd = [tool(host, "leanchecker"), "--from-export", str(export)]
    nd_cmd = [tool(host, "nanoda_bin"), str(cfg)]
    with ThreadPoolExecutor(max_workers=2) as pool:
        lc_job, nd_job = pool.submit(_timed, lc_cmd, workdir), pool.submit(_timed, nd_cmd, workdir)
        (r, lc_s), (rn, nd_s) = lc_job.result(), nd_job.result()
    rep.note(f"{label}: time {prep_s:.1f} s build and export, leanchecker {lc_s:.1f} s, nanoda {nd_s:.1f} s "
             f"(kernels together), unit {prep_s + time.monotonic() - t_unit:.1f} s")
    out = r.stdout + r.stderr
    if r.returncode != 0 or "Lean default kernel accepts the solution" not in out:
        rep.fail(f"{label}: leanchecker rejects (rc {r.returncode}): {out.strip()[-400:]}")

    # independent kernel
    r = rn
    out = r.stdout + r.stderr
    m = re.search(r"Checked (\d+) declarations with no typechecker errors", out)
    if r.returncode != 0 or not m:
        rep.fail(f"{label}: nanoda rejects (rc {r.returncode}): {out.strip()[-400:]}")
    elif int(m.group(1)) != len(info["decls"]):
        rep.fail(f"{label}: nanoda checked {m.group(1)} declarations, export has {len(info['decls'])}")
    else:
        if skipped:
            rep.note(f"{label}: {len(skipped)} unsafe/partial constants not replayed (no safe constant can "
                     f"use them): {', '.join(skipped[:6])}{' …' if len(skipped) > 6 else ''}")
        rep.note(f"{label}: {len(roots)} roots, closure {len(info['decls'])} declarations, axioms "
                 f"{sorted(dotted(a) for a in info['axioms'])}; leanchecker and nanoda accept")


def clash_free_batches(host: Path, fd: Path, file_mods: list[tuple[str, Path]]) -> list[list[tuple[str, Path]]]:
    """Group independently compiled files into batches whose defined names are disjoint (files that
    define the same name cannot be imported together). First fit, in file order."""
    helper = GATES / "replay" / "ModuleNames.lean"
    r = run(["lake", "env", "lean", "--run", str(helper), *[str(fd / f"{m}.olean") for m, _ in file_mods]],
            host, 1800)
    lines = [l for l in r.stdout.splitlines() if l.strip()]
    if r.returncode != 0 or len(lines) != len(file_mods):
        raise GateError(f"reading module names failed: {(r.stdout + r.stderr)[-800:]}")
    batches: list[tuple[set[Name], list[tuple[str, Path]]]] = []
    for (mod, p), line in zip(file_mods, lines):
        names = {tuple(n) for n in json.loads(line)}
        for taken, members in batches:
            if not (taken & names):
                taken |= names
                members.append((mod, p))
                break
        else:
            batches.append((set(names), [(mod, p)]))
    return [members for _, members in batches]


def compile_module(host: Path, src_text: str, mod: str, td: Path, extra: Path | None = None) -> None:
    f = td / f"{mod}.lean"
    f.write_text(src_text, encoding="utf-8")
    cmd = ["lake", "env", "lean", f"--root={td}", str(f), "-o", str(td / f"{mod}.olean")]
    if extra is not None:
        cmd = ["lake", "env", "sh", "-c", f'{_env_with(extra)}lean --root="{td}" "{f}" -o "{td / f"{mod}.olean"}"']
    r = run(cmd, host, 7200)
    if r.returncode != 0:
        raise GateError(f"compile of {mod} failed: {(r.stdout + r.stderr)[-1500:]}")


def gate() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True)
    ap.add_argument("--release", action="store_true",
                    help="a release run: path B replays with leanchecker --fresh (the whole closure)")
    a = ap.parse_args()
    t = load_target(a.target)
    cfg = t.cfg.get("replay")
    if cfg is None:
        raise GateError("target has no [replay] section")
    tamper = cfg.get("tamper")
    # olean_mode: test hook (fixtures only), "fresh" forces the release mode of path B
    fresh = a.release or cfg.get("olean_mode") == "fresh"
    rep = Report("G3")
    rep.note("path B (leanchecker on .olean): " + ("--fresh, release mode" if fresh else "default mode"))
    lean = t.lean()
    host = t.root / lean["project"] if lean.get("mode", "project") == "project" else CUSTODES / "lean"
    units = 0
    pin_file = (t.root / cfg["pin_file"]) if cfg.get("pin_file") else PINS
    hosts = {host}
    if cfg.get("certs"):
        hosts.add(CUSTODES / "lean")
    if not all([check_pins(h, pin_file, rep) for h in sorted(hosts)]):
        return rep.finish()
    with tempfile.TemporaryDirectory(prefix="g3-") as tds:
        td = Path(tds)

        if cfg.get("library"):
            if lean.get("mode", "project") != "project":
                raise GateError("replay.library needs [lean] mode = project")
            libs = [lib["name"] for lib in lean.get("libs", [])]
            t0 = time.monotonic()
            b = run(["lake", "build", *libs], host, 7200)
            if b.returncode != 0:
                raise GateError("lake build failed:\n" + (b.stdout + b.stderr)[-2000:])
            mods = sorted(lib_modules(t))
            exp, roots = td / "lib.ndjson", td / "lib.roots"
            export_modules(host, mods, None, exp, roots)
            check_export(f"library ({len(mods)} modules)", exp, roots, rep, td, tamper, host,
                         time.monotonic() - t0)
            exp.unlink()
            check_olean(f"library ({len(mods)} modules)", host, mods, None, fresh, rep, td)
            units += 1

        # standalone files: each compiled as its own module, then exported together (one import of
        # their common dependencies instead of one per file)
        file_mods: list[tuple[str, Path]] = []
        for pat in cfg.get("files", []):
            matches = sorted(t.root.glob(pat))
            if not matches:
                rep.fail(f"replay file pattern {pat!r} matches nothing")
            for p in matches:
                file_mods.append((f"G3File{len(file_mods)}", p))
        if file_mods:
            fd = td / "files"
            fd.mkdir()
            t0 = time.monotonic()
            for mod, p in file_mods:
                compile_module(host, p.read_text(encoding="utf-8"), mod, fd)
            compile_s = time.monotonic() - t0
            for batch in clash_free_batches(host, fd, file_mods):
                bd = td / f"batch{units}"
                bd.mkdir()
                exp, roots = bd / "x.ndjson", bd / "x.roots"
                t0 = time.monotonic()
                export_modules(host, [m for m, _ in batch], fd, exp, roots)
                rels = [str(p.relative_to(t.root)) for _, p in batch]
                label = rels[0] if len(rels) == 1 else f"{len(rels)} standalone files ({rels[0]} …)"
                check_export(label, exp, roots, rep, bd, tamper, host, compile_s + time.monotonic() - t0)
                compile_s = 0.0   # the shared compile is charged to the first batch
                exp.unlink()
                check_olean(label, host, [m for m, _ in batch], fd, fresh, rep, bd)
                units += 1

        if cfg.get("certs"):
            sys.path.insert(0, str(CUSTODES / "python"))
            from custodes_cert import emit
            files = sorted(q for d in t.cfg.get("certs", {}).get("dirs", []) for q in (t.root / d).glob("*.json"))
            if not files:
                rep.fail("replay.certs: no certificates found")
            for i, p in enumerate(files):
                t0 = time.monotonic()
                src, _ = emit.emit(json.loads(p.read_text()))
                mod = f"G3Cert{i}"
                ud = td / mod
                ud.mkdir()
                compile_module(CUSTODES / "lean", src, mod, ud)
                exp, roots = ud / "x.ndjson", ud / "x.roots"
                export_modules(CUSTODES / "lean", [mod], ud, exp, roots)
                check_export(f"cert {p.name}", exp, roots, rep, ud, tamper, CUSTODES / "lean",
                             time.monotonic() - t0)
                exp.unlink()
                check_olean(f"cert {p.name}", CUSTODES / "lean", [mod], ud, fresh, rep, ud)
                units += 1

    if units == 0:
        rep.fail("[replay] selects nothing; nothing was replayed")
    return rep.finish()


if __name__ == "__main__":
    main_wrapper("G3", gate)
