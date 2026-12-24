"""The preflight checks (python/custodes_cert/preflight.py) as a gate G0 can test: one check on one planted case.

Usage: python3 gates/preflight_check.py --case CASE/case.toml

Each case names one check and plants one setup error in a temporary folder (a fake binary first on PATH, a pin
file with a wrong hash, a throwaway key with the wrong mode, a dirty generated file, a held battery lock, a stale
tiny Lake project, an orphan .olean, a timing ledger whose recorded peak exceeds a cap, ...). The check must refuse
it for its named reason; a pass case must pass. Cases named real_* run the check on this checkout itself.

    [case]
    check = "toolchain"    # toolchain | binaries | keys | tree | disk | disk-hold | memory | timeouts | setup | flags |
                           # release-pin | ssh-keygen | sidecar-scope | docs |
                           # g3-build | g3-export | g3-memory | g3-coverage | g3-mode | g3-estimate
    real = true            # run on this checkout (toolchain, binaries, sidecar-scope, g3-*), nothing planted
    ...                    # the planted inputs of that check (see the functions below)

Exit 0 the check passed, 1 it refused (each finding printed with its named reason), 2 the case could not run.
Private keys are made per case in a temporary folder; none is ever committed."""
from __future__ import annotations

import argparse
import fcntl
import os
import shutil
import stat
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # the checkout root, for gates.common
from gates.common import CUSTODES, GateError, Report, Table, main_wrapper, toml_loads  # noqa: E402

sys.path.insert(0, str(CUSTODES / "python"))
from custodes_cert import preflight as pf  # noqa: E402
from custodes_cert import sign, timings  # noqa: E402

LEAN = CUSTODES / "lean"
PINS = CUSTODES / "gates" / "replay" / "binaries.toml"
BASE_PATH = "/usr/bin:/bin"


def script(d: Path, name: str, body: str) -> Path:
    d.mkdir(parents=True, exist_ok=True)
    p = d / name
    p.write_text("#!/bin/sh\n" + body + "\n", encoding="utf-8")
    p.chmod(0o755)
    return p


def sh(argv: list[str], cwd: Path) -> None:
    r = subprocess.run(argv, cwd=cwd, capture_output=True, text=True, timeout=300, check=False,
                       env=pf.run_env(), stdin=subprocess.DEVNULL)
    if r.returncode != 0:
        raise GateError(f"case setup `{' '.join(argv)}` failed: {(r.stdout + r.stderr)[-300:]}")


def pin_version() -> str:
    return pf.toolchain_pin(LEAN).rsplit(":", 1)[-1].lstrip("v")


# ---------------------------------------------------------------------------------------------- general

def c_toolchain(c: pf.Check, k: Table, td: Path) -> None:
    if k.get("real"):
        pf.check_toolchain(c, LEAN, pf.run_env())
        return
    lean_dir = td / "lean"
    lean_dir.mkdir()
    shutil.copyfile(LEAN / "lean-toolchain", lean_dir / "lean-toolchain")
    ver = str(k.get("fake_lean_version", pin_version()))
    script(td / "bin", "lean", f'echo "Lean (version {ver}, x86_64-unknown-linux-gnu, commit 0, Release)"')
    if k.get("lake", True):
        script(td / "bin", "lake", 'echo "Lake version 5.0.0"')
    py = [int(x) for x in k.get("python", [3, 14])]
    pf.check_toolchain(c, lean_dir, {"PATH": f"{td / 'bin'}:{BASE_PATH}", "HOME": str(td)}, py=(py[0], py[1]))


def c_binaries(c: pf.Check, k: Table, td: Path) -> None:
    pins = PINS
    env = pf.run_env()
    if not k.get("real"):
        text = PINS.read_text(encoding="utf-8")
        tc = pf.toolchain_pin(LEAN)
        if k.get("drop_toolchain"):
            text = text.replace(f'["{tc}"]', '["leanprover/lean4:v0.0.0"]')
        for name, h in dict(k.get("pin_override", {})).items():
            tbl: Table = toml_loads(text)[tc]
            text = text.replace(f'{name} = "{tbl[name]}"', f'{name} = "{h}"')
        pins = td / "binaries.toml"
        pins.write_text(text, encoding="utf-8")
        if k.get("shadow"):
            script(td / "shadow", str(k["shadow"]), "exit 0")
            env["PATH"] = f"{td / 'shadow'}:{env['PATH']}"
    pf.check_binaries(c, LEAN, pins, env)


def keygen(td: Path, label: str) -> tuple[Path, str]:
    key = td / label
    sh(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", label, "-f", str(key)], td)
    return key, " ".join(key.with_name(key.name + ".pub").read_text(encoding="utf-8").split()[:2])


def c_keys(c: pf.Check, k: Table, td: Path) -> None:
    root = td / "co"
    (root / "keys").mkdir(parents=True)
    key, pub = keygen(td, "throwaway")
    kinds = list(k.get("kinds", ["toolcert", "runreport", "receipt"]))
    ns = ",".join(sign.NAMESPACES[x] for x in k.get("namespaces", kinds))
    (root / "keys" / "allowed_signers").write_text(f'{k.get("principal", "battery@test")} namespaces="{ns}" {pub}\n',
                                                   encoding="utf-8")
    if k.get("missing"):
        key.unlink()
    if "mode" in k:
        key.chmod(int(str(k["mode"]), 8))
    if k.get("bad_header"):
        key.write_text("not a key\n", encoding="utf-8")
        key.chmod(0o600)
    pf.check_keys(c, root, key, kinds, bool(k.get("release", False)))


def c_ssh_keygen(c: pf.Check, k: Table, td: Path) -> None:
    """The trusted ssh-keygen (pinning audit item 5).
        real = true        the system ssh-keygen with a PATH of /usr/bin:/bin, nothing planted
        untrusted = true   a user-owned script planted as $CUSTODES_SSH_KEYGEN
        shadow = true      a script named ssh-keygen first on PATH"""
    env = {"PATH": BASE_PATH, "HOME": str(td)}
    if k.get("untrusted"):
        env[sign.SSH_KEYGEN_ENV] = str(script(td / "planted", "ssh-keygen", "exit 0"))
    if k.get("shadow"):
        script(td / "shadow", "ssh-keygen", "exit 0")
        env["PATH"] = f"{td / 'shadow'}:{BASE_PATH}"
    pf.check_ssh_keygen(c, env)


def c_release_pin(c: pf.Check, k: Table, td: Path) -> None:
    """A checkout whose allowed_signers names a throwaway release key, and a pin file in the case folder (never
    ~/.config/custodes/release.fpr: the pin path is passed through CUSTODES_RELEASE_FPR in the check's env).
        pin = "release" | "other" | "none" | "garbage" | "two" | "lf_line"   what the pin file holds
        signers = "release" | "attacker"   the key on the release@author line (attacker: the pinned key swapped)
        pin_mode = "664"                   the pin file's mode (default 644)
        pin_inside = true                  the pin file lies inside the checkout"""
    root = td / "co"
    (root / "keys").mkdir(parents=True)
    pins = td / "pins"
    pins.mkdir(mode=0o700)
    rel, rel_pub = keygen(td, "throwaway_release")
    oth, oth_pub = keygen(td, "throwaway_other")
    ns = ",".join(sign.NAMESPACES[x] for x in ("toolcert", "runreport", "receipt"))
    line_pub = oth_pub if k.get("signers") == "attacker" else rel_pub
    (root / "keys" / "allowed_signers").write_text(f'release@author namespaces="{ns}" {line_pub}\n', encoding="utf-8")

    def lf(key: Path) -> str:
        r = subprocess.run(["ssh-keygen", "-lf", str(key.with_name(key.name + ".pub"))], capture_output=True,
                           text=True, check=True, stdin=subprocess.DEVNULL)
        return r.stdout.strip()

    what = str(k.get("pin", "release"))
    text = {"release": lf(rel).split()[1], "lf_line": lf(rel), "other": lf(oth).split()[1],
            "garbage": "SHA256:not-a-fingerprint", "two": lf(rel).split()[1] + "\n" + lf(oth).split()[1],
            "none": ""}[what]
    pin = (root / "release.fpr") if k.get("pin_inside") else (pins / "release.fpr")
    if what != "none":
        pin.write_text(text + "\n", encoding="utf-8")
        pin.chmod(int(str(k.get("pin_mode", "644")), 8))
    env = pf.run_env()
    env["CUSTODES_RELEASE_FPR"] = str(pin)
    pf.check_release_pin(c, root, env)


def c_tree(c: pf.Check, k: Table, td: Path) -> None:
    root = td / "co"
    root.mkdir()
    (root / "README.md").write_text("stats 1\n", encoding="utf-8")
    if not k.get("no_git"):
        sh(["git", "init", "-q"], root)
        sh(["git", "-c", "user.email=t@t", "-c", "user.name=t", "add", "README.md"], root)
        sh(["git", "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-q", "-m", "c"], root)
    if k.get("dirty"):
        (root / "README.md").write_text("stats 2\n", encoding="utf-8")
    for name in k.get("untracked", []):
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text("left by an earlier run\n", encoding="utf-8")
    holder = None
    if k.get("locked"):
        pf.lock_path(root).parent.mkdir(parents=True, exist_ok=True)
        holder = pf.lock_path(root).open("a")
        fcntl.flock(holder, fcntl.LOCK_EX)
    try:
        pf.check_tree(c, root, (".custodiet",), False, generated=[] if k.get("no_git") else ["README.md"])
    finally:
        if holder is not None:
            holder.close()


def c_disk(c: pf.Check, k: Table, td: Path) -> None:
    pf.check_disk(c, [(td, float(k["need_gb"]), "planted output")])


def c_disk_hold(c: pf.Check, k: Table, td: Path) -> None:
    """The disk hold on a planted declared need and reserve, against the free space of the case's folder."""
    pf.check_disk_hold(c, [(td, "planted output")], float(k["need_gb"]), float(k["reserve_gb"]))


def c_memory(c: pf.Check, k: Table, td: Path) -> None:
    os.environ["CUSTODES_POOL_GB"] = str(k["pool_gb"])
    os.environ["CUSTODES_BUDGET_DIR"] = str(td / "budget")
    pf.check_memory(c, int(k["budget_gb"]))


def plans(k: Table) -> list[pf.StepPlan]:
    return [pf.StepPlan(str(s["id"]), tuple(s.get("argv", ["true"])), s.get("timeout_s"))
            for s in k.get("steps", [])]


def c_timeouts(c: pf.Check, k: Table, td: Path) -> None:
    pf.check_timeouts(c, plans(k), k.get("run_timeout_s"), bool(k.get("require_own", False)))


def c_setup(c: pf.Check, k: Table, td: Path) -> None:
    root = td / "co"
    for rel in k.get("present", []):
        (root / str(rel)).mkdir(parents=True)
    root.mkdir(exist_ok=True)
    pf.check_setup(c, root, plans(k))


def c_flags(c: pf.Check, k: Table, td: Path) -> None:
    """`cold`: CUSTODES_COLD=1 in the run's environment; `cold_flag`: the release command's --cold (A30 as amended:
    only a --cold release must be cold, a warm release is not)."""
    env = {"CUSTODES_COLD": "1"} if k.get("cold") else {}
    pf.check_flags(c, plans(k), list(k.get("extra_argv", [])), bool(k.get("release", False)), env,
                   bool(k.get("cold_flag", False)))


def c_sidecar_scope(c: pf.Check, k: Table, td: Path) -> None:
    """The first sentence of `scope`, on a planted corpus: every folder of the table with one certificate and its sidecar,
    all in order. Then
        remove = ["signaling/good.meta.toml", ...]   takes files or whole folders away
        [case.files]                                 writes these files, by their path in the corpus
        corpus = false                               leaves out the corpus itself, as in an installed package"""
    if k.get("real"):
        pf.check_sidecar_scope(c, CUSTODES / "python" / "corpus")
        return
    corpus = td / "corpus"
    for folder, sentence in pf.SCOPE_SENTENCES.items() if k.get("corpus", True) else ():
        (corpus / folder).mkdir(parents=True)
        (corpus / folder / "good.json").write_text("{}\n", encoding="utf-8")
        (corpus / folder / "good.meta.toml").write_text(f'claim = "planted"\nscope = "{sentence} One table only."\n', encoding="utf-8")
    for rel in k.get("remove", []):
        p = corpus / str(rel)
        shutil.rmtree(p) if p.is_dir() else p.unlink()
    for rel, text in dict(k.get("files", {})).items():
        p = corpus / str(rel)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(str(text), encoding="utf-8")
    pf.check_sidecar_scope(c, corpus)


# -------------------------------------------------------------------------------------------------- G3

def tiny_project(td: Path, build: bool) -> Path:
    p = td / "proj"
    p.mkdir()
    shutil.copyfile(LEAN / "lean-toolchain", p / "lean-toolchain")
    (p / "lakefile.toml").write_text('name = "Tiny"\ndefaultTargets = ["Tiny"]\n\n[[lean_lib]]\nname = "Tiny"\n',
                                     encoding="utf-8")
    (p / "Tiny.lean").write_text("def tiny : Nat := 1\n", encoding="utf-8")
    if build:
        sh(["lake", "build", "Tiny"], p)
    return p


def settings(k: Table, td: Path, **over: Any) -> pf.G3Settings:
    base: dict[str, Any] = dict(
        host=td, libs=("Tiny",), modules=("Tiny",), certs=(), cert_dirs_empty=(), units=("library",),
        caps_g={"olean": 24, "export": 24, "digest": 24, "kernel": 12}, budget_g=40, olean_threads=2, unit_jobs=3,
        replay_cfg={"library": True}, fixture_target=False, argv=("gates/g3_replay.py", "--target", "t.toml"),
        release=False, timeout_s=10800, variant="jobs=4", export_dir=td / "export")
    for key in ("libs", "modules", "units", "argv", "cert_dirs_empty"):
        if key in k:
            base[key] = tuple(k[key])
    for key in ("budget_g", "olean_threads", "unit_jobs", "release", "timeout_s", "variant", "fixture_target"):
        if key in k:
            base[key] = k[key]
    if "caps_g" in k:
        base["caps_g"] = dict(k["caps_g"])
    if "replay_cfg" in k:
        base["replay_cfg"] = dict(k["replay_cfg"])
    base.update(over)
    return pf.G3Settings(**base)


def ledger(k: Table, td: Path) -> Path:
    path = td / "ledger.jsonl"
    for r in k.get("ledger", []):
        timings.record(timings.Run(str(r["id"]), str(r.get("variant", "")), float(r.get("seconds", 1.0)),
                                   int(r.get("rc", 0)), peak_kb=r.get("peak_kb")), path)
    return path


def real_settings() -> pf.G3Settings:
    tgt = CUSTODES / "targets" / "custodes.toml"
    return pf.g3_settings(CUSTODES, tgt, ["gates/g3_replay.py", "--target", str(tgt)], False, 10800, "")


def c_g3_build(c: pf.Check, k: Table, td: Path) -> None:
    if k.get("real"):
        pf.check_g3_build(c, real_settings(), pf.run_env())
        return
    p = tiny_project(td, build=True)
    if k.get("stale"):
        with open(p / "Tiny.lean", "a", encoding="utf-8") as f:
            f.write("def tiny2 : Nat := 2\n")
    pf.check_g3_build(c, settings(k, td, host=p), pf.run_env())


def c_g3_export(c: pf.Check, k: Table, td: Path) -> None:
    if k.get("real"):
        pf.check_g3_export(c, real_settings(), pf.run_env())
        return
    exp = td / "export"
    exp.mkdir()
    if k.get("unwritable"):
        exp.chmod(stat.S_IRUSR | stat.S_IXUSR)
    src = pf.EXPORT_PROBE
    if "format" in k:
        src = ('def main : IO Unit := IO.println "{\\"meta\\":{\\"exporter\\":{\\"name\\":\\"planted\\",'
               f'\\"version\\":\\"0\\"}},\\"format\\":{{\\"version\\":\\"{k["format"]}\\"}}}}}}"\n')
    try:
        pf.check_g3_export(c, settings(k, td, host=LEAN, export_dir=exp), pf.run_env(), probe_src=src)
    finally:
        exp.chmod(0o755)


def c_g3_memory(c: pf.Check, k: Table, td: Path) -> None:
    os.environ["CUSTODES_POOL_GB"] = str(k.get("pool_gb", 64))
    pf.check_g3_memory(c, settings(k, td), ledger(k, td))


def c_g3_coverage(c: pf.Check, k: Table, td: Path) -> None:
    base = td / ".lake" / "build" / "lib" / "lean"
    for m in k.get("built", ["Tiny"]):
        p = base.joinpath(*str(m).split(".")).with_suffix(".olean")
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"")
    pf.check_g3_coverage(c, settings(k, td))


def c_g3_mode(c: pf.Check, k: Table, td: Path) -> None:
    pf.check_g3_mode(c, settings(k, td))


def c_g3_estimate(c: pf.Check, k: Table, td: Path) -> None:
    pf.check_g3_estimate(c, settings(k, td), ledger(k, td))


def c_g3_real(c: pf.Check, k: Table, td: Path) -> None:
    for sub in pf.g3_checks(real_settings()):
        c.findings += sub.findings
        c.notes += [f"{sub.name}: {n}" for n in sub.notes]


def c_docs(c: pf.Check, k: Table, td: Path) -> None:
    """A checkout whose tools/doc_stats.py is the case's `tool` (none: the file is absent). The tool itself is tested in
    tests/test_doc_stats.py; here it is asked what the preflight makes of its answer."""
    if "tool" in k:
        (td / "tools").mkdir()
        (td / "tools" / "doc_stats.py").write_text(str(k["tool"]), encoding="utf-8")
    pf.check_docs(c, td)


CHECKS = {"toolchain": c_toolchain, "binaries": c_binaries, "keys": c_keys, "tree": c_tree, "disk": c_disk,
          "disk-hold": c_disk_hold, "ssh-keygen": c_ssh_keygen, "sidecar-scope": c_sidecar_scope,
          "memory": c_memory, "timeouts": c_timeouts, "setup": c_setup, "flags": c_flags, "release-pin": c_release_pin,
          "docs": c_docs,
          "g3-build": c_g3_build,
          "g3-export": c_g3_export, "g3-memory": c_g3_memory, "g3-coverage": c_g3_coverage, "g3-mode": c_g3_mode,
          "g3-estimate": c_g3_estimate, "g3-all": c_g3_real}


def gate() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", required=True)
    a = ap.parse_args()
    k: Table = toml_loads(Path(a.case).read_text(encoding="utf-8")).get("case", {})
    fn = CHECKS.get(str(k.get("check")))
    if fn is None:
        raise GateError(f"unknown check {k.get('check')!r}; known: {', '.join(CHECKS)}")
    rep = Report("PREFLIGHT")
    with tempfile.TemporaryDirectory(prefix="preflight-case-") as tds:
        c = pf.Check(str(k["check"]))
        fn(c, k, Path(tds))
    for n in c.notes:
        rep.note(n)
    for f in c.findings:
        rep.fail(f)
    return rep.finish()


if __name__ == "__main__":
    main_wrapper("PREFLIGHT", gate)
