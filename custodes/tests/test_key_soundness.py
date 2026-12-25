"""Soundness of the reuse keys: the key audit's differential tests as permanent tests, and the transitive dependency
audit (KEY_SOUNDNESS_AUDIT.md, 19 December 2026; owner: "Retain the differential tests and transitive dependency
audit"; "Dependency discovery must go beyond the import and call graph").

Differential: an edit to an input must change its key; a docstring or comment edit, or an edit to exempt live code,
must not. The three latent gaps the audit found (R1 nested-comment headers, R2 modules a path B target prefixes
outside the unit, R3 toolchain library .olean in closure mode) were closed with audit O1 in v0.1.9; their
tests stay. tests/test_key_closure.py tests the same rules on files on disk, with a sabotage for each.

Dependency audit (tests/key_deps.py): from the functions whose results a unit or path B record stands for, every
project module called, external executable started, dynamic import, file read and environment variable read must
map to the key input that covers it by content hash, or to a reviewed allowlist entry with a reason. An unmapped
item fails; a sabotage that adds an unmapped file read must trip it. Golden keys (tests/test_key_screen.py) are a
different check: they detect key-generation changes for fixed inputs and prove nothing about coverage.

No Lean, no network: fake hosts, fake checkouts, copies of the keyed files in temporary folders."""
from __future__ import annotations
# pyright: reportPrivateUsage=false

import hashlib
import shutil
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "python"))
from gates import g3_replay as g3  # noqa: E402
from gates.common import CUSTODES, GATES  # noqa: E402
from custodes_cert import decide  # noqa: E402
from tools import key_screen as ks  # noqa: E402
from tools import selftest_sample as ss  # noqa: E402
from tests import key_deps as kd  # noqa: E402

# ------------------------------------------------------------------------------- code input (C cases)


def code_tree(tmp: Path) -> Path:
    """A copy of every file the code input reads, laid out as the checkout lays it out."""
    root = tmp / "cust"
    from custodes_cert import keycompat
    unkeyed = [CUSTODES / "lean" / s for s in decide.SOURCES if s not in decide.KEYED]
    for p in [*keycompat.keyed_code_paths(GATES, CUSTODES, g3.LEDGER_CODE), *unkeyed]:
        dst = root / p.relative_to(CUSTODES)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(p, dst)
    return root


def code_hash_of(root: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    monkeypatch.setattr(g3, "GATES", root / "gates")
    monkeypatch.setattr(g3, "CUSTODES", root)
    return g3._code_hash()


def edit(p: Path, old: str | None, new: str) -> None:
    s = p.read_text(encoding="utf-8")
    if old is None:
        p.write_text(s + new, encoding="utf-8")
        return
    assert s.count(old) == 1, f"anchor occurs {s.count(old)} times in {p.name}: {old!r}"
    p.write_text(s.replace(old, new), encoding="utf-8")


G = "gates/g3_replay.py"
CODE_CASES = [
    # id, file, old, new, key must change
    ("C1", G, '"""Hash every binary G3 runs for', '"""Hash (edited wording) every binary G3 runs for', False),
    ("C2", G, "# test hook (fixtures only, [replay] path_prepend)",
     "# test hook (fixtures only, [replay] path_prepend; edited)", False),
    ("C4", "gates/common.py", None, "\n# a comment only\n", False),
    ("C5", G, '"Lean default kernel accepts the solution" in out', '"Lean default kernel" in out', True),
    ("C6", G, 'mode: str = "default", run_id: str = "",', 'mode: str = "release", run_id: str = "",', True),
    ("C7", G, '"nat_extension": True, "string_extension": True', '"nat_extension": False, "string_extension": True',
     True),
    ("C8", "gates/common.py", 'ALLOWED_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}',
     'ALLOWED_AXIOMS = {"propext", "Classical.choice", "Quot.sound", "sorryAx"}', True),
    ("C9", "python/custodes_cert/declcert.py", "            if d not in facts:",
     "            if d not in facts and False:", True),
    ("C10", "gates/replay/ExportModules.lean", None, "\n-- comment only\n", True),   # Lean drivers: by bytes (O3)
    ("C11", G, 'return os.environ.get(RELEASE_COLD_ENV) == "1"', "return False", False),
    # the decisions in Lean, by bytes; ReleaseReuse.lean only takes answers away, in a cold release (see _code_hash)
    ("C11a", "lean/Custodes/Policy/ReleaseReuse.lean", None, "\n-- edited\n", False),
    ("C11b", "lean/Custodes/Policy/Reuse.lean", None, "\n-- edited\n", True),
    ("C11c", "lean/Custodes/Policy/Kernels.lean", None, "\n-- edited\n", True),
    ("C11d", "lean/CustodesDecide.lean", None, "\n-- edited\n", True),
    ("C11e", "python/custodes_cert/decide.py", "if r.returncode != 0:", "if r.returncode > 2:", True),
    ("C11f", "python/custodes_cert/declledger.py", "decide.flag(k in lg.revoked)", "decide.flag(False)", True),
    ("C12", G, 'release = a.release or cfg.get("release") is True', 'release = cfg.get("release") is True', False),
    ("C14", G, "UNIT_JOBS = 3", "UNIT_JOBS = 2", True),                                 # over-invalidation (O2)
]


@pytest.mark.parametrize("cid,rel,old,new,changes", CODE_CASES, ids=[c[0] for c in CODE_CASES])
def test_code_input_differential(cid: str, rel: str, old: str | None, new: str, changes: bool, tmp_path: Path,
                                 monkeypatch: pytest.MonkeyPatch) -> None:
    root = code_tree(tmp_path)
    base = code_hash_of(root, monkeypatch)
    edit(root / rel, old, new)
    after = code_hash_of(root, monkeypatch)
    assert (after != base) is changes, f"{cid}: key {'did not change' if changes else 'changed'}"


# ------------------------------------------------------------------- unit and path B keys on a fake host (F cases)

class Host:
    """A fake Lean host: module table injected into g3_replay's cache (no lake; the .olean files on disk
    hold each module's imports, `files` the content the key sees)."""

    def __init__(self, tmp: Path, monkeypatch: pytest.MonkeyPatch, headers: dict[str, str] | None = None) -> None:
        self.dir = tmp / "host"
        (self.dir).mkdir(parents=True)
        (self.dir / "lean-toolchain").write_text(ks.TOOLCHAIN + "\n", encoding="utf-8")
        srcs = {"P": "import P.A\n", "P/A": "import P.B\n", "P/B": "import Dep\n", "Q": "import Dep\n",
                "P/Stale": "import Dep\n", "Dep": "-- leaf\n"}
        srcs.update(headers or {})
        self.srcs: dict[str, Path] = {}
        for m, s in srcs.items():
            p = self.dir / f"{m}.lean"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(s, encoding="utf-8")
            self.srcs[m.replace("/", ".")] = p
        self.files: dict[str, list[tuple[str, str]]] = {
            m: [(".olean", hashlib.sha256(f"olean {m} v1".encode()).hexdigest())]
            for m in ("P", "P.A", "P.B", "Q", "Dep", "P.Stale", "Init")}
        self.mp = monkeypatch
        self.mp.setitem(g3._MODULES, str(self.dir), (self.files, self.srcs))
        built = {"P": ["P.A"], "P.A": ["P.B"], "P.B": ["Dep"], "Q": ["Dep"], "P.Stale": ["Dep"], "Dep": []}
        self.mp.setitem(g3._OLEANS, str(self.dir), ks.write_oleans(self.dir, built))

    def bump(self, m: str) -> None:
        self.files[m] = [(".olean", hashlib.sha256(self.files[m][0][1].encode()).hexdigest())]

    def unit(self, mods: list[str] | None = None, sources: dict[str, str] | None = None) -> str:
        return g3.unit_key("u", self.dir, mods or ["P"], sources or {})

    def pathb(self) -> str:
        return g3.pathb_keys(self.dir, ["P"], {})["P"]


def test_f1_closure_edits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    h = Host(tmp_path, monkeypatch)
    k0, b0 = h.unit(), h.pathb()
    h.bump("Q")
    assert h.unit() == k0 and h.pathb() == b0             # outside the closure: no re-key
    h.bump("P.B")
    k1 = h.unit()
    assert k1 != k0 and h.pathb() != b0                   # two imports down
    h.bump("Dep")
    assert h.unit() != k1                                 # package module, three imports down


def test_f6_certificate_source_and_pins(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    h = Host(tmp_path, monkeypatch)
    a = h.unit(["G3Cert0"], {"G3Cert0": "import P\ntheorem t : True := trivial\n"})
    b = h.unit(["G3Cert0"], {"G3Cert0": "import P\nset_option maxHeartbeats 1\ntheorem t : True := trivial\n"})
    assert a != b
    pins = tmp_path / "pins.toml"
    text = g3.PINS.read_text(encoding="utf-8")
    pins.write_text(text.replace('nanoda_bin = "', 'nanoda_bin = "0', 1), encoding="utf-8")
    k0 = h.unit()
    monkeypatch.setattr(g3, "_PIN_FILE", [pins])
    assert h.unit() != k0


def test_f7_thread_and_budget_variables_do_not_rekey(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    h = Host(tmp_path, monkeypatch)
    k0 = h.unit()
    for v in ("LEAN_NUM_THREADS", "CUSTODES_NANODA_THREADS", "CUSTODES_BUDGET_GB"):
        monkeypatch.setenv(v, "1")
    assert h.unit() == k0


def test_r1_nested_comment_header(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    h = Host(tmp_path, monkeypatch, {"P/A": "/- a /- b -/ c -/\nimport P.B\n"})
    k0 = h.unit()
    h.bump("P.B")
    assert h.unit() != k0


def test_r2_prefixed_module_outside_unit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    h = Host(tmp_path, monkeypatch)
    b0 = h.pathb()
    h.bump("P.Stale")
    assert h.pathb() != b0


def test_r3_toolchain_init(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    h = Host(tmp_path, monkeypatch)
    k0 = h.unit()
    h.bump("Init")
    assert h.unit() != k0


# ------------------------------------------------------------------------------ self-test key (S cases, R4, R5)

def st_key(root: Path, env: dict[str, object] | None = None) -> str:
    return ss.key_of(ss.key_inputs(root, env=env or dict(ks.FIXED_ENV)))


ST_CASES = [
    ("S2", "python/check_x.py", True), ("S9", "docs/explainer/claims.toml", True),
    ("S10", "docs/explainer/paper.tex", True), ("S11", "targets/t.toml", True),
    ("S12", "proj/lake-manifest.json", True), ("S13", "proj/lean-toolchain", True),
    ("S15", "tools/requirements-lock.txt", True), ("S1", "tools/selftest_advanced.py", True),
    ("S3", "python/custodes_cert/under_test.py", False),          # code under test: excluded by design (R6)
]


@pytest.mark.parametrize("cid,rel,changes", ST_CASES, ids=[c[0] for c in ST_CASES])
def test_selftest_differential(cid: str, rel: str, changes: bool, tmp_path: Path) -> None:
    root = ks._fake_selftest_root(tmp_path)
    k0 = st_key(root)
    p = root / rel
    p.write_text(p.read_text(encoding="utf-8") + "\n# edited\n", encoding="utf-8")
    assert (st_key(root) != k0) is changes, cid


def test_r4_package_content_in_key(tmp_path: Path) -> None:
    root = ks._fake_selftest_root(tmp_path)
    env = dict(ks.FIXED_ENV)
    k0 = st_key(root, env)
    env["python_packages"] = {"sympy": "4" * 64}          # same version, other content
    assert st_key(root, env) != k0


def fake_dist(site: Path, body: str) -> None:
    import base64
    pkg = site / "fakepkg_r4"
    pkg.mkdir(parents=True, exist_ok=True)
    (pkg / "__init__.py").write_text(body, encoding="utf-8")
    di = site / "fakepkg_r4-1.4.2.dist-info"
    di.mkdir(exist_ok=True)
    (di / "METADATA").write_text("Metadata-Version: 2.1\nName: fakepkg-r4\nVersion: 1.4.2\n", encoding="utf-8")
    h = base64.urlsafe_b64encode(hashlib.sha256(b"X = 1\n").digest()).rstrip(b"=").decode()
    (di / "RECORD").write_text(f"fakepkg_r4/__init__.py,sha256={h},6\nfakepkg_r4-1.4.2.dist-info/RECORD,,\n",
                               encoding="utf-8")


def test_r4_same_version_different_content(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Two installs that both report 1.4.2: the edited one must give another digest."""
    site = tmp_path / "site"
    fake_dist(site, "X = 1\n")
    monkeypatch.setattr(sys, "path", [str(site), *sys.path])
    a = ss.package_contents(["fakepkg-r4"])
    (site / "fakepkg_r4" / "__init__.py").write_text("X = 2\n", encoding="utf-8")
    b = ss.package_contents(["fakepkg-r4"])
    assert a["fakepkg-r4"] != b["fakepkg-r4"] and len(a["fakepkg-r4"]) == 64
    assert ss.package_contents(["no-such-dist-r4"]) == {"no-such-dist-r4": "absent"}


def test_r5_fault_item_set_in_key(tmp_path: Path) -> None:
    root = ks._fake_selftest_root(tmp_path)
    k0 = st_key(root)
    items0 = ss.fault_item_ids(root)
    assert isinstance(items0, list) and "gate_G1_drop_sorry" in items0
    g1 = root / "gates" / "g1_tokens.py"
    g1.write_text(g1.read_text(encoding="utf-8") + '    "admit": r"\\badmit\\b",\n', encoding="utf-8")
    (root / "gates" / "fixtures" / "g1" / "fail_admit").mkdir(parents=True)
    assert st_key(root) != k0                             # a new gate fault item re-keys: a full run is due


def test_key_scheme_recorded() -> None:
    names = {n for n, _ in ss.key_inputs(Path(__file__).resolve().parent / "nonexistent", env=dict(ks.FIXED_ENV))}
    assert "config:key_scheme" in names and "config:fault_items" in names


# ------------------------------------------------------------------------------------- dependency audit

KEYED = "keyed"
# (kind, what) -> (KEYED or "allow", reason). Executables by name; reads by expression; modules by name.
DEPS: dict[tuple[str, str], tuple[str, str]] = {
    ("module", "custodes_cert.declcert"): (KEYED, "in the code input (_code_hash)"),
    ("module", "custodes_cert.declledger"): (KEYED, "in the code input (_code_hash)"),
    ("module", "custodes_cert.decide"): (KEYED, "in the code input (_code_hash), with the Lean files the program is built "
                                                "from; ReleaseReuse.lean is not: it only takes answers away"),
    ("module", "gates.common.CUSTODES"): (KEYED, "gates/common.py is in the code input"),
    ("module", "custodes_cert.certbatch"): ("allow", "key-function input (header parser): a change re-keys once then "
                                            "misses (audit R1, C19); guarded by tests/test_certbatch.py and the R1 "
                                            "test above"),
    ("module", "custodes_cert.reuse"): ("allow", "receipt path only (unit_reuse_key), off when the ledger is on "
                                        "(audit C24)"),
    ("module", "custodes_cert.sign"): ("allow", "signing of declaration bundles, after the verdict (audit C22)"),
    ("exec", "lean"): (KEYED, "binary content pinned in binaries.toml, in the policy fingerprint; check_pins hashes "
                              "it every run, also as resolved under lake env (A05)"),
    ("exec", "leanchecker"): (KEYED, "binary content pinned, in the policy fingerprint; check_pins every run"),
    ("exec", "nanoda_bin"): (KEYED, "binary content pinned, in the policy fingerprint; check_pins every run"),
    ("exec", "lean_bin"): (KEYED, "the pinned lean (digest_binary compiles OleanDigest with it)"),
    ("exec", "Path(lean_bin).parent / 'leanc'"): (KEYED, "leanc of the pinned toolchain; the digest binary cache is "
                                                         "keyed on the lean sha256 and the driver source (keyed)"),
    ("exec", "lake"): ("allow", "not pinned: builds and prints LEAN_PATH; its effect enters the key as .olean "
                                "content by module name"),
    ("exec", "elan"): ("allow", "resolves a binary path; the binary itself is hashed by check_pins"),
    ("exec", "git"): ("allow", "write_run_record: run metadata, not a verdict input"),
    ("exec", "cmd"): ("allow", "generic wrappers (run, _timed) and argv built in compile_module (lake env lean, the "
                               "pinned lean) and leanchecker_olean (leanchecker, pinned): each binary is listed above"),
    ("read", "GATES / 'replay'.iterdir"): (KEYED, "the keyed Lean drivers and pins (code input)"),
    ("read", "p.read_text"): (KEYED, "_code_hash reading the keyed files"),
    ("read", "Path(resolved).read_bytes"): (KEYED, "check_pins hashing the lean resolved under lake env"),
    ("read", "Path(tool(host, name)).read_bytes"): (KEYED, "check_pins hashing each pinned binary"),
    ("read", "Path(tool(host, 'nanoda_bin')).read_bytes"): ("allow", "run record metadata (nanoda sha256), after "
                                                                     "the verdict"),
    ("read", "d.rglob"): (KEYED, "olean_set: every .olean on LEAN_PATH, hashed into the content input"),
    ("read", "host / 'lean-toolchain'.read_text"): (KEYED, "toolchain, in the policy fingerprint"),
    ("read", "host / 'lake-manifest.json'.read_text"): ("allow", "run record metadata (package commits)"),
    ("read", "pin_file.read_text"): (KEYED, "binary pins, in the policy fingerprint"),
    ("read", "toml_loads(pin_file.read_text(encoding='utf-8'))"): (KEYED, "binary pins, in the policy fingerprint"),
    ("read", "rec.read_text"): (KEYED, "digest binary cache record, keyed on lean sha256 and driver source"),
    ("read", "export.read_text"): ("allow", "tamper test hook; a tampered run never uses the ledger"),
    ("read", "out.read_text"): ("allow", "the unit's own export, a product of keyed inputs (modules, .olean content, "
                                         "keyed drivers, pinned binaries), not an independent input"),
    ("read", "path.read_text"): ("allow", "OleanDigest output, a product of keyed inputs"),
    ("read", "roots_file.read_text"): ("allow", "export roots, a product of keyed inputs"),
    ("read", "skipped_file.read_text"): ("allow", "export roots, a product of keyed inputs"),
    ("read", "open(path)"): ("allow", "the unit's export (scan, digest, dependencies, hashing), a product of keyed "
                                      "inputs"),
    ("read", "open(olean)"): (KEYED, "olean_imports: a .olean file olean_set hashes into the content input"),
    ("read", "open(src)"): ("allow", "rewriting the unit's own export (theorems as axioms)"),
    ("read", "open(dst)"): ("allow", "rewriting the unit's own export (theorems as axioms)"),
    ("read", "open(original)"): ("allow", "the unit's own export"),
    ("read", "open(rewritten)"): ("allow", "the unit's own rewritten export"),
    ("read", "open(export)"): ("allow", "run record metadata over the unit's own export"),
    ("env", "LEAN_PATH"): (KEYED, "unit_reuse_key (receipt path); for unit and path B keys LEAN_PATH enters as "
                                  ".olean content by module name"),
    ("env", "CUSTODES_ALEXANDRIA"): ("allow", "where run records are written; not a verdict input"),
    ("env", "RELEASE_COLD_ENV"): ("allow", "read live every run (exempt release_cold); it only turns reuse off"),
    ("env", "os.environ (whole)"): ("allow", "the environment handed to Lean processes: thread counts and budget "
                                             "cannot change a verdict (audit F7); PATH and ELAN_TOOLCHAIN select "
                                             "binaries that check_pins hashes"),
}
# exempt (unkeyed) functions the cached region may call: they run live on every run and can only narrow reuse
LIVE_EXEMPT = {"release_cold", "_code_hash", "code_digest"}


def sources(g3_text: str | None = None) -> dict[str, str]:
    return {"gates.g3_replay": g3_text if g3_text is not None else (REPO / G).read_text(encoding="utf-8"),
            "gates.common": (REPO / "gates" / "common.py").read_text(encoding="utf-8")}


def unmapped(src: dict[str, str]) -> list[str]:
    seen, items = kd.scan(src)
    bad = [f"{i.kind} {i.what!r} in {i.where}" for i in sorted(items, key=lambda i: (i.kind, i.what, i.where))
           if (i.kind, i.what) not in DEPS]
    bad += [f"exempt function {f} reached from the cached region" for f in sorted(seen & g3.KEY_EXEMPT - LIVE_EXEMPT)]
    return bad


def test_every_dependency_of_the_cached_region_is_mapped() -> None:
    assert unmapped(sources()) == []


def test_every_allowlist_entry_has_a_reason() -> None:
    assert all(v[0] in (KEYED, "allow") and len(v[1]) > 20 for v in DEPS.values())


def test_no_dynamic_import_in_the_cached_region() -> None:
    _, items = kd.scan(sources())
    assert [i for i in items if i.kind == "dynimport"] == []


def test_sabotage_unmapped_file_read_trips_the_audit() -> None:
    text = (REPO / G).read_text(encoding="utf-8")
    anchor = "def check_export(label: str, export: Path, roots_file: Path, rep: Report, workdir: Path,"
    assert text.count(anchor) == 1
    i = text.index(":\n", text.index(")", text.index(anchor) + len(anchor) - 1)) + 2
    bad = text[:i] + '    _extra = Path("/etc/custodes-extra.toml").read_text()\n' + text[i:]
    found = unmapped(sources(bad))
    assert any("custodes-extra" in f for f in found), found


def test_sabotage_unmapped_executable_and_env_trip_the_audit() -> None:
    text = (REPO / G).read_text(encoding="utf-8")
    anchor = "    out, out_nd = lean.stdout + lean.stderr, nanoda.stdout + nanoda.stderr\n"
    assert text.count(anchor) == 1                               # the first line of judge_kernels
    bad = text.replace(anchor, anchor +
                       '    run(["z3", "-version"], copy, 60)\n    os.environ.get("CUSTODES_SECRET_KNOB")\n', 1)
    assert bad != text
    found = unmapped(sources(bad))
    assert any("'z3'" in f for f in found) and any("CUSTODES_SECRET_KNOB" in f for f in found), found
