"""Per-declaration certificates for the imported cone (custodes.declcert/1; v0.1.8, decision 6 as amended).

G3 path A exports a unit's whole closure at the declaration level and both kernels check all of it. Once
both accept and the export agrees with the .olean environment, G3 writes one bundle per unit: every declaration
of the closure with a key that pins what was checked. A release run then needs every declaration of each
unit's imported cone (closure minus the unit's roots) certified by a signed bundle written in that same run.

Key. `digest_export` hashes a `const` node by name only, so a type or value hash does not cover what the
declaration references. The key chains through direct dependencies (a Merkle chain over the dependency DAG):

    key = sha256(canonical {members: [[name, kind, type_hash, value_hash], ...], toolchain,
                            pins: {lean, leanchecker, nanoda_bin}, deps: sorted keys of direct dependencies})

computed in dependency order. A node is one declaration, or a group that must share one node: an inductive
block (types, constructors, recursors), a mutual `all` group, or any dependency cycle (strongly connected
component). Members of a node share its key. Any change to a dependency changes every key above it.

Bundle: `$CUSTODES_ALEXANDRIA/decls/<closure_sha256>.jsonl` (default ~/.cache/custodes/alexandria; a folder
inside the checkout is refused). Line 1 is the header (schema, unit, run, toolchain, pins, packages,
closure_sha256, both kernel verdicts, date, declaration count, and what the hashes cover: FACTS); then one line per declaration: name (its
components), kind, type_hash, value_hash, deps (keys), key. Written atomically. Signed beside it as
`<file>.sig` under the namespace custodes.declcert/1 when a signing key is configured.

Index: bundles are loaded only if their signature verifies against keys/allowed_signers of the given root, if
every line's key recomputes from its own fields and dependency keys (and every dependency key is in the
bundle), and, for a release, if the bundle was written in the given run. Anything else is ignored with a
reason. `certified(name, key)` then answers for one declaration.

Standard library only (plus custodes_cert.sign, which calls ssh-keygen)."""
from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import cast

from custodes_cert import sign

SCHEMA = "custodes.declcert/1"
# What a row's two hashes cover, by the name of the scheme: raised whenever gates/g3_replay.py digest_export or
# export_deps covers more or spells it differently. /1 (v0.1.8 to v0.1.9, never written down in a bundle) left out the
# universe parameters and every other fact beside type and value. The name is in the policy fingerprint, and through it
# in every node, unit and path B key of the ledger; a bundle says it in its header. SCHEMA and node_key stay as they
# are on purpose: a checkout of an earlier version audits every bundle of the shared store and revokes, for good, the
# keys of one whose keys do not recompute by its own rule.
FACTS = "custodes.declfacts/2"
KIND = "declcert"                      # the sign.NAMESPACES entry
PIN_NAMES = ("lean", "leanchecker", "nanoda_bin")

Name = tuple[str | int, ...]          # a Lean name's components, as gates/g3_replay.py spells it
Json = dict[str, object]


class DeclCertError(RuntimeError):
    """A bundle cannot be written or a key cannot be computed (named reason)."""


@dataclass(frozen=True)
class Facts:
    """What G3 knows of one declaration of a closure: kind, Merkle type and value hashes (digest_export),
    the names it shares a node with (its block, itself included) and its direct dependencies outside it."""
    kind: str
    type_hash: str
    value_hash: str
    block: frozenset[Name]
    deps: frozenset[Name]


def dotted(n: Name) -> str:
    return ".".join(str(c) for c in n)


def canonical(obj: object) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def node_key(members: Iterable[tuple[Name, str, str, str]], toolchain: str, pins: Mapping[str, str],
             dep_keys: Iterable[str], policy: str | None = None) -> str:
    """The key of one node: its members (name, kind, type hash, value hash), the toolchain, the three binary
    pins and the sorted keys of its direct dependencies. With `policy` (the ledger's policy fingerprint,
    declledger.policy_fingerprint: permitted axioms, nanoda settings, binary pins), the key binds that too, at
    every node, so a policy change changes every key; without it the key is the custodes.declcert/1 key as
    before."""
    rows = sorted(([list(n), k, t, v] for n, k, t, v in members), key=lambda r: json.dumps(r[0]))
    node: Json = {"members": rows, "toolchain": toolchain,
                  "pins": {p: pins[p] for p in PIN_NAMES}, "deps": sorted(set(dep_keys))}
    if policy is not None:
        node["policy"] = policy
    return hashlib.sha256(canonical(node)).hexdigest()


def _groups(facts: Mapping[Name, Facts]) -> dict[Name, Name]:
    """Union of every declaration with the members of its block that are in the closure: name -> group
    representative."""
    parent: dict[Name, Name] = {n: n for n in facts}

    def find(x: Name) -> Name:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for n, f in facts.items():
        for m in f.block:
            if m in parent:
                a, b = find(n), find(m)
                if a != b:
                    parent[max(a, b, key=json.dumps)] = min(a, b, key=json.dumps)
    return {n: find(n) for n in facts}


def _sccs(nodes: Sequence[Name], edges: Mapping[Name, Sequence[Name]]) -> list[list[Name]]:
    """Strongly connected components (Tarjan, iterative), each emitted after every component it reaches:
    dependencies first."""
    index: dict[Name, int] = {}
    low: dict[Name, int] = {}
    on: set[Name] = set()
    stack: list[Name] = []
    out: list[list[Name]] = []
    counter = 0
    for v0 in nodes:
        if v0 in index:
            continue
        index[v0] = low[v0] = counter
        counter += 1
        stack.append(v0)
        on.add(v0)
        work: list[tuple[Name, int]] = [(v0, 0)]
        while work:
            v, i = work[-1]
            es = edges[v]
            if i < len(es):
                work[-1] = (v, i + 1)
                w = es[i]
                if w not in index:
                    index[w] = low[w] = counter
                    counter += 1
                    stack.append(w)
                    on.add(w)
                    work.append((w, 0))
                elif w in on:
                    low[v] = min(low[v], index[w])
                continue
            work.pop()
            if work:
                u = work[-1][0]
                low[u] = min(low[u], low[v])
            if low[v] == index[v]:
                comp: list[Name] = []
                while True:
                    w = stack.pop()
                    on.discard(w)
                    comp.append(w)
                    if w == v:
                        break
                out.append(comp)
    return out


def compute_keys(facts: Mapping[Name, Facts], toolchain: str, pins: Mapping[str, str],
                 policy: str | None = None) -> dict[Name, str]:
    """The key of every declaration of a closure, in dependency order (the returned dict's insertion order puts
    every node after all of its dependencies). A dependency outside the closure is an error: a key that cannot
    chain through it would certify less than it claims. `policy`: see node_key."""
    for p in PIN_NAMES:
        if p not in pins:
            raise DeclCertError(f"no pin for {p}: a key needs the lean, leanchecker and nanoda_bin pins")
    for n, f in facts.items():
        for d in f.deps:
            if d not in facts:
                raise DeclCertError(f"dependency {dotted(d)} of {dotted(n)} is not in the closure")
    rep = _groups(facts)
    members: dict[Name, list[Name]] = {}
    for n in sorted(facts, key=json.dumps):
        members.setdefault(rep[n], []).append(n)
    gdeps: dict[Name, list[Name]] = {}
    for g, ms in members.items():
        ds = {rep[d] for m in ms for d in facts[m].deps} - {g}
        gdeps[g] = sorted(ds, key=json.dumps)
    keys: dict[Name, str] = {}
    for comp in _sccs(sorted(members, key=json.dumps), gdeps):
        inside = set(comp)
        names = [m for g in comp for m in members[g]]
        dep_keys = {keys[members[d][0]] for g in comp for d in gdeps[g] if d not in inside}
        k = node_key(((m, facts[m].kind, facts[m].type_hash, facts[m].value_hash) for m in names),
                     toolchain, pins, dep_keys, policy)
        for m in names:
            keys[m] = k
    return keys


def bundle_dir(checkout: Path, base: Path | None = None) -> Path:
    """Where bundles go: `base`, else $CUSTODES_ALEXANDRIA/decls (default ~/.cache/custodes/alexandria/decls).
    A folder inside the checkout is refused."""
    if base is None:
        root = os.environ.get("CUSTODES_ALEXANDRIA") or str(Path.home() / ".cache" / "custodes" / "alexandria")
        base = Path(root).expanduser() / "decls"
    d = base.expanduser().resolve()
    c = checkout.resolve()
    if d == c or c in d.parents:
        raise DeclCertError(f"declaration bundle folder {d} is inside the checkout {c}; bundles live outside it")
    return d


def write_bundle(store: Path, checkout: Path, header: Mapping[str, object], facts: Mapping[Name, Facts],
                 keys: Mapping[Name, str], stem: str | None = None) -> Path:
    """Write one bundle atomically (tmp, then replace) as <store>/<closure_sha256>.jsonl, or <store>/<stem>.jsonl
    (the ledger names each bundle per run, so a later run never rewrites a file the ledger recorded the sha256
    of). A stale signature beside it is removed: a bundle is signed after it is written, or not at all."""
    d = bundle_dir(checkout, store)
    closure = str(header["closure_sha256"])
    for h in (closure, stem if stem is not None else closure):
        if len(h) != 64 or any(ch not in "0123456789abcdef" for ch in h):
            raise DeclCertError(f"closure_sha256 or file stem {h!r} is not a sha256")
    closure = stem if stem is not None else closure
    groups: dict[str, list[Name]] = {}
    for n, k in keys.items():
        groups.setdefault(k, []).append(n)
    deps_of: dict[str, list[str]] = {}
    for k, ms in groups.items():
        inside = set(ms)
        deps_of[k] = sorted({keys[x] for m in ms for x in facts[m].deps if x not in inside} - {k})
    lines = [canonical({**header, "schema": SCHEMA, "facts": FACTS, "decl_count": len(keys)})]
    for n in sorted(keys, key=lambda n: (dotted(n), json.dumps(n))):
        f = facts[n]
        lines.append(canonical({"name": list(n), "kind": f.kind, "type_hash": f.type_hash,
                                "value_hash": f.value_hash, "deps": deps_of[keys[n]], "key": keys[n]}))
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"{closure}.jsonl"
    tmp = d / f".{closure}.jsonl.tmp{os.getpid()}"
    tmp.write_bytes(b"\n".join(lines) + b"\n")
    sign.sig_path(path).unlink(missing_ok=True)
    tmp.replace(path)
    return path


def check_bundle(path: Path) -> tuple[Json, dict[str, set[str]]] | str:
    """Parse a bundle and recompute every key from its lines: (header, key -> dotted names), or the reason it
    does not hold."""
    try:
        raw = path.read_bytes().splitlines()
        header: Json = json.loads(raw[0])
        rows: list[Json] = [json.loads(x) for x in raw[1:] if x.strip()]
    except (OSError, ValueError, IndexError) as e:
        return f"unreadable: {type(e).__name__}: {e}"
    if header.get("schema") != SCHEMA:
        return f"schema {header.get('schema')!r}, not {SCHEMA}"
    tc, pins = header.get("toolchain"), header.get("pins")
    if not isinstance(tc, str) or not isinstance(pins, dict) or any(p not in pins for p in PIN_NAMES):
        return "header has no toolchain or pins"
    pin_map = {str(k): str(v) for k, v in cast(dict[str, object], pins).items()}
    pol = header.get("policy")
    if pol is not None and not isinstance(pol, str):
        return "header policy is not a string"
    if header.get("decl_count") != len(rows):
        return f"header counts {header.get('decl_count')} declarations, the bundle has {len(rows)}"
    groups: dict[str, list[Json]] = {}
    for r in rows:
        groups.setdefault(str(r.get("key")), []).append(r)
    seen: set[str] = set()
    out: dict[str, set[str]] = {}
    for k, rs in groups.items():
        deps = rs[0].get("deps")
        if not isinstance(deps, list) or any(r.get("deps") != deps for r in rs):
            return f"members of node {k[:12]} disagree on their dependencies"
        dep_keys = [str(x) for x in cast(list[object], deps)]
        missing = [x for x in dep_keys if x not in groups]
        if missing:
            return f"dependency key {missing[0][:12]} of node {k[:12]} is not in the bundle"
        mem: list[tuple[Name, str, str, str]] = []
        for r in rs:
            nm = r.get("name")
            if not isinstance(nm, list) or not nm:
                return f"line without a name in node {k[:12]}"
            n: Name = tuple(cast(list[str | int], nm))
            if dotted(n) in seen:
                return f"declaration {dotted(n)} listed twice"
            seen.add(dotted(n))
            mem.append((n, str(r.get("kind")), str(r.get("type_hash")), str(r.get("value_hash"))))
        if node_key(mem, tc, pin_map, dep_keys, pol) != k:
            return f"key of {dotted(mem[0][0])} does not recompute from its fields and dependency keys"
        out[k] = {dotted(m[0]) for m in mem}
    return header, out


def facts_problem(header: Mapping[str, object]) -> str | None:
    """None if the bundle's hashes cover what today's cover, else why its keys certify nothing today."""
    got = header.get("facts")
    return None if got == FACTS else f"its hashes follow {got or 'an earlier scheme'}, not {FACTS}"


@dataclass
class Index:
    """Declarations certified by the bundles that hold: key -> dotted names."""
    by_key: dict[str, set[str]] = field(default_factory=dict[str, set[str]])
    bundles: list[Path] = field(default_factory=list[Path])
    ignored: list[tuple[Path, str]] = field(default_factory=list[tuple[Path, str]])

    @classmethod
    def load(cls, paths: Iterable[Path], root: Path, run: str | None = None,
             require_signature: bool = True) -> Index:
        """Load bundles whose signature verifies against root/keys/allowed_signers (namespace
        custodes.declcert/1) and whose keys recompute; with `run`, only bundles written in that run.

        `require_signature=False` is for the Library Builder's unsigned measurement mode only: a bundle with
        no signature file is then loaded (one whose signature exists and fails is still ignored). A release
        (release_cone) never passes it."""
        ix = cls()
        for p in paths:
            v = sign.verify(p, root, KIND)
            unsigned_ok = not require_signature and not Path(str(p) + ".sig").exists()
            if not v.ok and not unsigned_ok:
                ix.ignored.append((p, v.reason))
                continue
            got = check_bundle(p)
            if isinstance(got, str):
                ix.ignored.append((p, f"inconsistent: {got}"))
                continue
            header, keys = got
            if (old := facts_problem(header)) is not None:
                ix.ignored.append((p, old))
                continue
            if run is not None and header.get("run") != run:
                ix.ignored.append((p, f"written in another run (run {header.get('run')!r}, not this run "
                                      f"{run!r}); a release run certifies only what it checked itself"))
                continue
            for k, names in keys.items():
                ix.by_key.setdefault(k, set()).update(names)
            ix.bundles.append(p)
        return ix

    @classmethod
    def load_store(cls, checkout: Path, root: Path, store: Path | None = None, run: str | None = None,
                   require_signature: bool = True) -> Index:
        """Every bundle under the store (refused if inside the checkout)."""
        d = bundle_dir(checkout, store)
        return cls.load(sorted(d.glob("*.jsonl")) if d.is_dir() else [], root, run, require_signature)

    def certified(self, name: Name | str, key: str) -> bool:
        return (name if isinstance(name, str) else dotted(name)) in self.by_key.get(key, set())


def release_findings(cones: Sequence[tuple[str, Mapping[Name, str]]], index: Index) -> tuple[list[str], str]:
    """Findings of a release check over the units' imported cones (label, name -> key as computed in this
    run), and a summary note."""
    out: list[str] = []
    for p, why in index.ignored:
        if why.startswith("signature"):
            out.append(f"release: declaration bundle not signed: {p.name}: {why}")
        else:
            out.append(f"release: declaration bundle ignored: {p.name}: {why}")
    total = 0
    missing: list[str] = []
    for label, cone in cones:
        for n in sorted(cone, key=lambda n: (dotted(n), json.dumps(n))):
            total += 1
            if not index.certified(n, cone[n]):
                missing.append(f"{dotted(n)} ({label})" if len(cones) > 1 else dotted(n))
    if missing:
        out.append(f"release: imported declarations not certified: {len(missing)} of {total}, e.g. {missing[0]}")
    return out, f"imported declarations certified: {total - len(missing)} of {total}, by {len(index.bundles)} bundle(s)"
