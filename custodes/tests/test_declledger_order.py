"""Order independence and precedence of the declaration ledger (STRUCTURES_PLAN S1, "Stateful components").

Three properties are kept apart. Order independence: independent certifications commute, so the key-to-certificate
map (key -> the recorded certificate file and its sha256) and the live set do not depend on the order lines
arrive in. Sufficiency: that map is all a lookup needs; it is lossy with respect to history (it forgets when and in
which order). Auditability: the hash chain is the authenticated history, and it is path-dependent by design, so
two orders give two different chains.

Property test: from a fixed recorded seed, a random closure (a DAG with one block of two members) is certified in
two different valid dependency orders, each on a fresh ledger, one certificate file per node, written from the
node's own content only. The maps must be equal, the chains must differ. A revocation inside each order (at a
different position) must leave the same live set.

Precedence: a revocation of a key dominates every certification of that key, in whatever order the two lines
arrive (revoke then certify, certify then revoke): the key is dead in both, and only a NEW key, from changed
content, can be certified and live.

Sabotage: a key that depends on insertion order (the chain position folded into node_key), and "the last line
wins" for certify versus revoke. Each must make its test fail.

With CUSTODES_S1_REPORT set, the orders tried and the results are written there as JSON. Throwaway keys only."""
from __future__ import annotations

import json
import os
import random
import shutil
import subprocess
import sys
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "python"))
from gates import g3_replay as g3  # noqa: E402
from custodes_cert import decide, declcert, declledger as dl  # noqa: E402

pytestmark = pytest.mark.skipif(shutil.which("ssh-keygen") is None, reason="no ssh-keygen")
SEED = int(os.environ.get("CUSTODES_S1_SEED", "20261218"))
TC = "leanprover/lean4:v4.35.0"
PINS = {p: str(i) * 64 for i, p in enumerate(declcert.PIN_NAMES, 1)}
Name = declcert.Name
F = declcert.Facts


def random_closure(rng: random.Random, n: int = 14) -> dict[Name, declcert.Facts]:
    """n declarations d0..d(n-1); each depends on up to three earlier ones; d3 and d4 form one block (an inductive
    and its constructor, one node)."""
    out: dict[Name, declcert.Facts] = {}
    for i in range(n):
        deps = frozenset((f"d{j}",) for j in rng.sample(range(i), min(i, rng.randint(0, 3))))
        block = frozenset({("d3",), ("d4",)}) if i in (3, 4) else frozenset({(f"d{i}",)})
        kind = "inductive" if i == 3 else "ctor" if i == 4 else rng.choice(["def", "thm"])
        out[(f"d{i}",)] = F(kind, f"t{i}", f"v{i}", block, deps - {("d3",), ("d4",)} if i in (3, 4) else deps)
    return out


def random_topo(facts: Mapping[Name, declcert.Facts], rng: random.Random) -> list[Name]:
    """A valid dependency order (every declaration after its dependencies), ties broken at random."""
    left = dict(facts)
    done: set[Name] = set()
    order: list[Name] = []
    while left:
        ready = sorted((n for n, f in left.items() if f.deps <= done), key=json.dumps)
        n = rng.choice(ready)
        order.append(n)
        done.add(n)
        del left[n]
    return order


@dataclass
class World:
    key: Path
    root: Path
    alex: Path
    pin: Path

    @property
    def store(self) -> Path:
        return self.alex / "ledger"

    def open(self, monkeypatch: pytest.MonkeyPatch) -> dl.Ledger:
        monkeypatch.setenv(dl.PIN_ENV, str(self.pin))
        return dl.open_ledger(self.store, self.root, dl.checkpoints(self.store, self.root))

    def append(self, entries: list[dict[str, object]], monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv(dl.PIN_ENV, str(self.pin))
        dl.append(self.store, self.root, self.root, entries, self.key)

    def cert_file(self, key: str, doc: Mapping[str, object]) -> dict[str, object]:
        """The node's certificate file, written from the node's content only, named by its key."""
        p = self.alex / "decls" / f"{key}.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(doc, sort_keys=True, separators=(",", ":")) + "\n", encoding="utf-8")
        return {"op": "batch", "file": f"decls/{key}.json", "cert": dl.sha256_file(p)}


@pytest.fixture
def keypair(tmp_path: Path) -> tuple[Path, Path]:
    key = tmp_path / "k" / "s1"
    key.parent.mkdir()
    subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", "s1", "-f", str(key)], check=True,
                   capture_output=True, stdin=subprocess.DEVNULL)
    root = tmp_path / "root"
    (root / "keys").mkdir(parents=True)
    pub = key.with_suffix(".pub").read_text(encoding="utf-8").strip()
    (root / "keys" / "allowed_signers").write_text(f's1@test namespaces="custodes.declcert/1" {pub}\n',
                                                    encoding="utf-8")
    return key, root


def world(tmp: Path, keypair: tuple[Path, Path], label: str) -> World:
    return World(keypair[0], keypair[1], tmp / label / "alex", tmp / label / "pin" / "p.pin")


def certify_in_order(w: World, facts: Mapping[Name, declcert.Facts], order: list[Name], revoke: Name,
                     revoke_after: int, monkeypatch: pytest.MonkeyPatch) -> tuple[dict[str, tuple[str, str]],
                                                                                   set[str], list[str], str]:
    """Insert `facts` in `order` (the dict's insertion order is what compute_keys walks), certify node by node in
    that order, one append per node, and revoke `revoke` after `revoke_after` appends. Returns the key-to-certificate
    map, the live set, the order of keys as certified, and the chain's head line hash."""
    ordered = {n: facts[n] for n in order}
    keys = declcert.compute_keys(ordered, TC, PINS, "s1-policy")
    seen: list[str] = []
    rkey = keys[revoke]
    for i, n in enumerate(order):
        k = keys[n]
        if k in seen:                                 # the second member of a block: same node, already certified
            continue
        f = facts[n]
        doc = {"key": k, "members": sorted([list(m), facts[m].kind, facts[m].type_hash, facts[m].value_hash]
                                           for m in f.block if m in facts),
               "deps": sorted({keys[d] for d in f.deps})}
        w.append([w.cert_file(k, doc), {"op": "cert", "key": k, "b": "last"}], monkeypatch)
        seen.append(k)
        if i == revoke_after:
            w.append([{"op": "revoke", "key": rkey, "reason": "planted: kernel bug found later"}], monkeypatch)
    if revoke_after >= len(order):
        w.append([{"op": "revoke", "key": rkey, "reason": "planted: kernel bug found later"}], monkeypatch)
    lg = w.open(monkeypatch)
    cmap = {k: lg.batches[b] for k, (_, b) in lg.certs.items()}
    live = {k for k in lg.certs if lg.alive(k)}
    return cmap, live, seen, lg.head.last


def order_property(tmp: Path, keypair: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch,
                   seed: int = SEED) -> dict[str, object]:
    rng = random.Random(seed)
    facts = random_closure(rng)
    a = random_topo(facts, rng)
    b = a
    while b == a:
        b = random_topo(facts, rng)
    revoke = rng.choice(sorted(facts, key=json.dumps))
    ma, la, sa, ha = certify_in_order(world(tmp, keypair, "A"), facts, a, revoke, 2, monkeypatch)
    mb, lb, sb, hb = certify_in_order(world(tmp, keypair, "B"), facts, b, revoke, len(b), monkeypatch)
    return {"seed": seed, "declarations": len(facts), "order_a": [".".join(map(str, n)) for n in a],
            "order_b": [".".join(map(str, n)) for n in b], "revoked": ".".join(map(str, revoke)),
            "map_equal": ma == mb, "map_size": len(ma), "live_equal": la == lb, "live": len(la),
            "chain_differs": ha != hb and sa != sb}


def test_certification_order_does_not_change_the_map(tmp_path: Path, keypair: tuple[Path, Path],
                                                     monkeypatch: pytest.MonkeyPatch) -> None:
    r = order_property(tmp_path, keypair, monkeypatch)
    if os.environ.get("CUSTODES_S1_REPORT"):
        Path(os.environ["CUSTODES_S1_REPORT"]).write_text(json.dumps(r, indent=1), encoding="utf-8")
    print(json.dumps(r, indent=1))
    assert r["map_equal"] and r["live_equal"], r
    assert r["chain_differs"], r                       # the chain is path-dependent by design


def precedence(tmp: Path, keypair: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch) -> dict[str, bool]:
    """Both arrival orders of certify and revoke for one key; then a new key from changed content."""
    p: Name = ("p",)
    facts: dict[Name, declcert.Facts] = {p: F("thm", "tp", "vp", frozenset({p}), frozenset())}
    k = declcert.compute_keys(facts, TC, PINS, "s1-policy")[p]
    changed: dict[Name, declcert.Facts] = {p: F("thm", "tp", "vp-changed", frozenset({p}), frozenset())}
    k2 = declcert.compute_keys(changed, TC, PINS, "s1-policy")[p]
    out: dict[str, bool] = {}
    for label, first_revoke in (("revoke_then_certify", True), ("certify_then_revoke", False)):
        w = world(tmp, keypair, label)
        cert: list[dict[str, object]] = [w.cert_file(k, {"key": k}), {"op": "cert", "key": k, "b": "last"}]
        rev: list[dict[str, object]] = [{"op": "revoke", "key": k, "reason": "planted"}]
        for batch in ((rev, cert) if first_revoke else (cert, rev)):
            w.append(list(batch), monkeypatch)
        lg = w.open(monkeypatch)
        out[f"{label}: old key dead"] = not lg.alive(k)
        w.append([w.cert_file(k2, {"key": k2}), {"op": "cert", "key": k2, "b": "last"}], monkeypatch)
        out[f"{label}: new key live"] = w.open(monkeypatch).alive(k2)
    return out


def test_revocation_dominates_in_either_order(tmp_path: Path, keypair: tuple[Path, Path],
                                              monkeypatch: pytest.MonkeyPatch) -> None:
    r = precedence(tmp_path, keypair, monkeypatch)
    assert all(r.values()), r


# ------------------------------------------------------------------------------------------------ sabotage

def _positional_node_key(orig: Callable[..., str]) -> Callable[..., str]:
    pos = [0]

    def node_key(members: Iterable[tuple[Name, str, str, str]], toolchain: str, pins: Mapping[str, str],
                 dep_keys: Iterable[str], policy: str | None = None) -> str:
        pos[0] += 1                                    # the chain position, folded into the key
        return orig(members, toolchain, pins, [*dep_keys, f"{pos[0]:064x}"], policy)
    return node_key


def test_sabotage_order_dependent_key_is_caught(tmp_path: Path, keypair: tuple[Path, Path],
                                                monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(declcert, "node_key", _positional_node_key(declcert.node_key))
    r = order_property(tmp_path, keypair, monkeypatch)
    assert not r["map_equal"], "an order-dependent key went unnoticed"


def test_sabotage_last_line_wins_is_caught(tmp_path: Path, keypair: tuple[Path, Path],
                                           monkeypatch: pytest.MonkeyPatch) -> None:
    def alive(self: dl.Ledger, key: str) -> bool:      # the last of cert and revoke decides
        c, r = self.certs.get(key), self.revoked.get(key)
        return c is not None and (r is None or r[0] < c[0])

    monkeypatch.setattr(dl.Ledger, "alive", alive)
    r = precedence(tmp_path, keypair, monkeypatch)
    assert not all(r.values()), "last-line-wins went unnoticed"
    assert not r["revoke_then_certify: old key dead"]


def test_g3_never_recertifies_a_revoked_key() -> None:
    """The G3 side of precedence: of a passing unit with a certified key, a new one and a revoked one, custodes-decide names
    the new key alone, and G3 records the keys it names and no others."""
    h = "ab" * 32
    unit = ["N - 0 - 0", "N - 1 - 0", "N 8 1 0 0", *g3.POLICY_LINES, "D 0", f"K 0 1 0 3 3 {h} {h}", "M - 0 A", "B 0 0 1 A", "G 1 0"]
    for release in (False, True):
        a = decide.ask("append", [f"F {h} {h}", *unit], release)
        assert a.yes("append") and a.write == [0]
        assert decide.ask("append", [f"F {h} {h}", *(x.replace("N - 1", "N - 0") for x in unit)], release).write == [0, 1]
    src = Path(g3.__file__).read_text(encoding="utf-8")
    assert src.count('"op": "cert"') == 1 and '{"op": "cert", "key": c.keys[i], "b": "last"} for i in a.write' in src
