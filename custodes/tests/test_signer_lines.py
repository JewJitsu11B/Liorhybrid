"""One plain form of a line in keys/allowed_signers (v0.1.9.1, plan items 3 and 4).

ssh-keygen reads more than one form of a line: principals in quotes, lists, patterns, tabs, further options. Until
v0.1.9.1 the release checks split a line at its blanks, so a second line `"release@author" ... <another key>` was one
more principal for ssh-keygen and none for them: a receipt signed by that other key was accepted beside an untouched,
pinned release line. Now one reader (release_pin.signer_lines) takes one plain form and refuses the whole file for
anything else, the key inside the signature must be the pinned one, and the publish gate reads the same pin.

Every key here is a throwaway key in a pytest temp folder; the pin is a file there too."""
from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "python"))
from custodes_cert import release_pin, runner, sign  # noqa: E402
from tests import test_release_publish_gate as gate  # noqa: E402
from tests.test_release_pin import NS, PIN_ENV, World, keygen, lf, pub  # noqa: E402

pytestmark = pytest.mark.skipif(shutil.which("ssh-keygen") is None, reason="no ssh-keygen")
PLAIN = "allowed_signers is not in the plain form: "      # release_pin.R_SIGNERS
OTHER_KEY = "release receipt not signed by the pinned key: "      # release_pin.R_OTHER_KEY
OPT = f'namespaces="{NS}"'

# a further line that is not in the plain form; {k} is the type and the base64 of a key that is not the release key
NOT_PLAIN: dict[str, str] = {
    "quoted": f'"release@author" {OPT} {{k}}',
    "quoted list": f'"release@author,x@test" {OPT} {{k}}',
    "list, release first": f"release@author,x@test {OPT} {{k}}",
    "list, release last": f"x@test,release@author {OPT} {{k}}",
    "pattern *": f"* {OPT} {{k}}",
    "pattern release@*": f"release@* {OPT} {{k}}",
    "pattern with ?": f"releas?@author {OPT} {{k}}",
    "negated pattern": f"!x@test,release@author {OPT} {{k}}",
    "tabs": f"release@author\t{OPT}\t{{k}}",
    "two blanks": f"release@author  {OPT} {{k}}",
    "blank before": f" release@author {OPT} {{k}}",
    "blank behind": f"x@test {OPT} {{k}} ",
    "comment behind": f"x@test {OPT} {{k}} a comment",
    "no namespaces": "x@test {k}",
    "empty namespaces": 'x@test namespaces="" {k}',
    "namespace pattern": 'x@test namespaces="custodes.*" {k}',
    "option in capitals": f'x@test NAMESPACES="{NS}" {{k}}',
    "a second option": f'x@test {OPT},valid-after="20200101" {{k}}',
    "certificate authority": f"x@test cert-authority,{OPT} {{k}}",
    "option runs into the key type": f"x@test {OPT}{{k}}",
    "no key": f"x@test {OPT} ssh-ed25519",
    "key is not base64": f"x@test {OPT} ssh-ed25519 AAAA!!!!",
    "key of another type": f"x@test {OPT} ssh-rsa AAAAC3NzaC1lZDI1NTE5",
    "unknown key type": f"x@test {OPT} ssh-new AAAAB3NzaC1uZXc=",
    "carriage return": f"x@test {OPT} {{k}}\r",
    "line end that only Python knows": f"# note\x0crelease@author {OPT} {{k}}",
    "comment behind a blank": " # note",
    "a line of blanks": "  ",
    "a letter beyond ASCII": "# caf\u00e9",
    "byte order mark": f"\ufeffx@test {OPT} {{k}}",
    "a zero byte": "# a\x00b",
    "one word": "release@author",
}


def with_line(root: Path, line: str) -> None:
    p = root / "keys" / "allowed_signers"
    p.write_bytes(p.read_bytes() + (line + "\n").encode())


@pytest.fixture
def w(tmp_path: Path) -> World:
    """A checkout whose release line holds the pinned key."""
    w = World(tmp_path)
    w.write_pin(lf(w.k["release"]) + "\n")
    os.environ[PIN_ENV] = str(w.pin)       # restored by conftest's monkeypatch
    return w


@pytest.mark.parametrize("form", NOT_PLAIN)
def test_a_line_in_another_form_refuses_the_file(w: World, form: str) -> None:
    """Whoever signed: the file is refused for the release key's own receipt and for the other key's."""
    good, other = w.receipt("good", "release"), w.receipt("other", "attacker")
    assert runner.release_receipt_problem(good, w.root) is None
    with_line(w.root, NOT_PLAIN[form].replace("{k}", pub(w.k["attacker"])))
    got = [runner.release_receipt_problem(p, w.root) for p in (good, other)]
    assert all(str(g).startswith((PLAIN + "keys/allowed_signers line 3 ", PLAIN + "keys/allowed_signers line 3: "))
               for g in got), got
    pin = release_pin.problem(w.root)
    assert pin is not None and f"{pin[0]}: {pin[1]}" == got[0]


def test_the_plain_form_is_read(w: World) -> None:
    p = w.root / "keys" / "allowed_signers"
    p.write_bytes(b"# a comment\n\n" + p.read_bytes().rstrip(b"\n"))      # no line end behind the last line either
    lines = release_pin.signer_lines(w.root)
    assert [(x.principal, x.namespaces) for x in lines] == [
        ("battery@test", frozenset(NS.split(","))), ("release@author", frozenset(NS.split(",")))]
    assert [f"{x.key_type} {x.key}" for x in lines] == [pub(w.k["battery"]), pub(w.k["release"])]
    assert runner.release_receipt_problem(w.receipt("good", "release"), w.root) is None


@pytest.mark.skipif(not (REPO / "keys" / "allowed_signers").is_file(), reason="signing not enabled in this checkout")
def test_the_committed_file_is_in_the_plain_form() -> None:
    names = [x.principal for x in release_pin.signer_lines(REPO)]
    assert names.count("release@author") == 1 and len(names) == len(set(names))


def test_a_second_plain_release_line_is_refused(w: World) -> None:
    with_line(w.root, f'release@author {OPT} {pub(w.k["attacker"])}')
    got = runner.release_receipt_problem(w.receipt("other", "attacker"), w.root)
    assert str(got).startswith(f"{runner.R_RELEASE_SIGNER}: keys/allowed_signers names release@author on 2 lines")


def test_the_key_in_the_signature_must_be_the_pinned_one(w: World, monkeypatch: pytest.MonkeyPatch) -> None:
    """keys/allowed_signers is exchanged after the pin check and before the signature check: principal, signer field
    and signature are in order, and only the key inside the signature tells."""
    real = release_pin.problem

    def then_exchanged(root: Path, env: object = None) -> tuple[str, str] | None:
        out = real(root)
        w.signers("attacker")
        return out
    monkeypatch.setattr(release_pin, "problem", then_exchanged)
    got = runner.release_receipt_problem(w.receipt("other", "attacker"), w.root)
    assert str(got).startswith(OTHER_KEY), got


@pytest.mark.parametrize("kind", ["ed25519", "rsa", "ecdsa"])
def test_the_fingerprint_in_a_signature_is_the_signing_key(tmp_path: Path, kind: str) -> None:
    key, f = tmp_path / "throwaway", tmp_path / "f"
    keygen(key, kind)
    f.write_bytes(b"x")
    data = sign.sign(f, key, "receipt").read_bytes()
    want = lf(key).split()[1]
    assert release_pin.signature_fingerprint(data) == want
    assert release_pin.signature_fingerprint(data.replace(b"\n", b"\r\n")) == want
    for bad in (b"", data[:-20], b"x" + data, data + data, data.replace(b"U1NIU0lH", b"U1NIU0lI"), data[:80]):
        with pytest.raises(ValueError):
            release_pin.signature_fingerprint(bad)


# ------------------------------------------------------------------------------------------- the publish gate

def release_line_of(g: gate.World, key: Path) -> None:
    """The release line names `key`, in the tag's commit."""
    p = g.root / "keys" / "allowed_signers"
    rest = [ln for ln in p.read_text(encoding="utf-8").splitlines() if not ln.startswith("release@author ")]
    p.write_text("\n".join([*rest, f"release@author {OPT} {pub(key)}"]) + "\n", encoding="utf-8")
    commit(g)


def commit(g: gate.World) -> None:
    gate.git(g.root, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-q", "-a", "-m", "signers")
    g.commit = gate.git(g.root, "rev-parse", "HEAD")


@pytest.fixture
def g(tmp_path: Path) -> gate.World:
    return gate.World(tmp_path)      # it pins its release key


def test_publish_refuses_another_key_on_the_release_line(g: gate.World, tmp_path: Path) -> None:
    assert g.problems() == []
    key, _ = gate.keygen(tmp_path, "other")
    release_line_of(g, key)
    g.write(key=key)
    probs = g.problems()
    assert len(probs) == 1 and probs[0].startswith("receipt: release key differs from the pinned fingerprint: "), probs
    r = g.cli()
    assert r.returncode == 2 and r.stderr.startswith("REFUSE publish refused: receipt: release key differs "), r


def test_publish_without_a_pin_is_refused(g: gate.World) -> None:
    os.environ[PIN_ENV] = str(g.rel / "absent.fpr")
    probs = g.problems()
    assert len(probs) == 1 and probs[0].startswith("receipt: release key fingerprint pin missing: "), probs


@pytest.mark.parametrize("form", ["quoted", "list, release last", "pattern release@*", "blank behind"])
def test_publish_refuses_a_line_in_another_form(g: gate.World, tmp_path: Path, form: str) -> None:
    key, _ = gate.keygen(tmp_path, "other")
    with_line(g.root, NOT_PLAIN[form].replace("{k}", pub(key)))
    commit(g)
    for signer in (g.release_key, key):
        g.write(key=signer)
        probs = g.problems()
        assert probs and probs[0].startswith("receipt: " + PLAIN), probs


def test_publish_compares_the_key_in_the_signature(g: gate.World, tmp_path: Path,
                                                   monkeypatch: pytest.MonkeyPatch) -> None:
    key, _ = gate.keygen(tmp_path, "other")
    real = release_pin.problem

    def then_exchanged(root: Path, env: object = None) -> tuple[str, str] | None:
        out = real(root)
        release_line_of(g, key)
        return out
    release_line_of(g, g.release_key)
    g.write(key=key)
    monkeypatch.setattr(release_pin, "problem", then_exchanged)
    probs = g.problems()
    assert any(p.startswith("receipt: " + OTHER_KEY) for p in probs), probs
