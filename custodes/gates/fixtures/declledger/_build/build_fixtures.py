#!/usr/bin/env python3
"""Write the DECLLEDGER G0 cases (gates/fixtures/declledger/<case>/case.toml and expect).

    python gates/fixtures/declledger/_build/build_fixtures.py

Every case shares one small closure: f (a definition), g (a theorem using f), k (a theorem using g) and h (a
theorem with no dependency). Keys, ledgers and pins are made per run by gates/declledger_check.py in a temporary
folder; nothing here holds a key."""
from __future__ import annotations

from pathlib import Path

HERE = Path(__file__).resolve().parent.parent

CLOSURE = """
[[certified]]
name = "f"
kind = "def"
type_hash = "a1"
value_hash = "b1"
deps = []

[[certified]]
name = "g"
kind = "thm"
type_hash = "a2"
value_hash = "b2"
deps = ["f"]

[[certified]]
name = "k"
kind = "thm"
type_hash = "a3"
value_hash = "b3"
deps = ["g"]

[[certified]]
name = "h"
kind = "thm"
type_hash = "a4"
value_hash = "b4"
deps = []
"""

ALL = 'reuse = ["f", "g", "k", "h"]'

# name: (comment, [case] body, extra toml after the closure, expect lines)
CASES: dict[str, tuple[str, str, str, list[str]]] = {
    "pass_reuse_all": ("A good ledger, nothing changed: every declaration is reused by key.",
                       ALL, "", ["pass", "4 node(s) reusable, 0 to check in full"]),
    "fail_forged_head": ("A forged certificate: the signed head edited after signing.",
                         ALL + '\ntamper = "head_sig"', "", ["fail", "ledger refused: ledger head signature invalid"]),
    "fail_unknown_key": ("A certificate signed by a key keys/allowed_signers does not list.",
                         ALL + '\ntamper = "unknown_key"', "", ["fail", "ledger head signature invalid"]),
    "fail_type_changed": ("A key mismatch after a declaration's type changed: it must be re-checked.",
                          'reuse = ["g"]', '\n[[changed]]\nname = "g"\ntype_hash = "a2-changed"\n',
                          ["fail", "g is not reusable: not certified"]),
    "fail_dep_value_changed": ("A dependency's value changed while the dependent's text did not: the dependent's "
                               "key changes through the chain and it must be re-checked.",
                               'reuse = ["g"]', '\n[[changed]]\nname = "f"\nvalue_hash = "b1-changed"\n',
                               ["fail", "g is not reusable: not certified"]),
    "fail_dependency_after_dependent": ("A dependency certified out of order (on a later line than its dependent).",
                                        'reuse = ["g"]\norder = "dependent_first"', "",
                                        ["fail", "g is not reusable: dependency certified out of order"]),
    "fail_dependency_never_certified": ("A dependent certified while its dependency never was.",
                                        'reuse = ["g"]\norder = "dependent_only"', "",
                                        ["fail", "g is not reusable: dependency certified out of order"]),
    "fail_entry_altered": ("An altered ledger entry: the revocation of h rewritten to name no real key.",
                           ALL + '\nrevoke = ["h"]\ntamper = "entry_edit"', "",
                           ["fail", "ledger refused: ledger entry altered"]),
    "fail_truncated": ("A truncated chain: the line revoking h cut off, so h would look alive again.",
                       'reuse = ["h"]\nrevoke = ["h"]\ntamper = "truncate"', "",
                       ["fail", "ledger refused: ledger truncated"]),
    "fail_foreign_rebuild": ("The chain truncated, rebuilt and re-signed under a foreign key (pin rewritten too).",
                             'reuse = ["f"]\ntamper = "foreign_rebuild"', "",
                             ["fail", "ledger refused: ledger head signature invalid"]),
    "fail_cert_file_hash": ("An entry whose certificate file no longer hashes to what the ledger recorded.",
                            ALL + '\ntamper = "cert_file"', "", ["fail", "ledger: ledger certificate hash mismatch"]),
    "fail_policy_widened": ("The permitted axioms widened: no old certificate may be reused.",
                            ALL + '\npolicy_after = "wider"', "", ["fail", "f is not reusable: not certified",
                                                                   "h is not reusable: not certified"]),
    "fail_policy_soft": ("nanoda's unpermitted_axiom_hard_error turned off: no old certificate may be reused.",
                         ALL + '\npolicy_after = "soft"', "", ["fail", "h is not reusable: not certified"]),
    "fail_revoked": ("One certificate revoked: it and its dependents must be re-checked.",
                     'reuse = ["f", "g", "k"]\nrevoke = ["f"]', "",
                     ["fail", "f is not reusable: revoked (planted: kernel bug found later)",
                      "g is not reusable: dependency", "k is not reusable: dependency"]),
    "pass_revoked_nothing_else": ("One certificate revoked: nothing outside its dependents is re-checked.",
                                  'reuse = ["h"]\nexpect_miss = ["f", "g", "k"]\nrevoke = ["f"]', "",
                                  ["pass", "1 node(s) reusable, 3 to check in full"]),
    "fail_rollback": ("An older signed ledger restored after a later revocation (resurrection): refused.",
                      ALL + '\nhistory = "rollback"', "", ["fail", "ledger refused: ledger rolled back"]),
    "fail_fork": ("A fork: the same counter with a different head (f revoked in one branch, h in the other).",
                  'reuse = ["f", "g", "k"]\nhistory = "fork"', "",
                  ["fail", "ledger refused: ledger forked"]),
    "pass_ahead_of_checkpoint": ("A ledger one append ahead of its checkpoint (a normal append): accepted.",
                                 'reuse = ["h"]\nhistory = "ahead"', "", ["pass", "head counter 2"]),
    "fail_uncertified_axiom": ("An uncertified theorem turned into an axiom: refused.",
                               'kind = "axioms"\nrewrite = "uncertified"', "",
                               ["fail", "uncertified theorem turned into an axiom"]),
    "fail_definition_axiom": ("A definition turned into an axiom: refused.", 'kind = "axioms"\nrewrite = "definition"',
                              "", ["fail", "definition turned into an axiom"]),
    "pass_certified_axiom": ("A certified theorem turned into an axiom of the same type: accepted.",
                             'kind = "axioms"\nrewrite = "certified"', "",
                             ["pass", "1 certified theorem(s) accepted as temporary axioms"]),
    "fail_stale_certificate": ("N2: a stale certificate, keyed without the changed dependency: the incremental "
                               "verdicts differ from a cold run's, which must be refused.",
                               'kind = "equality"\nkey_fn = "omit_deps"',
                               '\n[[changed]]\nname = "f"\nvalue_hash = "b1-changed"\n\n[[changed]]\nname = "g"\n'
                               'valid = false\n',
                               ["fail", "incremental differs from cold: g: incremental PASS, cold FAIL"]),
    "pass_incremental_equals_cold": ("N2: the same edit with the real (chained) key: incremental equals cold.",
                                     'kind = "equality"\nkey_fn = "real"',
                                     '\n[[changed]]\nname = "f"\nvalue_hash = "b1-changed"\n\n[[changed]]\n'
                                     'name = "g"\nvalid = false\n', ["pass", "4 declarations; 1 reused, 3 checked"]),
}


def main() -> None:
    for name, (comment, case, extra, expect) in CASES.items():
        d = HERE / name
        d.mkdir(exist_ok=True)
        (d / "case.toml").write_text(f"# {comment}\n[case]\n{case}\n{CLOSURE}{extra}", encoding="utf-8")
        (d / "expect").write_text("\n".join(expect) + "\n", encoding="utf-8")
    print(f"{len(CASES)} cases written under {HERE}")


if __name__ == "__main__":
    main()
