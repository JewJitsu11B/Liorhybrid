"""Cadabra side of the independent tensor-identity check. Runs ONLY under tools/independent/cadabra/run.sh
(the system python3.12 with the Ubuntu cadabra2 module, started with `env -i` and `python -I`).

Reads one JSON request on stdin, writes one JSON reply on stdout. Never reads repo files and never imports
anything from the repo: the claims arrive as data from tools/independent/cadabra_tensors.py (the 3.14t
side), which also decides what each answer means.

Request: {"claims": [Claim, ...]}
  Claim: {"id": str,
          "decl": [[property, pattern] | [property, pattern, argument], ...],
          "checks": [{"label": str, "ex": str, "steps": [[algorithm] | [algorithm, argument], ...]}, ...]}
  Each claim runs in a fresh Cadabra scope (an index set declared for one claim must not leak into the next).
  property  in DECLS: the Cadabra property attached to `pattern`, with `argument` as its parameters;
  algorithm in STEPS: applied in order to the expression `ex`; "evaluate" takes its component rules as
  argument and runs with rhsonly=True.
Reply: {"claims": [{"id", "checks": [{"label", "form", "zero", "seconds"}], "error"}],
        "module": path of the imported cadabra2 module, "peak_rss_kb": int}
  `form` is Cadabra's input_form of the final expression with whitespace collapsed; `zero` is form == "0".
"""
from __future__ import annotations

import importlib
import json
import os
import resource
import sys
import time
from typing import Any, Callable, Protocol, TypedDict


# ---------------------------------------------------------------- the Cadabra API used here, typed
# cadabra2 ships no type information. This Protocol states the part of its API this file uses; the module
# crosses the boundary as Any once, in load().

class Expr(Protocol):
    def input_form(self) -> str: ...


class Cadabra(Protocol):
    __file__: str

    def Ex(self, s: str) -> Expr: ...
    def create_scope(self) -> object: ...


Algorithm = Callable[..., object]


class Check(TypedDict):
    label: str
    ex: str
    steps: list[list[str]]


class Claim(TypedDict):
    id: str
    decl: list[list[str]]
    checks: list[Check]


# Cadabra properties a claim may declare, and algorithms it may apply. Anything else is refused, so a
# request cannot run arbitrary code through getattr.
DECLS = ("Indices", "Coordinate", "Integer", "KroneckerDelta", "EpsilonTensor", "AntiSymmetric",
         "Symmetric")
STEPS = ("substitute", "evaluate", "eliminate_kronecker", "canonicalise", "rename_dummies", "collect_terms",
         "distribute", "sort_product", "epsilon_to_delta", "expand_power")

SYMPY_DIR = os.environ.get("CADABRA_SYMPY", "")


def load() -> tuple[Cadabra, dict[str, Algorithm]]:
    # the Ubuntu package installs the module here, outside any site directory python -I would search
    sys.path[:0] = ["/usr/lib/python3/dist-packages"] + ([SYMPY_DIR] if SYMPY_DIR else [])
    # Cadabra imports sympy only inside evaluate: without this check a missing sympy surfaces per claim
    try:
        importlib.import_module("sympy")
    except ImportError as e:
        raise RuntimeError(f"sympy does not import (CADABRA_SYMPY={SYMPY_DIR!r}): {e}") from e
    mod: Any = importlib.import_module("cadabra2")      # untyped: the Cadabra boundary
    cdb: Cadabra = mod
    funcs: dict[str, Algorithm] = {name: getattr(mod, name) for name in DECLS + STEPS}
    return cdb, funcs


def form(e: Expr) -> str:
    return " ".join(e.input_form().split())


def run_claim(cdb: Cadabra, funcs: dict[str, Algorithm], claim: Claim) -> dict[str, object]:
    # Cadabra algorithms find their kernel as the global __cdbkernel__ of the calling module
    globals()["__cdbkernel__"] = cdb.create_scope()
    checks: list[dict[str, object]] = []
    out: dict[str, object] = {"id": claim["id"], "checks": checks, "error": None}
    where = "declarations"
    try:
        for d in claim["decl"]:
            if d[0] not in DECLS:
                raise ValueError(f"property {d[0]!r} is not allowed")
            if len(d) == 2:
                funcs[d[0]](cdb.Ex(d[1]))
            else:
                funcs[d[0]](cdb.Ex(d[1]), cdb.Ex(d[2]))
        for c in claim["checks"]:
            where = c["label"]
            t = time.time()
            ex = cdb.Ex(c["ex"])
            for st in c["steps"]:
                if st[0] not in STEPS:
                    raise ValueError(f"algorithm {st[0]!r} is not allowed")
                if st[0] == "evaluate":
                    funcs["evaluate"](ex, cdb.Ex(st[1]), rhsonly=True)
                elif len(st) == 2:
                    funcs[st[0]](ex, cdb.Ex(st[1]))
                else:
                    funcs[st[0]](ex)
            f = form(ex)
            checks.append({"label": c["label"], "form": f[:2000], "zero": f == "0",
                           "seconds": round(time.time() - t, 3)})
    except Exception as e:  # reported; the 3.14t side counts it as disagreement
        out["error"] = f"{where}: {type(e).__name__}: {e}"
    return out


def main() -> None:
    req: dict[str, list[Claim]] = json.load(sys.stdin)
    reply: dict[str, object] = {}
    try:
        cdb, funcs = load()
        reply["module"] = cdb.__file__
        reply["claims"] = [run_claim(cdb, funcs, c) for c in req["claims"]]
        reply["error"] = None
    except Exception as e:
        reply["error"] = f"{type(e).__name__}: {e}"
        reply.setdefault("claims", [])
    reply["peak_rss_kb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    json.dump(reply, sys.stdout)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
