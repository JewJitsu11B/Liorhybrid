"""Sage side of the independent homology check. Runs ONLY under `tools/sage/sage.sh -python`.

Reads one JSON request on stdin, writes one JSON reply on stdout. Never reads repo files and
never imports anything from the repo: the complexes arrive as data from
tools/independent/sage_homology.py (the 3.14t side), which also does all comparing.

Request: {"id": str,
          "kind": "simplicial" | "chain",
          "facets": [[int, ...], ...]                      (simplicial)
          "degree": -1 | 1, "differentials": {"n": [[int]]} (chain; matrix of d_n, rows = target)
          "want": ["homology_ZZ", "cohomology_ZZ", "homology_GF2", "cohomology_GF2"]}
Reply:   {"id", "sage_version", "groups": {want: {deg: {"rank": r, "torsion": [..]}}},
          "seconds": {want: s}, "peak_rss_kb": int, "f_vector": [...], "error": str | null}
A Z-module is given as rank and torsion invariants; a GF(2) vector space as rank with no torsion.
Homology and cohomology are unreduced.
"""
from __future__ import annotations

import importlib
import json
import resource
import sys
import time
from typing import Any, Callable, Iterable, Literal, Mapping, Protocol, SupportsInt, TypedDict, Union


# ---------------------------------------------------------------- the Sage API used here, typed
# Sage ships no type information. These Protocols state the part of its API this file uses; the
# two Sage modules cross the boundary as Any once each, in main().

class Ring(Protocol):
    def characteristic(self) -> SupportsInt: ...


class Matrix(Protocol):
    def nrows(self) -> SupportsInt: ...


class Group(Protocol):
    """A homology group: invariants() is used over ZZ, dimension() over GF(2)."""
    def invariants(self) -> Iterable[SupportsInt]: ...
    def dimension(self) -> SupportsInt: ...


Groups = Mapping[SupportsInt, Group]     # degree -> group, as homology()/cohomology() return them


class SimplicialCx(Protocol):
    def f_vector(self) -> Iterable[SupportsInt]: ...
    def homology(self, base_ring: Ring, reduced: bool) -> Groups: ...
    def cohomology(self, base_ring: Ring, reduced: bool) -> Groups: ...


class ChainCx(Protocol):
    def homology(self) -> Groups: ...
    def dual(self) -> ChainCx: ...


class SageAll(Protocol):
    ZZ: Ring
    def GF(self, p: int) -> Ring: ...
    def matrix(self, ring: Ring, rows: int, cols: int, entries: list[list[int]]) -> Matrix: ...
    def ChainComplex(self, data: dict[int, Matrix], degree_of_differential: int, check: bool) -> ChainCx: ...
    def SimplicialComplex(self, facets: list[tuple[int, ...]]) -> SimplicialCx: ...


# ---------------------------------------------------------------- request and reply

class SimplicialRequest(TypedDict):
    id: str
    kind: Literal["simplicial"]
    facets: list[list[int]]
    want: list[str]


class ChainRequest(TypedDict):
    id: str
    kind: Literal["chain"]
    degree: int
    differentials: dict[str, list[list[int]]]
    want: list[str]


Request = Union[SimplicialRequest, ChainRequest]
GroupJSON = dict[str, Union[int, list[int]]]     # {"rank": r, "torsion": [...]}


def norm_zz(H: Group) -> GroupJSON:
    inv = [int(x) for x in H.invariants()]
    return {"rank": sum(1 for x in inv if x == 0), "torsion": sorted(x for x in inv if x > 1)}


def norm_gf2(H: Group) -> GroupJSON:
    return {"rank": int(H.dimension()), "torsion": []}


def main() -> None:
    req: Request = json.load(sys.stdin)
    groups: dict[str, dict[str, GroupJSON]] = {}
    seconds: dict[str, float] = {}
    out: dict[str, object] = {"id": req["id"], "groups": groups, "seconds": seconds, "error": None,
                              "f_vector": None}
    try:
        sage_all_untyped: Any = importlib.import_module("sage.all")       # untyped: the Sage boundary
        sage_version_untyped: Any = importlib.import_module("sage.version")
        sage: SageAll = sage_all_untyped
        version: str = sage_version_untyped.version
        ZZ, GF, matrix, ChainComplex, SimplicialComplex = (sage.ZZ, sage.GF, sage.matrix, sage.ChainComplex,
                                                           sage.SimplicialComplex)
        out["sage_version"] = version
        compute: Callable[[str], Groups]
        if req["kind"] == "simplicial":
            K = SimplicialComplex([tuple(f) for f in req["facets"]])
            out["f_vector"] = [int(x) for x in K.f_vector()][1:]  # drop the empty face

            def compute_simplicial(want: str) -> Groups:
                ring = ZZ if want.endswith("ZZ") else GF(2)
                if want.startswith("homology"):
                    return K.homology(base_ring=ring, reduced=False)
                return K.cohomology(base_ring=ring, reduced=False)
            compute = compute_simplicial
        else:
            deg = int(req["degree"])
            mats: dict[int, tuple[int, int, list[list[int]]]] = {}
            for n, M in req["differentials"].items():
                rows = len(M)
                cols = len(M[0]) if rows else 0
                mats[int(n)] = (rows, cols, M)

            def build(ring: Ring) -> ChainCx:
                # check=True: Sage refuses data whose differentials do not compose to zero.
                return ChainComplex({n: matrix(ring, r, c, M) for n, (r, c, M) in mats.items()},
                                    degree_of_differential=deg, check=True)

            def compute_chain(want: str) -> Groups:
                ring = ZZ if want.endswith("ZZ") else GF(2)
                C = build(ring)
                if want.startswith("homology"):
                    return C.homology()
                # cohomology of the data = homology of the dual (transposed) complex
                return C.dual().homology()
            compute = compute_chain
        for want in req["want"]:
            t = time.time()
            H = compute(want)
            seconds[want] = round(time.time() - t, 3)
            f = norm_zz if want.endswith("ZZ") else norm_gf2
            groups[want] = {str(int(k)): f(v) for k, v in sorted(H.items()) if int(k) >= 0}
    except Exception as e:  # reported, and the 3.14t side counts it as disagreement
        out["error"] = f"{type(e).__name__}: {e}"
        out.setdefault("sage_version", None)
    out["peak_rss_kb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    json.dump(out, sys.stdout)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
