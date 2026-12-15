#!/usr/bin/env python3
"""Kernel-cost benchmark: random integer matrices (entries in [-9, 9], seed fixed), certificates
Q.unique_solve, Q.det (LU) and Q.inverse; wall time of the full kernel run (emit + lake env lean +
axiom audit), certificate size and the largest denominator / numerator digit counts.
Usage: bench.py N [N ...] [--specs a,b] [--timeout S]."""
import argparse
import json
import random
import time
from fractions import Fraction as F
from typing import cast

from custodes_cert import run, schema, specs


def rand_mat(n: int, rng: random.Random) -> list[list[F]]:
    while True:
        A = [[F(rng.randint(-9, 9)) for _ in range(n)] for _ in range(n)]
        try:
            from custodes_cert import exact
            exact.lu(exact.QR, A)     # need nonzero pivots for the unpivoted LU certificate
            return A
        except ZeroDivisionError:
            continue


def digits(cert: schema.Cert) -> tuple[int, int]:
    dmax = nmax = 0
    def walk(v: object) -> None:
        nonlocal dmax, nmax
        if isinstance(v, str):
            x = schema.dec_q(v)
            dmax = max(dmax, len(str(x.denominator)))
            nmax = max(nmax, len(str(abs(x.numerator))))
        elif isinstance(v, list):
            for w in cast(list[object], v):
                walk(w)
    data = cert["data"]
    assert isinstance(data, dict)
    walk(list(cast(dict[str, object], data).values()))
    return nmax, dmax


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("ns", type=int, nargs="+")
    ap.add_argument("--specs", default="Q.unique_solve,Q.det,Q.inverse")
    ap.add_argument("--timeout", type=int, default=1800)
    a = ap.parse_args()
    rows: list[dict[str, object]] = []
    for n in a.ns:
        rng = random.Random(n)
        A = rand_mat(n, rng)
        b = [F(rng.randint(-9, 9)) for _ in range(n)]
        for s in a.specs.split(","):
            t0 = time.time()
            cert = specs.produce(s, A, b) if s == "Q.unique_solve" else specs.produce(s, A)
            tp = time.time() - t0
            t0 = time.time()
            v = run.run_cert(cert, timeout=a.timeout)
            tk = time.time() - t0
            nd, dd = digits(cert)
            row: dict[str, object] = {"n": n, "spec": s, "verdict": v["verdict"], "produce_s": round(tp, 2),
                   "kernel_s": round(tk, 1), "json_kB": round(len(schema.canonical(cert)) / 1024, 1),
                   "max_num_digits": nd, "max_den_digits": dd, "reason": v.get("reason", "")[:120]}
            rows.append(row)
            print(json.dumps(row, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
