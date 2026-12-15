# Independent homology check with SageMath

`tools/independent/sage_homology.py` recomputes, with SageMath, the integer (and mod 2) homology and
cohomology of every complex whose groups the repo claims, and compares them claim by claim.

## Pieces

| file | runs in | role |
|---|---|---|
| `tools/sage/install.sh` | bash | micromamba 2.10.0-0 (sha256 pinned in `tools/sage/common.sh`, fail closed) and the env `~/.local/share/custodiet/sage-env` from the explicit lockfile; idempotent |
| `tools/sage/sage-linux-64.lock` | data | `@EXPLICIT` lock: 381 conda-forge packages, each by URL and sha256 (md5 and size listed too); sage 10.10 build `py313h26ed350_1`, python 3.13.18; 1,466,939,594 bytes to download |
| `tools/sage/lock.sh` | bash | regenerates the lock (dry-run solve, nothing installed); run by hand only |
| `tools/sage/sage.sh` | bash | `sage.sh -python FILE` runs the env's python with `env -i` and `python -I`: no PYTHONPATH, PYTHONHOME, VIRTUAL_ENV, user site or venv PATH entry can reach it |
| `tools/independent/sage_homology.py` | 3.14t venv | reads the complexes from the repo's files as text, sends each as JSON on stdin to the worker, compares; never imports Sage |
| `tools/independent/sage_worker.py` | `sage -python` | `SimplicialComplex(...).homology()/.cohomology()` and `ChainComplex(...).homology()` over ZZ and GF(2); reads nothing from the repo |
| `tools/independent/fixtures/sage/*.json` | data | planted faults, one mutation each |

## Run

```bash
bash tools/sage/install.sh                      # once; a rerun verifies in well under a second
~/.venvs/custodes/bin/python tools/independent/sage_homology.py --result /tmp/sage.json
# --no-hp2 skips the 490-facet HP2 (its 18 claims then stay in scope but unchecked)
```

Output: one `PASS`/`FAIL` line per claim (with the file:line where the repo states it) and per planted
fault, then `PASS=n FAIL=m`; exit 0 iff `FAIL=0`. `--result FILE` writes the tool step result JSON of
`docs/plans/ALL_GREEN_PLAN.md`, with `"tool": "sage"`, `"interpreter": "sage"` and Sage's version.
Measured: full run (49 claims, 5 faults) PASS=54 FAIL=0 in 21 s wall; HP2 alone takes 1.9 s for
homology and 4.7 s for cohomology over ZZ, 7.5 s wall with startup, peak RSS 325 MB; every other
complex is under 1 s and about 220 MB (mostly Sage's import). Each Sage call is a separate process under `systemd-run --user --scope -p MemoryMax=40G` when a user
systemd is present; OpenMP and OpenBLAS are held to one thread.

## Complexes and where they come from

| id | data | claims compared |
|---|---|---|
| `smith_chain` | Delta-complex RP2, `bd1`, `bd2` in `python/check_smith.py` | H_1 = Z/2 (check_smith.py), H^1 = 0 and H^2 = Z/2 (`rp2_H1_zero`, `rp2_H2_torsion`, Smith.lean), mod 2 groups |
| `smith_cochain_py` | `d0`, `d1` in `python/check_smith.py` | H^1 = 0, H^2 = Z/2 |
| `smith_cochain_lean` | `rp2δ0`, `rp2δ1` in `lean/Custodes/Matrix/Smith.lean` | H^1 = 0, H^2 = Z/2 |
| `rp2_simplicial` | `Triangles (sorted):` line of `lean/Custodes/Matrix/RP2Simplicial.lean` | H^0 = Z, H^1 = 0, H^2 = Z/2, H_1 = Z/2, H_2 = 0, mod 2 groups |
| `cp2` | `def facets` in `lean/Custodes/Topology/CP2/Data.lean` | H^0..H^4 = Z,0,Z,0,Z (`cp2_H0`..`cp2_H4`), free homology with Betti 1,0,1,0,1 (check_projplanes.py) |
| `hp2` | `facets` of `python/data/hp2_cert.json` | free homology with Betti 1,0,0,0,1,0,0,0,1 (check_projplanes.py), cohomology Z in degrees 0, 4, 8 (gluing_obstructions.tex) |

The repo states no mod 2 groups. The mod 2 rows are derived from the integer claims by universal
coefficients (Z/2 in every degree of RP2) and are labelled so in the output. Each claim's statement
is looked up in the current file text: if the statement disappears, that claim fails.

## Planted faults (measured)

| fixture | mutation | Sage then says |
|---|---|---|
| `rp2_corrupt_facet.json` | triangle (0,1,2) replaced by (0,1,3) | H^2 = 0 (claim Z/2), H_1 = 0 (claim Z/2), mod 2 H_1 = 0 |
| `cp2_drop_facet.json` | facet [0,1,2,6,7] dropped | H_4 = H^4 = 0 (claim Z) |
| `hp2_drop_facet.json` | facet [0,1,2,3,4,5,6,8,12] dropped | H_8 = H^8 = 0 (claim Z) |
| `smith_flip_entry.json` | `bd2[c,U]` +1 to -1 (still a chain complex) | H_1 = Z (claim Z/2), H^1 = Z (claim 0), H^2 = Z (claim Z/2) |
| `smith_flip_entry_not_complex.json` | `bd2[a,U]` -1 to +1 | Sage rejects the data: d_1 d_2 is not zero |

## Independence, and its limit

The CP2 and HP2 facet lists were originally taken from SageMath's own
`simplicial_complexes.ComplexProjectivePlane()` and `QuaternionicProjectivePlane()`
(`python/gen_projplanes.py:4-7`). So this check is not independent on its input for those two: a
facet list that Sage itself got wrong would come back unchanged. It is still independent of the
repo's homology code, which is what it is meant to test:

* the repo computes the groups with its own code (Smith certificates checked in Lean, sympy Smith
  forms in `check_smith.py` and `check_rp2_simplicial.py`, unit-pivot elimination in
  `check_projplanes.py:integral_homology`); none of that code is used here;
* Sage builds its own face lattice and boundary maps from the facets and computes the groups with
  its own Smith form and elimination code, inside a separate interpreter that cannot import the repo;
* the facets are read from the repo's files as they are now (Lean text and JSON), not regenerated
  from Sage, so the check covers every renumbering, copy and transcription step between Sage and the
  Lean and JSON files; a corrupted or dropped facet changes the answer (fixtures above).

The RP2 complexes and the Smith Delta-complex did not come from Sage at all.
