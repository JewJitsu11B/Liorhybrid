#!/usr/bin/env bash
# Permanent environment for the full Custodiet Scientiam checks: every gate, every Python
# re-check, the Cadabra2 confirmation, the Physlib cross-check, and `custodiet selftest --advanced`.
# Idempotent: rerun it any time; finished steps are skipped.
#
#   bash tools/setup_env.sh            # from the custodes/ folder of a clone
#   source ~/.venvs/custodes/bin/activate   # afterwards, in every new shell
#
# What it installs, and where (nothing goes into a system or conda Python):
#   ~/.venvs/custodes       Python 3.14t (free-threaded, MANDATORY: no other interpreter is accepted) with
#                           the exact pins of targets/custodes.toml [python.requires] and the custodiet
#                           command built from this checkout. Override the location with CUSTODES_VENV.
#   lean/.lake              the Lean project's own build (elan must be installed)
#   physcheck/.lake         the Physlib cross-check's own build (the Standard Model cross-check)
#   ~/.cache/custodes/lake-packages/<key>   the dependencies of both (Mathlib from its cache, Physlib at the
#                           pinned commit), once per machine, read-only, linked from <project>/.lake/packages
#                           (python/custodes_cert/lakepkgs.py; CUSTODES_LAKE_PACKAGES= keeps them in the checkout)
#   ~/.cache/custodes/cadabra-py312-<key>   sympy and mpmath for Cadabra's Python 3.12 module, from the
#                           hashed lock tools/independent/cadabra/requirements-py312.txt (key: its sha256),
#                           shared by every checkout; built by tools/independent/cadabra/build_env.sh
# Lean's replay tools (leanexport, leanchecker, nanoda_bin) ship with the pinned toolchain via elan.
# Cadabra2 itself is an Ubuntu package and needs sudo: `sudo apt-get install -y cadabra2 libgmpxx4ldbl`.
#
# Heavy builds run under a 40 GB memory cap with at most 12 threads (systemd-run when available).
# Smaller machines (a hosted CI runner: 4 cores, 16 GB) override these:
#   CUSTODES_THREADS=N      Lean/Lake/cargo parallelism (default 12). Lake runs up to N Lean processes at
#                           once and the heaviest module (Custodes/Algebra/Killing.lean) peaks near 5 GB
#                           however many threads it gets, so N is the memory knob: N=2 needs about 10 GB.
#   CUSTODES_MEMMAX=SIZE    memory cap for the heavy builds (default 40G).
#   CUSTODES_SKIP_PHYSCHECK=1  skip the Physlib build (used only by selftest_advanced).
#   CUSTODES_SKIP_SAGE=1       skip the SageMath install (used only by sage_homology).
# Requires /usr/bin/python3.14t (Ubuntu: the deadsnakes package python3.14-nogil).
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
cd "$here"

# The pre-commit hook keeps the repository maps in step with the tracked files (CI's "repo map" check
# fails otherwise). Git does not enable a hooks folder by itself, so turn it on for this clone or worktree.
top="$(git rev-parse --show-toplevel 2>/dev/null || true)"
if [ -n "$top" ] && [ -f "$top/.githooks/pre-commit" ] && [ "$(git config --get core.hooksPath || true)" != ".githooks" ]; then
  git config core.hooksPath .githooks && echo "enabled the repository's pre-commit hook (core.hooksPath .githooks)"
fi
export PATH="$HOME/.elan/bin:$HOME/.cargo/bin:$PATH"
PY=python3.14t
VENV=${CUSTODES_VENV:-$HOME/.venvs/custodes}
THREADS=${CUSTODES_THREADS:-12}
MEMMAX=${CUSTODES_MEMMAX:-40G}
cap() { if command -v systemd-run >/dev/null; then systemd-run --user --scope -q -p "MemoryMax=$MEMMAX" "$@"; else "$@"; fi; }
step() { printf '\n== %s\n' "$*"; }

step "Python 3.14t venv at $VENV with pinned packages"
command -v "$PY" >/dev/null || { echo "python3.14t is required (free-threaded build) and was not found"; exit 2; }
if [ -x "$VENV/bin/python" ] && ! "$VENV/bin/python" -c 'import sys; raise SystemExit(0 if sys.version_info[:2] == (3, 14) and not sys._is_gil_enabled() else 1)'; then
  echo "$VENV exists but is not a free-threaded 3.14 venv; refusing to use it (remove it, or set CUSTODES_VENV)"; exit 2
fi
[ -x "$VENV/bin/python" ] || "$PY" -m venv "$VENV"
# Everything, transitive dependencies, pip and maturin included, at the exact version and file hash of
# tools/requirements-lock.txt (regenerate it with tools/lock_requirements.sh; the direct pins are in
# tools/requirements-full.txt). A file whose hash does not match is refused, not installed.
grep -v '^#' tools/requirements-full.txt | grep . | while IFS= read -r pin; do
  grep -qi "^$pin " tools/requirements-lock.txt || { echo "lock is stale: $pin missing; run tools/lock_requirements.sh"; exit 2; }
done
"$VENV/bin/python" -m pip install -q --require-hashes --no-deps -r tools/requirements-lock.txt
"$VENV/bin/python" -m pip check
# Pyright's Node.js runtime is the locked nodejs-wheel-binaries (exact version and hash, pinning audit item 7),
# never a Node found on PATH or one nodeenv downloads at run time.
"$VENV/bin/python" -c 'from pyright import node; s = node._resolve_strategy("node"); assert s.type == "nodejs_wheel", s; import importlib.metadata as m; print("pyright runs on Node from nodejs-wheel-binaries", m.version("nodejs-wheel-binaries"))'
"$VENV/bin/python" - <<'PY'
import sys, tomllib, importlib.metadata as m
req = tomllib.load(open("targets/custodes.toml", "rb"))["python"]["requires"]
bad = {k: (v, m.version(k)) for k, v in req.items() if m.version(k) != v}
import sympy, flint, hypothesis, numpy, scipy  # noqa: E401,F401  an extension that is not thread-safe re-enables the GIL
gil = sys._is_gil_enabled()
print(f"Python {sys.version.split()[0]} free-threaded, GIL {'ON (FAIL)' if gil else 'off'}; "
      + ("pins match targets/custodes.toml" if not bad else f"PIN MISMATCH: {bad}"))
raise SystemExit(1 if bad or gil else 0)
PY

step "custodiet command, built from this checkout into the venv"
if ! "$VENV/bin/custodiet" --help >/dev/null 2>&1 || [ "${REBUILD:-0}" = 1 ]; then
  command -v rustup >/dev/null || { echo "needs rustup (https://rustup.rs)"; exit 2; }
  # rust-toolchain.toml pins 1.100.1 with clippy and rustfmt; this installs exactly that (idempotent).
  rustup toolchain install 1.100.1 --profile minimal --component clippy,rustfmt
  # maturin itself comes from tools/requirements-lock.txt above
  VIRTUAL_ENV="$VENV" CARGO_BUILD_JOBS="$THREADS" "$VENV/bin/maturin" develop --release -q
fi
"$VENV/bin/custodiet" --help | head -1

step "Lean: toolchain, Mathlib cache, Custodes library"
command -v elan >/dev/null || { echo "needs elan: https://github.com/leanprover/elan"; exit 2; }
# Dependencies (Mathlib and the rest) live once per machine in a shared, read-only folder keyed by the manifest,
# toolchain, Lake version, platform and dependency settings (python/custodes_cert/lakepkgs.py); lean/.lake/packages
# links to it and the Mathlib cache is fetched only by the first checkout. CUSTODES_LAKE_PACKAGES= (empty) keeps
# them in the checkout. The project's own build (lean/.lake/build) is always this checkout's.
if [ "${CUSTODES_LAKE_PACKAGES-unset}" = "" ]; then
  (cd lean && lake exe cache get >/dev/null)
else
  PYTHONPATH=python "$VENV/bin/python" -m custodes_cert.lakepkgs ensure lean -- \
    sh -c "lake exe cache get >/dev/null && LEAN_NUM_THREADS=$THREADS lake build -q"
fi
(cd lean && cap env LEAN_NUM_THREADS="$THREADS" lake build -q)
for t in leanexport leanchecker nanoda_bin; do (cd lean && printf '%s: %s\n' "$t" "$(elan which "$t")"); done
# G3 replays only with pinned binaries (gates/replay/binaries.toml); after a toolchain bump, review and add these:
echo "[\"$(cat lean/lean-toolchain)\"]"
for t in lean leanchecker nanoda_bin leanexport; do (cd lean && printf '%s = "%s"\n' "$t" "$(sha256sum "$(elan which "$t")" | cut -d' ' -f1)"); done

step "Physlib cross-check project (first build is long)"
if [ "${CUSTODES_SKIP_PHYSCHECK:-0}" = 1 ]; then
  echo "skipped (CUSTODES_SKIP_PHYSCHECK=1); selftest_advanced needs it"
else
  if [ "${CUSTODES_LAKE_PACKAGES-unset}" != "" ]; then   # Physlib built once per machine, like Mathlib above
    PYTHONPATH=python "$VENV/bin/python" -m custodes_cert.lakepkgs ensure physcheck -- \
      sh -c "LEAN_NUM_THREADS=$THREADS lake build -q"
  fi
  (cd physcheck && cap env LEAN_NUM_THREADS="$THREADS" lake build -q)
fi

step "Cadabra2"
if command -v cadabra2 >/dev/null || python3.12 -c "import cadabra2" 2>/dev/null; then
  # sympy and mpmath from the hashed lock tools/independent/cadabra/requirements-py312.txt, in the one folder
  # (keyed by the lock's sha256, shared by every checkout) that both run.sh scripts use
  bash tools/independent/cadabra/build_env.sh >/dev/null
  bash tools/independent/cadabra/run.sh --probe >/dev/null && echo "cadabra2 present, sympy found"
else
  echo "cadabra2 missing: run   sudo apt-get install -y cadabra2 libgmpxx4ldbl   then rerun this script"
fi

step "SageMath (micromamba, pinned lockfile; for the independent homology check)"
if [ "${CUSTODES_SKIP_SAGE:-0}" = 1 ]; then
  echo "skipped (CUSTODES_SKIP_SAGE=1); the sage step will be greyed out"
else
  bash tools/sage/install.sh || echo "SageMath env not installed; the sage step will be greyed out"
fi

step "done"
echo "activate with: source $VENV/bin/activate"
