#!/usr/bin/env bash
# Build the pinned SAT tooling (tools/sat/pins.toml) from source, outside the checkout.
# Usage: tools/sat/build_solvers.sh [DEST]   (default ~/.cache/custodes/sat; binaries land in DEST/bin)
# Refuses to build a clone whose commit is not the pinned one. Prints the sha256 of each binary built.
set -euo pipefail
DEST=${1:-$HOME/.cache/custodes/sat}
JOBS=${CUSTODES_THREADS:-8}
PINS=$(cd "$(dirname "$0")" && pwd)/pins.toml
mkdir -p "$DEST/src" "$DEST/bin"
cd "$DEST/src"
pin() { python3 -c "import tomllib,sys; print(tomllib.load(open(sys.argv[1],'rb'))[sys.argv[2]][sys.argv[3]])" "$PINS" "$1" "$2"; }
fetch() {  # name
  local repo commit; repo=$(pin "$1" repo); commit=$(pin "$1" commit)
  [ -d "$1" ] || git clone -q "$repo" "$1"
  git -C "$1" -c advice.detachedHead=false checkout -q "$commit"
  [ "$(git -C "$1" rev-parse HEAD)" = "$commit" ] || { echo "$1: commit is not the pinned $commit"; exit 2; }
  echo "$1 $commit"
}
fetch cadical
fetch drat-trim
(cd cadical && ./configure >/dev/null && make -j"$JOBS" -C build >/dev/null)
(cd drat-trim && make >/dev/null)
cp cadical/build/cadical drat-trim/drat-trim "$DEST/bin/"
"$DEST/bin/cadical" --version
(cd "$DEST/bin" && sha256sum cadical drat-trim)
