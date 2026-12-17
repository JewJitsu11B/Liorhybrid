#!/bin/bash
# Planted-fault test for the Clippy step. Passes (exit 0) only if:
#   1. plain `cargo check` accepts the fixture (so the fault is something only Clippy can see), and
#   2. `cargo clippy -- -D warnings` on it FAILS, naming the planted lint.
# Prints one line `FAULT clippy_needless_return caught=true|false why=...` for the step result.
# Runs from the fixture directory so the package-root rust-toolchain.toml applies.
set -u
LINT="clippy::needless_return"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FIX="$HERE/clippy_fault"
[ -f "$HOME/.cargo/env" ] && . "$HOME/.cargo/env"
TGT="$(mktemp -d)"
trap 'rm -rf "$TGT"' EXIT
export CARGO_TARGET_DIR="$TGT" CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-3}"
cd "$FIX" || exit 2

echo "toolchain: $(rustup show active-toolchain 2>/dev/null | head -1)"
echo "clippy:    $(cargo clippy --version)"

if ! cargo check --locked --quiet 2>"$TGT/check.txt"; then
  echo "FAULT clippy_needless_return caught=false why=fixture does not compile"; cat "$TGT/check.txt"; exit 1
fi
if grep -q '^warning' "$TGT/check.txt"; then
  echo "FAULT clippy_needless_return caught=false why=rustc already warns; fault is not Clippy-only"; exit 1
fi

cargo clippy --locked -- -D warnings >"$TGT/clippy.txt" 2>&1
rc=$?
sed -n '1,20p' "$TGT/clippy.txt" | grep -E "^(error|warning)|-->|= help|= note: .-D" || true
echo "clippy rc=$rc"
if [ "$rc" -ne 0 ] && grep -q "$LINT" "$TGT/clippy.txt"; then
  where=$(grep -m1 -- '-->' "$TGT/clippy.txt" | sed 's/.*--> //')
  echo "FAULT clippy_needless_return caught=true why=clippy -D warnings exited $rc with $LINT at $where"
  exit 0
fi
echo "FAULT clippy_needless_return caught=false why=clippy exited $rc without $LINT"
exit 1
