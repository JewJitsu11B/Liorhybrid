#!/usr/bin/env bash
# Install SageMath 10.10 for the independent homology check, user level, no sudo.
#   1. micromamba 2.10.0-0 into ~/.local/share/custodiet/micromamba, sha256 pinned (common.sh).
#   2. env ~/.local/share/custodiet/sage-env from the explicit lockfile tools/sage/sage-linux-64.lock
#      (every package pinned by URL and sha256; no solver runs).
# The create step runs under systemd-run with MemoryMax=40G when a user systemd is available.
# Idempotent: when the env exists and matches the lock, it verifies and exits in about a second.
# Exit 0 = env present and verified; anything else = not usable.
set -euo pipefail
source "$(dirname "$0")/common.sh"
[ -f "$SAGE_LOCK" ] || die "missing lockfile $SAGE_LOCK (run tools/sage/lock.sh)"
LOCK_SHA=$(sha256sum "$SAGE_LOCK" | cut -d' ' -f1)
STAMP="$SAGE_ENV/.custodiet-lock-sha256"

ensure_micromamba

# Every package in the lock must be linked in the env (conda-meta/<name-version-build>.json).
verify_env() {
  [ -d "$SAGE_ENV/conda-meta" ] || return 1
  [ -f "$STAMP" ] && [ "$(cat "$STAMP")" = "$LOCK_SHA" ] || return 1
  local url base missing=0
  while read -r url; do
    base=${url%%#*}; base=${base##*/}; base=${base%.conda}; base=${base%.tar.bz2}; base=${base//%21/!}
    [ -f "$SAGE_ENV/conda-meta/$base.json" ] || { echo "missing package: $base" >&2; missing=1; }
  done < <(grep '^https://' "$SAGE_LOCK")
  [ "$missing" = 0 ] || return 1
  [ -x "$SAGE_ENV/bin/sage" ] || return 1
  grep -q "10.10" "$SAGE_ENV/lib/python3.13/site-packages/sage/version.py" 2>/dev/null || return 1
}

if verify_env; then
  echo "sage-env OK: $SAGE_ENV matches lock $LOCK_SHA"
  exit 0
fi

if [ -e "$SAGE_ENV" ]; then
  echo "sage-env at $SAGE_ENV does not match the lock; recreating"
  rm -rf "$SAGE_ENV"
fi

echo "lock: $(sed -n 3p "$SAGE_LOCK" | sed 's/^# //')"
t0=$(date +%s)
run=(env -u PYTHONPATH -u PYTHONHOME -u VIRTUAL_ENV MAMBA_ROOT_PREFIX="$MM_ROOT"
     "$MM_BIN" --no-rc -r "$MM_ROOT" create -y -p "$SAGE_ENV" --file "$SAGE_LOCK")
if systemd-run --user --scope -q true 2>/dev/null; then
  systemd-run --user --scope -q -p MemoryMax=40G -- "${run[@]}"
else
  echo "warning: no user systemd, running without the 40G memory cap" >&2
  "${run[@]}"
fi
t1=$(date +%s)
echo "$LOCK_SHA" > "$STAMP"
verify_env || die "env created but does not match the lock"
echo "sage-env created in $(( t1 - t0 )) s; size on disk $(du -sh "$SAGE_ENV" | cut -f1)"
