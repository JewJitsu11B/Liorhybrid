#!/bin/bash
# Run one command, time it and record it in the timing ledger (python/custodes_cert/timings.py).
#
#   tools/timed.sh ID [--variant V] [--lock] [--cap 40G] [--note TEXT] -- COMMAND [ARGS...]
#
# --lock takes ~/.custodes-heavy.lock first and records the wait separately from the run time.
# --cap runs the command in a systemd-run scope with that MemoryMax. Peak RSS comes from /usr/bin/time.
# Prints "estimate: N s" from the series' 5-run average before running, and the command's own exit code is
# returned unchanged. A ledger failure is reported and ignored: timing never changes a result.
set -u
here="$(cd "$(dirname "$0")" && pwd)"; root="$(cd "$here/.." && pwd)"
PY="${CUSTODES_PYTHON:-$HOME/.venvs/custodes/bin/python}"
id="${1:?usage: tools/timed.sh ID [--variant V] [--lock] [--cap SIZE] [--note TEXT] -- COMMAND...}"; shift
variant=""; lock=0; cap=""; note=""
while [ $# -gt 0 ] && [ "$1" != "--" ]; do
  case "$1" in
    --variant) variant="$2"; shift 2 ;;
    --lock) lock=1; shift ;;
    --cap) cap="$2"; shift 2 ;;
    --note) note="$2"; shift 2 ;;
    *) echo "timed.sh: unknown option $1" >&2; exit 2 ;;
  esac
done
[ "${1:-}" = "--" ] || { echo "timed.sh: missing -- before the command" >&2; exit 2; }
shift
[ $# -gt 0 ] || { echo "timed.sh: no command" >&2; exit 2; }
ledger() { PYTHONPATH="$root/python" PYTHONDONTWRITEBYTECODE=1 "$PY" -m custodes_cert.timings "$@"; }
ledger estimate "$id" --variant "$variant" 2>/dev/null | sed 's/^/estimate: /'
wait_s=0
if [ $lock = 1 ]; then
  exec 9>"$HOME/.custodes-heavy.lock"
  w0=$(date +%s.%N); flock 9; w1=$(date +%s.%N)
  wait_s=$(awk -v a="$w0" -v b="$w1" 'BEGIN{printf "%.3f", b-a}')
  echo "lock held after ${wait_s} s"
fi
pre=(); [ -n "$cap" ] && pre=(systemd-run --user --scope -q -p "MemoryMax=$cap")
tf=$(mktemp)
t0=$(date +%s.%N)
/usr/bin/time -o "$tf" -f "%M" "${pre[@]}" "$@"
rc=$?
t1=$(date +%s.%N)
secs=$(awk -v a="$t0" -v b="$t1" 'BEGIN{printf "%.3f", b-a}')
peak=$(tail -1 "$tf" | tr -dc '0-9'); rm -f "$tf"
commit=$(git -C "$root" rev-parse --short HEAD 2>/dev/null || true)
branch=$(git -C "$root" rev-parse --abbrev-ref HEAD 2>/dev/null || true)
ledger record "$id" --variant "$variant" --seconds "$secs" --rc "$rc" --wait "$wait_s" \
  ${peak:+--peak-kb "$peak"} --commit "$commit" --branch "$branch" --note "$note" || true
echo "timed: $id [${variant:--}] ${secs} s, rc $rc, wait ${wait_s} s, peak ${peak:-?} KB"
exit $rc
