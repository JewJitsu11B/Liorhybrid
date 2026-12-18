#!/bin/bash
# Run one command, time it and record it in the timing ledger (python/custodes_cert/timings.py).
#
#   tools/timed.sh ID [--variant V] [--budget auto|GB] [--priority P] [--lock] [--cap 40G] [--note TEXT] \
#                  -- COMMAND [ARGS...]
#
# --budget reserves memory from the scheduler's pool (python/custodes_cert/membudget.py) and runs the command
#   under a cap of exactly that much; `auto` takes the reservation from this series' recorded peaks (the whole
#   pool when there are none). --priority is critical, normal (default) or low. The wait for the reservation
#   is recorded apart from the run time.
# --lock takes ~/.custodes-heavy.lock exclusively first (the whole machine; budget jobs wait for it).
# --cap runs the command in a systemd-run scope with that MemoryMax. Not with --budget, which sets its own cap.
# --preflight runs the general preflight (python/custodes_cert/preflight.py: toolchain, pinned binaries, tree,
#   disk, the memory budget against the pool, forbidden flags in COMMAND) before reserving or running anything;
#   a refusal exits 2 with its named reason and records nothing. --preflight-g3 adds the G3 checks.
# Peak memory: the command runs in its own cgroup scope (the --budget or --cap scope, or one made for it), and the
#   peak is the larger of that scope's memory.peak (tools/cgpeak.sh; every process the scope held, page cache
#   included, as the cap counts it) and /usr/bin/time's largest reaped process. Processes the command leaves
#   running in its scope are stopped when it returns. Without systemd-run only /usr/bin/time is used. Prints "estimate: N s" from the series' 5-run average before running, and
# the command's own exit code is returned unchanged. A ledger failure is reported and ignored: timing never
# changes a result.
set -u
here="$(cd "$(dirname "$0")" && pwd)"; root="$(cd "$here/.." && pwd)"
PY="${CUSTODES_PYTHON:-$HOME/.venvs/custodes/bin/python}"
usage="usage: tools/timed.sh ID [--variant V] [--budget auto|GB] [--priority P] [--lock] [--cap SIZE] [--note TEXT] [--preflight|--preflight-g3] -- COMMAND..."
id="${1:?$usage}"; shift
variant=""; lock=0; cap=""; note=""; budget=""; priority="normal"; preflight=""
while [ $# -gt 0 ] && [ "$1" != "--" ]; do
  case "$1" in
    --preflight) preflight=general; shift ;;
    --preflight-g3) preflight=g3; shift ;;
    --variant) variant="$2"; shift 2 ;;
    --budget) budget="$2"; shift 2 ;;
    --priority) priority="$2"; shift 2 ;;
    --lock) lock=1; shift ;;
    --cap) cap="$2"; shift 2 ;;
    --note) note="$2"; shift 2 ;;
    *) echo "timed.sh: unknown option $1" >&2; exit 2 ;;
  esac
done
[ "${1:-}" = "--" ] || { echo "timed.sh: missing -- before the command" >&2; exit 2; }
shift
[ $# -gt 0 ] || { echo "timed.sh: no command" >&2; exit 2; }
if [ -n "$budget" ] && { [ $lock = 1 ] || [ -n "$cap" ]; }; then
  echo "timed.sh: --budget sets its own cap and replaces --lock; give one or the other" >&2; exit 2
fi
pyenv() { PYTHONPATH="$root/python" PYTHONDONTWRITEBYTECODE=1 "$@"; }
ledger() { pyenv "$PY" -m custodes_cert.timings "$@"; }
if [ -n "$preflight" ]; then
  pf=(--root "$root" --no-lock); [ "$preflight" = g3 ] && pf+=(--g3)
  case "$budget" in ''|auto) ;; *) pf+=(--budget-gb "$budget") ;; esac
  pyenv "$PY" -m custodes_cert.preflight "${pf[@]}" -- "$@" || {
    echo "timed.sh: preflight refused $id; nothing was run or recorded" >&2; exit 2; }
fi
ledger estimate "$id" --variant "$variant" 2>/dev/null | sed 's/^/estimate: /'
wait_s=0
if [ $lock = 1 ]; then
  exec 9>"$HOME/.custodes-heavy.lock"
  w0=$(date +%s.%N); flock 9; w1=$(date +%s.%N)
  wait_s=$(awk -v a="$w0" -v b="$w1" 'BEGIN{printf "%.3f", b-a}')
  echo "lock held after ${wait_s} s"
fi
pre=(); [ -n "$cap" ] && pre=(systemd-run --user --scope -q -p "MemoryMax=$cap")
wf=$(mktemp)
if [ -n "$budget" ]; then
  if [ "$budget" = auto ]; then size=(--id "$id" --variant "$variant"); else size=(--gb "$budget"); fi
  pre=(env PYTHONPATH="$root/python" PYTHONDONTWRITEBYTECODE=1 "$PY" -m custodes_cert.membudget run
       "${size[@]}" --priority "$priority" --label "$id${variant:+ [$variant]}" --wait-file "$wf" --)
fi
tf=$(mktemp); pf=$(mktemp)
meas=()
if [ ${#pre[@]} -eq 0 ] && [ "${CUSTODES_BUDGET_NOCAP:-0}" != 1 ] && command -v systemd-run >/dev/null; then
  meas=(systemd-run --user --scope -q)
fi
t0=$(date +%s.%N)
CGPEAK_OUTER=$(sed -n 's/^0:://p' /proc/self/cgroup) \
  /usr/bin/time -o "$tf" -f "%M" "${pre[@]}" "${meas[@]}" bash "$here/cgpeak.sh" "$pf" "$@"
rc=$?
t1=$(date +%s.%N)
if [ -n "$budget" ] && [ -s "$wf" ]; then wait_s=$(tr -dc '0-9.' < "$wf"); fi
secs=$(awk -v a="$t0" -v b="$t1" -v w="${budget:+$wait_s}" 'BEGIN{printf "%.3f", b-a-(w==""?0:w)}')
peak=$(tail -1 "$tf" | tr -dc '0-9')
cgb=$(tr -dc '0-9' < "$pf" 2>/dev/null || true)
if [ -n "$cgb" ]; then cgk=$((cgb / 1024)); if [ -z "$peak" ] || [ "$cgk" -gt "$peak" ]; then peak=$cgk; fi; fi
rm -f "$tf" "$wf" "$pf"
commit=$(git -C "$root" rev-parse --short HEAD 2>/dev/null || true)
branch=$(git -C "$root" rev-parse --abbrev-ref HEAD 2>/dev/null || true)
ledger record "$id" --variant "$variant" --seconds "$secs" --rc "$rc" --wait "$wait_s" \
  ${peak:+--peak-kb "$peak"} --commit "$commit" --branch "$branch" --note "$note" || true
echo "timed: $id [${variant:--}] ${secs} s, rc $rc, wait ${wait_s} s, peak ${peak:-?} KB"
exit $rc
