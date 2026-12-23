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
# --disk GB (default 10) is the GB the command may write. Before anything else (preflight, reservation, run),
#   every filesystem holding the checkout, the working folder or ~/.cache/custodes must have free at least GB
#   plus a reserve of 50 GB ($CUSTODES_DISK_RESERVE_GB overrides), as the preflight's disk hold requires
#   (python/custodes_cert/preflight.py). A shortfall prints "HOLD: insufficient disk: PATH ..." with the free
#   and needed GB, exits 2 and runs nothing: a hold for the machine, not a result of the command.
# Peak memory: the command runs in its own cgroup scope (the --budget or --cap scope, or one made for it), and the
#   peak is the larger of that scope's memory.peak (tools/cgpeak.sh; every process the scope held, page cache
#   included, as the cap counts it) and /usr/bin/time's largest reaped process. Processes the command leaves
#   running in its scope are stopped when it returns. Without systemd-run only /usr/bin/time is used. Prints "estimate: N s" from the series' 5-run average before running, and
# the command's own exit code is returned unchanged. A ledger failure is reported and ignored: timing never
# changes a result.
# Incidents (A5, python/custodes_cert/incidents.py): a failure of timed.sh itself or of the scheduling (a usage
#   error, a preflight refusal, a memory budget not granted, a ledger write that failed) and a command that could
#   not run (exit 126 or 127) or was killed by a signal (exit 128 or more) are recorded as draft incidents. Any
#   other exit is the command's result, not an incident. Recording never changes the exit code.
#   Hook B (resolution): a later exit 0 of the same series ID verifies its open or fixed timed.sh incidents
#   (evidence "run timed-ID-TIME step ID PASS", TIME in UTC with its Z), and a recorded failure of
#   a series whose incident was verified reopens it (`incidents settle`). Nothing with CUSTODES_INCIDENTS=off.
# Durations are differences of /proc/uptime (a clock that is never set back or forward; 0.01 s steps), not of
#   `date`: a clock correction during a run would enter the ledger's estimates.
set -u
here="$(cd "$(dirname "$0")" && pwd)"; root="$(cd "$here/.." && pwd)"
PY="${CUSTODES_PYTHON:-$HOME/.venvs/custodes/bin/python}"
usage="usage: tools/timed.sh ID [--variant V] [--budget auto|GB] [--priority P] [--lock] [--cap SIZE] [--note TEXT] [--disk GB] [--preflight|--preflight-g3] -- COMMAND..."
incident() {   # incident PHASE CATEGORY WHAT [EXIT]: a draft record; never fails, never changes an exit code
  PYTHONPATH="$root/python" PYTHONDONTWRITEBYTECODE=1 "$PY" -m custodes_cert.incidents capture --source timed.sh \
    --phase "$1" --category "$2" --what "$3" --step "${id:-?}" ${4:+--exit-code "$4"} 2>&1 >/dev/null \
    | sed 's/^/timed.sh: /' >&2 || true
  errored=1
  settle --error "${id:-?}"
}
settle() {   # settle --pass|--error ID: verify or reopen this series' incidents; never fails
  PYTHONPATH="$root/python" PYTHONDONTWRITEBYTECODE=1 "$PY" -m custodes_cert.incidents settle --source timed.sh \
    --run "timed-${id:-?}-$(date -u +%Y%m%dT%H%M%SZ)" "$@" 2>&1 >/dev/null | sed 's/^/timed.sh: /' >&2 || true
}
uptime_s() { local up _; read -r up _ < /proc/uptime; printf '%s' "$up"; }
errored=0
id="${1:?$usage}"; shift
variant=""; lock=0; cap=""; note=""; budget=""; priority="normal"; preflight=""; disk=10
while [ $# -gt 0 ] && [ "$1" != "--" ]; do
  case "$1" in
    --disk) disk="$2"; shift 2 ;;
    --preflight) preflight=general; shift ;;
    --preflight-g3) preflight=g3; shift ;;
    --variant) variant="$2"; shift 2 ;;
    --budget) budget="$2"; shift 2 ;;
    --priority) priority="$2"; shift 2 ;;
    --lock) lock=1; shift ;;
    --cap) cap="$2"; shift 2 ;;
    --note) note="$2"; shift 2 ;;
    *) echo "timed.sh: unknown option $1" >&2; incident launch E-LAUNCH "timed.sh $id: unknown option $1"; exit 2 ;;
  esac
done
[ "${1:-}" = "--" ] || { echo "timed.sh: missing -- before the command" >&2
  incident launch E-LAUNCH "timed.sh $id: missing -- before the command"; exit 2; }
shift
[ $# -gt 0 ] || { echo "timed.sh: no command" >&2; incident launch E-LAUNCH "timed.sh $id: no command"; exit 2; }
if [ -n "$budget" ] && { [ $lock = 1 ] || [ -n "$cap" ]; }; then
  echo "timed.sh: --budget sets its own cap and replaces --lock; give one or the other" >&2
  incident launch E-LAUNCH "timed.sh $id: --budget given with --lock or --cap"; exit 2
fi
num='^[0-9]+([.][0-9]+)?$'
reserve="${CUSTODES_DISK_RESERVE_GB:-50}"
if ! [[ "$disk" =~ $num ]] || ! [[ "$reserve" =~ $num ]]; then
  echo "timed.sh: --disk ($disk) and CUSTODES_DISK_RESERVE_GB ($reserve) must be non-negative numbers of GB" >&2
  incident launch E-LAUNCH "timed.sh $id: malformed --disk or CUSTODES_DISK_RESERVE_GB"; exit 2
fi
existing() { local d="$1"; while [ ! -e "$d" ] && [ "$d" != / ]; do d=$(dirname "$d"); done; printf '%s' "$d"; }
seen_fs=" "
for spot in "$root:checkout" "$PWD:working folder" "$HOME/.cache/custodes:cache folder"; do
  dpath=$(existing "${spot%:*}"); what="${spot##*:}"
  row=$(df -Pk "$dpath" 2>/dev/null | awk 'NR==2 {print $1 "|" $4}')
  [ -n "$row" ] || { echo "timed.sh: df cannot read $dpath; holding $id" >&2
    incident launch E-RES "timed.sh $id: df cannot read $dpath"; exit 2; }
  fs="${row%%|*}"; avail_kb="${row##*|}"
  case "$seen_fs" in *" $fs "*) continue ;; esac
  seen_fs="$seen_fs$fs "
  hold=$(awk -v a="$avail_kb" -v n="$disk" -v r="$reserve" -v p="$dpath" -v w="$what" 'BEGIN {
    free = a * 1024 / 1e9; want = n + r
    if (free < want) printf "HOLD: insufficient disk: %s (%s): %.1f GB free, %.1f GB needed (declared %g GB + reserve %g GB); free space or move the run to a larger disk, then rerun", p, w, free, want, n, r }')
  if [ -n "$hold" ]; then
    echo "$hold" >&2
    echo "timed.sh: $id held for disk; nothing was run or recorded" >&2
    incident launch E-RES "timed.sh $id: $hold" 2; exit 2
  fi
done
pyenv() { PYTHONPATH="$root/python" PYTHONDONTWRITEBYTECODE=1 "$@"; }
ledger() { pyenv "$PY" -m custodes_cert.timings "$@"; }
if [ -n "$preflight" ]; then
  pf=(--root "$root" --no-lock --disk-gb "$disk"); [ "$preflight" = g3 ] && pf+=(--g3)
  case "$budget" in ''|auto) ;; *) pf+=(--budget-gb "$budget") ;; esac
  pfo=$(pyenv "$PY" -m custodes_cert.preflight "${pf[@]}" -- "$@" 2>&1); pfrc=$?
  [ -n "$pfo" ] && printf '%s\n' "$pfo"
  [ $pfrc = 0 ] || {
    echo "timed.sh: preflight refused $id; nothing was run or recorded" >&2
    why=$(printf '%s\n' "$pfo" | grep -m1 'preflight' | cut -c1-300)
    incident launch E-ENV "timed.sh $id: preflight refused: ${why:-exit $pfrc}" "$pfrc"; exit 2; }
fi
ledger estimate "$id" --variant "$variant" 2>/dev/null | sed 's/^/estimate: /'
wait_s=0
if [ $lock = 1 ]; then
  exec 9>"$HOME/.custodes-heavy.lock"
  w0=$(uptime_s); flock 9; w1=$(uptime_s)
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
t0=$(uptime_s)
CGPEAK_OUTER=$(sed -n 's/^0:://p' /proc/self/cgroup) \
  /usr/bin/time -o "$tf" -f "%M" "${pre[@]}" "${meas[@]}" bash "$here/cgpeak.sh" "$pf" "$@"
rc=$?
t1=$(uptime_s)
granted=1
if [ -n "$budget" ]; then
  if [ -s "$wf" ]; then wait_s=$(tr -dc '0-9.' < "$wf"); else granted=0; fi
fi
secs=$(awk -v a="$t0" -v b="$t1" -v w="${budget:+$wait_s}" 'BEGIN{printf "%.3f", b-a-(w==""?0:w)}')
peak=$(tail -1 "$tf" | tr -dc '0-9')
cgb=$(tr -dc '0-9' < "$pf" 2>/dev/null || true)
if [ -n "$cgb" ]; then cgk=$((cgb / 1024)); if [ -z "$peak" ] || [ "$cgk" -gt "$peak" ]; then peak=$cgk; fi; fi
rm -f "$tf" "$wf" "$pf"
commit=$(git -C "$root" rev-parse --short HEAD 2>/dev/null || true)
branch=$(git -C "$root" rev-parse --abbrev-ref HEAD 2>/dev/null || true)
ledger record "$id" --variant "$variant" --seconds "$secs" --rc "$rc" --wait "$wait_s" \
  ${peak:+--peak-kb "$peak"} --commit "$commit" --branch "$branch" --note "$note" \
  || incident launch E-ENV "timed.sh $id: the timing ledger could not record the run (rc $rc)" "$rc"
if [ $granted = 0 ]; then
  incident launch E-RES "timed.sh $id: memory budget of $budget GB not granted; the command did not run (rc $rc)" "$rc"
elif [ $rc = 126 ] || [ $rc = 127 ]; then
  incident launch E-LAUNCH "timed.sh $id: the command could not run (exit $rc: not executable or not found): $1" "$rc"
elif [ $rc -ge 128 ]; then
  incident gate E-RES "timed.sh $id: the command was killed by signal $((rc - 128)) (exit $rc): $1" "$rc"
fi
if [ $rc = 0 ] && [ $errored = 0 ]; then
  settle --pass "$id"
fi
echo "timed: $id [${variant:--}] ${secs} s, rc $rc, wait ${wait_s} s, peak ${peak:-?} KB"
exit $rc
