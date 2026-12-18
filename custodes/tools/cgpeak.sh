#!/bin/bash
# tools/cgpeak.sh PEAKFILE COMMAND [ARGS...]  (called by tools/timed.sh)
# Runs COMMAND in the caller's cgroup scope. When it returns, stops whatever it left running in that scope
# (for example a `lean` orphaned when `timeout` killed `lake`), then writes the scope's memory.peak in bytes
# to PEAKFILE. memory.peak counts every process the scope ever held, which /usr/bin/time does not: it sees
# only the largest process it reaped. Outside a systemd scope it writes nothing, since the cgroup would then
# be shared with unrelated processes, and it does nothing when its scope is the caller's own (CGPEAK_OUTER,
# set by timed.sh): then no scope was made for this command, and stopping the scope's other processes would
# stop the caller. The command's exit code is returned unchanged.
pf="$1"; shift
cg=$(sed -n 's/^0:://p' /proc/self/cgroup)
"$@"; rc=$?
case "$cg" in
  "${CGPEAK_OUTER:-}") ;;
  *.scope)
    d="/sys/fs/cgroup$cg"
    left() { grep -vx "$$" "$d/cgroup.procs" 2>/dev/null; }
    p=$(left)
    if [ -n "$p" ]; then
      kill -TERM $p 2>/dev/null; sleep 1
      p=$(left); [ -n "$p" ] && kill -KILL $p 2>/dev/null
    fi
    cat "$d/memory.peak" > "$pf" 2>/dev/null ;;
esac
exit $rc
