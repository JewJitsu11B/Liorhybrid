#!/bin/bash
# Operation Library Builder: certify Mathlib modules into the Cert Library on this machine's own systemd user
# timer, with no session or model involved. Every batch goes through G3's checks (python/custodes_cert/certbatch.py).
#
#   tools/library_builder.sh install [--every 2min] [--jobs 4] [--batch 8]    write and start the timer
#   tools/library_builder.sh uninstall                                         stop and remove it
#   tools/library_builder.sh status                                            timer, last run, Library counts
#   tools/library_builder.sh run-now                                           one run in the foreground
#
# Each run: batches until 50 minutes are used, then a pause of --every, through tools/timed.sh at --priority low (any real job takes the memory
# first), stops at the first failing batch. Without a signing key a run is refused (exit 2) and does nothing;
# set CERTBATCH_ALLOW_UNSIGNED=1 in ~/.config/custodes/library-builder.env to measure without signing
# (unsigned bundles never count for a release and are redone once a key exists).
# Logs: journalctl --user -u custodes-library-builder; per batch: $CUSTODES_ALEXANDRIA/certbatch/log.jsonl.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
UNIT=custodes-library-builder
UD="$HOME/.config/systemd/user"
ENVF="$HOME/.config/custodes/library-builder.env"
PY="${CUSTODES_PYTHON:-$HOME/.venvs/custodes/bin/python}"

cmd="${1:-status}"; shift || true
EVERY=2min; JOBS=4; BATCH=8
while [ $# -gt 0 ]; do
  case "$1" in
    --every) EVERY="$2"; shift 2;;
    --jobs) JOBS="$2"; shift 2;;
    --batch) BATCH="$2"; shift 2;;
    *) echo "unknown option $1" >&2; exit 2;;
  esac
done

case "$cmd" in
  install)
    mkdir -p "$UD" "$(dirname "$ENVF")"
    [ -f "$ENVF" ] || printf '# Operation Library Builder settings (read by the service on each run)\nCERTBATCH_JOBS=%s\nCERTBATCH_SIZE=%s\n# CERTBATCH_ALLOW_UNSIGNED=1\n# CUSTODES_SIGNING_KEY=\n' "$JOBS" "$BATCH" > "$ENVF"
    cat > "$UD/$UNIT.service" <<EOF
[Unit]
Description=Custodiet Scientiam: Operation Library Builder (certify Mathlib into the Cert Library)

[Service]
Type=oneshot
Nice=15
IOSchedulingClass=idle
EnvironmentFile=-$ENVF
Environment=PYTHONDONTWRITEBYTECODE=1 CUSTODES_ROOT=$ROOT PYTHONPATH=$ROOT/python PATH=$HOME/.elan/bin:/usr/local/bin:/usr/bin:/bin
WorkingDirectory=$ROOT
ExecStart=/bin/bash -c 'exec bash "$ROOT/tools/timed.sh" certbatch --budget 40 --priority low -- "$PY" -m custodes_cert.certbatch run \${CERTBATCH_ALLOW_UNSIGNED:+--allow-unsigned}'
SuccessExitStatus=1 2
TimeoutStartSec=3h
EOF
    cat > "$UD/$UNIT.timer" <<EOF
[Unit]
Description=Run the Operation Library Builder every $EVERY after the last run ends

[Timer]
OnBootSec=10min
OnUnitInactiveSec=$EVERY
Unit=$UNIT.service

[Install]
WantedBy=timers.target
EOF
    systemctl --user daemon-reload
    systemctl --user enable --now "$UNIT.timer"
    echo "installed: $UD/$UNIT.{service,timer}; settings $ENVF; checkout $ROOT"
    systemctl --user list-timers "$UNIT.timer" --no-pager | head -3 ;;
  uninstall)
    systemctl --user disable --now "$UNIT.timer" 2>/dev/null || true
    rm -f "$UD/$UNIT.service" "$UD/$UNIT.timer"
    systemctl --user daemon-reload
    echo "removed (settings $ENVF and the Library are kept)" ;;
  status)
    systemctl --user list-timers "$UNIT.timer" --no-pager 2>/dev/null | head -3 || true
    systemctl --user status "$UNIT.service" --no-pager 2>/dev/null | sed -n 1,4p || true
    CUSTODES_ROOT="$ROOT" PYTHONPATH="$ROOT/python" "$PY" -m custodes_cert.certbatch status ;;
  run-now)
    set -a; [ -f "$ENVF" ] && . "$ENVF"; set +a
    CUSTODES_ROOT="$ROOT" PYTHONPATH="$ROOT/python" exec bash "$ROOT/tools/timed.sh" certbatch --budget 40 \
      --priority low -- "$PY" -m custodes_cert.certbatch run ${CERTBATCH_ALLOW_UNSIGNED:+--allow-unsigned} ;;
  *) echo "usage: $0 install|uninstall|status|run-now" >&2; exit 2 ;;
esac
