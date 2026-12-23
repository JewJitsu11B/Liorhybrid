#!/usr/bin/env bash
# The one place that installs sympy for Cadabra2's Python 3.12 module (pinning audit item 10).
#
#   bash tools/independent/cadabra/build_env.sh          # build it if missing; print its folder
#   bash tools/independent/cadabra/build_env.sh --path   # print the folder only (built or not)
#
# Installs requirements-py312.txt (sympy and mpmath, exact versions and wheel sha256) with --require-hashes
# --no-deps into ${CUSTODES_CADABRA_ENV_ROOT:-${XDG_CACHE_HOME:-~/.cache}/custodes}/cadabra-py312-<key>, where
# <key> is the first 16 hex digits of the lock file's sha256. A changed lock gives a new folder beside the old
# one; an existing folder is never modified. The folder is built in a temporary sibling and renamed into place
# only after both packages import, then made read-only, so a half-built folder is never used.
# tools/setup_env.sh and cadabra/run.sh call this; tools/independent/cadabra/run.sh uses the same folder.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
lock="$here/requirements-py312.txt"
key="$(sha256sum "$lock" | cut -c1-16)"
base="${CUSTODES_CADABRA_ENV_ROOT:-${XDG_CACHE_HOME:-$HOME/.cache}/custodes}"
dest="$base/cadabra-py312-$key"
if [ "${1:-}" = "--path" ]; then echo "$dest"; exit 0; fi
if [ -f "$dest/.custodes-lock-sha256" ]; then echo "$dest"; exit 0; fi
command -v python3.12 >/dev/null || { echo "cadabra env: python3.12 not found (Ubuntu: apt install python3.12)" >&2; exit 2; }
mkdir -p "$base"
tmp="$(mktemp -d "$base/.cadabra-py312-$key.XXXXXX")"
trap 'chmod -R u+w "$tmp" 2>/dev/null; rm -rf "$tmp"' EXIT
python3.12 -m pip install -q --disable-pip-version-check --no-input --require-hashes --no-deps \
  --target "$tmp" -r "$lock" >&2
env -i PATH=/usr/bin:/bin CADABRA_SYMPY="$tmp" python3.12 -I -c \
  'import os, sys; sys.path.insert(0, os.environ["CADABRA_SYMPY"]); import sympy, mpmath; assert sympy.__version__ == "1.14.0" and mpmath.__version__ == "1.3.0", (sympy.__version__, mpmath.__version__)'
sha256sum "$lock" | cut -d' ' -f1 > "$tmp/.custodes-lock-sha256"
chmod -R a-w "$tmp"
chmod u+w "$tmp"
if mv -T "$tmp" "$dest" 2>/dev/null; then
  chmod a-w "$dest"
  trap - EXIT
else
  # another builder won the race; its folder holds the same lock
  [ -f "$dest/.custodes-lock-sha256" ] || { echo "cadabra env: could not place $dest" >&2; exit 2; }
fi
echo "$dest"
