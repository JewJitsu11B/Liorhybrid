#!/bin/bash
# Install the opt-in git hooks of this checkout (never run automatically):
#   tools/install_hooks.sh [--force]
# commit-msg: refuses a `Fixes-Incident:` trailer naming an id that is not in the incident log
#   (tools/hooks/commit-msg; docs/plans/INCIDENT_LOG_PLAN.md, "Resolution lifecycle").
# The hook goes into the directory git uses for hooks here (core.hooksPath when set, else .git/hooks) as a
# two-line wrapper that runs this checkout's tools/hooks/commit-msg. An existing commit-msg that is not ours is
# left alone unless --force is given.
set -eu
here="$(cd "$(dirname "$0")" && pwd)"
force=0; [ "${1:-}" = "--force" ] && force=1
hooks="$(git -C "$here" rev-parse --path-format=absolute --git-path hooks)"
mkdir -p "$hooks"
dst="$hooks/commit-msg"
marker="# custodes commit-msg (tools/install_hooks.sh)"
if [ -e "$dst" ] && ! grep -qF "$marker" "$dst" && [ $force = 0 ]; then
  echo "install_hooks: $dst exists and is not ours; left alone (--force replaces it)" >&2
  exit 1
fi
printf '#!/bin/sh\n%s\nexec "%s" "$@"\n' "$marker" "$here/hooks/commit-msg" > "$dst"
chmod +x "$dst" "$here/hooks/commit-msg"
echo "install_hooks: commit-msg installed in $dst"
