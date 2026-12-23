#!/bin/bash
# Install the opt-in git hooks of this checkout (never run automatically):
#   tools/install_hooks.sh [--force]
# commit-msg: refuses a `Fixes-Incident:` trailer naming an id that is not in the incident log
#   (tools/hooks/commit-msg; docs/plans/INCIDENT_LOG_PLAN.md, "Resolution lifecycle").
# post-rewrite, post-merge: after a rebase, an amend, a merge or a pull, regenerate and commit the registered
#   generated files that went stale (tools/hooks/post-rewrite, tools/hooks/post-merge running
#   tools/git_maint.py fix --only generated-stale). They print what they did and never fail a git command.
# Each hook goes into the directory git uses for hooks here (core.hooksPath when set, else .git/hooks) as a
# two-line wrapper that runs this checkout's tools/hooks/<name>. If any of the three exists and is not ours,
# nothing is installed unless --force is given. A clone with core.hooksPath=.githooks already has post-rewrite and
# post-merge as tracked wrappers (<repository top>/.githooks, beside pre-commit); those are left in place, never
# overwritten, even with --force.
set -eu
here="$(cd "$(dirname "$0")" && pwd)"
force=0; [ "${1:-}" = "--force" ] && force=1
hooks="$(git -C "$here" rev-parse --path-format=absolute --git-path hooks)"
mkdir -p "$hooks"
names="commit-msg post-rewrite post-merge"
tracked() {   # tracked NAME: the hooks directory already holds the repository's tracked wrapper for NAME
  [ -f "$hooks/$1" ] && grep -qF "# custodes tracked hook: $1." "$hooks/$1"
}
foreign=0
for name in $names; do
  dst="$hooks/$name"
  marker="# custodes $name (tools/install_hooks.sh)"
  tracked "$name" && continue
  if [ -e "$dst" ] && ! grep -qF "$marker" "$dst" && [ $force = 0 ]; then
    echo "install_hooks: $dst exists and is not ours; left alone (--force replaces it)" >&2
    foreign=1
  fi
done
[ $foreign = 0 ] || { echo "install_hooks: nothing installed" >&2; exit 1; }
for name in $names; do
  dst="$hooks/$name"
  marker="# custodes $name (tools/install_hooks.sh)"
  if tracked "$name"; then
    echo "install_hooks: $name is the tracked wrapper in $hooks; left in place (it runs tools/hooks/$name)"
    continue
  fi
  printf '#!/bin/sh\n%s\nexec "%s" "$@"\n' "$marker" "$here/hooks/$name" > "$dst"
  chmod +x "$dst" "$here/hooks/$name"
  echo "install_hooks: $name installed in $dst"
done
