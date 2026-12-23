#!/usr/bin/env bash
# Claude Code hook: runs the verification battery automatically (no prompts).
#   battery_hook.sh edit    PostToolUse on Write|Edit: fast tier for the paper the file belongs to
#   battery_hook.sh commit  PreToolUse on Bash git commit: full tier for every staged paper; blocks on FAIL
# A paper is a directory under docs/paper/ or docs/papers/ that holds a .tex file. Lean edits map to the papers whose
# LEAN_FILES list the file.
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
MODE="$1"; input=$(cat)
papers_for() { # path relative to ROOT -> paper dirs
  case "$1" in
    docs/paper/*|docs/papers/*) d=$(echo "$1" | cut -d/ -f1-3); ls "$ROOT/$d"/*.tex >/dev/null 2>&1 && echo "$d" ;;
    canonicalization/lean/*) rel=${1#canonicalization/lean/}
      grep -lxF "$rel" "$ROOT"/docs/paper/*/LEAN_FILES "$ROOT"/docs/papers/*/LEAN_FILES 2>/dev/null | xargs -r -n1 dirname | sed "s|^$ROOT/||" ;;
  esac
}
if [ "$MODE" = edit ]; then
  f=$(echo "$input" | jq -r '.tool_input.file_path // .tool_response.filePath // empty'); f=${f#$ROOT/}
  case "$f" in *BATTERY_REPORT.txt|*.pdf|*.log|*.aux) exit 0;; esac
  dirs=$(papers_for "$f")
else
  cmd=$(echo "$input" | jq -r '.tool_input.command // empty')
  echo "$cmd" | grep -qE '(^|[;&| ])git( -C [^ ]+)? commit' || exit 0
  # staged, unstaged and untracked changes: the command may stage files itself ("git add ... && git commit")
  dirs=$(cd "$ROOT" && { git diff --cached --name-only; git diff --name-only; git ls-files -o --exclude-standard; } \
    | while read -r p; do papers_for "$p"; done | sort -u)
fi
[ -z "$dirs" ] && exit 0
rc=0
for d in $dirs; do
  tier=""; [ "$MODE" = commit ] && tier=--full
  bash "$ROOT/docs/paper_standard/run_battery.sh" "$ROOT/$d" $tier > /dev/null 2>&1 || rc=1
done
if [ $rc -ne 0 ]; then
  { echo "Verification battery FAILED for: $dirs"; for d in $dirs; do grep -E 'FAIL|^    ' "$ROOT/$d/BATTERY_REPORT.txt"; done; } >&2
  exit 2   # blocks the commit (PreToolUse) / wakes Claude with the failure (async PostToolUse)
fi
exit 0
