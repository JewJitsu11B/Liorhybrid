"""Sample override hook: appends the event it receives on stdin to .custodiet/override_hook_sample.log.

It does nothing else, so it is safe to try. Enable it in custodiet.toml:

    [hooks]
    on_override = ["{python} tools/notify_override.py"]

Hooks run with the project root as working directory and get one override event as JSON on stdin.
A non-zero exit marks the hook as failed in the override log (fatal only when hook_required = true)."""
from __future__ import annotations

import json
import sys
from pathlib import Path


def main() -> int:
    raw = sys.stdin.read()
    try:
        event = json.loads(raw)
    except ValueError:
        print("notify_override: stdin is not JSON", file=sys.stderr)
        return 1
    out = Path.cwd() / ".custodiet" / "override_hook_sample.log"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "a", encoding="utf-8") as f:
        f.write(json.dumps(event, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
