"""A stand-in gate for G0's own fixtures. Reads [dummy] verdict = pass | fail | crash."""
import sys, tomllib
cfg = tomllib.load(open(sys.argv[2], "rb")).get("dummy", {})
v = cfg.get("verdict", "crash")
print(cfg.get("message", ""))
sys.exit({"pass": 0, "fail": 1}.get(v, 2))
