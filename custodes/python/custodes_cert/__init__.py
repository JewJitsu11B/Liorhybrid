"""custodes_cert: untrusted producers, a fixed-template Lean emitter, and a kernel runner.

Nothing in this package is trusted. A result is accepted only when the Lean kernel checks the
emitted certificate (`decide +kernel`) and the soundness theorem turns it into a Mathlib statement
whose axioms are within {propext, Classical.choice, Quot.sound}."""
SCHEMA = "custodes.cert/1"

import sys as _sys

# certificates carry integers far beyond Python's default 4300-digit str() guard
if hasattr(_sys, "set_int_max_str_digits"):
    _sys.set_int_max_str_digits(0)
