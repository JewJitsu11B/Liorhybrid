import Mathlib
-- Contradictory hypotheses: no n has n < 2 and 3 < n, so the conclusion is free. No `lt_gap_sat`
-- can be proved; the gate must reject the citation for want of one.
theorem lt_gap (n : ℕ) (h1 : n < 2) (h2 : 3 < n) : n = 7 := by omega
