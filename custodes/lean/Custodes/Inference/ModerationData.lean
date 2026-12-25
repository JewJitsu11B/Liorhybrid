import Custodes.Inference.Moderation

/-! # Observation points as written (family F4)

An observation point written straight into `Fin n` would be read as its remainder modulo `n`, so the value would
count at another point. `pointsOf` takes the plain numbers with a proof that all are below `n`; `pointsOf_val`:
every observation sits at the written point. -/

namespace Custodes.Moderation

/-- Every written number names a point. -/
def pointsOK (n : ℕ) {k : ℕ} (l : Fin k → ℕ) : Bool := decide (∀ a, l a < n)

/-- The observation points as written. -/
def pointsOf (n : ℕ) {k : ℕ} (l : Fin k → ℕ) (h : pointsOK n l = true) : Fin k → Fin n :=
  fun a => ⟨l a, of_decide_eq_true h a⟩

theorem pointsOf_val {n k : ℕ} (l : Fin k → ℕ) (h : pointsOK n l = true) (a : Fin k) :
    (pointsOf n l h a).val = l a := rfl

example : pointsOK 3 ![0, 2] = true := by decide
-- planted: 5 would be read as point 2
example : pointsOK 3 ![0, 5] = false := by decide

end Custodes.Moderation
