import Challenge.Custodes_Algebra_NonAbelian
import Challenge.Custodes_Matrix_Transport
-- Challenge definitions mirroring Custodes.Algebra.NonAbelianLie, bootstrapped from the library by tools/challenge_bootstrap.py:
-- proofs replaced by sorry, theorems written as lemma, cited theorems renamed *_challenge_stmt.

/-! # Nonabelian gluing with Lie-group coefficients: SU(n) for any n (examples SU(2), SU(3))

The structure group is `SU n := Matrix.specialUnitaryGroup (Fin n) ℂ`, all of it, not a finite
subgroup. Transition functions are given by matrices over the Gaussian rationals `ℚ(i)` (`QI`);
the kernel decides each identity exactly over `QI`, and `QI.toC` (an injective star-ring map)
carries the result into ℂ.

Because `SU n` is infinite, inequivalence cannot be decided by trying every conjugator. The
certificate is a **Wilson loop**: the trace of the holonomy around a closed loop is a gauge
invariant (`trace_conj`), so different traces prove that no gauge change in `SU(n, ℂ)` (rational or
not) relates the two bundles (`not_cohom_of_trace`). The other certificates:
* `obstructed_of_checkQ`: a closed loop whose holonomy is not the identity;
* `trivial_of_checkQ`: an explicit gauge with values in `SU(n)` over `ℚ(i)`;
* `conj_of_checkQ`: an explicit `c ∈ SU(n)` conjugating one holonomy to another;
* `cocycle_of_checkQ`: the flatness condition on every triangle. -/

namespace Custodes.NonAbelian.Lie

open Matrix Custodes Custodes.Cert Custodes.NonAbelian

noncomputable section

variable {n m : ℕ}

/-- The special unitary group `SU(n)` over ℂ. -/
abbrev SU (n : ℕ) := Matrix.specialUnitaryGroup (Fin n) ℂ

/-- A `ℚ(i)` matrix lies in `SU(n)`: `A Aᴴ = 1` and `det A = 1`, decided exactly. -/
def checkSU (A : Matrix (Fin n) (Fin n) QI) : Bool := checkUnitary A && checkDet A 1

lemma mem_SU {A : Matrix (Fin n) (Fin n) QI} (h : checkSU A = true) :
    toCM A ∈ specialUnitaryGroup (Fin n) ℂ := sorry
/-- The element of `SU(n)` a checked `ℚ(i)` matrix defines (the identity if the check fails). -/
noncomputable def ofQI (A : Matrix (Fin n) (Fin n) QI) : SU n :=
  if h : checkSU A = true then ⟨toCM A, mem_SU h⟩ else 1

lemma ofQI_val {A : Matrix (Fin n) (Fin n) QI} (h : checkSU A = true) :
    ((ofQI A : SU n) : Matrix (Fin n) (Fin n) ℂ) = toCM A := sorry
/-- An `SU(n)`-valued cochain from a table of `ℚ(i)` matrices. -/
noncomputable def liftC (gq : Fin m → Fin m → Matrix (Fin n) (Fin n) QI) : Fin m → Fin m → SU n :=
  fun i j => ofQI (gq i j)

lemma coe_inv (x : SU n) : ((x⁻¹ : SU n) : Matrix (Fin n) (Fin n) ℂ) = (x : Matrix _ _ ℂ)ᴴ := sorry
/-! ## Holonomy computed over `ℚ(i)` -/

def stepQ (gq : Fin m → Fin m → Matrix (Fin n) (Fin n) QI) (a b : Fin m) :
    Bool → Matrix (Fin n) (Fin n) QI
  | true => gq a b
  | false => (gq b a)ᴴ

def holQ (gq : Fin m → Fin m → Matrix (Fin n) (Fin n) QI) :
    Fin m → List (Fin m × Bool) → Matrix (Fin n) (Fin n) QI
  | _, [] => 1
  | a, (b, f) :: p => stepQ gq a b f * holQ gq b p

/-- Every transition function the path uses passes `checkSU`. -/
def pathSU (gq : Fin m → Fin m → Matrix (Fin n) (Fin n) QI) : Fin m → List (Fin m × Bool) → Bool
  | _, [] => true
  | a, (b, f) :: p => (if f then checkSU (gq a b) else checkSU (gq b a)) && pathSU gq b p

lemma hol_lift {gq : Fin m → Fin m → Matrix (Fin n) (Fin n) QI} :
    ∀ (a : Fin m) (p : List (Fin m × Bool)), pathSU gq a p = true →
      ((hol (liftC gq) a p : SU n) : Matrix (Fin n) (Fin n) ℂ) = toCM (holQ gq a p) := sorry
/-! ## Wilson loops: the trace is a class function -/

lemma trace_conj (c x : SU n) :
    ((c * x * c⁻¹ : SU n) : Matrix (Fin n) (Fin n) ℂ).trace = (x : Matrix (Fin n) (Fin n) ℂ).trace := sorry
/-! ## Certificates -/

/-- **Wilson-loop certificate of inequivalence.** A closed loop around which the two bundles have
holonomies of different trace: no gauge change in `SU(n, ℂ)` relates them. -/
lemma not_cohom_of_trace_challenge_stmt {N : Nerve m} {gq gq' : Fin m → Fin m → Matrix (Fin n) (Fin n) QI}
    {a : Fin m} {p : List (Fin m × Bool)} (hp : onEdges N a p = true) (hc : endpt a p = a)
    (hs : pathSU gq a p = true) (hs' : pathSU gq' a p = true)
    (ht : (holQ gq a p).trace ≠ (holQ gq' a p).trace) :
    ¬ Cohom N (liftC gq) (liftC gq') := sorry
/-- **Obstruction.** A closed loop with holonomy `≠ 1`. -/
lemma obstructed_of_checkQ {N : Nerve m} {gq : Fin m → Fin m → Matrix (Fin n) (Fin n) QI}
    {a : Fin m} {p : List (Fin m × Bool)} (hp : onEdges N a p = true) (hc : endpt a p = a)
    (hs : pathSU gq a p = true) (hne : holQ gq a p ≠ 1) : ¬ IsTrivial N (liftC gq) := sorry
/-- Check of an explicit `SU(n)` gauge trivializing `gq`: `gq i j = hq i * (hq j)ᴴ` on edges. -/
def checkTrivialQ (N : Nerve m) (gq : Fin m → Fin m → Matrix (Fin n) (Fin n) QI)
    (hq : Fin m → Matrix (Fin n) (Fin n) QI) : Bool :=
  (List.finRange m).all (fun v => checkSU (hq v)) &&
    N.edges.all (fun e => checkSU (gq e.1 e.2) && decide (gq e.1 e.2 = hq e.1 * (hq e.2)ᴴ))

lemma trivial_of_checkQ_challenge_stmt {N : Nerve m} {gq : Fin m → Fin m → Matrix (Fin n) (Fin n) QI}
    {hq : Fin m → Matrix (Fin n) (Fin n) QI} (c : checkTrivialQ N gq hq = true) :
    IsTrivial N (liftC gq) := sorry
/-- Check of an explicit conjugator `c ∈ SU(n)` with `c X = Y c`. -/
def checkConjQ (c X Y : Matrix (Fin n) (Fin n) QI) : Bool :=
  checkSU c && decide (c * X = Y * c)

lemma conj_of_checkQ {gq gq' : Fin m → Fin m → Matrix (Fin n) (Fin n) QI}
    {a : Fin m} {p : List (Fin m × Bool)} {c : Matrix (Fin n) (Fin n) QI}
    (hs : pathSU gq a p = true) (hs' : pathSU gq' a p = true)
    (hk : checkConjQ c (holQ gq a p) (holQ gq' a p) = true) :
    ∃ u : SU n, u * hol (liftC gq) a p * u⁻¹ = hol (liftC gq') a p := sorry
/-- Check of the flatness (cocycle) condition, with every transition function in `SU(n)`. -/
def checkCocycleQ (N : Nerve m) (gq : Fin m → Fin m → Matrix (Fin n) (Fin n) QI) : Bool :=
  N.tris.all fun t => checkSU (gq t.1 t.2.1) && checkSU (gq t.2.1 t.2.2) &&
    checkSU (gq t.1 t.2.2) && decide (gq t.1 t.2.1 * gq t.2.1 t.2.2 = gq t.1 t.2.2)

lemma cocycle_of_checkQ {N : Nerve m} {gq : Fin m → Fin m → Matrix (Fin n) (Fin n) QI}
    (c : checkCocycleQ N gq = true) : IsCocycle N (liftC gq) := sorry
end

end Custodes.NonAbelian.Lie
