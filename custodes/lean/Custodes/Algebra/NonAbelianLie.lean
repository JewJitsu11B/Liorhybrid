import Custodes.Algebra.NonAbelian
import Custodes.Matrix.Transport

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

theorem mem_SU {A : Matrix (Fin n) (Fin n) QI} (h : checkSU A = true) :
    toCM A ∈ specialUnitaryGroup (Fin n) ℂ := by
  simp only [checkSU, Bool.and_eq_true] at h
  rw [mem_specialUnitaryGroup_iff]
  exact ⟨unitary_C h.1, by rw [det_C h.2, QI.toC_one]⟩

/-- The element of `SU(n)` a checked `ℚ(i)` matrix defines (the identity if the check fails). -/
noncomputable def ofQI (A : Matrix (Fin n) (Fin n) QI) : SU n :=
  if h : checkSU A = true then ⟨toCM A, mem_SU h⟩ else 1

theorem ofQI_val {A : Matrix (Fin n) (Fin n) QI} (h : checkSU A = true) :
    ((ofQI A : SU n) : Matrix (Fin n) (Fin n) ℂ) = toCM A := by
  simp [ofQI, h]

/-- An `SU(n)`-valued cochain from a table of `ℚ(i)` matrices. -/
noncomputable def liftC (gq : Fin m → Fin m → Matrix (Fin n) (Fin n) QI) : Fin m → Fin m → SU n :=
  fun i j => ofQI (gq i j)

theorem coe_inv (x : SU n) : ((x⁻¹ : SU n) : Matrix (Fin n) (Fin n) ℂ) = (x : Matrix _ _ ℂ)ᴴ := by
  rw [← star_eq_inv, specialUnitaryGroup.coe_star, star_eq_conjTranspose]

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

theorem hol_lift {gq : Fin m → Fin m → Matrix (Fin n) (Fin n) QI} :
    ∀ (a : Fin m) (p : List (Fin m × Bool)), pathSU gq a p = true →
      ((hol (liftC gq) a p : SU n) : Matrix (Fin n) (Fin n) ℂ) = toCM (holQ gq a p)
  | a, [], _ => by simp [hol, holQ, toCM_one]
  | a, (b, f) :: p, hp => by
    simp only [pathSU, Bool.and_eq_true] at hp
    have ih := hol_lift b p hp.2
    simp only [hol, holQ, Submonoid.coe_mul, ih, toCM_mul]
    cases f with
    | true => simp only [step, stepQ, liftC]; rw [ofQI_val (by simpa using hp.1)]
    | false =>
      simp only [step, stepQ, liftC]
      rw [coe_inv, ofQI_val (by simpa using hp.1), toCM_conjTranspose]

/-! ## Wilson loops: the trace is a class function -/

theorem trace_conj (c x : SU n) :
    ((c * x * c⁻¹ : SU n) : Matrix (Fin n) (Fin n) ℂ).trace = (x : Matrix (Fin n) (Fin n) ℂ).trace := by
  have hc : (c : Matrix (Fin n) (Fin n) ℂ)ᴴ * c = 1 := by
    have := (mem_unitaryGroup_iff').mp (specialUnitaryGroup_le_unitaryGroup c.2)
    rwa [star_eq_conjTranspose] at this
  rw [Submonoid.coe_mul, Submonoid.coe_mul, coe_inv, trace_mul_comm, ← Matrix.mul_assoc, hc,
    Matrix.one_mul]

/-! ## Certificates -/

/-- **Wilson-loop certificate of inequivalence.** A closed loop around which the two bundles have
holonomies of different trace: no gauge change in `SU(n, ℂ)` relates them. -/
theorem not_cohom_of_trace {N : Nerve m} {gq gq' : Fin m → Fin m → Matrix (Fin n) (Fin n) QI}
    {a : Fin m} {p : List (Fin m × Bool)} (hp : onEdges N a p = true) (hc : endpt a p = a)
    (hs : pathSU gq a p = true) (hs' : pathSU gq' a p = true)
    (ht : (holQ gq a p).trace ≠ (holQ gq' a p).trace) :
    ¬ Cohom N (liftC gq) (liftC gq') := by
  rintro ⟨h, hh⟩
  have := hol_gauge hh a p hp
  rw [hc] at this
  apply ht
  apply QI.toC_injective
  rw [← toCM_trace, ← toCM_trace, ← hol_lift a p hs, ← hol_lift a p hs', this, trace_conj]

/-- **Obstruction.** A closed loop with holonomy `≠ 1`. -/
theorem obstructed_of_checkQ {N : Nerve m} {gq : Fin m → Fin m → Matrix (Fin n) (Fin n) QI}
    {a : Fin m} {p : List (Fin m × Bool)} (hp : onEdges N a p = true) (hc : endpt a p = a)
    (hs : pathSU gq a p = true) (hne : holQ gq a p ≠ 1) : ¬ IsTrivial N (liftC gq) := by
  refine not_trivial_of_hol hp hc fun h1 => hne (toCM_injective ?_)
  rw [← hol_lift a p hs, h1, toCM_one]; rfl

/-- Check of an explicit `SU(n)` gauge trivializing `gq`: `gq i j = hq i * (hq j)ᴴ` on edges. -/
def checkTrivialQ (N : Nerve m) (gq : Fin m → Fin m → Matrix (Fin n) (Fin n) QI)
    (hq : Fin m → Matrix (Fin n) (Fin n) QI) : Bool :=
  (List.finRange m).all (fun v => checkSU (hq v)) &&
    N.edges.all (fun e => checkSU (gq e.1 e.2) && decide (gq e.1 e.2 = hq e.1 * (hq e.2)ᴴ))

theorem trivial_of_checkQ {N : Nerve m} {gq : Fin m → Fin m → Matrix (Fin n) (Fin n) QI}
    {hq : Fin m → Matrix (Fin n) (Fin n) QI} (c : checkTrivialQ N gq hq = true) :
    IsTrivial N (liftC gq) := by
  simp only [checkTrivialQ, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq] at c
  refine ⟨fun v => ofQI (hq v), fun e he => ?_⟩
  obtain ⟨hsu, heq⟩ := c.2 e he
  apply Subtype.ext
  simp only [liftC, Submonoid.coe_mul, coe_inv, mul_one]
  rw [ofQI_val hsu, ofQI_val (c.1 e.1 (List.mem_finRange _)), ofQI_val (c.1 e.2 (List.mem_finRange _)),
    heq, toCM_mul, toCM_conjTranspose]

/-- Check of an explicit conjugator `c ∈ SU(n)` with `c X = Y c`. -/
def checkConjQ (c X Y : Matrix (Fin n) (Fin n) QI) : Bool :=
  checkSU c && decide (c * X = Y * c)

theorem conj_of_checkQ {gq gq' : Fin m → Fin m → Matrix (Fin n) (Fin n) QI}
    {a : Fin m} {p : List (Fin m × Bool)} {c : Matrix (Fin n) (Fin n) QI}
    (hs : pathSU gq a p = true) (hs' : pathSU gq' a p = true)
    (hk : checkConjQ c (holQ gq a p) (holQ gq' a p) = true) :
    ∃ u : SU n, u * hol (liftC gq) a p * u⁻¹ = hol (liftC gq') a p := by
  simp only [checkConjQ, Bool.and_eq_true, decide_eq_true_eq] at hk
  refine ⟨ofQI c, Subtype.ext ?_⟩
  have hu : toCM c * (toCM c)ᴴ = 1 := by
    have := (mem_unitaryGroup_iff).mp (specialUnitaryGroup_le_unitaryGroup (mem_SU hk.1))
    rwa [star_eq_conjTranspose] at this
  rw [Submonoid.coe_mul, Submonoid.coe_mul, coe_inv, ofQI_val hk.1, hol_lift a p hs,
    hol_lift a p hs', ← toCM_mul, hk.2, toCM_mul, Matrix.mul_assoc, hu,
    Matrix.mul_one]

/-- Check of the flatness (cocycle) condition, with every transition function in `SU(n)`. -/
def checkCocycleQ (N : Nerve m) (gq : Fin m → Fin m → Matrix (Fin n) (Fin n) QI) : Bool :=
  N.tris.all fun t => checkSU (gq t.1 t.2.1) && checkSU (gq t.2.1 t.2.2) &&
    checkSU (gq t.1 t.2.2) && decide (gq t.1 t.2.1 * gq t.2.1 t.2.2 = gq t.1 t.2.2)

theorem cocycle_of_checkQ {N : Nerve m} {gq : Fin m → Fin m → Matrix (Fin n) (Fin n) QI}
    (c : checkCocycleQ N gq = true) : IsCocycle N (liftC gq) := by
  intro t ht
  simp only [checkCocycleQ, List.all_eq_true, Bool.and_eq_true, decide_eq_true_eq] at c
  obtain ⟨⟨⟨h1, h2⟩, h3⟩, h4⟩ := c t ht
  apply Subtype.ext
  simp only [liftC, Submonoid.coe_mul]
  rw [ofQI_val h1, ofQI_val h2, ofQI_val h3, ← toCM_mul, h4]

end

end Custodes.NonAbelian.Lie
