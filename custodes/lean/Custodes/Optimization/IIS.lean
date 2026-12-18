import Custodes.Optimization.LP

/-! # Minimal infeasibility: irreducible infeasible subsystems (on family F1)

The system is the F1 one, `A x ≤ b` with `x ≥ 0` (entrywise), `A` rational with `m` rows and `n` columns.
The sign constraints `x ≥ 0` are a fixed background: they are never removed, and every statement below
keeps them. A set `I` of rows is an **irreducible infeasible subsystem** (IIS) when

* no `x ≥ 0` satisfies every row of `I` (the subsystem is infeasible), and
* for every `j ∈ I` some `x ≥ 0` satisfies every row of `I` except `j` (every row is needed).

The certificate for `IsIIS A b I` is

* a Farkas vector `y ≥ 0` whose support lies inside `I`, with `yᵀ A ≥ 0` and `b ⬝ y < 0`: the F1
  infeasibility witness (`LP.checkInfeasible`) restricted to the rows of `I`, and
* one point per row `j` of `I`, each `x ≥ 0` and satisfying every row of `I` except `j`.

`iis_sound` states the claim over the **reals**; the checker `checkIIS` decides it on exactly the
certificate's rationals. An IIS certificate says nothing about other IISs of the same system: it does not
state that this IIS is the only one, nor the smallest. `IsIIS.not_feasible` hands the whole system's
infeasibility (`¬ ∃ x, LP.Feasible A b x`) to any F1 consumer, so the certificate serves any F1 linear
system, for example a budget that cannot be met.

Rows are named by their indices `0 .. m - 1`, given as a list of natural numbers read by `rowSet`; the
checker itself refuses an index out of range or repeated, so the listed rows are exactly the set claimed.
-/

namespace Custodes.IIS

open Matrix Finset

variable {m n : ℕ}

section Generic

variable {K : Type*} [Field K] [LinearOrder K] [IsStrictOrderedRing K]

/-- `x ≥ 0` satisfies every row of `I` (rows outside `I` are not imposed). -/
def FeasibleOn (A : Matrix (Fin m) (Fin n) K) (b : Fin m → K) (I : Finset (Fin m)) (x : Fin n → K) :
    Prop :=
  (∀ i ∈ I, (A *ᵥ x) i ≤ b i) ∧ ∀ j, 0 ≤ x j

/-- `I` is an irreducible infeasible subsystem of `A x ≤ b, x ≥ 0`: infeasible, and feasible once any
one of its rows is removed (`x ≥ 0` is never removed). -/
def IsIIS (A : Matrix (Fin m) (Fin n) K) (b : Fin m → K) (I : Finset (Fin m)) : Prop :=
  (¬ ∃ x, FeasibleOn A b I x) ∧ ∀ j ∈ I, ∃ x, FeasibleOn A b (I.erase j) x

omit [IsStrictOrderedRing K] in
/-- On every row, `FeasibleOn` is the F1 feasibility of `LP.Feasible`. -/
lemma feasibleOn_univ {A : Matrix (Fin m) (Fin n) K} {b : Fin m → K} {x : Fin n → K} :
    FeasibleOn A b univ x ↔ LP.Feasible A b x := by
  simp [FeasibleOn, LP.Feasible]

/-- A Farkas vector supported inside `I` excludes every point that satisfies the rows of `I`. -/
theorem no_feasibleOn_of_farkas {A : Matrix (Fin m) (Fin n) K} {b : Fin m → K} {I : Finset (Fin m)}
    {y : Fin m → K} (hy : ∀ i, 0 ≤ y i) (hsupp : ∀ i, i ∉ I → y i = 0)
    (hyA : ∀ j, 0 ≤ (y ᵥ* A) j) (hb : y ⬝ᵥ b < 0) : ¬ ∃ x, FeasibleOn A b I x := by
  rintro ⟨x, hx, hx0⟩
  have h1 : 0 ≤ (y ᵥ* A) ⬝ᵥ x := Finset.sum_nonneg fun j _ => mul_nonneg (hyA j) (hx0 j)
  have h2 : y ⬝ᵥ (A *ᵥ x) ≤ y ⬝ᵥ b := by
    refine Finset.sum_le_sum fun i _ => ?_
    by_cases hi : i ∈ I
    · exact mul_le_mul_of_nonneg_left (hx i hi) (hy i)
    · simp [hsupp i hi]
  rw [← dotProduct_mulVec] at h1
  linarith

omit [IsStrictOrderedRing K] in
/-- An infeasible subsystem makes the whole system infeasible: adding rows removes points. -/
theorem IsIIS.not_feasible {A : Matrix (Fin m) (Fin n) K} {b : Fin m → K} {I : Finset (Fin m)}
    (h : IsIIS A b I) : ¬ ∃ x, LP.Feasible A b x := by
  rintro ⟨x, hx, hx0⟩
  exact h.1 ⟨x, fun i _ => hx i, hx0⟩

end Generic

/-! ## Data and checkers -/

/-- The rows named by a list of indices (an index `≥ m` names no row; `checkIIS` refuses one). -/
def rowSet (rows : List ℕ) : Finset (Fin m) := univ.filter fun i => (i : ℕ) ∈ rows

/-- `x ≥ 0` satisfies every row of `I` except the row with index `r`. -/
def checkDeleted (A : Matrix (Fin m) (Fin n) ℚ) (b : Fin m → ℚ) (I : Finset (Fin m)) (r : ℕ)
    (x : Fin n → ℚ) : Bool :=
  decide ((∀ i ∈ I, (i : ℕ) ≠ r → (A *ᵥ x) i ≤ b i) ∧ ∀ j, 0 ≤ x j)

/-- One point per listed row, in order: the `k`-th point satisfies `I` without the `k`-th row. The
lists must have the same length. -/
def checkPoints (A : Matrix (Fin m) (Fin n) ℚ) (b : Fin m → ℚ) (I : Finset (Fin m)) :
    List ℕ → List (Fin n → ℚ) → Bool
  | r :: rs, x :: xs => checkDeleted A b I r x && checkPoints A b I rs xs
  | [], [] => true
  | _ :: _, [] => false
  | [], _ :: _ => false

/-- The IIS certificate: the listed rows are in range and distinct; `y` vanishes outside them and is an
F1 Farkas vector (`LP.checkInfeasible`); and every listed row has its deletion point. -/
def checkIIS (A : Matrix (Fin m) (Fin n) ℚ) (b : Fin m → ℚ) (rows : List ℕ) (y : Fin m → ℚ)
    (pts : List (Fin n → ℚ)) : Bool :=
  decide ((∀ r ∈ rows, r < m) ∧ rows.Nodup ∧ ∀ i : Fin m, (i : ℕ) ∉ rows → y i = 0) &&
    LP.checkInfeasible A b y && checkPoints A b (rowSet rows) rows pts

/-! ## Soundness -/

lemma deleted_real {A : Matrix (Fin m) (Fin n) ℚ} {b : Fin m → ℚ} {I : Finset (Fin m)} {r : ℕ}
    {x : Fin n → ℚ} (h : checkDeleted A b I r x = true) {j : Fin m} (hj : (j : ℕ) = r) :
    FeasibleOn (LP.rm A) (LP.rv b) (I.erase j) (LP.rv x) := by
  obtain ⟨h1, h2⟩ := of_decide_eq_true h
  refine ⟨fun i hi => ?_, fun k => by exact_mod_cast h2 k⟩
  rw [Finset.mem_erase] at hi
  rw [LP.rm_mulVec]
  exact_mod_cast h1 i hi.2 fun hr => hi.1 (Fin.ext (hr.trans hj.symm))

lemma points_sound {A : Matrix (Fin m) (Fin n) ℚ} {b : Fin m → ℚ} {I : Finset (Fin m)} :
    ∀ {rs : List ℕ} {ps : List (Fin n → ℚ)}, checkPoints A b I rs ps = true →
      ∀ j : Fin m, (j : ℕ) ∈ rs → ∃ x : Fin n → ℝ, FeasibleOn (LP.rm A) (LP.rv b) (I.erase j) x
  | [], _, _, j, hj => by simp at hj
  | _ :: _, [], h, _, _ => by simp [checkPoints] at h
  | r :: rs, x :: xs, h, j, hj => by
    simp only [checkPoints, Bool.and_eq_true] at h
    rcases List.mem_cons.mp hj with hj | hj
    · exact ⟨_, deleted_real h.1 hj⟩
    · exact points_sound h.2 j hj

/-- **Minimal infeasibility** (an impossibility certificate with a minimality part): no real `x ≥ 0`
satisfies the listed rows, and removing any one of them leaves a real feasible point. -/
theorem iis_sound {A : Matrix (Fin m) (Fin n) ℚ} {b : Fin m → ℚ} {rows : List ℕ} {y : Fin m → ℚ}
    {pts : List (Fin n → ℚ)} (h : checkIIS A b rows y pts = true) :
    IsIIS (LP.rm A) (LP.rv b) (rowSet rows) := by
  simp only [checkIIS, Bool.and_eq_true] at h
  obtain ⟨⟨hd, hinf⟩, hpts⟩ := h
  obtain ⟨_, _, hsupp⟩ := of_decide_eq_true hd
  obtain ⟨h1, h2, h3⟩ := of_decide_eq_true hinf
  refine ⟨no_feasibleOn_of_farkas (y := LP.rv y) (fun i => by exact_mod_cast h1 i) (fun i hi => ?_)
    (fun j => by rw [LP.rm_vecMul]; exact_mod_cast h2 j) (by rw [LP.rv_dot]; exact_mod_cast h3),
    fun j hj => points_sound hpts j ?_⟩
  · have hr : (i : ℕ) ∉ rows := by simpa [rowSet] using hi
    simp [hsupp i hr]
  · simpa [rowSet] using hj

/-! ## Smoke tests, checked by the kernel -/

/-- `x₀ + x₁ ≥ 3`, `x₀ ≤ 1`, `x₁ ≤ 1`: every two rows are feasible, all three are not (`y = (1, 1, 1)`). -/
example : checkIIS !![-1, -1; 1, 0; 0, 1] ![-3, 1, 1] [0, 1, 2] ![1, 1, 1]
    [![0, 0], ![2, 1], ![1, 2]] = true := by decide +kernel

/-- The same with a redundant fourth row `x₀ ≤ 5` claimed: not minimal, its point cannot exist. -/
example : checkIIS !![-1, -1; 1, 0; 0, 1; 1, 0] ![-3, 1, 1, 5] [0, 1, 2, 3] ![1, 1, 1, 0]
    [![0, 0], ![2, 1], ![1, 2], ![1, 1]] = false := by decide +kernel

/-- `x₀ ≥ 2` with `x₀ ≤ 1` (rows 0, 1) and `x₀ ≤ 0` (row 2): a Farkas vector on rows 0 and 2 is refused
for the claimed set `{0, 1}` (support outside the set), although `{0, 1}` is an IIS. -/
example : checkIIS !![-1; 1; 1] ![-2, 1, 0] [0, 1] ![1, 0, 1] [![0], ![2]] = false := by decide +kernel

/-- A deletion point that violates a kept row is refused: `(0, 0)` breaks `x₀ + x₁ ≥ 3` when row 1 is
the one deleted. -/
example : checkIIS !![-1, -1; 1, 0; 0, 1] ![-3, 1, 1] [0, 1, 2] ![1, 1, 1]
    [![0, 0], ![0, 0], ![1, 2]] = false := by decide +kernel

end Custodes.IIS
