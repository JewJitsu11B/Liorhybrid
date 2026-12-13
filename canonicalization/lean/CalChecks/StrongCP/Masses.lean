/-
# Strong CP, Section 5: the quark-mass phase and the CKM phase

Lean checks for "Strong CP as a Property of the Algebraic Medium" (v17), Section 5
(Theorem 5.1, Lemma 5.3, Remark 5.4), Section 6 (Corollary 6.1, algebraic part) and the
anomaly bookkeeping `θ̄ = θ + arg det M`.  Exact statements quantified over all masses and all
unitary matrices; the independent Python checks are C1-C6 of `docs/paper/strong_cp/strong_cp_checks.py`.

Conventions:
* `Vᴴ` is the conjugate transpose; a unitary matrix is an element of
  `Matrix.unitaryGroup (Fin n) ℂ`.
* Readings: `D_u = diagonal (m_u, m_c, m_t)`, `D_d = diagonal (m_d, m_s, m_b)` with real
  positive entries; `M_u = D_u`, `M_d = V D_d Vᴴ`.
* Jarlskog invariant (0-indexed): `J(V) = Im (V 0 0 * V 1 1 * conj (V 0 1) * conj (V 1 0))`,
  i.e. `Im (V_ud V_cs V_us* V_cd*)`.  With this convention the identity of Lemma 4 holds
  with exactly the sign printed in the paper (eq. (4)), for all unitary `V` and all
  (even complex) diagonal entries.
* Phases are taken in `Real.Angle = ℝ/2πℤ`; `θ̄(θ, M) = θ + arg det M`.

Related existing code: `CalChecks/Category/Closure.lean` proves the `2×2` versions of the
closure facts (`cat_closure_coequalizes`, `cat_closure_fibre`); here the needed facts are
reproved for every `n` (they are one-liners) since the existing ones are stated for `M2`.
-/
import Mathlib

open Matrix Complex ComplexConjugate

namespace CalChecks.StrongCP

variable {n : Type*} [Fintype n] [DecidableEq n]

/-! ## Unitary helpers -/

/-- Helper for Theorem 2 / Remark 5 (checks C3-C9): `U Uᴴ = 1` for a unitary `U`. -/
theorem unitary_mul_conjTranspose (U : Matrix.unitaryGroup n ℂ) :
    (U : Matrix n n ℂ) * (U : Matrix n n ℂ)ᴴ = 1 := by
  have := (Matrix.mem_unitaryGroup_iff).1 U.2
  simpa [Matrix.star_eq_conjTranspose] using this

/-- Helper for Theorem 2 / Remark 5 (checks C3-C9): `Uᴴ U = 1` for a unitary `U`. -/
theorem conjTranspose_mul_unitary (U : Matrix.unitaryGroup n ℂ) :
    (U : Matrix n n ℂ)ᴴ * (U : Matrix n n ℂ) = 1 := by
  have := (Matrix.mem_unitaryGroup_iff').1 U.2
  simpa [Matrix.star_eq_conjTranspose] using this

/-- Helper for Theorem 2 / Remark 5 (checks C3-C9): `det U · det Uᴴ = 1` for a unitary `U`. -/
theorem det_mul_det_conjTranspose (U : Matrix.unitaryGroup n ℂ) :
    (U : Matrix n n ℂ).det * ((U : Matrix n n ℂ)ᴴ).det = 1 := by
  rw [← det_mul, unitary_mul_conjTranspose, det_one]

/-- Helper for Theorem 2 / Remark 5 (checks C3-C9): a unitary matrix has nonzero determinant. -/
theorem det_unitary_ne_zero (U : Matrix.unitaryGroup n ℂ) : (U : Matrix n n ℂ).det ≠ 0 := by
  intro h
  have := det_mul_det_conjTranspose U
  rw [h, zero_mul] at this
  exact zero_ne_one this

/-- Helper (Theorem 2, check C9): a unitary change of basis `A ↦ U A Uᴴ` preserves `det`. -/
theorem det_unitary_conj (U : Matrix.unitaryGroup n ℂ) (A : Matrix n n ℂ) :
    ((U : Matrix n n ℂ) * A * (U : Matrix n n ℂ)ᴴ).det = A.det := by
  rw [det_mul, det_mul]
  linear_combination A.det * det_mul_det_conjTranspose U

/-! ## S3.1  Theorem 2: the mass phase vanishes -/

/-- The diagonal reading `diag(m₁, …, mₙ)` as a complex matrix. -/
noncomputable def massDiag (m : n → ℝ) : Matrix n n ℂ := diagonal fun i => (m i : ℂ)

/-- Theorem 2 (checks C3, C4): for all diagonal readings `D_u, D_d` and every unitary
mixing `V`, with `M_u = D_u` and `M_d = V D_d Vᴴ`,
`det (M_u M_d) = (∏ m_u) (∏ m_d)` (a real number).  Valid for every `n`. -/
theorem det_massProduct (mu md : n → ℝ) (V : Matrix.unitaryGroup n ℂ) :
    (massDiag mu * ((V : Matrix n n ℂ) * massDiag md * (V : Matrix n n ℂ)ᴴ)).det
      = (((∏ i, mu i) * ∏ i, md i : ℝ) : ℂ) := by
  rw [det_mul, det_unitary_conj, massDiag, massDiag, det_diagonal, det_diagonal]
  push_cast; ring

/-- Theorem 2 (checks C3, C4, C7): with all masses positive, `det (M_u M_d) > 0` as a real
number, and hence `arg det (M_u M_d) = 0`. -/
theorem theorem2_arg_det_zero (mu md : n → ℝ) (hu : ∀ i, 0 < mu i) (hd : ∀ i, 0 < md i)
    (V : Matrix.unitaryGroup n ℂ) :
    0 < (∏ i, mu i) * ∏ i, md i ∧
    (massDiag mu * ((V : Matrix n n ℂ) * massDiag md * (V : Matrix n n ℂ)ᴴ)).det
      = (((∏ i, mu i) * ∏ i, md i : ℝ) : ℂ) ∧
    arg (massDiag mu * ((V : Matrix n n ℂ) * massDiag md * (V : Matrix n n ℂ)ᴴ)).det = 0 := by
  have hpos : 0 < (∏ i, mu i) * ∏ i, md i :=
    mul_pos (Finset.prod_pos fun i _ => hu i) (Finset.prod_pos fun i _ => hd i)
  refine ⟨hpos, det_massProduct mu md V, ?_⟩
  rw [det_massProduct]
  exact arg_ofReal_of_nonneg hpos.le

/-- Theorem 2, three generations (check C3): `det (M_u M_d) = m_u m_c m_t m_d m_s m_b`. -/
theorem theorem2_three (mu mc mt md ms mb : ℝ) (V : Matrix.unitaryGroup (Fin 3) ℂ) :
    (massDiag ![mu, mc, mt] *
        ((V : Matrix (Fin 3) (Fin 3) ℂ) * massDiag ![md, ms, mb] * (V : Matrix _ _ ℂ)ᴴ)).det
      = ((mu * mc * mt * md * ms * mb : ℝ) : ℂ) := by
  rw [det_massProduct]
  simp [Fin.prod_univ_three]; ring

/-- Theorem 2 (check C9): a common unitary change of basis `M ↦ Q M Qᴴ` applied to both
`M_u` and `M_d` leaves `det (M_u M_d)` unchanged; valid for arbitrary `M_u, M_d`. -/
theorem det_product_common_basis (Q : Matrix.unitaryGroup n ℂ) (Mu Md : Matrix n n ℂ) :
    (((Q : Matrix n n ℂ) * Mu * (Q : Matrix n n ℂ)ᴴ) *
        ((Q : Matrix n n ℂ) * Md * (Q : Matrix n n ℂ)ᴴ)).det = (Mu * Md).det := by
  rw [det_mul, det_unitary_conj, det_unitary_conj, det_mul]

/-- Theorem 2, "in every common basis": for positive masses, every mixing `V` and every
common unitary change of basis `Q`, `arg det ((Q M_u Qᴴ)(Q M_d Qᴴ)) = 0`. -/
theorem theorem2_every_basis (mu md : n → ℝ) (hu : ∀ i, 0 < mu i) (hd : ∀ i, 0 < md i)
    (V Q : Matrix.unitaryGroup n ℂ) :
    arg (((Q : Matrix n n ℂ) * massDiag mu * (Q : Matrix n n ℂ)ᴴ) *
        ((Q : Matrix n n ℂ) * ((V : Matrix n n ℂ) * massDiag md * (V : Matrix n n ℂ)ᴴ) *
          (Q : Matrix n n ℂ)ᴴ)).det = 0 := by
  rw [det_product_common_basis]
  exact (theorem2_arg_det_zero mu md hu hd V).2.2

/-! ## S3.4  Premise 4 as a closure: the phase of `det` is invisible to `c(J) = J Jᴴ` -/

/-- Premise 4 as a closure (n×n): `det (J Jᴴ) = |det J|²`, a nonnegative real. -/
theorem det_closure (J : Matrix n n ℂ) : (J * Jᴴ).det = ((normSq J.det : ℝ) : ℂ) := by
  rw [det_mul, det_conjTranspose]
  exact mul_conj J.det

/-- Premise 4 as a closure: `arg det (J Jᴴ) = 0` for every `J` (also when `det J = 0`). -/
theorem arg_det_closure (J : Matrix n n ℂ) : arg (J * Jᴴ).det = 0 := by
  rw [det_closure]; exact arg_ofReal_of_nonneg (normSq_nonneg _)

/-- Premise 4 as a closure (same content as `cat_closure_coequalizes` in
`Category/Closure.lean`, there for `2×2`): a right unitary rotation does not change the
closure, `(J U)(J U)ᴴ = J Jᴴ`. -/
theorem closure_right_unitary (J : Matrix n n ℂ) (U : Matrix.unitaryGroup n ℂ) :
    (J * (U : Matrix n n ℂ)) * (J * (U : Matrix n n ℂ))ᴴ = J * Jᴴ := by
  rw [conjTranspose_mul, Matrix.mul_assoc, ← Matrix.mul_assoc (U : Matrix n n ℂ),
    unitary_mul_conjTranspose, Matrix.one_mul]

/-- Premise 4 as a closure: the right rotation moves the determinant,
`det (J U) = det J · det U`, while the closure is unchanged; so the phase of `det J`
is not a function of the closure. -/
theorem closure_hides_det_phase (J : Matrix n n ℂ) (U : Matrix.unitaryGroup n ℂ) :
    (J * (U : Matrix n n ℂ)) * (J * (U : Matrix n n ℂ))ᴴ = J * Jᴴ ∧
    (J * (U : Matrix n n ℂ)).det = J.det * (U : Matrix n n ℂ).det :=
  ⟨closure_right_unitary J U, det_mul _ _⟩

/-! ## S3.2  Remark 5: a separate right rotation moves `arg det` but not the masses -/

/-- The explicit chiral rotation `R_α = diag(e^{iα}, 1, 1)`. -/
noncomputable def chiralR (α : ℝ) : Matrix (Fin 3) (Fin 3) ℂ :=
  diagonal ![exp (α * I), 1, 1]

/-- `R_α` is unitary. -/
theorem chiralR_mem (α : ℝ) : chiralR α ∈ Matrix.unitaryGroup (Fin 3) ℂ := by
  rw [Matrix.mem_unitaryGroup_iff, Matrix.star_eq_conjTranspose, chiralR,
    diagonal_conjTranspose, diagonal_mul_diagonal, ← diagonal_one]
  congr 1
  ext i
  fin_cases i <;> simp [← exp_conj, ← Complex.exp_add]

/-- `R_α` as an element of the unitary group. -/
noncomputable def chiralRU (α : ℝ) : Matrix.unitaryGroup (Fin 3) ℂ := ⟨chiralR α, chiralR_mem α⟩

/-- `det R_α = e^{iα}`. -/
theorem det_chiralR (α : ℝ) : (chiralR α).det = exp (α * I) := by
  simp [chiralR, det_diagonal, Fin.prod_univ_three]

/-- Remark 5 (check C8, multiplicativity): `det (M R) = det M · det R`, so for `M, R`
invertible the phase shifts by `arg det R` modulo `2π`. -/
theorem arg_det_right_rotation (M R : Matrix n n ℂ) (hM : M.det ≠ 0) (hR : R.det ≠ 0) :
    (M * R).det = M.det * R.det ∧
    (arg (M * R).det : Real.Angle) = arg M.det + arg R.det :=
  ⟨det_mul M R, by rw [det_mul]; exact arg_mul_coe_angle hM hR⟩

/-- Remark 5 (check C8): for positive masses and any mixing `V`, the rotated product
`M_u M_d R_α` (equivalently `M_d ↦ M_d R_α`) has `arg det = α` (mod `2π`), while all
masses are unchanged: `(M_d R_α)(M_d R_α)ᴴ = M_d M_dᴴ` and
`(M_u M_d R_α)(M_u M_d R_α)ᴴ = (M_u M_d)(M_u M_d)ᴴ`. -/
theorem remark5_rotation (mu md : Fin 3 → ℝ) (hu : ∀ i, 0 < mu i) (hd : ∀ i, 0 < md i)
    (V : Matrix.unitaryGroup (Fin 3) ℂ) (α : ℝ) :
    let Mu := massDiag mu
    let Md := (V : Matrix (Fin 3) (Fin 3) ℂ) * massDiag md * (V : Matrix (Fin 3) (Fin 3) ℂ)ᴴ
    (arg (Mu * (Md * chiralR α)).det : Real.Angle) = α ∧
    (Md * chiralR α) * (Md * chiralR α)ᴴ = Md * Mdᴴ ∧
    (Mu * Md * chiralR α) * (Mu * Md * chiralR α)ᴴ = (Mu * Md) * (Mu * Md)ᴴ := by
  intro Mu Md
  refine ⟨?_, closure_right_unitary Md (chiralRU α), closure_right_unitary _ (chiralRU α)⟩
  have hpos := (theorem2_arg_det_zero mu md hu hd V).1
  rw [← Matrix.mul_assoc, det_mul, det_massProduct, det_chiralR, arg_real_mul _ hpos,
    arg_exp_mul_I, Real.Angle.coe_toIocMod]

/-- Remark 5 (check C8), concrete: with `α = 1`, `arg det (M_u M_d R_1) ≠ 0` while
`(M_d R_1)(M_d R_1)ᴴ = M_d M_dᴴ`. -/
theorem remark5_nonzero (mu md : Fin 3 → ℝ) (hu : ∀ i, 0 < mu i) (hd : ∀ i, 0 < md i)
    (V : Matrix.unitaryGroup (Fin 3) ℂ) :
    arg (massDiag mu * (((V : Matrix (Fin 3) (Fin 3) ℂ) * massDiag md *
      (V : Matrix (Fin 3) (Fin 3) ℂ)ᴴ) * chiralR 1)).det ≠ 0 := by
  have hpos := (theorem2_arg_det_zero mu md hu hd V).1
  rw [← Matrix.mul_assoc, det_mul, det_massProduct, det_chiralR, arg_real_mul _ hpos,
    arg_exp_mul_I,
    (toIocMod_eq_self _).2 (by constructor <;> linarith [Real.pi_gt_three])]
  norm_num

/-! ## S3.5  Anomaly bookkeeping: only `θ̄ = θ + arg det M` is basis independent -/

/-- `θ̄(θ, M) = θ + arg det M` in `ℝ/2πℤ`. -/
noncomputable def thetaBar (θ : Real.Angle) (M : Matrix n n ℂ) : Real.Angle :=
  θ + (arg M.det : Real.Angle)

/-- Anomaly bookkeeping: the chiral rotation `M ↦ M R` together with the anomalous shift
`θ ↦ θ - arg det R` leaves `θ̄` unchanged, for every invertible `M` and unitary `R`. -/
theorem thetaBar_invariant (θ : Real.Angle) (M : Matrix n n ℂ) (hM : M.det ≠ 0)
    (R : Matrix.unitaryGroup n ℂ) :
    thetaBar (θ - (arg (R : Matrix n n ℂ).det : Real.Angle)) (M * (R : Matrix n n ℂ))
      = thetaBar θ M := by
  unfold thetaBar
  rw [det_mul, arg_mul_coe_angle hM (det_unitary_ne_zero R)]
  abel

/-- Anomaly bookkeeping (counterexample): neither `θ` nor `arg det M` alone is invariant.
With `M = 1`, `R = R_{π/2} = diag(i,1,1)`, the shift of `θ` is `-π/2 ≠ 0` and
`arg det (M R) = π/2 ≠ arg det M = 0`. -/
theorem thetaBar_parts_not_invariant (θ : Real.Angle) :
    θ - (arg (chiralR (Real.pi / 2)).det : Real.Angle) ≠ θ ∧
    (arg ((1 : Matrix (Fin 3) (Fin 3) ℂ) * chiralR (Real.pi / 2)).det : Real.Angle)
      ≠ (arg (1 : Matrix (Fin 3) (Fin 3) ℂ).det : Real.Angle) := by
  have h : (arg (chiralR (Real.pi / 2)).det : Real.Angle) = ((Real.pi / 2 : ℝ) : Real.Angle) := by
    rw [det_chiralR, arg_exp_mul_I, Real.Angle.coe_toIocMod]
  refine ⟨?_, ?_⟩
  · rw [h]; exact fun h' => Real.Angle.pi_div_two_ne_zero (sub_eq_self.1 h')
  · rw [Matrix.one_mul, h, det_one, arg_one]
    simpa using Real.Angle.pi_div_two_ne_zero

/-! ## S3.3  Lemma 4: the Jarlskog commutator identity -/

/-- The Jarlskog invariant (0-indexed): `J(V) = Im (V₀₀ V₁₁ conj V₀₁ conj V₁₀)`. -/
noncomputable def jarlskog (V : Matrix (Fin 3) (Fin 3) ℂ) : ℝ :=
  (V 0 0 * V 1 1 * conj (V 0 1) * conj (V 1 0)).im

/-- Lemma 4, step A: for a diagonal `D = diag(a)` and any `3×3` matrix `X`, the
commutator `[D, X]` has zero diagonal and
`det [D, X] = (a₀-a₁)(a₁-a₂)(a₂-a₀)(X₀₁X₁₂X₂₀ - X₀₂X₁₀X₂₁)`. -/
theorem det_comm_diagonal (a : Fin 3 → ℂ) (X : Matrix (Fin 3) (Fin 3) ℂ) :
    (diagonal a * X - X * diagonal a).det
      = (a 0 - a 1) * (a 1 - a 2) * (a 2 - a 0) *
        (X 0 1 * X 1 2 * X 2 0 - X 0 2 * X 1 0 * X 2 1) := by
  rw [det_fin_three]
  simp only [Matrix.sub_apply, diagonal_mul, mul_diagonal]
  ring

/-- Lemma 4, step B (the algebraic core): for every unitary `V` and every
`d : Fin 3 → ℂ`, with `X = V diag(d) Vᴴ`,
`X₀₁X₁₂X₂₀ - X₀₂X₁₀X₂₁ = 2i J(V) (d₀-d₁)(d₁-d₂)(d₂-d₀)`.
Uses only the orthogonality/normalisation relations of `V Vᴴ = 1` and `Vᴴ V = 1`. -/
theorem jarlskog_core (V : Matrix.unitaryGroup (Fin 3) ℂ) (d : Fin 3 → ℂ) :
    let X := (V : Matrix (Fin 3) (Fin 3) ℂ) * diagonal d * (V : Matrix (Fin 3) (Fin 3) ℂ)ᴴ
    X 0 1 * X 1 2 * X 2 0 - X 0 2 * X 1 0 * X 2 1
      = 2 * I * (jarlskog (V : Matrix (Fin 3) (Fin 3) ℂ) : ℂ) *
          ((d 0 - d 1) * (d 1 - d 2) * (d 2 - d 0)) := by
  intro X
  set W : Matrix (Fin 3) (Fin 3) ℂ := (V : Matrix (Fin 3) (Fin 3) ℂ) with hW
  have hrow := unitary_mul_conjTranspose V
  have hcol := conjTranspose_mul_unitary V
  rw [← hW] at hrow hcol
  have hX : ∀ i j, X i j = W i 0 * d 0 * conj (W j 0) + W i 1 * d 1 * conj (W j 1)
      + W i 2 * d 2 * conj (W j 2) := by
    intro i j
    simp [X, Matrix.mul_apply, Fin.sum_univ_three, diagonal, conjTranspose_apply, ← hW]
  have R : ∀ i j, i ≠ j → W i 0 * conj (W j 0) + W i 1 * conj (W j 1)
      + W i 2 * conj (W j 2) = 0 := by
    intro i j hij
    have := congrFun (congrFun hrow i) j
    simpa [Matrix.mul_apply, Fin.sum_univ_three, conjTranspose_apply, Complex.star_def,
      one_apply, hij] using this
  have C : ∀ i j, conj (W 0 i) * W 0 j + conj (W 1 i) * W 1 j + conj (W 2 i) * W 2 j
      = if i = j then 1 else 0 := by
    intro i j
    have := congrFun (congrFun hcol i) j
    simpa [Matrix.mul_apply, Fin.sum_univ_three, conjTranspose_apply, Complex.star_def,
      one_apply] using this
  have Cc01 := C 0 1
  have Cc10 := C 1 0
  have N0 := C 0 0
  have N1 := C 1 1
  simp only [Fin.isValue, ite_true, show (0 : Fin 3) ≠ 1 by decide,
    show (1 : Fin 3) ≠ 0 by decide, ite_false] at Cc01 Cc10 N0 N1
  -- off-diagonal entries of `X`, after removing `d₂ · (V Vᴴ)ᵢⱼ = 0`
  have hXo : ∀ i j, i ≠ j → X i j = (d 0 - d 2) * (W i 0 * conj (W j 0))
      + (d 1 - d 2) * (W i 1 * conj (W j 1)) := by
    intro i j hij
    rw [hX]; linear_combination d 2 * R i j hij
  rw [hXo 0 1 (by decide), hXo 1 2 (by decide), hXo 2 0 (by decide), hXo 0 2 (by decide),
    hXo 1 0 (by decide), hXo 2 1 (by decide)]
  have hJ : 2 * I * (jarlskog W : ℂ) = W 0 0 * W 1 1 * conj (W 0 1) * conj (W 1 0)
      - conj (W 0 0) * conj (W 1 1) * W 0 1 * W 1 0 := by
    have h := Complex.sub_conj (W 0 0 * W 1 1 * conj (W 0 1) * conj (W 1 0))
    simp only [map_mul, Complex.conj_conj] at h
    push_cast at h
    rw [jarlskog]
    linear_combination -h
  rw [hJ]
  set q := W 0 0 * W 1 1 * conj (W 0 1) * conj (W 1 0) with hq
  set qb := conj (W 0 0) * conj (W 1 1) * W 0 1 * W 1 0 with hqb
  -- the four quartet relations (all quartets have imaginary part `±J`)
  have E1 : W 0 0 * W 2 1 * conj (W 0 1) * conj (W 2 0)
      = -q - W 0 0 * conj (W 0 0) * W 0 1 * conj (W 0 1) := by
    linear_combination (conj (W 0 1) * W 0 0) * Cc01
  have E2 : W 2 0 * W 0 1 * conj (W 2 1) * conj (W 0 0)
      = -qb - W 0 0 * conj (W 0 0) * W 0 1 * conj (W 0 1) := by
    linear_combination (W 0 1 * conj (W 0 0)) * Cc10
  have E3 : W 1 0 * W 2 1 * conj (W 1 1) * conj (W 2 0)
      = -qb - W 1 0 * conj (W 1 0) * W 1 1 * conj (W 1 1) := by
    linear_combination (W 1 0 * conj (W 1 1)) * Cc01
  have E4 : W 2 0 * W 1 1 * conj (W 2 1) * conj (W 1 0)
      = -q - W 1 0 * conj (W 1 0) * W 1 1 * conj (W 1 1) := by
    linear_combination (W 1 1 * conj (W 1 0)) * Cc10
  set a := d 0 - d 2
  set b := d 1 - d 2
  have hd : (d 0 - d 1) * (d 1 - d 2) * (d 2 - d 0) = a * b * (b - a) := by ring
  rw [hd]
  linear_combination
    a ^ 2 * b * (W 1 0 * conj (W 1 0) * E1 + W 0 0 * conj (W 0 0) * E4
      - W 1 0 * conj (W 1 0) * E2 - W 0 0 * conj (W 0 0) * E3)
    + a * b ^ 2 * (W 0 1 * conj (W 0 1) * E3 + W 1 1 * conj (W 1 1) * E2
      - W 0 1 * conj (W 0 1) * E4 - W 1 1 * conj (W 1 1) * E1)
    - (q - qb) * a ^ 2 * b * N0 + (q - qb) * a * b ^ 2 * N1

/-- Lemma 4 (check C6), general form: for every unitary `V` and all diagonal entries
`a, d : Fin 3 → ℂ` (not even required real), with `M_u = diag(a)`, `M_d = V diag(d) Vᴴ`,
`det [M_u, M_d] = 2i J(V) (a₀-a₁)(a₁-a₂)(a₂-a₀)(d₀-d₁)(d₁-d₂)(d₂-d₀)`. -/
theorem lemma4_general (V : Matrix.unitaryGroup (Fin 3) ℂ) (a d : Fin 3 → ℂ) :
    let Mu := diagonal a
    let Md := (V : Matrix (Fin 3) (Fin 3) ℂ) * diagonal d * (V : Matrix (Fin 3) (Fin 3) ℂ)ᴴ
    (Mu * Md - Md * Mu).det
      = 2 * I * (jarlskog (V : Matrix (Fin 3) (Fin 3) ℂ) : ℂ) *
          ((a 0 - a 1) * (a 1 - a 2) * (a 2 - a 0)) *
          ((d 0 - d 1) * (d 1 - d 2) * (d 2 - d 0)) := by
  intro Mu Md
  rw [det_comm_diagonal, jarlskog_core V d]
  ring

/-- Lemma 4 (check C6), as printed in the paper, eq. (4): with
`M_u = diag(m_u, m_c, m_t)`, `M_d = V diag(m_d, m_s, m_b) Vᴴ`, `V` unitary,
`det [M_u, M_d] = 2i J (m_u-m_c)(m_c-m_t)(m_t-m_u)(m_d-m_s)(m_s-m_b)(m_b-m_d)`,
`J = Im (V₀₀ V₁₁ conj V₀₁ conj V₁₀)`.  The sign printed in the paper is correct for this
convention of `J`. -/
theorem lemma4_jarlskog (mu mc mt md ms mb : ℝ) (V : Matrix.unitaryGroup (Fin 3) ℂ) :
    let Mu := massDiag ![mu, mc, mt]
    let Md := (V : Matrix (Fin 3) (Fin 3) ℂ) * massDiag ![md, ms, mb] *
      (V : Matrix (Fin 3) (Fin 3) ℂ)ᴴ
    (Mu * Md - Md * Mu).det
      = 2 * I * (jarlskog (V : Matrix (Fin 3) (Fin 3) ℂ) : ℂ) *
          (((mu - mc) * (mc - mt) * (mt - mu) * (md - ms) * (ms - mb) * (mb - md) : ℝ) : ℂ) := by
  intro Mu Md
  have h := lemma4_general V (fun i => ((![mu, mc, mt] i : ℝ) : ℂ))
    (fun i => ((![md, ms, mb] i : ℝ) : ℂ))
  simp only at h
  simp only [Mu, Md, massDiag, h]
  simp; ring

/-- Lemma 4 (check C6), convention check: for every unitary `V` the invariant used here,
`Im (V_ud V_cs V_us* V_cd*)`, equals the PDG form of the Jarlskog invariant
`J_CKM = Im (V_us V_cb V_ub* V_cs*)` (0-indexed `Im (V₀₁ V₁₂ conj V₀₂ conj V₁₁)`).
So the sign in eq. (4) is the one for the standard `J_CKM`. -/
theorem jarlskog_eq_pdg (V : Matrix.unitaryGroup (Fin 3) ℂ) :
    let W := (V : Matrix (Fin 3) (Fin 3) ℂ)
    (W 0 1 * W 1 2 * conj (W 0 2) * conj (W 1 1)).im = jarlskog W := by
  intro W
  have hrow := unitary_mul_conjTranspose V
  have R10 : W 1 0 * conj (W 0 0) + W 1 1 * conj (W 0 1) + W 1 2 * conj (W 0 2) = 0 := by
    have := congrFun (congrFun hrow 1) 0
    simpa [W, Matrix.mul_apply, Fin.sum_univ_three, conjTranspose_apply, Complex.star_def,
      one_apply] using this
  have E : W 0 1 * W 1 2 * conj (W 0 2) * conj (W 1 1)
      = -(conj (W 0 0 * W 1 1 * conj (W 0 1) * conj (W 1 0)))
        - ((normSq (W 0 1) : ℂ) * (normSq (W 1 1) : ℂ)) := by
    simp only [map_mul, Complex.conj_conj, ← Complex.mul_conj]
    linear_combination (W 0 1 * conj (W 1 1)) * R10
  rw [E, jarlskog]
  simp only [Complex.sub_im, Complex.neg_im, Complex.conj_im, neg_neg]
  rw [← Complex.ofReal_mul, Complex.ofReal_im, sub_zero]

/-- Lemma 4 (check C6), basis independence of the CP-odd invariant: under a common unitary
change of basis `M ↦ Q M Qᴴ` the commutator matrix itself changes (`[M_u,M_d] ↦ Q[M_u,M_d]Qᴴ`)
but its determinant `det [M_u, M_d]` is invariant, for arbitrary `M_u, M_d`.  (The paper's
sentence "a change of basis affects the first and not the second" is read this way: the
commutator matrix moves, the determinant invariants of Theorem 2 and Lemma 4 do not.) -/
theorem det_commutator_common_basis (Q : Matrix.unitaryGroup n ℂ) (A B : Matrix n n ℂ) :
    let Q' := (Q : Matrix n n ℂ)
    ((Q' * A * Q'ᴴ) * (Q' * B * Q'ᴴ) - (Q' * B * Q'ᴴ) * (Q' * A * Q'ᴴ)).det
      = (A * B - B * A).det := by
  intro Q'
  have hQ : Q'ᴴ * Q' = 1 := conjTranspose_mul_unitary Q
  have : (Q' * A * Q'ᴴ) * (Q' * B * Q'ᴴ) - (Q' * B * Q'ᴴ) * (Q' * A * Q'ᴴ)
      = Q' * (A * B - B * A) * Q'ᴴ := by
    simp only [Matrix.mul_sub, Matrix.sub_mul, Matrix.mul_assoc]
    simp only [← Matrix.mul_assoc Q'ᴴ Q', hQ, Matrix.one_mul]
  rw [this, det_unitary_conj]

/-! ## S3.6  Corollary 1 (algebraic part) -/

/-- Corollary 1 (Strong CP), algebraic part: for positive masses and every unitary
mixing `V`, if `θ_QCD = 0` (Theorem 1, taken here as input) then
`θ̄ = θ_QCD + arg det (M_u M_d) = 0` in `ℝ/2πℤ`; and, simultaneously, the CP-odd
commutator invariant `det [M_u, M_d]` is nonzero exactly when the up-type masses are
distinct, the down-type masses are distinct and `J ≠ 0`. -/
theorem corollary1 (mu mc mt md ms mb : ℝ) (hu : 0 < mu) (hc : 0 < mc) (ht : 0 < mt)
    (hd : 0 < md) (hs : 0 < ms) (hb : 0 < mb) (V : Matrix.unitaryGroup (Fin 3) ℂ)
    (θQCD : Real.Angle) (hθ : θQCD = 0) :
    let Mu := massDiag ![mu, mc, mt]
    let Md := (V : Matrix (Fin 3) (Fin 3) ℂ) * massDiag ![md, ms, mb] *
      (V : Matrix (Fin 3) (Fin 3) ℂ)ᴴ
    thetaBar θQCD (Mu * Md) = 0 ∧
    ((Mu * Md - Md * Mu).det ≠ 0 ↔
      (mu ≠ mc ∧ mc ≠ mt ∧ mt ≠ mu) ∧ (md ≠ ms ∧ ms ≠ mb ∧ mb ≠ md) ∧
        jarlskog (V : Matrix (Fin 3) (Fin 3) ℂ) ≠ 0) := by
  intro Mu Md
  refine ⟨?_, ?_⟩
  · have h := (theorem2_arg_det_zero ![mu, mc, mt] ![md, ms, mb]
      (fun i => by fin_cases i <;> simpa) (fun i => by fin_cases i <;> simpa) V).2.2
    simp only [thetaBar, hθ, Mu, Md, h, Real.Angle.coe_zero, add_zero]
  · rw [lemma4_jarlskog]
    simp only [ne_eq, mul_eq_zero, OfNat.ofNat_ne_zero, I_ne_zero, ofReal_eq_zero,
      false_or, sub_eq_zero, not_or]
    tauto

/-! ## Axioms -/

#print axioms theorem2_arg_det_zero
#print axioms theorem2_three
#print axioms theorem2_every_basis
#print axioms remark5_rotation
#print axioms remark5_nonzero
#print axioms closure_hides_det_phase
#print axioms arg_det_closure
#print axioms thetaBar_invariant
#print axioms thetaBar_parts_not_invariant
#print axioms jarlskog_core
#print axioms lemma4_general
#print axioms lemma4_jarlskog
#print axioms jarlskog_eq_pdg
#print axioms det_commutator_common_basis
#print axioms corollary1

end CalChecks.StrongCP

-- Axiom audit for the remaining theorems of this file.
#print axioms CalChecks.StrongCP.unitary_mul_conjTranspose
#print axioms CalChecks.StrongCP.conjTranspose_mul_unitary
#print axioms CalChecks.StrongCP.det_mul_det_conjTranspose
#print axioms CalChecks.StrongCP.det_unitary_ne_zero
#print axioms CalChecks.StrongCP.det_unitary_conj
#print axioms CalChecks.StrongCP.det_massProduct
#print axioms CalChecks.StrongCP.det_product_common_basis
#print axioms CalChecks.StrongCP.det_closure
#print axioms CalChecks.StrongCP.closure_right_unitary
#print axioms CalChecks.StrongCP.chiralR_mem
#print axioms CalChecks.StrongCP.det_chiralR
#print axioms CalChecks.StrongCP.arg_det_right_rotation
#print axioms CalChecks.StrongCP.det_comm_diagonal
