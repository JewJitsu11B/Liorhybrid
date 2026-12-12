import Mathlib

/-! Linear-algebra results of Sections 3.2 and 4 that the paper proves in the text.

* Prop 3.12 (c), (d): congruence classes of positive semidefinite matrices; positive diagonal
  congruence on Born weights.
* Prop 3.13 (a), (b), (c): the Herm(2) light cone.
* Lemma 4.4: stochastic matrices with nonnegative inverse are permutations; `exp(−tQ)` for a nonzero
  Markov generator `Q` has a negative entry.

`congr_rank` and `diag_congr_entry` are restated from `Inertia.lean` (that file is not a library
module, so it cannot be imported).
-/

open Matrix Complex
open scoped ComplexOrder

namespace LinAlg2

/-! ## Congruence: basic facts -/

/-- `G'` is congruent to `G`: `G' = h G h†` for some invertible `h`. -/
def Cong {n : Type*} [Fintype n] [DecidableEq n] (G G' : Matrix n n ℂ) : Prop :=
  ∃ h : Matrix n n ℂ, IsUnit h.det ∧ G' = h * G * hᴴ

section Cong

variable {n : Type*} [Fintype n] [DecidableEq n]

/-- (= `Inertia.congr_rank`) Congruence by an invertible matrix preserves rank. -/
theorem congr_rank (A G : Matrix n n ℂ) (hA : IsUnit A.det) : (A * G * Aᴴ).rank = G.rank := by
  have hA' : IsUnit Aᴴ.det := by
    rw [det_conjTranspose]; exact hA.star
  rw [rank_mul_eq_left_of_isUnit_det _ _ hA', rank_mul_eq_right_of_isUnit_det _ _ hA]

theorem cong_symm {G G' : Matrix n n ℂ} (h : Cong G G') : Cong G' G := by
  obtain ⟨h, hh, rfl⟩ := h
  refine ⟨h⁻¹, (isUnit_nonsing_inv_det_iff).mpr hh, ?_⟩
  rw [conjTranspose_nonsing_inv, Matrix.mul_assoc, Matrix.mul_assoc, Matrix.mul_assoc,
    mul_nonsing_inv _ (by rw [det_conjTranspose]; exact hh.star), Matrix.mul_one,
    ← Matrix.mul_assoc, nonsing_inv_mul _ hh, Matrix.one_mul]

theorem cong_trans {G G' G'' : Matrix n n ℂ} (h1 : Cong G G') (h2 : Cong G' G'') : Cong G G'' := by
  obtain ⟨a, ha, rfl⟩ := h1
  obtain ⟨b, hb, rfl⟩ := h2
  refine ⟨b * a, by rw [det_mul]; exact hb.mul ha, ?_⟩
  rw [conjTranspose_mul]; simp only [Matrix.mul_assoc]

/-- The 0/1 diagonal matrix with ones where `p` is true. -/
def ind (p : n → Bool) : Matrix n n ℂ := diagonal fun i => if p i then 1 else 0

theorem ind_rank (p : n → Bool) : (ind p).rank = Fintype.card {i // p i = true} := by
  unfold ind
  rw [rank_diagonal]
  exact Fintype.card_congr (Equiv.subtypeEquivRight fun i => by by_cases h : p i <;> simp [h])

/-- Every positive semidefinite matrix is congruent to a 0/1 diagonal matrix. -/
theorem psd_cong_ind (G : Matrix n n ℂ) (hG : G.PosSemidef) : ∃ p : n → Bool, Cong (ind p) G := by
  have hA := hG.1
  set U : Matrix n n ℂ := (hA.eigenvectorUnitary : Matrix n n ℂ) with hUdef
  have hspec : G = U * diagonal (fun i => ((hA.eigenvalues i : ℝ) : ℂ)) * star U := by
    have := hA.spectral_theorem
    rw [Unitary.conjStarAlgAut_apply] at this
    exact this
  have hUU : U * star U = 1 := Unitary.mul_star_self_of_mem hA.eigenvectorUnitary.2
  let p : n → Bool := fun i => decide (0 < hA.eigenvalues i)
  let sq : n → ℂ := fun i => if 0 < hA.eigenvalues i then ((Real.sqrt (hA.eigenvalues i) : ℝ) : ℂ)
    else 1
  refine ⟨p, U * diagonal sq, ?_, ?_⟩
  · rw [det_mul, det_diagonal]
    refine (isUnit_det_of_right_inverse hUU).mul ?_
    refine IsUnit.mk0 _ (Finset.prod_ne_zero_iff.mpr fun i _ => ?_)
    simp only [sq]
    split_ifs with h
    · exact_mod_cast (Real.sqrt_pos.mpr h).ne'
    · exact one_ne_zero
  · rw [conjTranspose_mul, star_eq_conjTranspose] at *
    rw [hspec, diagonal_conjTranspose]
    have : diagonal (fun i => ((hA.eigenvalues i : ℝ) : ℂ))
        = diagonal sq * ind p * diagonal (star sq) := by
      unfold ind
      rw [diagonal_mul_diagonal, diagonal_mul_diagonal]
      congr 1
      funext i
      simp only [sq, p, Pi.star_apply]
      by_cases h : 0 < hA.eigenvalues i
      · simp only [h, ite_true, decide_true, mul_one, RCLike.star_def, Complex.conj_ofReal]
        rw [← Complex.ofReal_mul, Real.mul_self_sqrt h.le]
      · have h0 : hA.eigenvalues i = 0 := le_antisymm (not_lt.mp h) (hG.eigenvalues_nonneg i)
        simp [h, h0]
    rw [this]
    simp only [Matrix.mul_assoc]

/-- Prop 3.12(c): two positive semidefinite matrices are congruent iff they have equal rank. -/
theorem psd_cong_iff_rank (G G' : Matrix n n ℂ) (hG : G.PosSemidef) (hG' : G'.PosSemidef) :
    Cong G G' ↔ G.rank = G'.rank := by
  constructor
  · rintro ⟨h, hh, rfl⟩
    exact (congr_rank h G hh).symm
  · intro hr
    obtain ⟨p, hp⟩ := psd_cong_ind G hG
    obtain ⟨p', hp'⟩ := psd_cong_ind G' hG'
    have c1 : Fintype.card {i // p i = true} = Fintype.card {i // p' i = true} := by
      obtain ⟨a, ha, ea⟩ := hp
      obtain ⟨b, hb, eb⟩ := hp'
      have r1 : G.rank = (ind p).rank := by rw [ea]; exact congr_rank a _ ha
      have r2 : G'.rank = (ind p').rank := by rw [eb]; exact congr_rank b _ hb
      rw [← ind_rank, ← ind_rank, ← r1, ← r2, hr]
    have c2 : Fintype.card {i // ¬ p i = true} = Fintype.card {i // ¬ p' i = true} := by
      rw [Fintype.card_subtype_compl, Fintype.card_subtype_compl, c1]
    let σ : Equiv.Perm n := Equiv.subtypeCongr (Fintype.equivOfCardEq c1.symm)
      (Fintype.equivOfCardEq c2.symm)
    have hσ : ∀ i, p (σ i) = p' i := by
      intro i
      by_cases h : p' i = true
      · have := (Fintype.equivOfCardEq c1.symm ⟨i, h⟩).2
        simp only [σ, Equiv.subtypeCongr, Equiv.trans_apply, Equiv.sumCompl_symm_apply_of_pos (p := fun x => p' x = true) h,
          Equiv.sumCongr_apply, Sum.map_inl, Equiv.sumCompl_apply_inl]
        rw [this, h]
      · have := (Fintype.equivOfCardEq c2.symm ⟨i, h⟩).2
        simp only [σ, Equiv.subtypeCongr, Equiv.trans_apply, Equiv.sumCompl_symm_apply_of_neg (p := fun x => p' x = true) h,
          Equiv.sumCongr_apply, Sum.map_inr, Equiv.sumCompl_apply_inr]
        simp only [Bool.not_eq_true] at this h
        rw [this, h]
    -- `ind p` is congruent to `ind p'` via the permutation matrix of `σ`
    have hpp : Cong (ind p) (ind p') := by
      refine ⟨(1 : Matrix n n ℂ).submatrix σ id, ?_, ?_⟩
      · rw [det_permute, det_one, mul_one]
        rcases Int.units_eq_one_or (Equiv.Perm.sign σ) with h | h <;> simp [h]
      · have key : ((1 : Matrix n n ℂ).submatrix σ id) * ind p *
            ((1 : Matrix n n ℂ).submatrix σ id)ᴴ = (ind p).submatrix σ σ := by
          ext i j
          simp [Matrix.mul_apply, one_apply]
        rw [key]
        unfold ind
        rw [submatrix_diagonal_equiv]
        congr 1
        funext i
        simp only [Function.comp_apply, hσ]
    exact cong_trans (cong_trans (cong_symm hp) hpp) hp'

/-- Prop 3.12(c), normal form (`n = 3`): a positive semidefinite `G` of rank `r` is congruent to
`diag(1,…,1,0,…,0)` with `r` ones. -/
theorem psd_cong_normal_form (G : Matrix (Fin 3) (Fin 3) ℂ) (hG : G.PosSemidef) :
    Cong (diagonal fun i : Fin 3 => if (i : ℕ) < G.rank then (1 : ℂ) else 0) G := by
  have hle : G.rank ≤ 3 := by simpa using rank_le_card_width G
  have hD : (diagonal fun i : Fin 3 => if (i : ℕ) < G.rank then (1 : ℂ) else 0).PosSemidef := by
    rw [posSemidef_diagonal_iff]; intro i; split_ifs <;> simp
  refine (psd_cong_iff_rank _ G hD hG).mpr ?_
  rw [rank_diagonal]
  have : ∀ r : ℕ, r ≤ 3 →
      Fintype.card {i : Fin 3 // (if (i : ℕ) < r then (1 : ℂ) else 0) ≠ 0} = r := by
    intro r hr
    rw [Fintype.card_congr (Equiv.subtypeEquivRight (q := fun i : Fin 3 => (i : ℕ) < r)
      (fun i => by by_cases h : (i : ℕ) < r <;> simp [h]))]
    interval_cases r <;> rfl
  exact this _ hle

end Cong

/-! ## Proposition 3.12(d): positive diagonal congruence on Born weights -/

section BornWeights

variable {n : Type*} [Fintype n] [DecidableEq n]

/-- (= `Inertia.diag_congr_entry`) -/
theorem diag_congr_entry (a : n → ℝ) (G : Matrix n n ℂ) (i j : n) :
    (diagonal (fun k => (a k : ℂ)) * G * (diagonal (fun k => (a k : ℂ)))ᴴ) i j
      = (a i : ℂ) * (a j : ℂ) * G i j := by
  rw [diagonal_conjTranspose, mul_diagonal, diagonal_mul]
  simp [Complex.conj_ofReal]
  ring

/-- Born weights of a closure: `ωᵢ = Gᵢᵢ / tr G` (real parts; the diagonal of a Hermitian matrix
is real). -/
noncomputable def born (G : Matrix n n ℂ) : n → ℝ := fun i => (G i i).re / ∑ j, (G j j).re

/-- The simplex of weight vectors. -/
def simplex (n : Type*) [Fintype n] : Set (n → ℝ) := {d | (∀ i, 0 ≤ d i) ∧ ∑ i, d i = 1}

/-- The positive diagonal congruence `G ↦ hGh†`, `h = diag(a)`. -/
noncomputable def dcong (a : n → ℝ) (G : Matrix n n ℂ) : Matrix n n ℂ :=
  diagonal (fun k => (a k : ℂ)) * G * (diagonal (fun k => (a k : ℂ)))ᴴ

lemma trace_re_pos (G : Matrix n n ℂ) (hG : G.PosSemidef) (h0 : G ≠ 0) : 0 < ∑ j, (G j j).re := by
  have h1 : 0 ≤ G.trace := hG.trace_nonneg
  have h2 : G.trace ≠ 0 := fun h => h0 (hG.trace_eq_zero_iff.mp h)
  have : (G.trace).re = ∑ j, (G j j).re := by simp [trace, Complex.re_sum]
  rw [← this]
  rcases (Complex.le_def.mp h1) with ⟨hre, him⟩
  rcases lt_or_eq_of_le hre with h | h
  · simpa using h
  · exfalso; apply h2; apply Complex.ext
    · simpa using h.symm
    · simpa using him.symm

lemma diag_re_nonneg (G : Matrix n n ℂ) (hG : G.PosSemidef) (i : n) : 0 ≤ (G i i).re :=
  (Complex.le_def.mp hG.diag_nonneg).1

lemma dcong_diag_re (a : n → ℝ) (G : Matrix n n ℂ) (i : n) :
    (dcong a G i i).re = a i ^ 2 * (G i i).re := by
  unfold dcong
  rw [diag_congr_entry]
  rw [← Complex.ofReal_mul, Complex.re_ofReal_mul]; ring

lemma born_mem_simplex (G : Matrix n n ℂ) (hG : G.PosSemidef) (h0 : G ≠ 0) :
    born G ∈ simplex n := by
  have hT := trace_re_pos G hG h0
  refine ⟨fun i => div_nonneg (diag_re_nonneg G hG i) hT.le, ?_⟩
  simp only [born]
  rw [← Finset.sum_div, div_self hT.ne']

/-- Prop 3.12(d): congruence by a positive diagonal `h = diag(a)` sends the Born weights `ωᵢ` of a
closure `G ≠ 0` to `aᵢ² ωᵢ / Σⱼ aⱼ² ωⱼ`. -/
theorem dcong_born (a : n → ℝ) (G : Matrix n n ℂ) (hG : G.PosSemidef) (h0 : G ≠ 0) (i : n) :
    born (dcong a G) i = a i ^ 2 * born G i / ∑ j, a j ^ 2 * born G j := by
  have hT := trace_re_pos G hG h0
  simp only [born, dcong_diag_re]
  rw [← mul_div_assoc]
  simp_rw [← mul_div_assoc]
  rw [← Finset.sum_div, div_div_div_cancel_right₀ hT.ne']

/-- Prop 3.12(d): positive diagonal congruence preserves which Born weights are zero. -/
theorem dcong_born_zero_iff (a : n → ℝ) (ha : ∀ i, 0 < a i) (G : Matrix n n ℂ)
    (hG : G.PosSemidef) (h0 : G ≠ 0) (i : n) :
    born (dcong a G) i = 0 ↔ born G i = 0 := by
  have hT := trace_re_pos G hG h0
  have hT' : 0 < ∑ j, (dcong a G j j).re := by
    simp only [dcong_diag_re]
    obtain ⟨k, hk⟩ : ∃ k, 0 < (G k k).re := by
      by_contra hcon
      push Not at hcon
      have : ∑ j, (G j j).re ≤ 0 := Finset.sum_nonpos fun j _ => hcon j
      linarith
    calc 0 < a k ^ 2 * (G k k).re := mul_pos (pow_pos (ha k) 2) hk
      _ ≤ ∑ j, a j ^ 2 * (G j j).re :=
        Finset.single_le_sum (f := fun j => a j ^ 2 * (G j j).re)
          (fun j _ => mul_nonneg (sq_nonneg _) (diag_re_nonneg G hG j)) (Finset.mem_univ k)
  have hT'' : ∑ x, a x ^ 2 * (G x x).re ≠ 0 := by simpa only [dcong_diag_re] using hT'.ne'
  simp only [born, div_eq_zero_iff, hT.ne', hT'', or_false, dcong_diag_re, mul_eq_zero,
    pow_eq_zero_iff two_ne_zero, (ha i).ne', false_or]

/-- Prop 3.12(d): the action `ω ↦ a²ω/Σa²ω` of positive diagonal congruence is transitive on each
open face of `Δ`: two weight vectors with the same zero set are related by some `a > 0`. -/
theorem face_transitive (ω ω' : n → ℝ) (hω : ω ∈ simplex n) (hω' : ω' ∈ simplex n)
    (hz : ∀ i, ω i = 0 ↔ ω' i = 0) :
    ∃ a : n → ℝ, (∀ i, 0 < a i) ∧ ∀ i, a i ^ 2 * ω i / ∑ j, a j ^ 2 * ω j = ω' i := by
  let a : n → ℝ := fun i => if ω i = 0 then 1 else Real.sqrt (ω' i / ω i)
  have key : ∀ i, a i ^ 2 * ω i = ω' i := by
    intro i
    by_cases h : ω i = 0
    · simp [a, h, (hz i).mp h]
    · simp only [a, h, ite_false]
      rw [Real.sq_sqrt (div_nonneg (hω'.1 i) (hω.1 i)), div_mul_cancel₀ _ h]
  refine ⟨a, fun i => ?_, fun i => ?_⟩
  · by_cases h : ω i = 0
    · simp [a, h]
    · simp only [a, h, ite_false]
      apply Real.sqrt_pos.mpr
      have h' : ω' i ≠ 0 := fun h'' => h ((hz i).mpr h'')
      exact div_pos (lt_of_le_of_ne (hω'.1 i) (Ne.symm h')) (lt_of_le_of_ne (hω.1 i) (Ne.symm h))
  · simp only [key, hω'.2, div_one]

/-- Prop 3.12(d), matrix form: if two nonzero PSD closures have Born weights with the same zero
set, some positive diagonal congruence carries the Born weights of the first to those of the
second. -/
theorem dcong_transitive (G G' : Matrix n n ℂ) (hG : G.PosSemidef) (h0 : G ≠ 0)
    (hG' : G'.PosSemidef) (h0' : G' ≠ 0) (hz : ∀ i, born G i = 0 ↔ born G' i = 0) :
    ∃ a : n → ℝ, (∀ i, 0 < a i) ∧ born (dcong a G) = born G' := by
  obtain ⟨a, ha, h⟩ := face_transitive (born G) (born G') (born_mem_simplex G hG h0)
    (born_mem_simplex G' hG' h0') hz
  exact ⟨a, ha, funext fun i => by rw [dcong_born a G hG h0, h]⟩

end BornWeights

/-! ## Proposition 3.13: the Herm(2) light cone -/

section LightCone

/-- `G(ζ) = [[ζ₀+ζ₃, ζ₁−iζ₂], [ζ₁+iζ₂, ζ₀−ζ₃]]`. -/
noncomputable def herm2 (z0 z1 z2 z3 : ℝ) : Matrix (Fin 2) (Fin 2) ℂ :=
  !![(z0 + z3 : ℂ), z1 - Complex.I * z2; z1 + Complex.I * z2, z0 - z3]

/-- Prop 3.13(a): `det G = ζ₀² − |ζ|²` (= `Inertia.herm2_det`). -/
theorem herm2_det (z0 z1 z2 z3 : ℝ) :
    (herm2 z0 z1 z2 z3).det = ((z0 ^ 2 - z1 ^ 2 - z2 ^ 2 - z3 ^ 2 : ℝ) : ℂ) := by
  rw [herm2, det_fin_two_of]
  push_cast
  ring_nf
  rw [Complex.I_sq]
  ring

theorem herm2_isHermitian (z0 z1 z2 z3 : ℝ) : (herm2 z0 z1 z2 z3).IsHermitian := by
  ext i j
  fin_cases i <;> fin_cases j <;>
    simp [herm2, conjTranspose_apply, Complex.conj_ofReal, map_sub, map_add] <;> ring

/-- Prop 3.13(a): `G` is positive semidefinite iff `ζ₀ ≥ |ζ|`, i.e. `ζ₀ ≥ 0` and
`ζ₀² ≥ ζ₁² + ζ₂² + ζ₃²` (the closed future light cone). -/
theorem herm2_posSemidef_iff (z0 z1 z2 z3 : ℝ) :
    (herm2 z0 z1 z2 z3).PosSemidef ↔ 0 ≤ z0 ∧ z1 ^ 2 + z2 ^ 2 + z3 ^ 2 ≤ z0 ^ 2 := by
  constructor
  · intro h
    have d0 : (0 : ℂ) ≤ herm2 z0 z1 z2 z3 0 0 := h.diag_nonneg
    have d1 : (0 : ℂ) ≤ herm2 z0 z1 z2 z3 1 1 := h.diag_nonneg
    have dd : (0 : ℂ) ≤ (herm2 z0 z1 z2 z3).det := h.det_nonneg
    rw [herm2_det] at dd
    have e0 : herm2 z0 z1 z2 z3 0 0 = ((z0 + z3 : ℝ) : ℂ) := by simp [herm2]
    have e1 : herm2 z0 z1 z2 z3 1 1 = ((z0 - z3 : ℝ) : ℂ) := by simp [herm2]
    rw [e0, Complex.zero_le_real] at d0
    rw [e1, Complex.zero_le_real] at d1
    rw [Complex.zero_le_real] at dd
    constructor <;> linarith
  · rintro ⟨h0, h1⟩
    refine PosSemidef.of_dotProduct_mulVec_nonneg (herm2_isHermitian _ _ _ _) fun x => ?_
    set a := (x 0).re; set b := (x 0).im; set c := (x 1).re; set d := (x 1).im
    have hre : (star x ⬝ᵥ (herm2 z0 z1 z2 z3 *ᵥ x)).re
        = z0 * (a ^ 2 + b ^ 2 + c ^ 2 + d ^ 2) + z1 * (2 * a * c + 2 * b * d)
          + z2 * (2 * a * d - 2 * b * c) + z3 * (a ^ 2 + b ^ 2 - c ^ 2 - d ^ 2) := by
      simp [herm2, dotProduct, mulVec, Fin.sum_univ_two, Complex.mul_re, Complex.mul_im, a, b, c, d]
      ring
    have him : (star x ⬝ᵥ (herm2 z0 z1 z2 z3 *ᵥ x)).im = 0 := by
      simp [herm2, dotProduct, mulVec, Fin.sum_univ_two, Complex.mul_re, Complex.mul_im]
      ring
    rw [Complex.le_def, hre, him]
    refine ⟨?_, rfl⟩
    simp only [Complex.zero_re]
    -- Cauchy–Schwarz with the Bloch vector of `x`
    set N := a ^ 2 + b ^ 2 + c ^ 2 + d ^ 2
    set m := a ^ 2 + b ^ 2 - c ^ 2 - d ^ 2
    set X := 2 * a * c + 2 * b * d
    set Y := 2 * a * d - 2 * b * c
    have hbloch : m ^ 2 + X ^ 2 + Y ^ 2 = N ^ 2 := by simp only [m, X, Y, N]; ring
    have hcs : (z1 * X + z2 * Y + z3 * m) ^ 2 ≤ (z0 * N) ^ 2 := by
      have l : (z1 * X + z2 * Y + z3 * m) ^ 2 ≤ (z1 ^ 2 + z2 ^ 2 + z3 ^ 2) * (X ^ 2 + Y ^ 2 + m ^ 2) := by
        nlinarith [sq_nonneg (z1 * Y - z2 * X), sq_nonneg (z1 * m - z3 * X),
          sq_nonneg (z2 * m - z3 * Y)]
      have hN : 0 ≤ X ^ 2 + Y ^ 2 + m ^ 2 := by positivity
      calc _ ≤ _ := l
        _ ≤ z0 ^ 2 * (X ^ 2 + Y ^ 2 + m ^ 2) := mul_le_mul_of_nonneg_right h1 hN
        _ = (z0 * N) ^ 2 := by rw [mul_pow, ← hbloch]; ring
    have hN0 : 0 ≤ z0 * N := mul_nonneg h0 (by positivity)
    have := (abs_le_of_sq_le_sq' hcs hN0).1
    linarith

/-- Prop 3.13: every Hermitian `2×2` complex matrix is `herm2 ζ` for a unique real `ζ`. -/
theorem herm2_exists_unique (G : Matrix (Fin 2) (Fin 2) ℂ) (hG : G.IsHermitian) :
    ∃! z : Fin 4 → ℝ, G = herm2 (z 0) (z 1) (z 2) (z 3) := by
  have h00 := congrFun (congrFun hG 0) 0
  have h11 := congrFun (congrFun hG 1) 1
  have h01 := congrFun (congrFun hG 0) 1
  simp only [conjTranspose_apply, RCLike.star_def] at h00 h11 h01
  have i00 : (G 0 0).im = 0 := by
    have := congrArg Complex.im h00; simp at this; linarith
  have i11 : (G 1 1).im = 0 := by
    have := congrArg Complex.im h11; simp at this; linarith
  have r01 : (G 0 1).re = (G 1 0).re := by have := congrArg Complex.re h01; simpa using this.symm
  have m01 : (G 0 1).im = -(G 1 0).im := by have := congrArg Complex.im h01; simp at this; linarith
  refine ⟨![((G 0 0).re + (G 1 1).re) / 2, (G 1 0).re, (G 1 0).im, ((G 0 0).re - (G 1 1).re) / 2],
    ?_, ?_⟩
  · ext i j
    fin_cases i <;> fin_cases j <;> simp [herm2, Complex.ext_iff] <;>
      first | (constructor <;> linarith) | (refine ⟨?_, ?_⟩ <;> linarith) | linarith | skip
  · intro z hz
    rw [hz] at i00
    have e00 := congrArg (fun M => M 0 0) hz
    have e11 := congrArg (fun M => M 1 1) hz
    have e10 := congrArg (fun M => M 1 0) hz
    simp [herm2, Complex.ext_iff] at e00 e11 e10
    funext k
    fin_cases k <;> simp <;> linarith [e00, e11, e10.1, e10.2]

/-- Diagonal closure of a dilemma vertex `v ∈ {0,1}²`: `G_v = diag(1 − v)` (`v i = true` ↦ 0). -/
noncomputable def Gv (v : Fin 2 → Bool) : Matrix (Fin 2) (Fin 2) ℂ :=
  diagonal fun i => if v i then 0 else 1

/-- Deficit number of a dilemma vertex. -/
def Nv (v : Fin 2 → Bool) : ℕ := (Finset.univ.filter fun i => v i = false).card

/-- Prop 3.13(a), dilemma clause: `G_v = herm2 ζ` with `ζ` timelike (`ζ₀ > |ζ|`) when `N(v) = 2`,
null (`ζ₀ = |ζ| > 0`) when `N(v) = 1`, and `ζ = 0` when `N(v) = 0`. -/
theorem dilemma_light_cone (v : Fin 2 → Bool) :
    ∃ z0 z1 z2 z3 : ℝ, Gv v = herm2 z0 z1 z2 z3 ∧
      (Nv v = 2 → Real.sqrt (z1 ^ 2 + z2 ^ 2 + z3 ^ 2) < z0) ∧
      (Nv v = 1 → Real.sqrt (z1 ^ 2 + z2 ^ 2 + z3 ^ 2) = z0 ∧ 0 < z0) ∧
      (Nv v = 0 → z0 = 0 ∧ z1 = 0 ∧ z2 = 0 ∧ z3 = 0) := by
  have hN : Nv v = (if v 0 then 0 else 1) + (if v 1 then 0 else 1) := by
    unfold Nv
    rw [Finset.card_filter, Fin.sum_univ_two]
    rcases v 0 <;> rcases v 1 <;> rfl
  let d0 : ℝ := if v 0 then 0 else 1
  let d1 : ℝ := if v 1 then 0 else 1
  refine ⟨(d0 + d1) / 2, 0, 0, (d0 - d1) / 2, ?_, ?_⟩
  · ext i j
    fin_cases i <;> fin_cases j <;>
      simp only [Gv, herm2, d0, d1, diagonal_apply] <;>
      rcases h0 : v 0 <;> rcases h1 : v 1 <;> simp [h0, h1] <;> norm_num
  · rw [hN]
    simp only [d0, d1]
    rcases v 0 <;> rcases v 1 <;> simp <;> norm_num [Real.sqrt_sq_eq_abs, abs_of_pos]

theorem herm2_eq_zero_iff (z0 z1 z2 z3 : ℝ) :
    herm2 z0 z1 z2 z3 = 0 ↔ z0 = 0 ∧ z1 = 0 ∧ z2 = 0 ∧ z3 = 0 := by
  constructor
  · intro h
    have e00 := congrFun (congrFun h 0) 0
    have e11 := congrFun (congrFun h 1) 1
    have e10 := congrFun (congrFun h 1) 0
    simp [herm2, Complex.ext_iff] at e00 e11 e10
    refine ⟨by linarith, e10.1, e10.2, by linarith⟩
  · rintro ⟨rfl, rfl, rfl, rfl⟩
    ext i j; fin_cases i <;> fin_cases j <;> simp [herm2]

/-- Rank of a PSD `2×2` matrix through its 0/1 normal form. -/
lemma rank_one_iff_of_psd (G : Matrix (Fin 2) (Fin 2) ℂ) (hG : G.PosSemidef) :
    G.rank = 1 ↔ G.det = 0 ∧ G ≠ 0 := by
  obtain ⟨p, h, hh, rfl⟩ := psd_cong_ind G hG
  rw [congr_rank h _ hh, ind_rank, det_mul, det_mul, det_conjTranspose]
  have hdet : (h.det) * star h.det ≠ 0 := by
    have := hh.ne_zero; exact mul_ne_zero this (star_ne_zero.mpr this)
  have hz : h * ind p * hᴴ = 0 ↔ ind p = 0 := by
    constructor
    · intro e
      have hu : IsUnit h := (isUnit_iff_isUnit_det h).mpr hh
      have hu' : IsUnit hᴴ := (isUnit_iff_isUnit_det _).mpr (by rw [det_conjTranspose]; exact hh.star)
      have := congrArg (fun M => h⁻¹ * M * hᴴ⁻¹) e
      simp only [Matrix.zero_mul, Matrix.mul_zero] at this
      rw [← this, ← Matrix.mul_assoc, ← Matrix.mul_assoc, nonsing_inv_mul _ hh, Matrix.one_mul,
        Matrix.mul_assoc, mul_nonsing_inv _ ((isUnit_iff_isUnit_det _).mp hu'), Matrix.mul_one]
    · intro e; rw [e]; simp
  rw [Ne, hz]
  have hd : (ind p).det = (if p 0 then 1 else 0) * (if p 1 then 1 else 0) := by
    simp [ind, det_diagonal, Fin.prod_univ_two]
  have hzero : ind p = 0 ↔ p 0 = false ∧ p 1 = false := by
    constructor
    · intro e
      have a0 := congrFun (congrFun e 0) 0
      have a1 := congrFun (congrFun e 1) 1
      simp [ind] at a0 a1
      exact ⟨by simpa using a0, by simpa using a1⟩
    · rintro ⟨h0, h1⟩
      ext i j; fin_cases i <;> fin_cases j <;> simp [ind, h0, h1]
  have hcard : Fintype.card {i // p i = true} = (if p 0 then 1 else 0) + (if p 1 then 1 else 0) := by
    rw [Fintype.card_subtype, Finset.card_filter, Fin.sum_univ_two]
  rw [hzero, mul_comm h.det, mul_assoc, hd, hcard]
  rcases hp0 : p 0 <;> rcases hp1 : p 1 <;> simp [hh.ne_zero]

/-- Prop 3.13(a): a positive semidefinite `G` has rank one iff `ζ₀ = |ζ| > 0`, i.e.
`ζ₀² = ζ₁² + ζ₂² + ζ₃²` and `ζ₀ > 0` (a null vector). -/
theorem herm2_rank_one_iff (z0 z1 z2 z3 : ℝ) (hG : (herm2 z0 z1 z2 z3).PosSemidef) :
    (herm2 z0 z1 z2 z3).rank = 1 ↔ z0 ^ 2 = z1 ^ 2 + z2 ^ 2 + z3 ^ 2 ∧ 0 < z0 := by
  rw [rank_one_iff_of_psd _ hG, herm2_det, Complex.ofReal_eq_zero, Ne, herm2_eq_zero_iff]
  have hc := (herm2_posSemidef_iff z0 z1 z2 z3).mp hG
  constructor
  · rintro ⟨hd, hn⟩
    refine ⟨by linarith, lt_of_le_of_ne hc.1 fun h => hn ?_⟩
    subst h
    have s1 : z1 = 0 := by nlinarith [sq_nonneg z1, sq_nonneg z2, sq_nonneg z3]
    have s2 : z2 = 0 := by nlinarith [sq_nonneg z1, sq_nonneg z2, sq_nonneg z3]
    have s3 : z3 = 0 := by nlinarith [sq_nonneg z1, sq_nonneg z2, sq_nonneg z3]
    exact ⟨rfl, s1, s2, s3⟩
  · rintro ⟨hd, hp⟩
    exact ⟨by linarith, fun h => by linarith [h.1]⟩

/-- Prop 3.13(a): the apex. `G = 0` iff `ζ = 0`; for PSD `G`, rank two iff `ζ₀ > |ζ|` (timelike). -/
theorem herm2_rank_two_iff (z0 z1 z2 z3 : ℝ) (hG : (herm2 z0 z1 z2 z3).PosSemidef) :
    (herm2 z0 z1 z2 z3).rank = 2 ↔ z1 ^ 2 + z2 ^ 2 + z3 ^ 2 < z0 ^ 2 := by
  obtain ⟨p, h, hh, e⟩ := psd_cong_ind _ hG
  have hc := (herm2_posSemidef_iff z0 z1 z2 z3).mp hG
  constructor
  · intro hr
    have hu : IsUnit (herm2 z0 z1 z2 z3).det := by
      rw [e, det_mul, det_mul, det_conjTranspose]
      refine (hh.mul ?_).mul hh.star
      rw [e, congr_rank h _ hh, ind_rank] at hr
      have : ∀ i, p i = true := by
        intro i
        by_contra hi
        have : Fintype.card {i // p i = true} < Fintype.card (Fin 2) :=
          Fintype.card_subtype_lt hi
        simp at this; omega
      simp [ind, det_diagonal, this]
    rw [herm2_det, isUnit_iff_ne_zero, Ne, Complex.ofReal_eq_zero] at hu
    exact lt_of_le_of_ne (by linarith) (fun h => hu (by linarith))
  · intro hlt
    have hu : IsUnit (herm2 z0 z1 z2 z3).det := by
      rw [herm2_det, isUnit_iff_ne_zero, Ne, Complex.ofReal_eq_zero]; linarith
    simpa using rank_of_isUnit _ ((isUnit_iff_isUnit_det _).mpr hu)

/-- Prop 3.13(b): congruence by `h ∈ SL(2,ℂ)` preserves `det G` and the cone (positive
semidefiniteness). -/
theorem SL2_cong (h : SpecialLinearGroup (Fin 2) ℂ) (G : Matrix (Fin 2) (Fin 2) ℂ) :
    ((h : Matrix (Fin 2) (Fin 2) ℂ) * G * (h : Matrix (Fin 2) (Fin 2) ℂ)ᴴ).det = G.det ∧
      (G.PosSemidef → ((h : Matrix (Fin 2) (Fin 2) ℂ) * G * (h : Matrix (Fin 2) (Fin 2) ℂ)ᴴ).PosSemidef) := by
  refine ⟨?_, fun hG => hG.mul_mul_conjTranspose_same _⟩
  rw [det_mul, det_mul, det_conjTranspose, Matrix.SpecialLinearGroup.det_coe, star_one, one_mul,
    mul_one]

/-- Prop 3.13(b): congruence by `SL(2,ℂ)` maps `Herm(2)` into itself (so it acts on the
coordinates `ζ`). -/
theorem SL2_cong_hermitian (h : SpecialLinearGroup (Fin 2) ℂ) (z0 z1 z2 z3 : ℝ) :
    ((h : Matrix (Fin 2) (Fin 2) ℂ) * herm2 z0 z1 z2 z3 * (h : Matrix (Fin 2) (Fin 2) ℂ)ᴴ).IsHermitian :=
  by
    unfold IsHermitian
    rw [conjTranspose_mul, conjTranspose_mul, conjTranspose_conjTranspose, herm2_isHermitian,
      Matrix.mul_assoc]

/-- The boost `h = diag(e^{α/2}, e^{−α/2})`. -/
noncomputable def boost (α : ℝ) : Matrix (Fin 2) (Fin 2) ℂ :=
  diagonal fun k => ((![Real.exp (α / 2), Real.exp (-(α / 2))] k : ℝ) : ℂ)

/-- The boosted closure `hGh†`. -/
noncomputable def boostG (α z0 z1 z2 z3 : ℝ) : Matrix (Fin 2) (Fin 2) ℂ :=
  boost α * herm2 z0 z1 z2 z3 * (boost α)ᴴ

theorem boost_det (α : ℝ) : (boost α).det = 1 := by
  rw [boost, det_diagonal, Fin.prod_univ_two]
  simp only [Matrix.cons_val_zero, Matrix.cons_val_one]
  rw [← Complex.ofReal_mul, ← Real.exp_add]; simp

/-- Prop 3.13(c): `h = diag(e^{α/2}, e^{−α/2}) ∈ SL(2,ℂ)` sends `G₁₁ ↦ e^α G₁₁`,
`G₂₂ ↦ e^{−α} G₂₂`, leaves `G₁₂`, `G₂₁` unchanged, and acts on `ζ` as the boost of rapidity `α`
along `ζ₃`: `(ζ₀, ζ₃) ↦ (ζ₀ cosh α + ζ₃ sinh α, ζ₀ sinh α + ζ₃ cosh α)`. -/
theorem boost_action (α z0 z1 z2 z3 : ℝ) :
    let G' := boostG α z0 z1 z2 z3
    G' 0 0 = ((Real.exp α * (z0 + z3) : ℝ) : ℂ) ∧
    G' 1 1 = ((Real.exp (-α) * (z0 - z3) : ℝ) : ℂ) ∧
    G' 0 1 = herm2 z0 z1 z2 z3 0 1 ∧ G' 1 0 = herm2 z0 z1 z2 z3 1 0 ∧
    G' = herm2 (z0 * Real.cosh α + z3 * Real.sinh α) z1 z2 (z0 * Real.sinh α + z3 * Real.cosh α) := by
  intro G'
  have hent : ∀ i j, G' i j = (((![Real.exp (α / 2), Real.exp (-(α / 2))] i) *
      (![Real.exp (α / 2), Real.exp (-(α / 2))] j) : ℝ) : ℂ) * herm2 z0 z1 z2 z3 i j := by
    intro i j
    simp only [G', boostG, boost]
    rw [diag_congr_entry]; push_cast; ring
  have e00 : Real.exp (α / 2) * Real.exp (α / 2) = Real.exp α := by rw [← Real.exp_add]; ring_nf
  have e11 : Real.exp (-(α / 2)) * Real.exp (-(α / 2)) = Real.exp (-α) := by
    rw [← Real.exp_add]; ring_nf
  have e01 : Real.exp (α / 2) * Real.exp (-(α / 2)) = 1 := by rw [← Real.exp_add]; simp
  have e10 : Real.exp (-(α / 2)) * Real.exp (α / 2) = 1 := by rw [← Real.exp_add]; simp
  have c1 : Real.cosh α + Real.sinh α = Real.exp α := Real.cosh_add_sinh α
  have c2 : Real.cosh α - Real.sinh α = Real.exp (-α) := Real.cosh_sub_sinh α
  have g00 : G' 0 0 = ((Real.exp α * (z0 + z3) : ℝ) : ℂ) := by
    rw [hent]; simp [e00, herm2]
  have g11 : G' 1 1 = ((Real.exp (-α) * (z0 - z3) : ℝ) : ℂ) := by
    rw [hent]; simp [e11, herm2]
  have g01 : G' 0 1 = herm2 z0 z1 z2 z3 0 1 := by rw [hent]; simp [e01]
  have g10 : G' 1 0 = herm2 z0 z1 z2 z3 1 0 := by rw [hent]; simp [e10]
  refine ⟨g00, g11, g01, g10, ?_⟩
  ext i j
  fin_cases i <;> fin_cases j
  · simp only [Fin.zero_eta, Fin.isValue] at g00 ⊢
    rw [g00]; simp only [herm2, of_apply, cons_val', cons_val_zero, empty_val',
      cons_val_fin_one]
    rw [← c1]; push_cast; ring
  · simpa [herm2] using g01
  · simpa [herm2] using g10
  · simp only [Fin.mk_one, Fin.isValue] at g11 ⊢
    rw [g11]; simp only [herm2, of_apply, cons_val', cons_val_one, cons_val_zero, empty_val',
      cons_val_fin_one]
    rw [← c2]; push_cast; ring

/-- Prop 3.13(c): when `G₁₁ G₂₂ > 0`, the boost adds `2α` to the log-odds `log(G₁₁/G₂₂)`. -/
theorem boost_log_odds (α z0 z1 z2 z3 : ℝ) (hpos : 0 < (z0 + z3) * (z0 - z3)) :
    Real.log (boostG α z0 z1 z2 z3 0 0).re
        - Real.log (boostG α z0 z1 z2 z3 1 1).re
      = Real.log (z0 + z3) - Real.log (z0 - z3) + 2 * α ∧
    Real.log ((boostG α z0 z1 z2 z3 0 0).re
        / (boostG α z0 z1 z2 z3 1 1).re)
      = Real.log ((z0 + z3) / (z0 - z3)) + 2 * α := by
  obtain ⟨g00, g11, -⟩ := boost_action α z0 z1 z2 z3
  rw [g00, g11, Complex.ofReal_re, Complex.ofReal_re]
  have hx : z0 + z3 ≠ 0 := fun h => by rw [h, zero_mul] at hpos; exact lt_irrefl 0 hpos
  have hy : z0 - z3 ≠ 0 := fun h => by rw [h, mul_zero] at hpos; exact lt_irrefl 0 hpos
  have hratio : (Real.exp α * (z0 + z3)) / (Real.exp (-α) * (z0 - z3))
      = Real.exp (2 * α) * ((z0 + z3) / (z0 - z3)) := by
    rw [mul_div_mul_comm, ← Real.exp_sub]; ring_nf
  have hr : (z0 + z3) / (z0 - z3) ≠ 0 := div_ne_zero hx hy
  constructor
  · rw [Real.log_mul (Real.exp_pos _).ne' hx, Real.log_mul (Real.exp_pos _).ne' hy,
      Real.log_exp, Real.log_exp]; ring
  · rw [hratio, Real.log_mul (Real.exp_pos _).ne' hr, Real.log_exp]; ring

end LightCone

/-! ## Lemma 4.4 -/

section Stochastic

variable {n : Type*} [Fintype n] [DecidableEq n]

/-- If `B, C ≥ 0` entrywise and `B C = 1`, then `B i k > 0` forces `C k j = 0` for every `j ≠ i`. -/
lemma inv_support (B C : Matrix n n ℝ) (hB : ∀ i j, 0 ≤ B i j) (hC : ∀ i j, 0 ≤ C i j)
    (hBC : B * C = 1) {i k j : n} (hji : j ≠ i) (hik : 0 < B i k) : C k j = 0 := by
  have h := congrFun (congrFun hBC i) j
  rw [Matrix.mul_apply, one_apply_ne hji.symm] at h
  have := (Finset.sum_eq_zero_iff_of_nonneg (fun l _ => mul_nonneg (hB i l) (hC l j))).mp h k
    (Finset.mem_univ k)
  rcases mul_eq_zero.mp this with h1 | h1
  · exact absurd h1 hik.ne'
  · exact h1

/-- Lemma 4.4: if `B ≥ 0` is column-stochastic, invertible, and `B⁻¹ ≥ 0`, then `B` is a
permutation matrix: `B i j = [i = σ j]` for a permutation `σ`. -/
theorem stochastic_inv_nonneg_perm (B : Matrix n n ℝ) (hB : ∀ i j, 0 ≤ B i j)
    (hcol : ∀ j, ∑ i, B i j = 1) (hdet : IsUnit B.det) (hinv : ∀ i j, 0 ≤ B⁻¹ i j) :
    ∃ σ : Equiv.Perm n, ∀ i j, B i j = if i = σ j then 1 else 0 := by
  set C := B⁻¹
  have hBC : B * C = 1 := mul_nonsing_inv B hdet
  have hCB : C * B = 1 := nonsing_inv_mul B hdet
  -- each column of `B` has a positive entry
  have hex : ∀ k, ∃ i, 0 < B i k := by
    intro k
    by_contra hcon
    push Not at hcon
    have : ∑ i, B i k ≤ 0 := Finset.sum_nonpos fun i _ => hcon i
    linarith [hcol k]
  choose f hf using hex
  -- each row of `C` is nonzero
  have hrow : ∀ k, ∃ i, C k i ≠ 0 := by
    intro k
    by_contra hcon
    push Not at hcon
    have h := congrFun (congrFun hCB k) k
    rw [Matrix.mul_apply, one_apply_eq] at h
    simp [hcon] at h
  -- at most one positive entry per column
  have huniq : ∀ i k, 0 < B i k → i = f k := by
    intro i k hik
    by_contra hne
    obtain ⟨j, hj⟩ := hrow k
    apply hj
    by_cases hji : j = i
    · subst hji
      exact inv_support B C hB hinv hBC hne (hf k)
    · exact inv_support B C hB hinv hBC hji hik
  have hzero : ∀ i k, i ≠ f k → B i k = 0 := fun i k h =>
    le_antisymm (not_lt.mp fun hp => h (huniq i k hp)) (hB i k)
  have hone : ∀ k, B (f k) k = 1 := by
    intro k
    rw [← hcol k, Finset.sum_eq_single (f k) (fun i _ hi => hzero i k hi) (by simp)]
  -- `f` is injective
  have hCf : ∀ j j', C j (f j') = if j = j' then 1 else 0 := by
    intro j j'
    have h := congrFun (congrFun hCB j) j'
    rw [Matrix.mul_apply, Finset.sum_eq_single (f j') (fun i _ hi => by rw [hzero i j' hi, mul_zero])
      (by simp), hone, mul_one] at h
    rw [h, one_apply]
  have hinj : Function.Injective f := by
    intro j j' hjj
    have h1 := hCf j j
    have h2 := hCf j j'
    rw [← hjj] at h2
    rw [h2] at h1
    by_contra hne
    simp [hne] at h1
  let σ := Equiv.ofBijective f (Finite.injective_iff_bijective.mp hinj)
  refine ⟨σ, fun i j => ?_⟩
  show B i j = if i = f j then 1 else 0
  split_ifs with h
  · rw [h, hone]
  · exact hzero i j h

/-- If `N, M ≥ 0` are mutually inverse and `N` has positive diagonal, then `N` is diagonal. -/
lemma offdiag_zero_of_nonneg_inverse (N M : Matrix n n ℝ) (hN : ∀ i j, 0 ≤ N i j)
    (hM : ∀ i j, 0 ≤ M i j) (hNM : N * M = 1) (hMN : M * N = 1) (hdiag : ∀ i, 0 < N i i)
    (i j : n) (hij : i ≠ j) : N i j = 0 := by
  by_contra hne
  have hpos : 0 < N i j := lt_of_le_of_ne (hN i j) (Ne.symm hne)
  -- row `j` of `M` vanishes
  have hrow : ∀ l, M j l = 0 := by
    intro l
    by_cases hli : l = i
    · subst hli
      exact inv_support N M hN hM hNM hij (hdiag j)
    · exact inv_support N M hN hM hNM hli hpos
  have h := congrFun (congrFun hMN j) j
  rw [Matrix.mul_apply, one_apply_eq] at h
  simp [hrow] at h

section MatrixExp

open scoped Matrix.Norms.Operator

/-- Entrywise lower bound `exp P ≥ I + P` and nonnegativity for an entrywise nonnegative `P`. -/
lemma exp_ge_of_nonneg (P : Matrix n n ℝ) (hP : ∀ i j, 0 ≤ P i j) (i j : n) :
    (1 + P : Matrix n n ℝ) i j ≤ NormedSpace.exp P i j := by
  have hpow : ∀ k : ℕ, ∀ i j, 0 ≤ (P ^ k) i j := by
    intro k
    induction k with
    | zero => intro i j; rw [pow_zero, one_apply]; split_ifs <;> norm_num
    | succ k ih =>
      intro i j
      rw [pow_succ, Matrix.mul_apply]
      exact Finset.sum_nonneg fun l _ => mul_nonneg (ih i l) (hP l j)
  have hs : Summable fun k : ℕ => ((k.factorial : ℝ)⁻¹ • P ^ k) :=
    NormedSpace.expSeries_summable' (𝕂 := ℝ) P
  have hsij : Summable fun k : ℕ => ((k.factorial : ℝ)⁻¹ • P ^ k) i j :=
    Pi.summable.mp (Pi.summable.mp hs i) j
  rw [NormedSpace.exp_eq_tsum ℝ]
  have hsum : HasSum (fun k : ℕ => ((k.factorial : ℝ)⁻¹ • P ^ k) i j)
      ((∑' k : ℕ, ((k.factorial : ℝ)⁻¹ • P ^ k)) i j) :=
    Pi.hasSum.mp (Pi.hasSum.mp hs.hasSum i) j
  show (1 + P : Matrix n n ℝ) i j ≤ (∑' k : ℕ, ((k.factorial : ℝ)⁻¹ • P ^ k)) i j
  rw [← hsum.tsum_eq]
  have hnn : ∀ k : ℕ, 0 ≤ ((k.factorial : ℝ)⁻¹ • P ^ k) i j := fun k => by
    rw [Matrix.smul_apply, smul_eq_mul]; exact mul_nonneg (by positivity) (hpow k i j)
  have := hsij.sum_le_tsum (Finset.range 2) (fun k _ => hnn k)
  refine le_trans (le_of_eq ?_) this
  simp [Finset.sum_range_succ, Matrix.add_apply]

/-- Lemma 4.4, consequence: if `Q ≠ 0` is a Markov generator (off-diagonal entries `≥ 0`, columns
summing to `0`) and `t > 0`, then `exp(−tQ)` has a negative entry. -/
theorem exp_neg_generator_has_neg_entry (Q : Matrix n n ℝ) (hQ : Q ≠ 0)
    (hoff : ∀ i j, i ≠ j → 0 ≤ Q i j) (hcol : ∀ j, ∑ i, Q i j = 0) (t : ℝ) (ht : 0 < t) :
    ∃ i j, NormedSpace.exp (-t • Q) i j < 0 := by
  by_contra hcon
  push Not at hcon
  set c : ℝ := ∑ i, |Q i i|
  have hc : ∀ i, 0 ≤ Q i i + c := fun i => by
    have : |Q i i| ≤ c := Finset.single_le_sum (f := fun i => |Q i i|) (fun _ _ => abs_nonneg _)
      (Finset.mem_univ i)
    linarith [neg_abs_le (Q i i)]
  set P : Matrix n n ℝ := t • (Q + c • 1)
  have hP : ∀ i j, 0 ≤ P i j := by
    intro i j
    simp only [P, Matrix.smul_apply, Matrix.add_apply, smul_eq_mul, one_apply]
    by_cases h : i = j
    · subst h; simp; exact mul_nonneg ht.le (hc i)
    · simp [h]; exact mul_nonneg ht.le (hoff i j h)
  -- exp(tQ) = exp(P) · exp(−tc I), and exp(−tc I) = e^{−tc} I
  have hsplit : t • Q = P + diagonal (fun _ => -(t * c)) := by
    ext i j
    simp only [P, Matrix.smul_apply, Matrix.add_apply, smul_eq_mul, one_apply, diagonal_apply]
    split_ifs <;> ring
  have hexp : NormedSpace.exp (t • Q) = NormedSpace.exp P * diagonal (fun _ => Real.exp (-(t * c))) := by
    rw [hsplit, Matrix.exp_add_of_commute]
    · rw [Matrix.exp_diagonal]
      congr 1
      ext i j
      simp [diagonal_apply, Real.exp_eq_exp_ℝ]
    · have : diagonal (fun _ : n => -(t * c)) = (-(t * c)) • (1 : Matrix n n ℝ) := by
        ext i j; simp [diagonal_apply, one_apply]
      rw [this]
      exact (Commute.one_right P).smul_right _
  set N := NormedSpace.exp (t • Q)
  set M := NormedSpace.exp (-t • Q)
  have hent : ∀ i j, N i j = NormedSpace.exp P i j * Real.exp (-(t * c)) := by
    intro i j; simp only [N, hexp, mul_diagonal]
  have he := Real.exp_pos (-(t * c))
  have hN : ∀ i j, 0 ≤ N i j := fun i j => by
    rw [hent]
    exact mul_nonneg (le_trans (by
      simp only [Matrix.add_apply, one_apply]; split_ifs <;> linarith [hP i j]) (exp_ge_of_nonneg P hP i j))
      he.le
  have hdiag : ∀ i, 0 < N i i := fun i => by
    rw [hent]
    refine mul_pos (lt_of_lt_of_le ?_ (exp_ge_of_nonneg P hP i i)) he
    simp only [Matrix.add_apply, one_apply_eq]; linarith [hP i i]
  have hM_eq : M = N⁻¹ := by
    simp only [M, N, neg_smul]; exact Matrix.exp_neg _
  have hNu : IsUnit N.det := (isUnit_iff_isUnit_det N).mp (Matrix.isUnit_exp _)
  have hNM : N * M = 1 := by rw [hM_eq]; exact mul_nonsing_inv N hNu
  have hMN : M * N = 1 := by rw [hM_eq]; exact nonsing_inv_mul N hNu
  have hoffQ : ∀ i j, i ≠ j → Q i j = 0 := by
    intro i j hij
    have h0 := offdiag_zero_of_nonneg_inverse N M hN hcon hNM hMN hdiag i j hij
    have hge : t * Q i j ≤ NormedSpace.exp P i j := by
      have := exp_ge_of_nonneg P hP i j
      simpa [P, Matrix.add_apply, Matrix.smul_apply, one_apply_ne hij] using this
    rw [hent] at h0
    have hexpP : NormedSpace.exp P i j = 0 := by
      rcases mul_eq_zero.mp h0 with h | h
      · exact h
      · exact absurd h he.ne'
    rw [hexpP] at hge
    have := mul_nonneg ht.le (hoff i j hij)
    have : t * Q i j = 0 := le_antisymm hge this
    rcases mul_eq_zero.mp this with h | h
    · exact absurd h ht.ne'
    · exact h
  apply hQ
  ext i j
  by_cases hij : i = j
  · subst hij
    have := hcol i
    rw [Finset.sum_eq_single i (fun k _ hk => hoffQ k i hk) (by simp)] at this
    simpa using this
  · simpa using hoffQ i j hij

/-- `exp(tQ) ≥ 0` entrywise for a matrix with nonnegative off-diagonal entries and `t ≥ 0`. -/
lemma exp_generator_nonneg (Q : Matrix n n ℝ) (hoff : ∀ i j, i ≠ j → 0 ≤ Q i j) (t : ℝ)
    (ht : 0 ≤ t) (i j : n) : 0 ≤ NormedSpace.exp (t • Q) i j := by
  set c : ℝ := ∑ i, |Q i i|
  have hc : ∀ i, 0 ≤ Q i i + c := fun i => by
    have : |Q i i| ≤ c := Finset.single_le_sum (f := fun i => |Q i i|) (fun _ _ => abs_nonneg _)
      (Finset.mem_univ i)
    linarith [neg_abs_le (Q i i)]
  set P : Matrix n n ℝ := t • (Q + c • 1)
  have hP : ∀ i j, 0 ≤ P i j := by
    intro i j
    simp only [P, Matrix.smul_apply, Matrix.add_apply, smul_eq_mul, one_apply]
    by_cases h : i = j
    · subst h; simp; exact mul_nonneg ht (hc i)
    · simp [h]; exact mul_nonneg ht (hoff i j h)
  have hsplit : t • Q = P + diagonal (fun _ => -(t * c)) := by
    ext i j
    simp only [P, Matrix.smul_apply, Matrix.add_apply, smul_eq_mul, one_apply, diagonal_apply]
    split_ifs <;> ring
  have hexp : NormedSpace.exp (t • Q) =
      NormedSpace.exp P * diagonal (fun _ => Real.exp (-(t * c))) := by
    rw [hsplit, Matrix.exp_add_of_commute]
    · rw [Matrix.exp_diagonal]
      congr 1
      ext i j
      simp [diagonal_apply, Real.exp_eq_exp_ℝ]
    · have : diagonal (fun _ : n => -(t * c)) = (-(t * c)) • (1 : Matrix n n ℝ) := by
        ext i j; simp [diagonal_apply, one_apply]
      rw [this]
      exact (Commute.one_right P).smul_right _
  rw [hexp, mul_diagonal]
  refine mul_nonneg (le_trans ?_ (exp_ge_of_nonneg P hP i j)) (Real.exp_pos _).le
  simp only [Matrix.add_apply, one_apply]; split_ifs <;> linarith [hP i j]

/-- Column sums of `exp A` are `1` when the columns of `A` sum to `0`. -/
lemma exp_colsum (A : Matrix n n ℝ) (hcol : ∀ j, ∑ i, A i j = 0) (j : n) :
    ∑ i, NormedSpace.exp A i j = 1 := by
  have hpow : ∀ k : ℕ, ∀ j, ∑ i, (A ^ (k + 1)) i j = 0 := by
    intro k j
    rw [pow_succ']
    simp only [Matrix.mul_apply]
    rw [Finset.sum_comm]
    simp [← Finset.sum_mul, hcol]
  have hs : Summable fun k : ℕ => ((k.factorial : ℝ)⁻¹ • A ^ k) :=
    NormedSpace.expSeries_summable' (𝕂 := ℝ) A
  have hsum : ∀ i, HasSum (fun k : ℕ => ((k.factorial : ℝ)⁻¹ • A ^ k) i j)
      ((∑' k : ℕ, ((k.factorial : ℝ)⁻¹ • A ^ k)) i j) := fun i =>
    Pi.hasSum.mp (Pi.hasSum.mp hs.hasSum i) j
  rw [NormedSpace.exp_eq_tsum ℝ]
  have htot : HasSum (fun k : ℕ => ∑ i, ((k.factorial : ℝ)⁻¹ • A ^ k) i j)
      (∑ i, (∑' k : ℕ, ((k.factorial : ℝ)⁻¹ • A ^ k)) i j) :=
    hasSum_sum fun i _ => hsum i
  have hval : (fun k : ℕ => ∑ i, ((k.factorial : ℝ)⁻¹ • A ^ k) i j) =
      fun k => if k = 0 then 1 else 0 := by
    funext k
    rcases k with _ | k
    · simp [one_apply]
    · simp only [Matrix.smul_apply, smul_eq_mul, ← Finset.mul_sum, hpow k j, mul_zero]
      simp
  rw [hval] at htot
  exact (htot.unique (hasSum_ite_eq 0 1)).symm ▸ rfl

/-- Lemma 4.4, last clause: for a Markov generator `Q` and `t ≥ 0`, `exp(tQ)` is stochastic
(entries `≥ 0`, columns summing to `1`). -/
theorem exp_generator_stochastic (Q : Matrix n n ℝ) (hoff : ∀ i j, i ≠ j → 0 ≤ Q i j)
    (hcol : ∀ j, ∑ i, Q i j = 0) (t : ℝ) (ht : 0 ≤ t) :
    (∀ i j, 0 ≤ NormedSpace.exp (t • Q) i j) ∧ ∀ j, ∑ i, NormedSpace.exp (t • Q) i j = 1 :=
  ⟨exp_generator_nonneg Q hoff t ht, exp_colsum (t • Q) (fun j => by
    simp [Matrix.smul_apply, ← Finset.mul_sum, hcol])⟩

/-- Lemma 4.4, last clause: the family `{exp(tQ)}_{t ≥ 0}` is closed under multiplication
(`exp(sQ) exp(tQ) = exp((s+t)Q)`) and contains `exp(0·Q) = 1`. -/
theorem exp_generator_semigroup (Q : Matrix n n ℝ) (s t : ℝ) :
    NormedSpace.exp (s • Q) * NormedSpace.exp (t • Q) = NormedSpace.exp ((s + t) • Q) ∧
      NormedSpace.exp ((0 : ℝ) • Q) = 1 := by
  refine ⟨?_, by simp⟩
  rw [add_smul, Matrix.exp_add_of_commute]
  exact ((Commute.refl Q).smul_left s).smul_right t

/-- Lemma 4.4, last clause: for a Markov generator `Q ≠ 0` and `t > 0`, `exp(tQ)` has no
stochastic inverse (indeed no entrywise nonnegative left inverse), so `{exp(tQ)}_{t≥0}` is a
semigroup and not a group of stochastic matrices. -/
theorem exp_generator_no_stochastic_inverse (Q : Matrix n n ℝ) (hQ : Q ≠ 0)
    (hoff : ∀ i j, i ≠ j → 0 ≤ Q i j) (hcol : ∀ j, ∑ i, Q i j = 0) (t : ℝ) (ht : 0 < t) :
    ¬ ∃ B : Matrix n n ℝ, (∀ i j, 0 ≤ B i j) ∧ (∀ j, ∑ i, B i j = 1) ∧
      B * NormedSpace.exp (t • Q) = 1 := by
  rintro ⟨B, hB, -, hinv⟩
  obtain ⟨i, j, hneg⟩ := exp_neg_generator_has_neg_entry Q hQ hoff hcol t ht
  have hBeq : B = NormedSpace.exp (-t • Q) := by
    rw [neg_smul, Matrix.exp_neg]
    exact (Matrix.inv_eq_left_inv hinv).symm
  rw [← hBeq] at hneg
  exact absurd (hB i j) (not_le.mpr hneg)

end MatrixExp

end Stochastic

end LinAlg2

#print axioms LinAlg2.congr_rank
#print axioms LinAlg2.cong_symm
#print axioms LinAlg2.cong_trans
#print axioms LinAlg2.ind_rank
#print axioms LinAlg2.psd_cong_ind
#print axioms LinAlg2.psd_cong_iff_rank
#print axioms LinAlg2.psd_cong_normal_form
#print axioms LinAlg2.diag_congr_entry
#print axioms LinAlg2.born_mem_simplex
#print axioms LinAlg2.dcong_born
#print axioms LinAlg2.dcong_born_zero_iff
#print axioms LinAlg2.face_transitive
#print axioms LinAlg2.dcong_transitive
#print axioms LinAlg2.herm2_det
#print axioms LinAlg2.herm2_isHermitian
#print axioms LinAlg2.herm2_posSemidef_iff
#print axioms LinAlg2.herm2_exists_unique
#print axioms LinAlg2.dilemma_light_cone
#print axioms LinAlg2.herm2_eq_zero_iff
#print axioms LinAlg2.rank_one_iff_of_psd
#print axioms LinAlg2.herm2_rank_one_iff
#print axioms LinAlg2.herm2_rank_two_iff
#print axioms LinAlg2.SL2_cong
#print axioms LinAlg2.SL2_cong_hermitian
#print axioms LinAlg2.boost_det
#print axioms LinAlg2.boost_action
#print axioms LinAlg2.boost_log_odds
#print axioms LinAlg2.stochastic_inv_nonneg_perm
#print axioms LinAlg2.offdiag_zero_of_nonneg_inverse
#print axioms LinAlg2.exp_ge_of_nonneg
#print axioms LinAlg2.exp_neg_generator_has_neg_entry
#print axioms LinAlg2.exp_generator_nonneg
#print axioms LinAlg2.exp_colsum
#print axioms LinAlg2.exp_generator_stochastic
#print axioms LinAlg2.exp_generator_semigroup
#print axioms LinAlg2.exp_generator_no_stochastic_inverse

/-! ### The Bloch ball as the trace-one slice of the light cone (Remark after Prop 3.13) -/
namespace LinAlg2

/-- `tr G(ζ) = 2ζ₀`, so trace one means `ζ₀ = ½`. -/
theorem herm2_trace (z0 z1 z2 z3 : ℝ) : (herm2 z0 z1 z2 z3).trace = ((2 * z0 : ℝ) : ℂ) := by
  simp [herm2, Matrix.trace_fin_two]; ring

/-- Trace-one slice of the future light cone: the Bloch ball `|ζ| ≤ ½`. -/
theorem bloch_ball (z1 z2 z3 : ℝ) :
    (herm2 (1 / 2) z1 z2 z3).PosSemidef ↔ z1 ^ 2 + z2 ^ 2 + z3 ^ 2 ≤ 1 / 4 := by
  rw [herm2_posSemidef_iff]; norm_num

/-- Its pure (rank-one) states are the Bloch sphere `|ζ| = ½`. -/
theorem bloch_sphere (z1 z2 z3 : ℝ) (h : (herm2 (1 / 2) z1 z2 z3).PosSemidef) :
    (herm2 (1 / 2) z1 z2 z3).rank = 1 ↔ z1 ^ 2 + z2 ^ 2 + z3 ^ 2 = 1 / 4 := by
  rw [herm2_rank_one_iff _ _ _ _ h]
  constructor
  · rintro ⟨h1, -⟩; norm_num at h1; linarith
  · intro h1; constructor
    · norm_num; linarith
    · norm_num

/-- The dilemma row `diag(1,0)` is the north pole `ζ = (0,0,½)`. -/
theorem bloch_north : herm2 (1 / 2) 0 0 (1 / 2) = !![1, 0; 0, 0] := by
  ext i j; fin_cases i <;> fin_cases j <;> simp [herm2] <;> push_cast <;> ring

/-- The dilemma row `diag(0,1)` is the south pole `ζ = (0,0,−½)`. -/
theorem bloch_south : herm2 (1 / 2) 0 0 (-(1 / 2)) = !![0, 0; 0, 1] := by
  ext i j; fin_cases i <;> fin_cases j <;> simp [herm2] <;> push_cast <;> ring

/-- Missing both goals, `G = I`, normalises to `I/2`, the centre `ζ = 0`. -/
theorem bloch_centre : herm2 (1 / 2) 0 0 0 = (1 / 2 : ℂ) • (1 : Matrix (Fin 2) (Fin 2) ℂ) := by
  ext i j; fin_cases i <;> fin_cases j <;> simp [herm2, Matrix.one_apply]

/-- The apex: a positive semidefinite closure of trace zero is `0`, so it has no normalised state. -/
theorem apex_of_trace_zero (z1 z2 z3 : ℝ) (h : (herm2 0 z1 z2 z3).PosSemidef) :
    herm2 0 z1 z2 z3 = 0 := by
  rw [herm2_posSemidef_iff] at h
  have hs : z1 ^ 2 + z2 ^ 2 + z3 ^ 2 ≤ 0 := by simpa using h.2
  have e1 : z1 ^ 2 = 0 := by nlinarith [sq_nonneg z1, sq_nonneg z2, sq_nonneg z3]
  have e2 : z2 ^ 2 = 0 := by nlinarith [sq_nonneg z1, sq_nonneg z2, sq_nonneg z3]
  have e3 : z3 ^ 2 = 0 := by nlinarith [sq_nonneg z1, sq_nonneg z2, sq_nonneg z3]
  rw [herm2_eq_zero_iff]
  exact ⟨rfl, by simpa using e1, by simpa using e2, by simpa using e3⟩

/-- The boost on amplitude vectors. -/
theorem boost_mulVec (α : ℝ) (a b : ℂ) :
    boost α *ᵥ ![a, b] = ![(Real.exp (α / 2) : ℂ) * a, (Real.exp (-(α / 2)) : ℂ) * b] := by
  ext i; fin_cases i <;> simp [boost, mulVec_diagonal]

/-- It fixes both poles (the two dilemma rows) as points of the sphere. -/
theorem boost_fixes_poles (α : ℝ) :
    boost α *ᵥ ![1, 0] = (Real.exp (α / 2) : ℂ) • ![1, 0] ∧
    boost α *ᵥ ![0, 1] = (Real.exp (-(α / 2)) : ℂ) • ![0, 1] := by
  refine ⟨?_, ?_⟩ <;> rw [boost_mulVec] <;> ext i <;> fin_cases i <;> simp

/-- In the stereographic coordinate `w = a/b` of the Riemann sphere the boost is the dilation
`w ↦ e^α w` (a Möbius transformation fixing `0` and `∞`). -/
theorem boost_dilation (α : ℝ) (a b : ℂ) :
    ((Real.exp (α / 2) : ℂ) * a) / ((Real.exp (-(α / 2)) : ℂ) * b) = (Real.exp α : ℂ) * (a / b) := by
  rw [mul_div_mul_comm, ← Complex.ofReal_div, ← Real.exp_sub]
  have : α / 2 - -(α / 2) = α := by ring
  rw [this]

end LinAlg2

#print axioms LinAlg2.herm2_trace
#print axioms LinAlg2.bloch_ball
#print axioms LinAlg2.bloch_sphere
#print axioms LinAlg2.bloch_north
#print axioms LinAlg2.bloch_south
#print axioms LinAlg2.bloch_centre
#print axioms LinAlg2.apex_of_trace_zero
#print axioms LinAlg2.boost_mulVec
#print axioms LinAlg2.boost_fixes_poles
#print axioms LinAlg2.boost_dilation
