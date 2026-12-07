/-
Category edition, task G2: planes and representations.

* G2.1 W4 CORRECTED  `cat_w4_printed_false`, `cat_w4_null_plane_counterexample`,
       `cat_plane_timelike_iff`, `cat_plane_timelike_iff'`, `cat_plane_pos_indep`, `cat_plane_spacelike_iff`, `cat_plane_null_iff`,
       `cat_plane_radical_iff`, `cat_root_real_iff`
* G2.2 `cat_hom_left_herm_zero`, `cat_left_not_iso_herm`, `cat_neg_one_actions`,
       `cat_herm_irreducible`
* G2.3 `cat_su2_adjoint_forms_eq`, `cat_su2_adjoint_forms_eq_span`,
       `cat_su2_adjoint_forms_finrank`, `cat_su2_adjoint_forms_symm`
* G2.4 `cat_chsh_le_sharp`, `cat_chsh_sharp_attained`, `cat_chsh_isGreatest`, `cat_chsh_sup`,
       `cat_tsirelson_sharp_le`, `cat_tsirelson_sharp_eq_iff`
* G2.5 `cat_su2_det_eq`, `cat_su2_neg_half_trace_sq`, `cat_killing_traceless_part`,
       `cat_killingForm_real_traceless_part`, `cat_su2_killing`
* G2.6 `cat_conc_flux_phase`, `cat_conc_flux_phase_mod`, `cat_flux_pi_closure_zero`
* G2.7 `cat_schur_bijective_or_zero`, `cat_schur_bijective_of_ne_zero`,
       `cat_schur_end_divisionRing`, `cat_schur_end_isUnit`; Weyl semisimplicity CITED (comment)
-/
import Mathlib
import CalChecks.Category.Wedge
import CalChecks.Category.Bell
import CalChecks.Category.Holonomy
import CalChecks.ThreeWay

open Matrix Complex
open scoped ComplexOrder InnerProductSpace

namespace CalChecks.Category

open CalChecks

attribute [local instance] LieRing.ofAssociativeRing LieAlgebra.ofAssociativeAlgebra

/-! ## G2.1 W4 corrected: the type of a plane is read off the sign of `-det h` -/

/-- The Minkowski norm of `a U + b V`. -/
noncomputable def planeQ (U V : M2) (a b : ℝ) : ℝ := wPair (a • U + b • V) (a • U + b • V)

/-- G2.1 helper: `planeQ` in terms of the Gram entries. -/
theorem planeQ_eq (U V : M2) (a b : ℝ) :
    planeQ U V a b = a ^ 2 * wPair U U + 2 * a * b * wPair U V + b ^ 2 * wPair V V :=
  wPair_comb a b U V

/-- G2.1 helper: `⟨X,X⟩ = Re det X`. -/
theorem wPair_self_det (X : M2) : wPair X X = X.det.re :=
  congrArg Complex.re (minkC_self X)

/-- G2.1 helper: a nonzero Hermitian `N` orthogonal to a timelike `T` is not null. -/
theorem null_orth_timelike {T N : M2} (hT : Tᴴ = T) (hN : Nᴴ = N) (hpos : 0 < wPair T T)
    (horth : wPair T N = 0) (hnull : wPair N N = 0) : N = 0 := by
  obtain ⟨u0, u1, u2, u3, rfl⟩ := exists_herm T hT
  obtain ⟨t, x, y, z, rfl⟩ := exists_herm N hN
  simp only [wPair_herm] at hpos horth hnull
  set D := u0 * u0 - u1 * u1 - u2 * u2 - u3 * u3 with hD
  have key : u0 ^ 2 * ((u0 * t - u1 * x - u2 * y - u3 * z) ^ 2 - D * (t * t - x * x - y * y - z * z))
      = (D * x) ^ 2 + (D * y) ^ 2 + (D * z) ^ 2
        + D * ((u2 * z - u3 * y) ^ 2 + (u3 * x - u1 * z) ^ 2 + (u1 * y - u2 * x) ^ 2)
        + (u0 * t - u1 * x - u2 * y - u3 * z) *
          ((u0 * t - u1 * x - u2 * y - u3 * z) * (u1 ^ 2 + u2 ^ 2 + u3 ^ 2)
            - 2 * D * (u1 * x + u2 * y + u3 * z)) := by
    rw [hD]; ring
  rw [horth, hnull] at key
  set C := (u2 * z - u3 * y) ^ 2 + (u3 * x - u1 * z) ^ 2 + (u1 * y - u2 * x) ^ 2 with hCdef
  have hC : 0 ≤ D * C := mul_nonneg hpos.le (by positivity)
  have hsum : (D * x) ^ 2 + (D * y) ^ 2 + (D * z) ^ 2 + D * C = 0 := by linarith
  have q1 := sq_nonneg (D * x)
  have q2 := sq_nonneg (D * y)
  have q3 := sq_nonneg (D * z)
  have fx : (D * x) ^ 2 = 0 := by linarith
  have fy : (D * y) ^ 2 = 0 := by linarith
  have fz : (D * z) ^ 2 = 0 := by linarith
  have hD0 : D ≠ 0 := hpos.ne'
  have hx : x = 0 := (mul_eq_zero.mp (pow_eq_zero_iff two_ne_zero |>.mp fx)).resolve_left hD0
  have hy : y = 0 := (mul_eq_zero.mp (pow_eq_zero_iff two_ne_zero |>.mp fy)).resolve_left hD0
  have hz : z = 0 := (mul_eq_zero.mp (pow_eq_zero_iff two_ne_zero |>.mp fz)).resolve_left hD0
  subst hx hy hz
  have ht : t = 0 := by nlinarith
  subst ht
  rw [herm_eq]; ext i j; fin_cases i <;> fin_cases j <;> simp

/-- G2.1 (radical): for all `U V`, `-det h = 0` iff some nontrivial combination `c U + d V`
is orthogonal to the whole plane (the Gram form is degenerate). -/
theorem cat_plane_radical_iff (U V : M2) :
    -(gram U V).det = 0 ↔ ∃ c d : ℝ, (c ≠ 0 ∨ d ≠ 0) ∧
      wPair (c • U + d • V) U = 0 ∧ wPair (c • U + d • V) V = 0 := by
  have eU : ∀ c d : ℝ, wPair (c • U + d • V) U = c * wPair U U + d * wPair U V := by
    intro c d; rw [wPair_add_left, wPair_smul_left, wPair_smul_left, wPair_symm V U]
  have eV : ∀ c d : ℝ, wPair (c • U + d • V) V = c * wPair U V + d * wPair V V := by
    intro c d; rw [wPair_add_left, wPair_smul_left, wPair_smul_left]
  simp only [eU, eV, gram_det_eq]
  set P := wPair U U
  set S := wPair U V
  set R := wPair V V
  constructor
  · intro h
    by_cases hSP : S = 0 ∧ P = 0
    · refine ⟨1, 0, Or.inl one_ne_zero, ?_, ?_⟩ <;> simp [hSP.1, hSP.2]
    · refine ⟨S, -P, ?_, by ring, by nlinarith⟩
      by_contra hc
      push Not at hc
      exact hSP ⟨hc.1, neg_eq_zero.mp hc.2⟩
  · rintro ⟨c, d, hcd, h1, h2⟩
    have k1 : c * (P * R - S ^ 2) = 0 := by linear_combination R * h1 - S * h2
    have k2 : d * (P * R - S ^ 2) = 0 := by linear_combination P * h2 - S * h1
    rcases hcd with hc | hd
    · have := (mul_eq_zero.mp k1).resolve_left hc; linarith
    · have := (mul_eq_zero.mp k2).resolve_left hd; linarith

/-- G2.1 (spacelike): for all Hermitian `U V`, `-det h < 0` iff every nonzero combination
`a U + b V` is spacelike (`⟨·,·⟩ < 0`). No independence hypothesis is needed: the right side
forces it. -/
theorem cat_plane_spacelike_iff {U V : M2} (hU : Uᴴ = U) (hV : Vᴴ = V) :
    -(gram U V).det < 0 ↔ ∀ a b : ℝ, (a ≠ 0 ∨ b ≠ 0) → planeQ U V a b < 0 := by
  have hroot := fun h => cat_wedge_root_real hU hV h
  simp only [planeQ_eq]
  rw [gram_det_eq] at hroot ⊢
  set P := wPair U U
  set S := wPair U V
  set R := wPair V V
  constructor
  · intro h a b hab
    have hP : P < 0 := by
      rcases lt_trichotomy P 0 with hP | hP | hP
      · exact hP
      · rw [hP] at h; nlinarith [sq_nonneg S]
      · have := hroot ⟨1, 0, by simp only [wPair_comb]; simpa using hP⟩
        linarith
    have key : P * (a ^ 2 * P + 2 * a * b * S + b ^ 2 * R)
        = (a * P + b * S) ^ 2 + b ^ 2 * (P * R - S ^ 2) := by ring
    have hpos : 0 < (a * P + b * S) ^ 2 + b ^ 2 * (P * R - S ^ 2) := by
      rcases hab with ha | hb
      · by_cases hb : b = 0
        · subst hb
          have : a * P ≠ 0 := mul_ne_zero ha hP.ne
          simp only [zero_mul, add_zero, ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true,
            zero_pow]
          positivity
        · have : 0 < b ^ 2 * (P * R - S ^ 2) := mul_pos (by positivity) (by linarith)
          nlinarith [sq_nonneg (a * P + b * S)]
      · have : 0 < b ^ 2 * (P * R - S ^ 2) := mul_pos (by positivity) (by linarith)
        nlinarith [sq_nonneg (a * P + b * S)]
    rw [← key] at hpos
    by_contra hq
    push Not at hq
    nlinarith [mul_nonpos_of_nonpos_of_nonneg hP.le hq]
  · intro h
    have hP : P < 0 := by simpa using h 1 0 (Or.inl one_ne_zero)
    have h2 := h S (-P) (Or.inr (neg_ne_zero.mpr hP.ne))
    have key : S ^ 2 * P + 2 * S * (-P) * S + (-P) ^ 2 * R = P * (P * R - S ^ 2) := by ring
    rw [key] at h2
    have : 0 < P * R - S ^ 2 := by
      by_contra hc; push Not at hc; nlinarith [mul_nonneg_of_nonpos_of_nonpos hP.le hc]
    linarith

/-- G2.1 helper: independence of `U, V` over `ℝ`. -/
def RIndep (U V : M2) : Prop := ∀ a b : ℝ, a • U + b • V = 0 → a = 0 ∧ b = 0

/-- G2.1 (timelike, the boost-like case): for linearly independent Hermitian `U V`,
`-det h > 0` iff the plane `span_ℝ{U,V}` contains a timelike vector. (`→` is
`cat_wedge_boostlike_of_pos`; `←` needs independence: `U = V = 1` is a counterexample
without it.) -/
theorem cat_plane_timelike_iff {U V : M2} (hU : Uᴴ = U) (hV : Vᴴ = V) (hind : RIndep U V) :
    0 < -(gram U V).det ↔ ∃ a b : ℝ, 0 < planeQ U V a b := by
  constructor
  · exact cat_wedge_boostlike_of_pos
  · rintro ⟨a, b, hT⟩
    have h0 := cat_wedge_root_real hU hV ⟨a, b, hT⟩
    rcases h0.lt_or_eq with h | h
    · exact h
    · exfalso
      obtain ⟨c, d, hcd, h1, h2⟩ := (cat_plane_radical_iff U V).mp h.symm
      set N := c • U + d • V with hN
      set T := a • U + b • V with hTdef
      have hNH : Nᴴ = N := herm_comb hU hV c d
      have hTH : Tᴴ = T := herm_comb hU hV a b
      have hTN : wPair T N = 0 := by
        rw [wPair_symm, hTdef, wPair_add_right, wPair_smul_right, wPair_smul_right, h1, h2]
        ring
      have hNN : wPair N N = 0 := by
        conv_lhs => rw [show wPair N N = wPair N (c • U + d • V) from rfl]
        rw [wPair_add_right, wPair_smul_right, wPair_smul_right, h1, h2]
        ring
      have := null_orth_timelike hTH hNH hT hTN hNN
      obtain ⟨hc, hd⟩ := hind c d this
      rcases hcd with h' | h' <;> contradiction

/-- G2.1 (independence is forced): `-det h > 0` implies `U, V` are `ℝ`-independent
(a dependence `aU + bV = 0` is a radical vector, so `det h = 0`). -/
theorem cat_plane_pos_indep {U V : M2} (h : 0 < -(gram U V).det) : RIndep U V := by
  intro a b hab
  by_contra hc
  have hc' : a ≠ 0 ∨ b ≠ 0 := by
    by_contra hn; push Not at hn; exact hc hn
  have h0 : wPair (0 : M2) U = 0 := by
    have := wPair_smul_left 0 (0 : M2) U; simpa using this
  have h0' : wPair (0 : M2) V = 0 := by
    have := wPair_smul_left 0 (0 : M2) V; simpa using this
  have := (cat_plane_radical_iff U V).mpr ⟨a, b, hc', by rw [hab]; exact h0, by rw [hab]; exact h0'⟩
  linarith

/-- G2.1 (timelike, unconditional form): for all Hermitian `U V`, `-det h > 0` iff `U, V` are
independent AND the plane they span contains a timelike vector. -/
theorem cat_plane_timelike_iff' {U V : M2} (hU : Uᴴ = U) (hV : Vᴴ = V) :
    0 < -(gram U V).det ↔ RIndep U V ∧ ∃ a b : ℝ, 0 < planeQ U V a b :=
  ⟨fun h => ⟨cat_plane_pos_indep h, cat_wedge_boostlike_of_pos h⟩,
    fun ⟨hi, ht⟩ => (cat_plane_timelike_iff hU hV hi).mpr ht⟩

/-- G2.1 (null / degenerate case): for linearly independent Hermitian `U V`, `-det h = 0` iff
the plane contains no timelike vector but contains a nonzero null vector. -/
theorem cat_plane_null_iff {U V : M2} (hU : Uᴴ = U) (hV : Vᴴ = V) (hind : RIndep U V) :
    -(gram U V).det = 0 ↔
      (¬ ∃ a b : ℝ, 0 < planeQ U V a b) ∧ ∃ a b : ℝ, (a ≠ 0 ∨ b ≠ 0) ∧ planeQ U V a b = 0 := by
  have T := cat_plane_timelike_iff hU hV hind
  have S := cat_plane_spacelike_iff hU hV
  constructor
  · intro h
    refine ⟨fun hx => by have := T.mpr hx; linarith, ?_⟩
    have hns : ¬ ∀ a b : ℝ, (a ≠ 0 ∨ b ≠ 0) → planeQ U V a b < 0 := fun hx => by
      have := S.mpr hx; linarith
    push Not at hns
    obtain ⟨a, b, hab, hq⟩ := hns
    refine ⟨a, b, hab, le_antisymm ?_ hq⟩
    by_contra hc; push Not at hc
    have := T.mpr ⟨a, b, hc⟩; linarith
  · rintro ⟨hnt, a, b, hab, hq⟩
    rcases lt_trichotomy (-(gram U V).det) 0 with h | h | h
    · have := S.mp h a b hab; linarith
    · exact h
    · exact absurd (T.mp h) hnt

/-- G2.1 W4 CORRECTED (the root is real exactly on non-spacelike planes): for all Hermitian
`U V`, `√(-det h)` is real (`-det h ≥ 0`) iff the plane contains a nonzero non-spacelike
vector (timelike or null). Combined with `cat_plane_timelike_iff`, the root is real and
nonzero exactly on boost-like planes; it is real and zero on null planes. -/
theorem cat_root_real_iff {U V : M2} (hU : Uᴴ = U) (hV : Vᴴ = V) :
    0 ≤ -(gram U V).det ↔ ∃ a b : ℝ, (a ≠ 0 ∨ b ≠ 0) ∧ 0 ≤ planeQ U V a b := by
  have S := cat_plane_spacelike_iff hU hV
  constructor
  · intro h
    by_contra hc
    push Not at hc
    have := S.mpr hc; linarith
  · rintro ⟨a, b, hab, hq⟩
    by_contra hc
    push Not at hc
    have := S.mp hc a b hab; linarith

/-- The null vector `1 + σz`. -/
noncomputable def nullU : M2 := herm 1 0 0 1
/-- `σx`. -/
noncomputable def sxV : M2 := herm 0 1 0 0

/-- G2.1 W4 counterexample: `U = 1 + σz`, `V = σx` are Hermitian and linearly independent,
`-det h = 0` (so the root is real), yet the plane contains no timelike vector: every
`a U + b V` has `det ≤ 0`. -/
theorem cat_w4_null_plane_counterexample :
    nullUᴴ = nullU ∧ sxVᴴ = sxV ∧ RIndep nullU sxV ∧ -(gram nullU sxV).det = 0 ∧
      ∀ a b : ℝ, planeQ nullU sxV a b ≤ 0 ∧ ((a • nullU + b • sxV).det).re ≤ 0 := by
  refine ⟨herm_isHermitian _ _ _ _, herm_isHermitian _ _ _ _, ?_, ?_, ?_⟩
  · intro a b h
    have h00 := congrFun (congrFun h 0) 0
    have h01 := congrFun (congrFun h 0) 1
    simp [nullU, sxV, herm_eq] at h00 h01
    exact ⟨h00, h01⟩
  · simp [gram_det_eq, nullU, sxV, wPair_herm]
  · intro a b
    have hq : planeQ nullU sxV a b = -b ^ 2 := by
      rw [planeQ_eq]; simp only [nullU, sxV, wPair_herm]; ring
    refine ⟨by rw [hq]; nlinarith [sq_nonneg b], ?_⟩
    rw [← wPair_self_det]
    change planeQ nullU sxV a b ≤ 0
    rw [hq]; nlinarith [sq_nonneg b]

/-- G2.1 The printed W4 ("its root, real exactly on boost-like planes") is false as an iff:
there are independent Hermitian `U V` with real root (`-det h ≥ 0`) whose plane contains no
timelike vector. -/
theorem cat_w4_printed_false :
    ¬ ∀ U V : M2, Uᴴ = U → Vᴴ = V → RIndep U V →
      (0 ≤ -(gram U V).det → ∃ a b : ℝ, 0 < planeQ U V a b) := by
  intro h
  obtain ⟨h1, h2, h3, h4, h5⟩ := cat_w4_null_plane_counterexample
  obtain ⟨a, b, hab⟩ := h nullU sxV h1 h2 h3 h4.symm.le
  linarith [(h5 a b).1]

/-! ## G2.2 The left action alone: `Hom(V, Herm) = 0`; `Herm` is irreducible -/

/-- `-1 ∈ SL(2,ℂ)`. -/
def negOneSL : SL2 := ⟨-1, by simp [det_fin_two]⟩

/-- G2.2 `-1 ∈ SL(2,ℂ)` acts by `-1` on `V = M₂(ℂ)` under the left action `J ↦ G J`, and by
`+1` on `Herm` under congruence `X ↦ G X G†`. -/
theorem cat_neg_one_actions (J X : M2) :
    (negOneSL : M2) * J = -J ∧ (negOneSL : M2) * X * (negOneSL : M2)ᴴ = X := by
  simp [negOneSL]

/-- G2.2 `Hom_{Rep_ℝ(S)}(V, Herm) = 0` for the LEFT action alone: an `ℝ`-linear
`f : M₂(ℂ) → M₂(ℂ)` with `f (G J) = G f(J) G†` for all `G ∈ SL(2,ℂ)` is zero (the target may
even be all of `M₂(ℂ)`; already `G = -1` forces it). -/
theorem cat_hom_left_herm_zero (f : M2 →ₗ[ℝ] M2)
    (hf : ∀ G : SL2, ∀ J : M2, f ((G : M2) * J) = (G : M2) * f J * (G : M2)ᴴ) : f = 0 := by
  ext1 J
  have h := hf negOneSL J
  rw [(cat_neg_one_actions J (f J)).1, (cat_neg_one_actions J (f J)).2, map_neg] at h
  have : (2 : ℝ) • f J = 0 := by rw [two_smul]; nth_rewrite 1 [← h]; simp
  simpa using this

/-- G2.2 `V = M₂(ℂ)` under left multiplication is not isomorphic to `Herm` under congruence in
`Rep_ℝ(SL(2,ℂ))`. -/
theorem cat_left_not_iso_herm :
    ¬ ∃ e : M2 ≃ₗ[ℝ] HermW, ∀ G : SL2, ∀ J : M2,
      ((e ((G : M2) * J) : HermW) : M2) = (G : M2) * (e J : M2) * (G : M2)ᴴ := by
  rintro ⟨e, he⟩
  have h0 := cat_hom_left_herm_zero (HermW.subtype ∘ₗ e.toLinearMap) (fun G J => he G J)
  have h1 : ((e 1 : HermW) : M2) = 0 := by
    simpa using LinearMap.congr_fun h0 1
  have h2 : e 1 = 0 := Subtype.ext h1
  have : (1 : M2) = 0 := e.injective (by rw [h2, map_zero])
  exact one_ne_zero this

/-- G2.2 helper: addition in coordinates. -/
theorem hermW_add (t x y z t' x' y' z' : ℝ) :
    hermW t x y z + hermW t' x' y' z' = hermW (t + t') (x + x') (y + y') (z + z') := by
  apply Subtype.ext
  simp only [hermW, hermR, Submodule.coe_add, herm_eq]
  ext i j; fin_cases i <;> fin_cases j <;> simp <;> ring

/-- G2.2 helper: scaling in coordinates. -/
theorem hermW_smul (r t x y z : ℝ) :
    r • hermW t x y z = hermW (r * t) (r * x) (r * y) (r * z) := by
  apply Subtype.ext
  simp only [hermW, hermR, Submodule.coe_smul, herm_eq]
  ext i j; fin_cases i <;> fin_cases j <;> simp <;> ring

/-- G2.2 helper: subtraction in coordinates. -/
theorem hermW_sub (t x y z t' x' y' z' : ℝ) :
    hermW t x y z - hermW t' x' y' z' = hermW (t - t') (x - x') (y - y') (z - z') := by
  apply Subtype.ext
  simp only [hermW, hermR, Submodule.coe_sub, herm_eq]
  ext i j; fin_cases i <;> fin_cases j <;> simp <;> ring

/-- Upper unipotent `[[1, c], [0, 1]]`. -/
def nUp (c : ℂ) : M2 := !![1, c; 0, 1]
/-- Lower unipotent `[[1, 0], [c, 1]]`. -/
def nLo (c : ℂ) : M2 := !![1, 0; c, 1]
/-- The Weyl element `[[0, 1], [-1, 0]]`. -/
def wSw : M2 := !![0, 1; -1, 0]

/-- G2.2 helper: upper unipotents lie in `SL(2,ℂ)`. -/
theorem nUp_det (c : ℂ) : (nUp c).det = 1 := by simp [nUp, det_fin_two]
/-- G2.2 helper: lower unipotents lie in `SL(2,ℂ)`. -/
theorem nLo_det (c : ℂ) : (nLo c).det = 1 := by simp [nLo, det_fin_two]
/-- G2.2 helper: the Weyl element lies in `SL(2,ℂ)`. -/
theorem wSw_det : wSw.det = 1 := by simp [wSw, det_fin_two]

/-- G2.2 helper: `N₁ X N₁† + N₋₁ X N₋₁† - 2X = 2 (X)₂₂ E₁₁`. -/
theorem conj_nUp_sum (t x y z : ℝ) :
    conjH (nUp 1) (hermW t x y z) + conjH (nUp (-1)) (hermW t x y z) - (2 : ℝ) • hermW t x y z
      = hermW (t - z) 0 0 (t - z) := by
  apply Subtype.ext
  simp only [Submodule.coe_add, Submodule.coe_sub, Submodule.coe_smul, conjH_coe, hermW, hermR,
    herm_eq, nUp]
  ext i j; fin_cases i <;> fin_cases j <;> apply Complex.ext <;>
    simp [Fin.sum_univ_two, conjTranspose_apply, vecMul, dotProduct] <;> ring

/-- G2.2 helper: `L₁ X L₁† + L₋₁ X L₋₁† - 2X = 2 (X)₁₁ E₂₂`. -/
theorem conj_nLo_sum (t x y z : ℝ) :
    conjH (nLo 1) (hermW t x y z) + conjH (nLo (-1)) (hermW t x y z) - (2 : ℝ) • hermW t x y z
      = hermW (t + z) 0 0 (-(t + z)) := by
  apply Subtype.ext
  simp only [Submodule.coe_add, Submodule.coe_sub, Submodule.coe_smul, conjH_coe, hermW, hermR,
    herm_eq, nLo]
  ext i j; fin_cases i <;> fin_cases j <;> apply Complex.ext <;>
    simp [Fin.sum_univ_two, conjTranspose_apply, vecMul, dotProduct] <;> ring

/-- G2.2 helper: for `X = xσx + yσy`, `N_q X N_q† - X = 2|q|² E₁₁` with `q = x - iy`. -/
theorem conj_nUp_off (x y : ℝ) :
    conjH (nUp ((x : ℂ) - I * y)) (hermW 0 x y 0) - hermW 0 x y 0
      = hermW (x ^ 2 + y ^ 2) 0 0 (x ^ 2 + y ^ 2) := by
  apply Subtype.ext
  simp only [Submodule.coe_sub, conjH_coe, hermW, hermR, herm_eq, nUp]
  ext i j; fin_cases i <;> fin_cases j <;> apply Complex.ext <;>
    simp [Fin.sum_univ_two, conjTranspose_apply, vecMul, dotProduct, sq, mul_comm]

/-- G2.2 helper: the Weyl element swaps `E₂₂` and `E₁₁`. -/
theorem conj_wSw (a : ℝ) : conjH wSw (hermW a 0 0 (-a)) = hermW a 0 0 a := by
  apply Subtype.ext
  simp only [conjH_coe, hermW, hermR, herm_eq, wSw]
  ext i j; fin_cases i <;> fin_cases j <;> apply Complex.ext <;>
    simp [mul_apply, Fin.sum_univ_two, conjTranspose_apply]

/-- G2.2 helper: the Weyl element swaps `E₁₁` and `E₂₂`. -/
theorem conj_wSw' : conjH wSw (hermW 1 0 0 1) = hermW 1 0 0 (-1) := by
  apply Subtype.ext
  simp only [conjH_coe, hermW, hermR, herm_eq, wSw]
  ext i j; fin_cases i <;> fin_cases j <;> apply Complex.ext <;>
    simp [mul_apply, Fin.sum_univ_two, conjTranspose_apply]

/-- G2.2 helper: `L₁ (2E₁₁) L₁† = 2 + 2σx`. -/
theorem conj_nLo_E : conjH (nLo 1) (hermW 1 0 0 1) = hermW 2 2 0 0 := by
  apply Subtype.ext
  simp only [conjH_coe, hermW, hermR, herm_eq, nLo]
  ext i j; fin_cases i <;> fin_cases j <;> apply Complex.ext <;>
    simp [mul_apply, Fin.sum_univ_two, conjTranspose_apply] <;> norm_num

/-- G2.2 helper: `L_i (2E₁₁) L_i† = 2 + 2σy`. -/
theorem conj_nLoI_E : conjH (nLo I) (hermW 1 0 0 1) = hermW 2 0 2 0 := by
  apply Subtype.ext
  simp only [conjH_coe, hermW, hermR, herm_eq, nLo]
  ext i j; fin_cases i <;> fin_cases j <;> apply Complex.ext <;>
    simp [mul_apply, Fin.sum_univ_two, conjTranspose_apply] <;> norm_num

/-- G2.2 `Herm` under congruence `X ↦ G X G†` is an irreducible real representation of
`SL(2,ℂ)`: every invariant `ℝ`-subspace is `0` or everything. -/
theorem cat_herm_irreducible (W : Submodule ℝ HermW)
    (hW : ∀ G : SL2, ∀ X ∈ W, conjH (G : M2) X ∈ W) : W = ⊥ ∨ W = ⊤ := by
  have hW' : ∀ G : M2, G.det = 1 → ∀ X ∈ W, conjH G X ∈ W := fun G hG X hX => hW ⟨G, hG⟩ X hX
  -- from `E = 2 E₁₁ ∈ W` everything follows
  have fromE : hermW 1 0 0 1 ∈ W → W = ⊤ := by
    intro hE
    have hE' : hermW 1 0 0 (-1) ∈ W := conj_wSw' ▸ hW' _ wSw_det _ hE
    have hA : hermW 2 2 0 0 ∈ W := conj_nLo_E ▸ hW' _ (nLo_det 1) _ hE
    have hB : hermW 2 0 2 0 ∈ W := conj_nLoI_E ▸ hW' _ (nLo_det I) _ hE
    have h0 : he0 ∈ W := by
      have := W.smul_mem (1 / 2 : ℝ) (W.add_mem hE hE')
      rw [hermW_add, hermW_smul] at this
      convert this using 1; simp only [he0]; congr 1 <;> norm_num
    have h3 : he3 ∈ W := by
      have := W.smul_mem (1 / 2 : ℝ) (W.sub_mem hE hE')
      rw [hermW_sub, hermW_smul] at this
      convert this using 1; simp only [he3]; congr 1 <;> norm_num
    have h1 : he1 ∈ W := by
      have := W.sub_mem (W.smul_mem (1 / 2 : ℝ) hA) h0
      rw [hermW_smul, he0, hermW_sub] at this
      convert this using 1; simp only [he1]; congr 1 <;> norm_num
    have h2 : he2 ∈ W := by
      have := W.sub_mem (W.smul_mem (1 / 2 : ℝ) hB) h0
      rw [hermW_smul, he0, hermW_sub] at this
      convert this using 1; simp only [he2]; congr 1 <;> norm_num
    rw [eq_top_iff]
    intro X _
    obtain ⟨t, x, y, z, rfl⟩ := exists_hermW X
    rw [hermW_decomp']
    exact W.add_mem (W.add_mem (W.add_mem (W.smul_mem _ h0) (W.smul_mem _ h1))
      (W.smul_mem _ h2)) (W.smul_mem _ h3)
  -- scaling `hermW a 0 0 a` to `E`
  have scaleE : ∀ a : ℝ, a ≠ 0 → hermW a 0 0 a ∈ W → hermW 1 0 0 1 ∈ W := by
    intro a ha h
    have := W.smul_mem a⁻¹ h
    rw [hermW_smul] at this
    convert this using 1; congr 1 <;> field_simp <;> simp
  rcases eq_or_ne W ⊥ with h | h
  · exact Or.inl h
  right
  obtain ⟨X, hX, hX0⟩ := (Submodule.ne_bot_iff W).mp h
  obtain ⟨t, x, y, z, rfl⟩ := exists_hermW X
  apply fromE
  by_cases h1 : t - z ≠ 0
  · apply scaleE (t - z) h1
    rw [← conj_nUp_sum]
    exact W.sub_mem (W.add_mem (hW' _ (nUp_det 1) _ hX) (hW' _ (nUp_det _) _ hX))
      (W.smul_mem _ hX)
  by_cases h2 : t + z ≠ 0
  · have hm : hermW (t + z) 0 0 (-(t + z)) ∈ W := by
      rw [← conj_nLo_sum]
      exact W.sub_mem (W.add_mem (hW' _ (nLo_det 1) _ hX) (hW' _ (nLo_det _) _ hX))
        (W.smul_mem _ hX)
    apply scaleE (t + z) h2
    rw [← conj_wSw]
    exact hW' _ wSw_det _ hm
  push Not at h1 h2
  have ht : t = 0 := by linarith
  have hz : z = 0 := by linarith
  subst ht hz
  have hxy : x ^ 2 + y ^ 2 ≠ 0 := by
    intro h0
    have hx : x = 0 := by nlinarith [sq_nonneg x, sq_nonneg y]
    have hy : y = 0 := by nlinarith [sq_nonneg x, sq_nonneg y]
    subst hx hy
    exact hX0 (by
      apply Subtype.ext; simp only [hermW, hermR, herm_eq]; ext i j; fin_cases i <;> fin_cases j <;> simp)
  apply scaleE _ hxy
  rw [← conj_nUp_off]
  exact W.sub_mem (hW' _ (nUp_det _) _ hX) hX

/-! ## G2.3 Group-level Schur for the adjoint representation of `SU(2)` -/

section Adjoint

open CalChecks.C2

/-- G2.3 helper: a special unitary `U` satisfies `U† U = 1`. -/
theorem su_star_mul {U : M2} (hU : U ∈ Matrix.specialUnitaryGroup (Fin 2) ℂ) : Uᴴ * U = 1 :=
  Matrix.mem_unitaryGroup_iff'.mp (Matrix.mem_specialUnitaryGroup_iff.mp hU).1

/-- G2.3 helper: conjugation by `U ∈ SU(2)` preserves `su(2)`. -/
theorem adSU_mem {U : M2} (hU : U ∈ Matrix.specialUnitaryGroup (Fin 2) ℂ) (A : su2) :
    U * (A : M2) * Uᴴ ∈ su2 := by
  obtain ⟨h1, h2⟩ := mem_su2.mp A.2
  refine mem_su2.mpr ⟨?_, ?_⟩
  · rw [conjTranspose_mul, conjTranspose_mul, conjTranspose_conjTranspose, h1]
    simp [Matrix.mul_assoc]
  · rw [Matrix.trace_mul_cycle, su_star_mul hU, Matrix.one_mul, h2]

/-- The adjoint action `A ↦ U A U† = U A U⁻¹` of `U ∈ SU(2)` on `su(2)`. -/
def adSU (U : M2) (hU : U ∈ Matrix.specialUnitaryGroup (Fin 2) ℂ) : su2 →ₗ[ℝ] su2 where
  toFun A := ⟨U * (A : M2) * Uᴴ, adSU_mem hU A⟩
  map_add' A B := Subtype.ext (by simp [Matrix.mul_add, Matrix.add_mul])
  map_smul' r A := Subtype.ext (by simp)

/-- G2.3 helper: underlying matrix of the adjoint action. -/
@[simp] theorem adSU_coe (U : M2) (hU) (A : su2) : ((adSU U hU A : su2) : M2) = U * A * Uᴴ := rfl

/-- The trace form `(A, B) ↦ Re tr(AB)` on `su(2)`. -/
noncomputable def trB : LinearMap.BilinForm ℝ su2 :=
  LinearMap.mk₂ ℝ (fun A B => (((A : M2) * (B : M2)).trace).re)
    (fun A A' B => by simp [Matrix.add_mul, trace_add])
    (fun r A B => by
      simp only [SetLike.val_smul]
      rw [← Complex.coe_smul, Matrix.smul_mul, trace_smul, smul_eq_mul, Complex.re_ofReal_mul,
        smul_eq_mul])
    (fun A B B' => by simp [Matrix.mul_add, trace_add])
    (fun r A B => by
      simp only [SetLike.val_smul]
      rw [← Complex.coe_smul, Matrix.mul_smul, trace_smul, smul_eq_mul, Complex.re_ofReal_mul,
        smul_eq_mul])

/-- G2.3 helper: evaluation of the trace form. -/
theorem trB_apply (A B : su2) : trB A B = (((A : M2) * (B : M2)).trace).re := rfl

/-- The `SU(2)`-invariant real bilinear forms on `su(2)` (adjoint action). -/
def adjointForms : Submodule ℝ (LinearMap.BilinForm ℝ su2) where
  carrier := {B | ∀ U (hU : U ∈ Matrix.specialUnitaryGroup (Fin 2) ℂ), ∀ A A',
    B (adSU U hU A) (adSU U hU A') = B A A'}
  add_mem' := by
    intro B C hB hC U hU A A'
    simp [hB U hU A A', hC U hU A A']
  zero_mem' := by simp
  smul_mem' := by
    intro r B hB U hU A A'
    simp [hB U hU A A']

/-- Basis `e₁, e₂, e₃` of `su(2)`. -/
def sf0 : su2 := ⟨mat ![1, 0, 0], mat_mem _⟩
/-- `e₂`. -/
def sf1 : su2 := ⟨mat ![0, 1, 0], mat_mem _⟩
/-- `e₃`. -/
def sf2 : su2 := ⟨mat ![0, 0, 1], mat_mem _⟩

/-- G2.3 helper: expansion of `A ∈ su(2)` in the basis `e₁, e₂, e₃`. -/
theorem su2_decomp (A : su2) :
    A = (coords A 0) • sf0 + (coords A 1) • sf1 + (coords A 2) • sf2 := by
  conv_lhs => rw [← coords.symm_apply_apply A]
  apply Subtype.ext
  change mat (coords A) = _
  simp only [AddMemClass.coe_add, SetLike.val_smul, sf0, sf1, sf2]
  ext i j; fin_cases i <;> fin_cases j <;> apply Complex.ext <;> simp [mat]

/-- G2.3 helper: the trace form in the basis: `Re tr(e_i e_j) = -2 δ_ij`. -/
theorem trB_basis :
    trB sf0 sf0 = -2 ∧ trB sf1 sf1 = -2 ∧ trB sf2 sf2 = -2 ∧
    trB sf0 sf1 = 0 ∧ trB sf0 sf2 = 0 ∧ trB sf1 sf0 = 0 ∧ trB sf1 sf2 = 0 ∧
    trB sf2 sf0 = 0 ∧ trB sf2 sf1 = 0 := by
  simp only [trB_apply, sf0, sf1, sf2, mat, trace_fin_two]
  norm_num [mul_apply, Fin.sum_univ_two]

/-- G2.3 helper: `iσz` acts on `e₁` by `-1`. -/
theorem adU3_0 : adSU U3 U3_mem sf0 = -sf0 := by
  apply Subtype.ext; simp only [adSU_coe, NegMemClass.coe_neg, sf0, mat, U3]
  ext i j; fin_cases i <;> fin_cases j <;> apply Complex.ext <;>
    simp [mul_apply, Fin.sum_univ_two, conjTranspose_apply]
/-- G2.3 helper: `iσz` acts on `e₂` by `-1`. -/
theorem adU3_1 : adSU U3 U3_mem sf1 = -sf1 := by
  apply Subtype.ext; simp only [adSU_coe, NegMemClass.coe_neg, sf1, mat, U3]
  ext i j; fin_cases i <;> fin_cases j <;> apply Complex.ext <;>
    simp [mul_apply, Fin.sum_univ_two, conjTranspose_apply]
/-- G2.3 helper: `iσz` fixes `e₃`. -/
theorem adU3_2 : adSU U3 U3_mem sf2 = sf2 := by
  apply Subtype.ext; simp only [adSU_coe, sf2, mat, U3]
  ext i j; fin_cases i <;> fin_cases j <;> apply Complex.ext <;>
    simp [mul_apply, Fin.sum_univ_two, conjTranspose_apply]
/-- G2.3 helper: `iσx` fixes `e₁`. -/
theorem adU1_0 : adSU U1 U1_mem sf0 = sf0 := by
  apply Subtype.ext; simp only [adSU_coe, sf0, mat, U1]
  ext i j; fin_cases i <;> fin_cases j <;> apply Complex.ext <;>
    simp [mul_apply, Fin.sum_univ_two, conjTranspose_apply]
/-- G2.3 helper: `iσx` acts on `e₂` by `-1`. -/
theorem adU1_1 : adSU U1 U1_mem sf1 = -sf1 := by
  apply Subtype.ext; simp only [adSU_coe, NegMemClass.coe_neg, sf1, mat, U1]
  ext i j; fin_cases i <;> fin_cases j <;> apply Complex.ext <;>
    simp [mul_apply, Fin.sum_univ_two, conjTranspose_apply]
/-- G2.3 helper: `iσx` acts on `e₃` by `-1`. -/
theorem adU1_2 : adSU U1 U1_mem sf2 = -sf2 := by
  apply Subtype.ext; simp only [adSU_coe, NegMemClass.coe_neg, sf2, mat, U1]
  ext i j; fin_cases i <;> fin_cases j <;> apply Complex.ext <;>
    simp [mul_apply, Fin.sum_univ_two, conjTranspose_apply]
/-- G2.3 helper: the third turn sends `e₁ ↦ e₃`. -/
theorem adUc_0 : adSU Uc Uc_mem sf0 = sf2 := by
  apply Subtype.ext; simp only [adSU_coe, sf0, sf2, mat, Uc]
  ext i j; fin_cases i <;> fin_cases j <;> apply Complex.ext <;>
    simp [mul_apply, Fin.sum_univ_two, conjTranspose_apply] <;> ring
/-- G2.3 helper: the third turn sends `e₂ ↦ e₁`. -/
theorem adUc_1 : adSU Uc Uc_mem sf1 = sf0 := by
  apply Subtype.ext; simp only [adSU_coe, sf0, sf1, mat, Uc]
  ext i j; fin_cases i <;> fin_cases j <;> apply Complex.ext <;>
    simp [mul_apply, Fin.sum_univ_two, conjTranspose_apply] <;> ring

/-- G2.3 Group-level Schur for the adjoint representation: every `SU(2)`-invariant real
bilinear form on `su(2)` (symmetric or not) is a real multiple of `(A, B) ↦ Re tr(AB)`. -/
theorem cat_su2_adjoint_forms_eq (B : LinearMap.BilinForm ℝ su2) (hB : B ∈ adjointForms) :
    B = (-(B sf0 sf0) / 2) • trB := by
  have r01 := hB U1 U1_mem sf0 sf1
  have r10 := hB U1 U1_mem sf1 sf0
  have r02 := hB U1 U1_mem sf0 sf2
  have r20 := hB U1 U1_mem sf2 sf0
  have r12 := hB U3 U3_mem sf1 sf2
  have r21 := hB U3 U3_mem sf2 sf1
  have c1 := hB Uc Uc_mem sf1 sf1
  have c0 := hB Uc Uc_mem sf0 sf0
  rw [adU1_0, adU1_1] at r01 r10
  rw [adU1_0, adU1_2] at r02 r20
  rw [adU3_1, adU3_2] at r12 r21
  rw [adUc_1] at c1
  rw [adUc_0] at c0
  simp only [map_neg, LinearMap.neg_apply] at r01 r10 r02 r20 r12 r21
  obtain ⟨t00, t11, t22, t01, t02, t10, t12, t20, t21⟩ := trB_basis
  apply LinearMap.ext₂
  intro A A'
  rw [su2_decomp A, su2_decomp A']
  simp only [map_add, map_smul, LinearMap.add_apply, LinearMap.smul_apply, smul_eq_mul,
    t00, t11, t22, t01, t02, t10, t12, t20, t21]
  have z01 : B sf0 sf1 = 0 := by linarith
  have z10 : B sf1 sf0 = 0 := by linarith
  have z02 : B sf0 sf2 = 0 := by linarith
  have z20 : B sf2 sf0 = 0 := by linarith
  have z12 : B sf1 sf2 = 0 := by linarith
  have z21 : B sf2 sf1 = 0 := by linarith
  rw [z01, z10, z02, z20, z12, z21, ← c1, c0]
  ring

/-- G2.3 `Re tr(AB)` is `SU(2)`-invariant. -/
theorem trB_mem : trB ∈ adjointForms := by
  intro U hU A A'
  simp only [trB_apply, adSU_coe]
  have h : U * (A : M2) * Uᴴ * (U * (A' : M2) * Uᴴ) = U * ((A : M2) * A') * Uᴴ := by
    simp only [Matrix.mul_assoc]
    rw [← Matrix.mul_assoc Uᴴ U, su_star_mul hU, Matrix.one_mul]
  rw [h, Matrix.trace_mul_cycle, su_star_mul hU, Matrix.one_mul]

/-- G2.3 helper: the trace form is nonzero. -/
theorem trB_ne_zero : trB ≠ 0 := by
  intro h
  have := trB_basis.1
  rw [h] at this
  simp at this

/-- G2.3 The space of `SU(2)`-invariant bilinear forms on `su(2)` is `ℝ · Re tr(AB)`. -/
theorem cat_su2_adjoint_forms_eq_span : adjointForms = Submodule.span ℝ {trB} := by
  apply le_antisymm
  · intro B hB
    rw [cat_su2_adjoint_forms_eq B hB]
    exact Submodule.smul_mem _ _ (Submodule.subset_span rfl)
  · rw [Submodule.span_le, Set.singleton_subset_iff]
    exact trB_mem

/-- G2.3 ... and it is one-dimensional. -/
theorem cat_su2_adjoint_forms_finrank : Module.finrank ℝ adjointForms = 1 := by
  rw [cat_su2_adjoint_forms_eq_span]
  exact finrank_span_singleton (K := ℝ) (V := LinearMap.BilinForm ℝ su2) trB_ne_zero

/-- G2.3 In particular the invariant SYMMETRIC forms are the same one-dimensional space:
every invariant form is automatically symmetric, and lies in `ℝ · Re tr(AB)`. -/
theorem cat_su2_adjoint_forms_symm (B : LinearMap.BilinForm ℝ su2) (hB : B ∈ adjointForms) :
    (∀ A A', B A A' = B A' A) ∧ ∃ c : ℝ, B = c • trB := by
  refine ⟨fun A A' => ?_, ⟨_, cat_su2_adjoint_forms_eq B hB⟩⟩
  rw [cat_su2_adjoint_forms_eq B hB]
  simp only [LinearMap.smul_apply, trB_apply, smul_eq_mul]
  rw [Matrix.trace_mul_comm]

end Adjoint

/-! ## G2.4 Tsirelson, sharp form -/

section Tsirelson

open scoped RealInnerProductSpace

/-- The CHSH combination for `E(x,y) = -x·y` (the form used in `Bell.cat_chsh_tsirelson`). -/
noncomputable def chshS (a a' b b' : EuclideanSpace ℝ (Fin 3)) : ℝ :=
  (-⟪a, b⟫) - (-⟪a, b'⟫) + (-⟪a', b⟫) + (-⟪a', b'⟫)

/-- G2.4 helper: `S = ⟪a, b' - b⟫ - ⟪a', b + b'⟫`. -/
theorem chshS_eq (a a' b b' : EuclideanSpace ℝ (Fin 3)) :
    chshS a a' b b' = ⟪a, b' - b⟫ - ⟪a', b + b'⟫ := by
  rw [chshS, inner_sub_right, inner_add_right]; ring

/-- G2.4 For unit `a, a'` (and any `b, b'`): `|S| ≤ |b + b'| + |b - b'|`. -/
theorem cat_chsh_le_sharp (a a' b b' : EuclideanSpace ℝ (Fin 3)) (ha : ‖a‖ = 1)
    (ha' : ‖a'‖ = 1) : |chshS a a' b b'| ≤ ‖b + b'‖ + ‖b - b'‖ := by
  rw [chshS_eq]
  have h1 : |⟪a, b' - b⟫| ≤ ‖b - b'‖ := by
    have := abs_real_inner_le_norm a (b' - b); rwa [ha, one_mul, norm_sub_rev] at this
  have h2 : |⟪a', b + b'⟫| ≤ ‖b + b'‖ := by
    have := abs_real_inner_le_norm a' (b + b'); rwa [ha', one_mul] at this
  calc |⟪a, b' - b⟫ - ⟪a', b + b'⟫| ≤ |⟪a, b' - b⟫| + |⟪a', b + b'⟫| := abs_sub _ _
    _ ≤ ‖b - b'‖ + ‖b + b'‖ := add_le_add h1 h2
    _ = ‖b + b'‖ + ‖b - b'‖ := add_comm _ _

/-- G2.4 helper: every vector `v` is aligned with some unit vector: `⟪u, v⟫ = |v|`. -/
theorem exists_unit_aligned (v : EuclideanSpace ℝ (Fin 3)) :
    ∃ u : EuclideanSpace ℝ (Fin 3), ‖u‖ = 1 ∧ ⟪u, v⟫ = ‖v‖ := by
  by_cases hv : v = 0
  · refine ⟨EuclideanSpace.single 0 1, by simp, by simp [hv]⟩
  · refine ⟨‖v‖⁻¹ • v, norm_smul_inv_norm hv, ?_⟩
    have hn : ‖v‖ ≠ 0 := norm_ne_zero_iff.mpr hv
    rw [real_inner_smul_left, real_inner_self_eq_norm_sq]
    field_simp

/-- G2.4 The bound is attained: for all `b, b'` there are unit `a, a'` with
`S = |b + b'| + |b - b'|`. -/
theorem cat_chsh_sharp_attained (b b' : EuclideanSpace ℝ (Fin 3)) :
    ∃ a a' : EuclideanSpace ℝ (Fin 3), ‖a‖ = 1 ∧ ‖a'‖ = 1 ∧
      chshS a a' b b' = ‖b + b'‖ + ‖b - b'‖ := by
  obtain ⟨a, ha, ha2⟩ := exists_unit_aligned (b' - b)
  obtain ⟨u, hu, hu2⟩ := exists_unit_aligned (b + b')
  refine ⟨a, -u, ha, by rw [norm_neg, hu], ?_⟩
  rw [chshS_eq, ha2, inner_neg_left, hu2, norm_sub_rev]
  ring

/-- G2.4 The supremum over unit `a, a'` of `|S|` is `|b + b'| + |b - b'|`, attained. -/
theorem cat_chsh_isGreatest (b b' : EuclideanSpace ℝ (Fin 3)) :
    IsGreatest {s | ∃ a a' : EuclideanSpace ℝ (Fin 3), ‖a‖ = 1 ∧ ‖a'‖ = 1 ∧
      s = |chshS a a' b b'|} (‖b + b'‖ + ‖b - b'‖) := by
  refine ⟨?_, ?_⟩
  · obtain ⟨a, a', ha, ha', h⟩ := cat_chsh_sharp_attained b b'
    exact ⟨a, a', ha, ha', by rw [h, abs_of_nonneg (by positivity)]⟩
  · rintro s ⟨a, a', ha, ha', rfl⟩
    exact cat_chsh_le_sharp a a' b b' ha ha'

/-- G2.4 The same as a `sSup`. -/
theorem cat_chsh_sup (b b' : EuclideanSpace ℝ (Fin 3)) :
    sSup {s | ∃ a a' : EuclideanSpace ℝ (Fin 3), ‖a‖ = 1 ∧ ‖a'‖ = 1 ∧
      s = |chshS a a' b b'|} = ‖b + b'‖ + ‖b - b'‖ :=
  (cat_chsh_isGreatest b b').csSup_eq

/-- G2.4 helper: for unit `b, b'`, `|b ± b'|² = 2 ± 2 b·b'`. -/
theorem norm_pm_sq {b b' : EuclideanSpace ℝ (Fin 3)} (hb : ‖b‖ = 1) (hb' : ‖b'‖ = 1) :
    ‖b + b'‖ ^ 2 = 2 + 2 * ⟪b, b'⟫ ∧ ‖b - b'‖ ^ 2 = 2 - 2 * ⟪b, b'⟫ := by
  rw [norm_add_sq_real, norm_sub_sq_real, hb, hb']
  constructor <;> ring

/-- G2.4 For unit `b, b'`: `|b + b'| + |b - b'| ≤ 2√2`. -/
theorem cat_tsirelson_sharp_le {b b' : EuclideanSpace ℝ (Fin 3)} (hb : ‖b‖ = 1)
    (hb' : ‖b'‖ = 1) : ‖b + b'‖ + ‖b - b'‖ ≤ 2 * Real.sqrt 2 := by
  obtain ⟨hp, hq⟩ := norm_pm_sq hb hb'
  have hs : Real.sqrt 2 ^ 2 = 2 := Real.sq_sqrt (by norm_num)
  have hs0 : 0 ≤ Real.sqrt 2 := Real.sqrt_nonneg 2
  have p0 := norm_nonneg (b + b')
  have q0 := norm_nonneg (b - b')
  nlinarith [sq_nonneg (‖b + b'‖ - ‖b - b'‖), sq_nonneg (‖b + b'‖ + ‖b - b'‖ - 2 * Real.sqrt 2)]

/-- G2.4 For unit `b, b'`: `|b + b'| + |b - b'| = 2√2` iff `b ⊥ b'`. -/
theorem cat_tsirelson_sharp_eq_iff {b b' : EuclideanSpace ℝ (Fin 3)} (hb : ‖b‖ = 1)
    (hb' : ‖b'‖ = 1) : ‖b + b'‖ + ‖b - b'‖ = 2 * Real.sqrt 2 ↔ ⟪b, b'⟫ = 0 := by
  obtain ⟨hp, hq⟩ := norm_pm_sq hb hb'
  have hs : Real.sqrt 2 ^ 2 = 2 := Real.sq_sqrt (by norm_num)
  have hs0 : 0 ≤ Real.sqrt 2 := Real.sqrt_nonneg 2
  have p0 := norm_nonneg (b + b')
  have q0 := norm_nonneg (b - b')
  constructor
  · intro h
    have h8 : (‖b + b'‖ + ‖b - b'‖) ^ 2 = 8 := by rw [h]; nlinarith
    have hd : (‖b + b'‖ - ‖b - b'‖) ^ 2 = 0 := by nlinarith
    have he : ‖b + b'‖ = ‖b - b'‖ := by
      have := pow_eq_zero_iff two_ne_zero |>.mp hd; linarith
    have : ‖b + b'‖ ^ 2 = ‖b - b'‖ ^ 2 := by rw [he]
    linarith
  · intro h
    rw [h] at hp hq
    have e1 : ‖b + b'‖ = Real.sqrt 2 := by
      rw [← Real.sqrt_sq p0, hp]; norm_num
    have e2 : ‖b - b'‖ = Real.sqrt 2 := by
      rw [← Real.sqrt_sq q0, hq]; norm_num
    rw [e1, e2]; ring

end Tsirelson

/-! ## G2.5 The generator row -/

/-- G2.5 On `su(2)` (`y⁰ = 0`): `det A = |y|²`. -/
theorem cat_su2_det_eq (y1 y2 y3 : ℝ) :
    (gen 0 y1 y2 y3).det = ((y1 ^ 2 + y2 ^ 2 + y3 ^ 2 : ℝ) : ℂ) := by
  rw [det_gen]; push_cast; ring

/-- G2.5 helper: `su(2)` elements are traceless. -/
theorem gen0_trace (y1 y2 y3 : ℝ) : (gen 0 y1 y2 y3).trace = 0 := by
  rw [gen_eq_I_smul_herm, trace_smul, herm_eq, trace_fin_two]; simp

/-- G2.5 On `su(2)`: `det A = |y|² = -½ tr A²` (the `-½ tr A²` equality explicitly). -/
theorem cat_su2_neg_half_trace_sq (y1 y2 y3 : ℝ) :
    (gen 0 y1 y2 y3).det = -(1 / 2) * (gen 0 y1 y2 y3 * gen 0 y1 y2 y3).trace ∧
      -(1 / 2) * (gen 0 y1 y2 y3 * gen 0 y1 y2 y3).trace = ((y1 ^ 2 + y2 ^ 2 + y3 ^ 2 : ℝ) : ℂ) := by
  have h : -(1 / 2) * (gen 0 y1 y2 y3 * gen 0 y1 y2 y3).trace = (gen 0 y1 y2 y3).det := by
    rw [trace_sq_fin_two, gen0_trace]; ring
  exact ⟨h.symm, h.trans (cat_su2_det_eq y1 y2 y3)⟩

/-- G2.5 The paper's form of the Killing form: `κ(A,B) = 4 tr(A′B′)` with `A′ = A - ½ tr A`
the traceless part; this equals `Structure.killingForm_gl2`'s `4 tr(AB) - 2 tr A tr B`. -/
theorem cat_killing_traceless_part (A B : M2) :
    killingForm ℂ M2 A B
      = 4 * ((A - (A.trace / 2) • (1 : M2)) * (B - (B.trace / 2) • (1 : M2))).trace := by
  rw [killingForm_gl2]
  simp only [Matrix.sub_mul, Matrix.mul_sub, Matrix.smul_mul, Matrix.mul_smul, Matrix.one_mul,
    Matrix.mul_one, trace_sub, trace_smul, trace_one, smul_eq_mul]
  simp
  ring

/-- G2.5 The real Killing form (`gl(2,ℂ)` as a real Lie algebra) is `8 Re tr(A′B′)`. -/
theorem cat_killingForm_real_traceless_part (A B : M2) :
    killingForm ℝ M2 A B
      = 8 * (((A - (A.trace / 2) • (1 : M2)) * (B - (B.trace / 2) • (1 : M2))).trace).re := by
  rw [killingForm_real, cat_killing_traceless_part]
  simp; ring

/-- G2.5 On `su(2)`: `κ(A,A) = -8 |y|²`, so `det A = |y|² = -½ tr A² = -⅛ κ(A,A)`. -/
theorem cat_su2_killing (y1 y2 y3 : ℝ) :
    killingForm ℂ M2 (gen 0 y1 y2 y3) (gen 0 y1 y2 y3) = -8 * ((y1 ^ 2 + y2 ^ 2 + y3 ^ 2 : ℝ) : ℂ) ∧
      (gen 0 y1 y2 y3).det = -(1 / 8) * killingForm ℂ M2 (gen 0 y1 y2 y3) (gen 0 y1 y2 y3) := by
  have hk : killingForm ℂ M2 (gen 0 y1 y2 y3) (gen 0 y1 y2 y3)
      = -8 * ((y1 ^ 2 + y2 ^ 2 + y3 ^ 2 : ℝ) : ℂ) := by
    rw [killingForm_gl2, gen0_trace, ← (cat_su2_neg_half_trace_sq y1 y2 y3).2]; ring
  refine ⟨hk, ?_⟩
  rw [hk, cat_su2_det_eq]; ring

/-! ## G2.6 Fringe correction: `C ↦ C` under the flux, stated in the phase `Φ` -/

/-- G2.6 helper: `e^{iΦ} = -1` forces `Φ ≡ π (mod 2π)`. -/
theorem exp_eq_neg_one_imp (Φ : ℝ) (h : Complex.exp (Φ * I) = -1) :
    ∃ k : ℤ, Φ = Real.pi + 2 * Real.pi * k := by
  have h1 : Complex.exp (((Φ - Real.pi : ℝ) : ℂ) * I) = 1 := by
    push_cast
    rw [sub_mul, Complex.exp_sub, h, Complex.exp_pi_mul_I]; norm_num
  obtain ⟨n, hn⟩ := Complex.exp_eq_one_iff.mp h1
  have := congrArg Complex.im hn
  simp at this
  exact ⟨n, by linarith⟩

/-- G2.6 Fringe correction (`C ↦ C`), phase form: for every carrier `J` and every `Φ` with
`e^{iΦ} ≠ -1`, `C(c((1 + e^{iΦ}) J)) = C(c J)`. (No `J ≠ 0` hypothesis is needed: for
`J = 0` both sides are `0` under Lean's `x/0 = 0`. Reuses `cat_conc_flux_invariant`.) -/
theorem cat_conc_flux_phase (J : M2) (Φ : ℝ) (hΦ : Complex.exp (Φ * I) ≠ -1) :
    concRatio (((1 + Complex.exp (Φ * I)) • J) * ((1 + Complex.exp (Φ * I)) • J)ᴴ)
      = concRatio (J * Jᴴ) := by
  rw [add_smul, one_smul]
  refine cat_conc_flux_invariant J _ ?_
  intro h
  exact hΦ (by linear_combination h)

/-- G2.6 The same with the hypothesis `Φ ≢ π (mod 2π)`. -/
theorem cat_conc_flux_phase_mod (J : M2) (Φ : ℝ)
    (hΦ : ∀ k : ℤ, Φ ≠ Real.pi + 2 * Real.pi * k) :
    concRatio (((1 + Complex.exp (Φ * I)) • J) * ((1 + Complex.exp (Φ * I)) • J)ᴴ)
      = concRatio (J * Jᴴ) := by
  refine cat_conc_flux_phase J Φ fun h => ?_
  obtain ⟨k, hk⟩ := exp_eq_neg_one_imp Φ h
  exact hΦ k hk

/-- G2.6 At `Φ = π` the closure is `0` (equal carriers cancel), so `C = 0`; with
`cat_conc_flux_pi_counterexample` (`C(c 1) = 1`) this shows the hypothesis is needed. -/
theorem cat_flux_pi_closure_zero (J : M2) :
    ((1 + Complex.exp (Real.pi * I)) • J) * ((1 + Complex.exp (Real.pi * I)) • J)ᴴ = 0 ∧
      concRatio (((1 + Complex.exp (Real.pi * I)) • J) *
        ((1 + Complex.exp (Real.pi * I)) • J)ᴴ) = 0 := by
  have h0 : ((1 + Complex.exp (Real.pi * I)) • J) = 0 := by
    rw [Complex.exp_pi_mul_I]; simp
  refine ⟨by rw [h0, Matrix.zero_mul], ?_⟩
  rw [h0, Matrix.zero_mul]; simp [concRatio]

/-! ## G2.7 Schur's lemma (Mathlib), re-exported -/

section Schur

variable {R M N : Type*} [Ring R] [AddCommGroup M] [Module R M] [AddCommGroup N] [Module R N]

/-- G2.7 Schur's lemma (Mathlib `LinearMap.bijective_or_eq_zero`): a morphism between simple
modules is zero or bijective. -/
theorem cat_schur_bijective_or_zero [IsSimpleModule R M] [IsSimpleModule R N]
    (f : M →ₗ[R] N) : Function.Bijective f ∨ f = 0 :=
  LinearMap.bijective_or_eq_zero f

/-- G2.7 Schur's lemma (Mathlib `LinearMap.bijective_of_ne_zero`): a nonzero morphism between
simple modules is bijective. -/
theorem cat_schur_bijective_of_ne_zero [IsSimpleModule R M] [IsSimpleModule R N]
    {f : M →ₗ[R] N} (h : f ≠ 0) : Function.Bijective f :=
  LinearMap.bijective_of_ne_zero h

/-- G2.7 Schur's lemma, endomorphism form (Mathlib `Module.End.instDivisionRing`): the
endomorphism ring of a simple module is a division ring. -/
noncomputable abbrev cat_schur_end_divisionRing [DecidableEq (Module.End R M)]
    [IsSimpleModule R M] : DivisionRing (Module.End R M) :=
  Module.End.instDivisionRing

/-- G2.7 Schur's lemma, endomorphism form as a theorem: every nonzero endomorphism of a simple
module is a unit of `End(M)`. -/
theorem cat_schur_end_isUnit [IsSimpleModule R M] {f : Module.End R M} (h : f ≠ 0) :
    IsUnit f :=
  (Module.End.isUnit_iff f).mpr (LinearMap.bijective_of_ne_zero h)

/- G2.7 CITED (not proved here): semisimplicity of `Rep_ℝ(SL(2,ℂ))` for finite-dimensional
continuous representations (Weyl's complete reducibility for the semisimple Lie algebra
`sl(2,ℂ)_ℝ`). Mathlib does not currently provide Weyl's theorem; nothing in this file
depends on it. -/

end Schur

end CalChecks.Category

#print axioms CalChecks.Category.cat_w4_printed_false
#print axioms CalChecks.Category.cat_w4_null_plane_counterexample
#print axioms CalChecks.Category.cat_plane_timelike_iff
#print axioms CalChecks.Category.cat_plane_timelike_iff'
#print axioms CalChecks.Category.cat_plane_pos_indep
#print axioms CalChecks.Category.cat_plane_spacelike_iff
#print axioms CalChecks.Category.cat_plane_null_iff
#print axioms CalChecks.Category.cat_plane_radical_iff
#print axioms CalChecks.Category.cat_root_real_iff
#print axioms CalChecks.Category.cat_neg_one_actions
#print axioms CalChecks.Category.cat_hom_left_herm_zero
#print axioms CalChecks.Category.cat_left_not_iso_herm
#print axioms CalChecks.Category.cat_herm_irreducible
#print axioms CalChecks.Category.cat_su2_adjoint_forms_eq
#print axioms CalChecks.Category.cat_su2_adjoint_forms_eq_span
#print axioms CalChecks.Category.cat_su2_adjoint_forms_finrank
#print axioms CalChecks.Category.cat_su2_adjoint_forms_symm
#print axioms CalChecks.Category.cat_chsh_le_sharp
#print axioms CalChecks.Category.cat_chsh_sharp_attained
#print axioms CalChecks.Category.cat_chsh_isGreatest
#print axioms CalChecks.Category.cat_chsh_sup
#print axioms CalChecks.Category.cat_tsirelson_sharp_le
#print axioms CalChecks.Category.cat_tsirelson_sharp_eq_iff
#print axioms CalChecks.Category.cat_su2_det_eq
#print axioms CalChecks.Category.cat_su2_neg_half_trace_sq
#print axioms CalChecks.Category.cat_killing_traceless_part
#print axioms CalChecks.Category.cat_killingForm_real_traceless_part
#print axioms CalChecks.Category.cat_su2_killing
#print axioms CalChecks.Category.cat_conc_flux_phase
#print axioms CalChecks.Category.cat_conc_flux_phase_mod
#print axioms CalChecks.Category.cat_flux_pi_closure_zero
#print axioms CalChecks.Category.cat_schur_bijective_or_zero
#print axioms CalChecks.Category.cat_schur_bijective_of_ne_zero
#print axioms CalChecks.Category.cat_schur_end_divisionRing
#print axioms CalChecks.Category.cat_schur_end_isUnit
