/-
Category edition, module M7: Bell and compact structure.

Port (Lean 4.14 → 4.35) of the package `LiorUnitTesting/lean/bell-lorentz-invariant`:
the spinor form `ε = iσ_y` is the unique `SL(2,ℂ)`-invariant cap on `ℂ² ⊗ ℂ²`, it makes
`ℂ²` self-dual in `Rep(S)`, and its cup–cap `2|ε⟩⟨ε| = Σ_a e_a ⊗ e_a` is the joint closure
of the Bell box.  The correlation `E(a,b) = -a·b` is the existing `bell_correlation`;
the map–state form `tr(εᴴ (a·σ) ε (b·σ)ᵀ) = -2 a·b` is derived from it (no second proof).
Local hidden-variable mixtures obey `|S| ≤ 2`; Tsirelson's `2√2` is attained.
-/
import Mathlib
import CalChecks.Naturality

open Matrix Complex
open scoped ComplexConjugate Kronecker RealInnerProductSpace

namespace CalChecks.Category

open CalChecks

/-! ## The spinor form `ε` -/

/-- The spinor metric `ε = iσ_y = [[0,1],[-1,0]]` (`BellLorentz.eps`). -/
def epsS : M2 := !![0, 1; -1, 0]

/-- C7.1 helper: `ε = -e₂` in the one-sheet convention `e₂ = -iσ_y`. -/
theorem epsS_eq_neg_e2 : epsS = -e2 := by
  ext i j; fin_cases i <;> fin_cases j <;> simp [epsS, e2, σy]

/-- C7.1 helper: `det ε = 1`, so `ε ∈ S`. -/
theorem epsS_det : epsS.det = 1 := by simp [epsS, Matrix.det_fin_two]

/-- C7.2 helper: `ε² = -1`. -/
theorem epsS_sq : epsS * epsS = -1 := by
  ext i j; fin_cases i <;> fin_cases j <;> simp [epsS, Matrix.mul_apply, Fin.sum_univ_two]

/-- C7.1 helper: `εᵀ = -ε`. -/
theorem epsS_transpose : epsSᵀ = -epsS := by
  ext i j; fin_cases i <;> fin_cases j <;> simp [epsS]

/-- C7.1 helper: `εᴴ = εᵀ` (real entries). -/
theorem epsS_conjTranspose : epsSᴴ = epsSᵀ := by
  ext i j; fin_cases i <;> fin_cases j <;> simp [epsS]

/-- C7.2 helper: `ε⁻¹ = -ε`. -/
theorem epsS_inv : epsS⁻¹ = -epsS :=
  Matrix.inv_eq_right_inv (by rw [mul_neg, epsS_sq, neg_neg])

/-! ## C7.1 Port: `eps_sl2_invariant`, `eps_unique_invariant` -/

/-- C7.1 (`BellLorentz.eps_transform`): for every `G : M₂(ℂ)`, `G ε Gᵀ = det G • ε`. -/
theorem eps_transform (G : M2) : G * epsS * Gᵀ = G.det • epsS := by
  ext i j; fin_cases i <;> fin_cases j <;>
    simp [epsS, Matrix.mul_apply, Fin.sum_univ_two, Matrix.det_fin_two] <;> ring

/-- C7.1 (`BellLorentz.eps_sl2_invariant`): `det G = 1 → G ε Gᵀ = ε`. -/
theorem eps_sl2_invariant (G : M2) (hdet : G.det = 1) : G * epsS * Gᵀ = epsS := by
  rw [eps_transform, hdet, one_smul]

/-- C7.1 (`BellLorentz.eps_unique_invariant`): a matrix `M` with `G M Gᵀ = M` for every
`G` with `det G = 1` is `M 0 1 • ε`. -/
theorem eps_unique_invariant (M : M2)
    (hinv : ∀ G : M2, G.det = 1 → G * M * Gᵀ = M) : M = M 0 1 • epsS := by
  have hd := hinv !![2, 0; 0, (2⁻¹ : ℂ)] (by simp [Matrix.det_fin_two])
  have he := hinv epsS epsS_det
  have h00 := congr_fun (congr_fun hd 0) 0
  have h11 := congr_fun (congr_fun hd 1) 1
  have h01 := congr_fun (congr_fun he 0) 1
  simp [Matrix.mul_apply, Fin.sum_univ_two, epsS, Matrix.vecMul, dotProduct] at h00 h11 h01
  have M00 : M 0 0 = 0 := by linear_combination ((1 : ℂ) / 3) * h00
  have M11 : M 1 1 = 0 := by linear_combination (-(4 : ℂ) / 3) * h11
  ext i j; fin_cases i <;> fin_cases j <;> simp [epsS, M00, M11]
  linear_combination -h01

/-- C7.1 (`BellLorentz.invariant_iff_span`): the `SL(2,ℂ)`-invariants are exactly `ℂ·ε`. -/
theorem invariant_iff_span (M : M2) :
    (∀ G : M2, G.det = 1 → G * M * Gᵀ = M) ↔ ∃ c : ℂ, M = c • epsS := by
  constructor
  · intro h; exact ⟨M 0 1, eps_unique_invariant M h⟩
  · rintro ⟨c, rfl⟩ G hG
    rw [Matrix.mul_smul, Matrix.smul_mul, eps_sl2_invariant G hG]

/-- C7.2 helper: the bilinear form of `M` pulled back along `G` is the form of `Gᵀ M G`. -/
theorem form_pullback (G M : M2) (x y : Fin 2 → ℂ) :
    (G *ᵥ x) ⬝ᵥ (M *ᵥ (G *ᵥ y)) = x ⬝ᵥ ((Gᵀ * M * G) *ᵥ y) := by
  rw [← Matrix.vecMul_transpose, ← Matrix.dotProduct_mulVec, Matrix.mulVec_mulVec,
    Matrix.mulVec_mulVec, Matrix.mul_assoc]

/-- C7.2 helper: a bilinear form determines its matrix. -/
theorem form_ext (N N' : M2) (h : ∀ x y : Fin 2 → ℂ, x ⬝ᵥ (N *ᵥ y) = x ⬝ᵥ (N' *ᵥ y)) :
    N = N' := by
  ext i j
  simpa [Matrix.mulVec_single, dotProduct, Pi.single_apply] using
    h (Pi.single i 1) (Pi.single j 1)

/-- C7.1 / C7.2 (`Hom_{Rep(S)}(ℂ² ⊗ ℂ², ℂ) = ℂ ε`, the unique cap): a bilinear form
`(x, y) ↦ xᵀ M y` on `ℂ²` is invariant under every `G ∈ SL(2,ℂ)` iff `M ∈ ℂ·ε`. -/
theorem cap_unique (M : M2) :
    (∀ G : SL2, ∀ x y : Fin 2 → ℂ,
        (G.val *ᵥ x) ⬝ᵥ (M *ᵥ (G.val *ᵥ y)) = x ⬝ᵥ (M *ᵥ y)) ↔
      ∃ c : ℂ, M = c • epsS := by
  rw [← invariant_iff_span]
  constructor
  · intro h G hG
    have hT : (Gᵀ).det = 1 := by rw [Matrix.det_transpose, hG]
    have := form_ext _ _ (fun x y => (form_pullback _ _ x y).symm.trans (h ⟨Gᵀ, hT⟩ x y))
    simpa using this
  · intro h G x y
    have hT : (G.val)ᵀ.det = 1 := by rw [Matrix.det_transpose, G.prop]
    have hG := h (G.val)ᵀ hT
    rw [Matrix.transpose_transpose] at hG
    rw [form_pullback, hG]

/-! ## C7.2 `ε` makes `ℂ²` self-dual in `Rep(S)` -/

/-- C7.2 (general form): for every `G ∈ GL(2,ℂ)`, `ε G ε⁻¹ = det G • (Gᵀ)⁻¹`. -/
theorem eps_conj_GL (G : M2) (hG : IsUnit G.det) :
    epsS * G * epsS⁻¹ = G.det • (Gᵀ)⁻¹ := by
  have hT : IsUnit (Gᵀ).det := by rwa [Matrix.det_transpose]
  rw [epsS_inv, Matrix.mul_neg]
  have key : -(epsS * G * epsS) * Gᵀ = G.det • (1 : M2) := by
    rw [Matrix.neg_mul, Matrix.mul_assoc, Matrix.mul_assoc, ← Matrix.mul_assoc G,
      eps_transform, Matrix.mul_smul, epsS_sq, smul_neg, neg_neg]
  calc -(epsS * G * epsS) = -(epsS * G * epsS) * Gᵀ * (Gᵀ)⁻¹ := by
        rw [Matrix.mul_nonsing_inv_cancel_right _ _ hT]
    _ = G.det • (Gᵀ)⁻¹ := by rw [key, Matrix.smul_mul, Matrix.one_mul]

/-- C7.2: `ε` makes `ℂ²` self-dual in `Rep(S)`: for every `G ∈ SL(2,ℂ)`,
`ε G ε⁻¹ = (Gᵀ)⁻¹`, the contragredient representation. -/
theorem eps_selfdual (G : SL2) : epsS * G.val * epsS⁻¹ = (G.valᵀ)⁻¹ := by
  rw [eps_conj_GL G.val (by rw [G.prop]; exact isUnit_one), G.prop, one_smul]

/-- C7.2 (intertwiner form): `v ↦ ε v` is an invertible `S`-equivariant map from the
defining representation `G` to the dual representation `(Gᵀ)⁻¹`. -/
theorem eps_intertwines (G : SL2) (v : Fin 2 → ℂ) :
    epsS *ᵥ (G.val *ᵥ v) = (G.valᵀ)⁻¹ *ᵥ (epsS *ᵥ v) := by
  rw [← eps_selfdual, Matrix.mulVec_mulVec, Matrix.mulVec_mulVec, Matrix.mul_assoc,
    Matrix.mul_assoc, Matrix.nonsing_inv_mul _ (by rw [epsS_det]; exact isUnit_one),
    Matrix.mul_one]

/-! ## C7.1 Port: `bell_joint_closure`, `correlation_neg_dot` -/

/-- The cap/cup vector `|ε⟩ ∈ ℂ² ⊗ ℂ²`, `|ε⟩_{(i,j)} = ε_{ij}` (the unnormalised singlet). -/
def epsVec : Fin 2 × Fin 2 → ℂ := fun p => epsS p.1 p.2

/-- C7.1 (`BellLorentz.bell_joint_closure`), cup–cap form: `2|ε⟩⟨ε| = Σ_a e_a ⊗ e_a`
(`e₀ = 1`, `e_j = -iσ_j`; the package's `qi, qj, qk` are `-e₃, -e₂, -e₁`, so their
Kronecker squares agree). -/
theorem bell_joint_closure :
    (2 : ℂ) • vecMulVec epsVec (star epsVec) =
      (1 : M2) ⊗ₖ (1 : M2) + e1 ⊗ₖ e1 + e2 ⊗ₖ e2 + e3 ⊗ₖ e3 := by
  ext ⟨i, j⟩ ⟨k, l⟩
  fin_cases i <;> fin_cases j <;> fin_cases k <;> fin_cases l <;>
    simp [epsVec, epsS, vecMulVec, e1, e2, e3, σx, σy, σz] <;> norm_num

/-- C7.1: the existing joint closure `ϱ` (`CalChecks.jointClosure`) is the normalised
singlet projector `½|ε⟩⟨ε|`. -/
theorem jointClosure_eq_singlet :
    jointClosure = (1 / 2 : ℂ) • vecMulVec epsVec (star epsVec) := by
  rw [jointClosure, ← bell_joint_closure, smul_smul]; norm_num

/-- C7.1 helper, map–state duality: `⟨ε| A ⊗ B |ε⟩ = tr(εᴴ A ε Bᵀ)`. -/
theorem mapState (A B : M2) :
    (vecMulVec epsVec (star epsVec) * (A ⊗ₖ B)).trace =
      (epsSᴴ * A * epsS * Bᵀ).trace := by
  simp [Matrix.trace, Matrix.mul_apply, Fintype.sum_prod_type, Fin.sum_univ_two,
    vecMulVec, epsVec, epsS, Matrix.kroneckerMap_apply]
  ring

/-- C7.1 (`BellLorentz.correlation_neg_dot`), map–state form:
`tr(εᴴ (a·σ) ε (b·σ)ᵀ) = -2 a·b`.  Deduplicated: derived from the existing
`CalChecks.bell_correlation` via `jointClosure_eq_singlet` and `mapState`. -/
theorem correlation_neg_dot (a b : Fin 3 → ℝ) :
    (epsSᴴ * dotσ a * epsS * (dotσ b)ᵀ).trace =
      (-2 : ℂ) * ((a 0 * b 0 + a 1 * b 1 + a 2 * b 2 : ℝ) : ℂ) := by
  have h := bell_correlation a b
  rw [jointClosure_eq_singlet, Matrix.smul_mul, Matrix.trace_smul, mapState] at h
  have h2 : (epsSᴴ * dotσ a * epsS * (dotσ b)ᵀ).trace =
      2 * ((-(a 0 * b 0 + a 1 * b 1 + a 2 * b 2) : ℝ) : ℂ) := by
    rw [← h, smul_eq_mul]; ring
  rw [h2]; push_cast; ring

/-- The package's quaternion units `qi = diag(i,-i)`, `qj = [[0,1],[-1,0]]`,
`qk = [[0,i],[i,0]]`. -/
def qi : M2 := !![I, 0; 0, -I]
def qj : M2 := !![0, 1; -1, 0]
def qk : M2 := !![0, I; I, 0]

/-- C7.1 (`BellLorentz.correlation_neg_dot`, verbatim statement of the package). -/
theorem correlation_neg_dot_pkg (a b : Fin 3 → ℝ) :
    let aSig : M2 := (a 0 : ℂ) • qi + (a 1 : ℂ) • qj + (a 2 : ℂ) • qk
    let bSig : M2 := (b 0 : ℂ) • qi + (b 1 : ℂ) • qj + (b 2 : ℂ) • qk
    (epsSᴴ * (I • aSig) * epsS * (I • bSig)ᵀ).trace =
      (-2 : ℂ) * ((a 0 * b 0 + a 1 * b 1 + a 2 * b 2 : ℝ) : ℂ) := by
  intro aSig bSig
  have hq : ∀ c : Fin 3 → ℝ, I • ((c 0 : ℂ) • qi + (c 1 : ℂ) • qj + (c 2 : ℂ) • qk) =
      -dotσ ![c 2, c 1, c 0] := by
    intro c
    ext i j; fin_cases i <;> fin_cases j <;> simp [qi, qj, qk, dotσ, σx, σy, σz] <;>
      ring_nf <;> simp [Complex.I_sq] <;> ring
  rw [show I • aSig = -dotσ ![a 2, a 1, a 0] from hq a,
    show I • bSig = -dotσ ![b 2, b 1, b 0] from hq b, Matrix.transpose_neg]
  simp only [Matrix.mul_neg, Matrix.neg_mul, neg_neg, correlation_neg_dot]
  simp; ring

/-! ## C7.3 Local bound for hidden-variable mixtures -/

/-- C7.3: for any finite set `Λ` of hidden variables with probability weights `p` and
`±1` answer sheets `A, A', B, B'`, the local correlations `E(X,Y) = Σ_λ p_λ X_λ Y_λ`
satisfy `|S| ≤ 2`.  Extends the existing deterministic `CalChecks.chsh_local`. -/
theorem chsh_local_mixture {Λ : Type*} [Fintype Λ] (p : Λ → ℝ) (hp : ∀ l, 0 ≤ p l)
    (hsum : ∑ l, p l = 1) (A A' B B' : Λ → ℤ)
    (hA : ∀ l, A l = 1 ∨ A l = -1) (hA' : ∀ l, A' l = 1 ∨ A' l = -1)
    (hB : ∀ l, B l = 1 ∨ B l = -1) (hB' : ∀ l, B' l = 1 ∨ B' l = -1) :
    let E : (Λ → ℤ) → (Λ → ℤ) → ℝ := fun X Y => ∑ l, p l * ((X l * Y l : ℤ) : ℝ)
    |E A B - E A B' + E A' B + E A' B'| ≤ 2 := by
  intro E
  have hS : E A B - E A B' + E A' B + E A' B' =
      ∑ l, p l * ((A l * (B l - B' l) + A' l * (B l + B' l) : ℤ) : ℝ) := by
    simp only [E, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun l _ => ?_
    push_cast; ring
  rw [hS]
  calc |∑ l, p l * ((A l * (B l - B' l) + A' l * (B l + B' l) : ℤ) : ℝ)|
      ≤ ∑ l, |p l * ((A l * (B l - B' l) + A' l * (B l + B' l) : ℤ) : ℝ)| :=
        Finset.abs_sum_le_sum_abs _ _
    _ = ∑ l, p l * 2 := by
        refine Finset.sum_congr rfl fun l _ => ?_
        rw [abs_mul, abs_of_nonneg (hp l)]
        rcases chsh_local _ _ _ _ (hA l) (hA' l) (hB l) (hB' l) with h | h <;>
          rw [h] <;> norm_num
    _ = 2 := by rw [← Finset.sum_mul, hsum, one_mul]

/-- C7.3 (extension to stochastic local models): with response functions valued in
`[-1, 1]` (outcome averages given the hidden variable), still `|S| ≤ 2`. -/
theorem chsh_local_mixture_stochastic {Λ : Type*} [Fintype Λ] (p : Λ → ℝ)
    (hp : ∀ l, 0 ≤ p l) (hsum : ∑ l, p l = 1) (A A' B B' : Λ → ℝ)
    (hA : ∀ l, |A l| ≤ 1) (hA' : ∀ l, |A' l| ≤ 1)
    (hB : ∀ l, |B l| ≤ 1) (hB' : ∀ l, |B' l| ≤ 1) :
    let E : (Λ → ℝ) → (Λ → ℝ) → ℝ := fun X Y => ∑ l, p l * (X l * Y l)
    |E A B - E A B' + E A' B + E A' B'| ≤ 2 := by
  intro E
  have hS : E A B - E A B' + E A' B + E A' B' =
      ∑ l, p l * (A l * (B l - B' l) + A' l * (B l + B' l)) := by
    simp only [E, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun l _ => ?_
    ring
  rw [hS]
  have pt : ∀ l, |A l * (B l - B' l) + A' l * (B l + B' l)| ≤ 2 := by
    intro l
    have h1 : |A l * (B l - B' l)| ≤ |B l - B' l| := by
      rw [abs_mul]; exact mul_le_of_le_one_left (abs_nonneg _) (hA l)
    have h2 : |A' l * (B l + B' l)| ≤ |B l + B' l| := by
      rw [abs_mul]; exact mul_le_of_le_one_left (abs_nonneg _) (hA' l)
    have h3 : |B l - B' l| + |B l + B' l| ≤ 2 := by
      have := hB l; have := hB' l
      rw [abs_le] at *
      rcases abs_cases (B l - B' l) with ⟨h, _⟩ | ⟨h, _⟩ <;>
        rcases abs_cases (B l + B' l) with ⟨h', _⟩ | ⟨h', _⟩ <;> rw [h, h'] <;>
        linarith
    exact (abs_add_le _ _).trans ((add_le_add h1 h2).trans h3)
  calc |∑ l, p l * (A l * (B l - B' l) + A' l * (B l + B' l))|
      ≤ ∑ l, |p l * (A l * (B l - B' l) + A' l * (B l + B' l))| :=
        Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ l, p l * 2 := by
        refine Finset.sum_le_sum fun l _ => ?_
        rw [abs_mul, abs_of_nonneg (hp l)]
        exact mul_le_mul_of_nonneg_left (pt l) (hp l)
    _ = 2 := by rw [← Finset.sum_mul, hsum, one_mul]

/-! ## C7.4 Tsirelson attained; marginals are `½·1` -/

/-- C7.4 (EXISTING `CalChecks.chsh_tsirelson`): for `E(a,b) = -a·b` and unit settings,
`|S| ≤ 2√2`. -/
theorem cat_chsh_tsirelson (a a' b b' : EuclideanSpace ℝ (Fin 3))
    (ha : ‖a‖ = 1) (ha' : ‖a'‖ = 1) (hb : ‖b‖ = 1) (hb' : ‖b'‖ = 1) :
    |(-⟪a, b⟫) - (-⟪a, b'⟫) + (-⟪a', b⟫) + (-⟪a', b'⟫)| ≤ 2 * Real.sqrt 2 :=
  chsh_tsirelson a a' b b' ha ha' hb hb'

/-- C7.4 (EXISTING `CalChecks.bell_marginal_left`): Alice's marginal is a fair coin. -/
theorem cat_bell_marginal_left (a : Fin 3 → ℝ) :
    (jointClosure * (dotσ a ⊗ₖ (1 : M2))).trace = 0 := bell_marginal_left a

/-- C7.4 (EXISTING `CalChecks.bell_marginal_right`): Bob's marginal is a fair coin. -/
theorem cat_bell_marginal_right (b : Fin 3 → ℝ) :
    (jointClosure * ((1 : M2) ⊗ₖ dotσ b)).trace = 0 := bell_marginal_right b

/-- The quantum correlation of the joint closure. -/
noncomputable def Equant (a b : Fin 3 → ℝ) : ℂ := (jointClosure * (dotσ a ⊗ₖ dotσ b)).trace

/-- C7.4: the quantum CHSH value is bounded by Tsirelson's `2√2` for all unit settings
(the existing `chsh_tsirelson` applied to `E = Equant`, via `bell_correlation`). -/
theorem chsh_quantum_le (a a' b b' : Fin 3 → ℝ)
    (ha : a 0 ^ 2 + a 1 ^ 2 + a 2 ^ 2 = 1) (ha' : a' 0 ^ 2 + a' 1 ^ 2 + a' 2 ^ 2 = 1)
    (hb : b 0 ^ 2 + b 1 ^ 2 + b 2 ^ 2 = 1) (hb' : b' 0 ^ 2 + b' 1 ^ 2 + b' 2 ^ 2 = 1) :
    ‖Equant a b - Equant a b' + Equant a' b + Equant a' b'‖ ≤ 2 * Real.sqrt 2 := by
  let L : (Fin 3 → ℝ) → EuclideanSpace ℝ (Fin 3) := WithLp.toLp 2
  have hin : ∀ x y : Fin 3 → ℝ, ⟪L x, L y⟫ = x 0 * y 0 + x 1 * y 1 + x 2 * y 2 := by
    intro x y; simp [L, PiLp.inner_apply, Fin.sum_univ_three]; ring
  have hn : ∀ x : Fin 3 → ℝ, x 0 ^ 2 + x 1 ^ 2 + x 2 ^ 2 = 1 → ‖L x‖ = 1 := by
    intro x hx
    have h : ‖L x‖ ^ 2 = 1 := by
      rw [← real_inner_self_eq_norm_sq, hin]; linear_combination hx
    exact (pow_eq_one_iff_of_nonneg (norm_nonneg _) two_ne_zero).mp h
  have h := chsh_tsirelson (L a) (L a') (L b) (L b') (hn a ha) (hn a' ha') (hn b hb) (hn b' hb')
  simp only [hin] at h
  simp only [Equant, bell_correlation]
  rw [← Complex.ofReal_sub, ← Complex.ofReal_add, ← Complex.ofReal_add, Complex.norm_real,
    Real.norm_eq_abs]
  convert h using 2

/-- C7.4: Tsirelson's bound is attained by the joint closure: with
`a = x̂`, `a' = ŷ`, `b = -(x̂+ŷ)/√2`, `b' = (x̂-ŷ)/√2` (all unit vectors),
`S = 2√2`. -/
theorem chsh_tsirelson_attained :
    let s : ℝ := Real.sqrt 2 / 2
    let a : Fin 3 → ℝ := ![1, 0, 0]
    let a' : Fin 3 → ℝ := ![0, 1, 0]
    let b : Fin 3 → ℝ := ![-s, -s, 0]
    let b' : Fin 3 → ℝ := ![s, -s, 0]
    (b 0 ^ 2 + b 1 ^ 2 + b 2 ^ 2 = 1 ∧ b' 0 ^ 2 + b' 1 ^ 2 + b' 2 ^ 2 = 1) ∧
      Equant a b - Equant a b' + Equant a' b + Equant a' b' = ((2 * Real.sqrt 2 : ℝ) : ℂ) := by
  intro s a a' b b'
  have h2 : Real.sqrt 2 ^ 2 = 2 := Real.sq_sqrt (by norm_num)
  refine ⟨⟨?_, ?_⟩, ?_⟩
  · simp [b, s]; nlinarith
  · simp [b', s]; nlinarith
  · simp only [Equant, bell_correlation]
    rw [← Complex.ofReal_sub, ← Complex.ofReal_add, ← Complex.ofReal_add]
    congr 1
    simp [a, a', b, b', s]; ring

/-- Partial trace over Bob's factor. -/
def ptraceB (ρ : Matrix (Fin 2 × Fin 2) (Fin 2 × Fin 2) ℂ) : M2 :=
  Matrix.of fun i j => ∑ k, ρ (i, k) (j, k)

/-- Partial trace over Alice's factor. -/
def ptraceA (ρ : Matrix (Fin 2 × Fin 2) (Fin 2 × Fin 2) ℂ) : M2 :=
  Matrix.of fun i j => ∑ k, ρ (k, i) (k, j)

/-- C7.4: both reduced states of the joint closure are maximally mixed, `½·1`. -/
theorem jointClosure_marginals :
    ptraceB jointClosure = (1 / 2 : ℂ) • (1 : M2) ∧
      ptraceA jointClosure = (1 / 2 : ℂ) • (1 : M2) := by
  constructor <;> ext i j <;> fin_cases i <;> fin_cases j <;>
    simp [ptraceA, ptraceB, jointClosure, Fin.sum_univ_two, e1, e2, e3, σx, σy, σz] <;>
    norm_num

/-- C7.4 (operational form): every local observable `X ⊗ 1` or `1 ⊗ Y` has the
expectation `½ tr X` (resp. `½ tr Y`) in the joint closure. -/
theorem jointClosure_local_expect (X Y : M2) :
    (jointClosure * (X ⊗ₖ (1 : M2))).trace = (1 / 2 : ℂ) * X.trace ∧
      (jointClosure * ((1 : M2) ⊗ₖ Y)).trace = (1 / 2 : ℂ) * Y.trace := by
  constructor <;>
    simp [jointClosure, Matrix.trace, Matrix.mul_apply, Fintype.sum_prod_type,
      Fin.sum_univ_two, e1, e2, e3, σx, σy, σz, Matrix.one_apply] <;> ring_nf

/-! ## Additions by the M7 reviewer: compact structure, purity, sharpness, Bell violation -/

/-- C7.2 (compact structure): the cup `η = ε⁻¹ = -ε` and the cap `ε` satisfy the snake
identity `Σ_j ε_{ij} η_{jk} = δ_{ik}`, and the cup is `S`-invariant, `G η Gᵀ = η`, for every
`G ∈ SL(2,ℂ)`.  Together with `cap_unique` this exhibits `ℂ²` as its own dual in `Rep(S)`. -/
theorem compact_snake :
    (∀ i k : Fin 2, ∑ j, epsS i j * (-epsS) j k = (1 : M2) i k) ∧
      ∀ G : SL2, G.val * (-epsS) * G.valᵀ = -epsS := by
  refine ⟨fun i k => ?_, fun G => ?_⟩
  · have h : epsS * (-epsS) = 1 := by rw [Matrix.mul_neg, epsS_sq, neg_neg]
    rw [← h, Matrix.mul_apply]
  · rw [Matrix.mul_neg, Matrix.neg_mul, eps_sl2_invariant G.val G.prop]

/-- C7.4 helper: the joint closure `ϱ` is a pure state: Hermitian, idempotent, unit trace. -/
theorem jointClosure_pure :
    jointClosureᴴ = jointClosure ∧ jointClosure * jointClosure = jointClosure ∧
      jointClosure.trace = 1 := by
  refine ⟨?_, ?_, ?_⟩
  · ext ⟨i, j⟩ ⟨k, l⟩
    fin_cases i <;> fin_cases j <;> fin_cases k <;> fin_cases l <;>
      simp [jointClosure, e1, e2, e3, σx, σy, σz, Matrix.conjTranspose_apply] <;> norm_num
  · ext ⟨i, j⟩ ⟨k, l⟩
    fin_cases i <;> fin_cases j <;> fin_cases k <;> fin_cases l <;>
      simp [jointClosure, e1, e2, e3, σx, σy, σz, Matrix.mul_apply, Fintype.sum_prod_type,
        Fin.sum_univ_two] <;> ring_nf
  · simp [jointClosure, Matrix.trace, Fintype.sum_prod_type, Fin.sum_univ_two,
      e1, e2, e3, σx, σy, σz]
    norm_num

/-- C7.3 (sharpness): the local bound `2` is attained, by the constant answer sheet
`A = A' = B = B' = 1` (one hidden variable). -/
theorem chsh_local_attained :
    let E : (Unit → ℤ) → (Unit → ℤ) → ℝ := fun X Y => ∑ l, (1 : ℝ) * ((X l * Y l : ℤ) : ℝ)
    let one : Unit → ℤ := fun _ => 1
    E one one - E one one + E one one + E one one = 2 := by
  intro E one; simp [E, one]; norm_num

/-- C7.3 + C7.4 (Bell's theorem, finite form): no finite local hidden-variable mixture with
`±1` answer sheets reproduces the joint-closure correlations `Equant` at the Tsirelson
settings of `chsh_tsirelson_attained`. -/
theorem bell_no_local_model {Λ : Type*} [Fintype Λ] (p : Λ → ℝ) (hp : ∀ l, 0 ≤ p l)
    (hsum : ∑ l, p l = 1) (A A' B B' : Λ → ℤ)
    (hA : ∀ l, A l = 1 ∨ A l = -1) (hA' : ∀ l, A' l = 1 ∨ A' l = -1)
    (hB : ∀ l, B l = 1 ∨ B l = -1) (hB' : ∀ l, B' l = 1 ∨ B' l = -1) :
    let s : ℝ := Real.sqrt 2 / 2
    let a : Fin 3 → ℝ := ![1, 0, 0]
    let a' : Fin 3 → ℝ := ![0, 1, 0]
    let b : Fin 3 → ℝ := ![-s, -s, 0]
    let b' : Fin 3 → ℝ := ![s, -s, 0]
    let E : (Λ → ℤ) → (Λ → ℤ) → ℝ := fun X Y => ∑ l, p l * ((X l * Y l : ℤ) : ℝ)
    ¬ ((E A B : ℂ) = Equant a b ∧ (E A B' : ℂ) = Equant a b' ∧
        (E A' B : ℂ) = Equant a' b ∧ (E A' B' : ℂ) = Equant a' b') := by
  intro s a a' b b' E ⟨h1, h2, h3, h4⟩
  have hloc := chsh_local_mixture p hp hsum A A' B B' hA hA' hB hB'
  have hq := (chsh_tsirelson_attained).2
  simp only at hloc hq
  rw [← h1, ← h2, ← h3, ← h4] at hq
  have hq' : E A B - E A B' + E A' B + E A' B' = 2 * Real.sqrt 2 := by
    exact_mod_cast hq
  have hs : (2 : ℝ) < 2 * Real.sqrt 2 := by
    have : (1 : ℝ) < Real.sqrt 2 := by
      rw [show (1 : ℝ) = Real.sqrt 1 by simp]
      exact Real.sqrt_lt_sqrt (by norm_num) (by norm_num)
    linarith
  have := (abs_le.mp hloc).2
  simp only [E] at hq' this
  linarith

end CalChecks.Category

#print axioms CalChecks.Category.eps_sl2_invariant
#print axioms CalChecks.Category.eps_unique_invariant
#print axioms CalChecks.Category.invariant_iff_span
#print axioms CalChecks.Category.cap_unique
#print axioms CalChecks.Category.eps_conj_GL
#print axioms CalChecks.Category.eps_selfdual
#print axioms CalChecks.Category.eps_intertwines
#print axioms CalChecks.Category.bell_joint_closure
#print axioms CalChecks.Category.jointClosure_eq_singlet
#print axioms CalChecks.Category.mapState
#print axioms CalChecks.Category.correlation_neg_dot
#print axioms CalChecks.Category.correlation_neg_dot_pkg
#print axioms CalChecks.Category.chsh_local_mixture
#print axioms CalChecks.Category.chsh_local_mixture_stochastic
#print axioms CalChecks.Category.cat_chsh_tsirelson
#print axioms CalChecks.Category.cat_bell_marginal_left
#print axioms CalChecks.Category.cat_bell_marginal_right
#print axioms CalChecks.Category.chsh_quantum_le
#print axioms CalChecks.Category.chsh_tsirelson_attained
#print axioms CalChecks.Category.jointClosure_marginals
#print axioms CalChecks.Category.jointClosure_local_expect
#print axioms CalChecks.Category.compact_snake
#print axioms CalChecks.Category.jointClosure_pure
#print axioms CalChecks.Category.chsh_local_attained
#print axioms CalChecks.Category.bell_no_local_model
