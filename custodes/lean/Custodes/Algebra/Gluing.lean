import Mathlib.LinearAlgebra.Matrix.ToLin
import Mathlib.LinearAlgebra.FiniteDimensional.Lemmas
import Custodes.Matrix.Rank

/-! # Local-to-global gluing, certified

A finite cover `{U_i}` with its overlaps `U_ij` and triple overlaps `U_ijk` gives the Čech cochain
complex `C⁰ →δ₀ C¹ →δ₁ C²` (constant coefficients in a field `K`; `δ₀ t` on `U_ij` is `t_j - t_i`).

The gluing problem: local solutions `s_i` on `U_i` differ on overlaps by `c_ij`. They can be
corrected by constants `t_i` so that they agree on every overlap iff `c = δ₀ t`. A discrepancy that is
consistent on every triple overlap is a cocycle, `δ₁ c = 0`.

* `glue_iff`: every cocycle can be glued away iff `dim ker δ₁ = dim range δ₀`, i.e. `Ȟ¹ = 0`.
* `glue_of_checkGlue`: the right-hand side, certified by exact witnesses checked by the kernel.
* `obstructed_of_check`: a cocycle that cannot be glued away, certified by a dual vector `y` with
  `yᵀ δ₀ = 0` and `y ⬝ c ≠ 0`.

No floating point and no tolerance enter: each `check…` is a `Bool` decided by the kernel. -/

namespace Custodes.Gluing

open Matrix Module

variable {K : Type*} [Field K] [DecidableEq K] {n0 n1 n2 m n k r : ℕ}

/-- `δ₁ δ₀ = 0`. -/
def checkChain (d0 : Matrix (Fin n1) (Fin n0) K) (d1 : Matrix (Fin n2) (Fin n1) K) : Bool :=
  decide (d1 * d0 = 0)

theorem checkChain_sound {d0 : Matrix (Fin n1) (Fin n0) K} {d1 : Matrix (Fin n2) (Fin n1) K}
    (h : checkChain d0 d1 = true) : d1 * d0 = 0 := of_decide_eq_true h

/-- Rectangular kernel-dimension certificate for `A : m × n`: the `k` columns of `N` are independent
vectors in `ker A` (`A N = 0`, `P N = 1`), the `r` columns of `A Q` are independent vectors in
`range A` (`R (A Q) = 1`), and `k + r = n`. -/
def checkKer (A : Matrix (Fin m) (Fin n) K) (N : Matrix (Fin n) (Fin k) K)
    (P : Matrix (Fin k) (Fin n) K) (Q : Matrix (Fin n) (Fin r) K) (R : Matrix (Fin r) (Fin m) K) :
    Bool :=
  decide (A * N = 0 ∧ P * N = 1 ∧ R * (A * Q) = 1 ∧ k + r = n)

theorem checkKer_sound {A : Matrix (Fin m) (Fin n) K} {N : Matrix (Fin n) (Fin k) K}
    {P : Matrix (Fin k) (Fin n) K} {Q : Matrix (Fin n) (Fin r) K} {R : Matrix (Fin r) (Fin m) K}
    (h : checkKer A N P Q R = true) :
    finrank K (LinearMap.ker (toLin' A)) = k ∧ finrank K (LinearMap.range (toLin' A)) = r := by
  obtain ⟨hAN, hPN, hRAQ, hkr⟩ := of_decide_eq_true h
  have hk : k ≤ finrank K (LinearMap.ker (toLin' A)) := by
    have hinj := Custodes.Cert.toLin'_injective_of_leftInv hPN
    have hle : LinearMap.range (toLin' N) ≤ LinearMap.ker (toLin' A) := by
      rintro _ ⟨x, rfl⟩
      simp [LinearMap.mem_ker, toLin'_apply, mulVec_mulVec, hAN]
    calc k = finrank K (Fin k → K) := (finrank_fin_fun K).symm
      _ = finrank K (LinearMap.range (toLin' N)) := (LinearMap.finrank_range_of_inj hinj).symm
      _ ≤ _ := Submodule.finrank_mono hle
  have hr : r ≤ finrank K (LinearMap.range (toLin' A)) := by
    have hinj := Custodes.Cert.toLin'_injective_of_leftInv hRAQ
    have hle : LinearMap.range (toLin' (A * Q)) ≤ LinearMap.range (toLin' A) := by
      rintro _ ⟨x, rfl⟩
      exact ⟨Q *ᵥ x, by simp [toLin'_apply, mulVec_mulVec]⟩
    calc r = finrank K (Fin r → K) := (finrank_fin_fun K).symm
      _ = finrank K (LinearMap.range (toLin' (A * Q))) :=
          (LinearMap.finrank_range_of_inj hinj).symm
      _ ≤ _ := Submodule.finrank_mono hle
  have hrn := LinearMap.finrank_range_add_finrank_ker (toLin' A)
  rw [finrank_fin_fun] at hrn
  omega

omit [DecidableEq K] in
/-- Coboundaries are cocycles. -/
theorem range_le_ker {d0 : Matrix (Fin n1) (Fin n0) K} {d1 : Matrix (Fin n2) (Fin n1) K}
    (hc : d1 * d0 = 0) : LinearMap.range (toLin' d0) ≤ LinearMap.ker (toLin' d1) := by
  rintro _ ⟨t, rfl⟩
  simp [LinearMap.mem_ker, toLin'_apply, mulVec_mulVec, hc]

omit [DecidableEq K] in
/-- **Gluing criterion.** For a cochain complex (`δ₁ δ₀ = 0`), every cocycle is a coboundary iff
`dim ker δ₁ = dim range δ₀`, i.e. iff `Ȟ¹ = ker δ₁ / range δ₀` vanishes. -/
theorem glue_iff {d0 : Matrix (Fin n1) (Fin n0) K} {d1 : Matrix (Fin n2) (Fin n1) K}
    (hc : d1 * d0 = 0) :
    (∀ c : Fin n1 → K, d1 *ᵥ c = 0 → ∃ t : Fin n0 → K, d0 *ᵥ t = c) ↔
      finrank K (LinearMap.ker (toLin' d1)) = finrank K (LinearMap.range (toLin' d0)) := by
  have hle := range_le_ker hc
  constructor
  · intro h
    have hge : LinearMap.ker (toLin' d1) ≤ LinearMap.range (toLin' d0) := by
      intro c hc1
      obtain ⟨t, ht⟩ := h c (by simpa [LinearMap.mem_ker, toLin'_apply] using hc1)
      exact ⟨t, by simpa [toLin'_apply] using ht⟩
    rw [le_antisymm hle hge]
  · intro h c hc1
    have heq := Submodule.eq_of_le_of_finrank_eq hle h.symm
    have hmem : c ∈ LinearMap.ker (toLin' d1) := by
      simpa [LinearMap.mem_ker, toLin'_apply] using hc1
    rw [← heq] at hmem
    obtain ⟨t, ht⟩ := hmem
    exact ⟨t, by simpa [toLin'_apply] using ht⟩

/-- Certificate that `Ȟ¹ = 0`: the chain condition, a kernel certificate for `δ₁` with `k` kernel
vectors, a rank certificate for `δ₀` with `r` range vectors, and `k = r`. -/
def checkGlue {k1 r1 k0 r0 : ℕ} (d0 : Matrix (Fin n1) (Fin n0) K) (d1 : Matrix (Fin n2) (Fin n1) K)
    (N1 : Matrix (Fin n1) (Fin k1) K) (P1 : Matrix (Fin k1) (Fin n1) K)
    (Q1 : Matrix (Fin n1) (Fin r1) K) (R1 : Matrix (Fin r1) (Fin n2) K)
    (N0 : Matrix (Fin n0) (Fin k0) K) (P0 : Matrix (Fin k0) (Fin n0) K)
    (Q0 : Matrix (Fin n0) (Fin r0) K) (R0 : Matrix (Fin r0) (Fin n1) K) : Bool :=
  checkChain d0 d1 && checkKer d1 N1 P1 Q1 R1 && checkKer d0 N0 P0 Q0 R0 && decide (k1 = r0)

/-- **Certified gluing.** If the certificate checks, every cocycle is a coboundary. -/
theorem glue_of_checkGlue {k1 r1 k0 r0 : ℕ} {d0 : Matrix (Fin n1) (Fin n0) K}
    {d1 : Matrix (Fin n2) (Fin n1) K}
    {N1 : Matrix (Fin n1) (Fin k1) K} {P1 : Matrix (Fin k1) (Fin n1) K}
    {Q1 : Matrix (Fin n1) (Fin r1) K} {R1 : Matrix (Fin r1) (Fin n2) K}
    {N0 : Matrix (Fin n0) (Fin k0) K} {P0 : Matrix (Fin k0) (Fin n0) K}
    {Q0 : Matrix (Fin n0) (Fin r0) K} {R0 : Matrix (Fin r0) (Fin n1) K}
    (h : checkGlue d0 d1 N1 P1 Q1 R1 N0 P0 Q0 R0 = true)
    (c : Fin n1 → K) (hc : d1 *ᵥ c = 0) : ∃ t : Fin n0 → K, d0 *ᵥ t = c := by
  simp only [checkGlue, Bool.and_eq_true, decide_eq_true_eq] at h
  obtain ⟨⟨⟨hch, h1⟩, h0⟩, hkr⟩ := h
  refine (glue_iff (checkChain_sound hch)).2 ?_ c hc
  rw [(checkKer_sound h1).1, (checkKer_sound h0).2, hkr]

/-- Certificate of an obstruction: `c` is a cocycle, `y` annihilates every coboundary
(`yᵀ δ₀ = 0`), and `y ⬝ c ≠ 0`. -/
def checkObstruction (d0 : Matrix (Fin n1) (Fin n0) K) (d1 : Matrix (Fin n2) (Fin n1) K)
    (y c : Fin n1 → K) : Bool :=
  decide (d1 *ᵥ c = 0 ∧ y ᵥ* d0 = 0 ∧ y ⬝ᵥ c ≠ 0)

/-- **Certified obstruction.** `c` is a cocycle that no choice of local corrections removes. -/
theorem obstructed_of_check {d0 : Matrix (Fin n1) (Fin n0) K} {d1 : Matrix (Fin n2) (Fin n1) K}
    {y c : Fin n1 → K} (h : checkObstruction d0 d1 y c = true) :
    d1 *ᵥ c = 0 ∧ ¬ ∃ t : Fin n0 → K, d0 *ᵥ t = c := by
  obtain ⟨h1, h2, h3⟩ := of_decide_eq_true h
  refine ⟨h1, ?_⟩
  rintro ⟨t, rfl⟩
  apply h3
  rw [dotProduct_mulVec, h2, zero_dotProduct]

/-! ### The first cohomology group itself -/

/-- `Ȟ¹ = ker δ₁ ⧸ range δ₀`, as a quotient of the cocycle space by the coboundaries inside it. -/
abbrev H1 (d0 : Matrix (Fin n1) (Fin n0) K) (d1 : Matrix (Fin n2) (Fin n1) K) :=
  LinearMap.ker (toLin' d1) ⧸
    (LinearMap.range (toLin' d0)).comap (LinearMap.ker (toLin' d1)).subtype

omit [DecidableEq K] in
theorem finrank_H1_add {d0 : Matrix (Fin n1) (Fin n0) K} {d1 : Matrix (Fin n2) (Fin n1) K}
    (hc : d1 * d0 = 0) :
    finrank K (H1 d0 d1) + finrank K (LinearMap.range (toLin' d0)) =
      finrank K (LinearMap.ker (toLin' d1)) := by
  have e := Submodule.comapSubtypeEquivOfLe (range_le_ker hc)
  rw [← e.finrank_eq]
  exact Submodule.finrank_quotient_add_finrank _

omit [DecidableEq K] in
/-- Every cocycle glues iff `Ȟ¹ = 0`. -/
theorem glue_iff_H1 {d0 : Matrix (Fin n1) (Fin n0) K} {d1 : Matrix (Fin n2) (Fin n1) K}
    (hc : d1 * d0 = 0) :
    (∀ c : Fin n1 → K, d1 *ᵥ c = 0 → ∃ t : Fin n0 → K, d0 *ᵥ t = c) ↔ finrank K (H1 d0 d1) = 0 := by
  rw [glue_iff hc]
  have := finrank_H1_add hc
  omega

/-- Certificate of `dim Ȟ¹ = k1 - r0`: the chain condition and kernel/rank certificates for `δ₁`
and `δ₀`. -/
def checkH1 {k1 r1 k0 r0 : ℕ} (d0 : Matrix (Fin n1) (Fin n0) K) (d1 : Matrix (Fin n2) (Fin n1) K)
    (N1 : Matrix (Fin n1) (Fin k1) K) (P1 : Matrix (Fin k1) (Fin n1) K)
    (Q1 : Matrix (Fin n1) (Fin r1) K) (R1 : Matrix (Fin r1) (Fin n2) K)
    (N0 : Matrix (Fin n0) (Fin k0) K) (P0 : Matrix (Fin k0) (Fin n0) K)
    (Q0 : Matrix (Fin n0) (Fin r0) K) (R0 : Matrix (Fin r0) (Fin n1) K) : Bool :=
  checkChain d0 d1 && checkKer d1 N1 P1 Q1 R1 && checkKer d0 N0 P0 Q0 R0

/-- **Certified first Betti number.** -/
theorem finrank_H1_of_check {k1 r1 k0 r0 : ℕ} {d0 : Matrix (Fin n1) (Fin n0) K}
    {d1 : Matrix (Fin n2) (Fin n1) K}
    {N1 : Matrix (Fin n1) (Fin k1) K} {P1 : Matrix (Fin k1) (Fin n1) K}
    {Q1 : Matrix (Fin n1) (Fin r1) K} {R1 : Matrix (Fin r1) (Fin n2) K}
    {N0 : Matrix (Fin n0) (Fin k0) K} {P0 : Matrix (Fin k0) (Fin n0) K}
    {Q0 : Matrix (Fin n0) (Fin r0) K} {R0 : Matrix (Fin r0) (Fin n1) K}
    (h : checkH1 d0 d1 N1 P1 Q1 R1 N0 P0 Q0 R0 = true) :
    finrank K (H1 d0 d1) = k1 - r0 := by
  simp only [checkH1, Bool.and_eq_true] at h
  obtain ⟨⟨hch, h1⟩, h0⟩ := h
  have := finrank_H1_add (checkChain_sound hch)
  rw [(checkKer_sound h1).1, (checkKer_sound h0).2] at this
  omega

end Custodes.Gluing
