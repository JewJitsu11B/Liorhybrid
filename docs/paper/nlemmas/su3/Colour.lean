import Mathlib

/-!
# Appendix C: a mathematical walkabout through colour

* `scalar_mem_SU`, `no_singlet`, `det_singlet`, `det_singlet_ne_zero`: for `k` fundamentals of
  SU(N) there is no nonzero invariant k-linear form unless `N ∣ k`; at `k = N` the determinant is
  one (Proposition C.2).
* `CritFeasible`, `critFeasible_classify`, `critFeasible_card_le`, `critFeasible_pair`,
  `critFeasible_all_one`, `critFeasible_all_neg_one`: minimal neutral clusters of charges `±1` in
  `ZMod N` are a pair `{1, -1}`, or `N` copies of `1`, or `N` copies of `-1` (Proposition C.3).
* `exch_eigen_eq`, `exch_pairwise_all`, `exch_not_nlemma`: two exact exchange-parity constraints
  for distinct transpositions of three slots are compatible only with equal signs, and pairwise
  compatibility implies compatibility of all; so there is no exchange-parity n-lemma for `n ≥ 3`
  (Proposition C.4).
* `det_closure`, `det_diag_carrier_ne_zero_iff`: `det (Ψ Ψᴴ) = |det Ψ|²`, and a diagonal carrier
  with entries in `{0, 1}` has nonzero determinant iff every entry is `1` (Proposition C.5).

`Achievable` and `IsNLemma` are copied verbatim from `defs/NLemma.lean`.
-/

open Matrix Finset

namespace Colour

/-! ## C.2: fundamentals of SU(N) -/

theorem scalar_mem_SU {N : ℕ} (hN : N ≠ 0) {ω : ℂ} (hω : IsPrimitiveRoot ω N) :
    (ω • (1 : Matrix (Fin N) (Fin N) ℂ)) ∈ Matrix.specialUnitaryGroup (Fin N) ℂ := by
  rw [Matrix.mem_specialUnitaryGroup_iff]
  refine ⟨?_, ?_⟩
  · rw [Matrix.mem_unitaryGroup_iff, star_smul, star_one, smul_mul_smul_comm, one_mul]
    have h1 : ω * star ω = 1 := by
      rw [Complex.star_def, Complex.mul_conj, Complex.normSq_eq_norm_sq, hω.norm'_eq_one hN]
      simp
    rw [h1, one_smul]
  · rw [Matrix.det_smul, Matrix.det_one, mul_one, Fintype.card_fin, hω.pow_eq_one]

/-- No nonzero SU(N)-invariant k-linear form on `ℂ^N` when `N ∤ k`. -/
theorem no_singlet {N k : ℕ} (hN : N ≠ 0) (hk : ¬ N ∣ k)
    (f : MultilinearMap ℂ (fun _ : Fin k => Fin N → ℂ) ℂ)
    (hinv : ∀ g ∈ Matrix.specialUnitaryGroup (Fin N) ℂ, ∀ v : Fin k → Fin N → ℂ,
      f (fun i => g *ᵥ v i) = f v) : f = 0 := by
  set ω := Complex.exp (2 * Real.pi * Complex.I / N)
  have hω : IsPrimitiveRoot ω N := Complex.isPrimitiveRoot_exp N hN
  refine MultilinearMap.ext fun v => ?_
  have h := hinv _ (scalar_mem_SU hN hω) v
  have hv : (fun i => (ω • (1 : Matrix (Fin N) (Fin N) ℂ)) *ᵥ v i) = fun i => ω • v i := by
    funext i; rw [Matrix.smul_mulVec, Matrix.one_mulVec]
  rw [hv, MultilinearMap.map_smul_univ (c := fun _ => ω), Finset.prod_const, Finset.card_univ,
    Fintype.card_fin, smul_eq_mul] at h
  have hne : ω ^ k ≠ 1 := fun e => hk ((hω.pow_eq_one_iff_dvd k).1 e)
  have : (ω ^ k - 1) * f v = 0 := by rw [sub_mul, one_mul, h, sub_self]
  rcases mul_eq_zero.1 this with h0 | h0
  · exact absurd (sub_eq_zero.1 h0) hne
  · simpa using h0

/-- The determinant of `N` colour vectors is SU(N)-invariant. -/
theorem det_singlet {N : ℕ} (g : Matrix (Fin N) (Fin N) ℂ)
    (hg : g ∈ Matrix.specialUnitaryGroup (Fin N) ℂ) (v : Fin N → Fin N → ℂ) :
    Matrix.detRowAlternating (fun i => g *ᵥ v i) = Matrix.detRowAlternating v := by
  have hrows : (Matrix.of fun i => g *ᵥ v i) = Matrix.of v * gᵀ := by
    ext i j; simp [Matrix.mulVec, dotProduct, Matrix.mul_apply, mul_comm]
  change (Matrix.of fun i => g *ᵥ v i).det = (Matrix.of v).det
  rw [hrows, Matrix.det_mul, Matrix.det_transpose, (Matrix.mem_specialUnitaryGroup_iff.1 hg).2, mul_one]

theorem det_singlet_ne_zero (N : ℕ) :
    Matrix.detRowAlternating (fun i : Fin N => (Pi.single i 1 : Fin N → ℂ)) ≠ 0 := by
  change (Matrix.of fun i : Fin N => (Pi.single i 1 : Fin N → ℂ)).det ≠ 0
  have : (Matrix.of fun i : Fin N => (Pi.single i 1 : Fin N → ℂ)) = 1 := by
    ext i j; simp [Matrix.one_apply, Pi.single_apply, eq_comm]
  rw [this, Matrix.det_one]; exact one_ne_zero

/-! ## C.3: minimal neutral clusters of quarks and antiquarks -/

section Clusters

variable {ι : Type} [Fintype ι] [DecidableEq ι] {N : ℕ}

/-- A cluster `J` is neutral if its charges sum to zero in `ZMod N`. -/
def Neutral (q : ι → ZMod N) (J : Finset ι) : Prop := ∑ i ∈ J, q i = 0

/-- Critical collective feasibility: the whole (nonempty) cluster is neutral, no nonempty proper
    subcluster is. -/
def CritFeasible (q : ι → ZMod N) : Prop :=
  (Finset.univ : Finset ι).Nonempty ∧ Neutral q Finset.univ ∧
    ∀ J : Finset ι, J.Nonempty → J ≠ Finset.univ → ¬ Neutral q J

lemma sum_const_one (J : Finset ι) : ∑ _i ∈ J, (1 : ZMod N) = (J.card : ZMod N) := by simp

lemma card_of_const (hN : 1 ≤ N) {q : ι → ZMod N} (c : ZMod N) (hc : ∀ J : Finset ι,
    (∑ i ∈ J, q i = 0 ↔ N ∣ J.card)) (h : CritFeasible q) : Fintype.card ι = N := by
  obtain ⟨hne, hU, hmin⟩ := h
  have hdvd : N ∣ Fintype.card ι := by rw [← Finset.card_univ]; exact (hc _).1 hU
  have hpos : 0 < Fintype.card ι := by rw [← Finset.card_univ]; exact Finset.card_pos.2 hne
  by_contra hne'
  have hlt : N < Fintype.card ι := lt_of_le_of_ne (Nat.le_of_dvd hpos hdvd) (Ne.symm hne')
  obtain ⟨J, -, hJ⟩ := Finset.exists_subset_card_eq (s := (Finset.univ : Finset ι)) (n := N)
    (by rw [Finset.card_univ]; exact hlt.le)
  apply hmin J (Finset.card_pos.1 (by omega)) (fun e => by rw [e, Finset.card_univ] at hJ; omega)
  exact (hc J).2 (hJ ▸ dvd_refl N)

/-- Proposition C.3 (classification). -/
theorem critFeasible_classify (hN : 2 ≤ N) (q : ι → ZMod N) (hq : ∀ i, q i = 1 ∨ q i = -1)
    (h : CritFeasible q) :
    (Fintype.card ι = 2 ∧ ∃ i j, i ≠ j ∧ q i = 1 ∧ q j = -1) ∨
    (Fintype.card ι = N ∧ ∀ i, q i = 1) ∨ (Fintype.card ι = N ∧ ∀ i, q i = -1) := by
  by_cases h1 : ∀ i, q i = 1
  · refine Or.inr (Or.inl ⟨card_of_const (by omega) 1 (fun J => ?_) h, h1⟩)
    rw [Finset.sum_congr rfl (fun i _ => h1 i), sum_const_one, ZMod.natCast_eq_zero_iff]
  by_cases h2 : ∀ i, q i = -1
  · refine Or.inr (Or.inr ⟨card_of_const (by omega) (-1) (fun J => ?_) h, h2⟩)
    rw [Finset.sum_congr rfl (fun i _ => h2 i), Finset.sum_neg_distrib, sum_const_one, neg_eq_zero,
      ZMod.natCast_eq_zero_iff]
  push Not at h1 h2
  obtain ⟨i, hi⟩ := h1; obtain ⟨j, hj⟩ := h2
  have hi' : q i = -1 := (hq i).resolve_left hi
  have hj' : q j = 1 := (hq j).resolve_right hj
  have hij : j ≠ i := fun e => hj (e ▸ hi')
  refine Or.inl ⟨?_, j, i, hij, hj', hi'⟩
  have hpair : Neutral q {j, i} := by
    simp only [Neutral]; rw [Finset.sum_pair hij, hj', hi', add_neg_cancel]
  by_contra hc
  apply h.2.2 {j, i} (Finset.insert_nonempty _ _) (fun e => hc ?_) hpair
  rw [← Finset.card_univ, ← e, Finset.card_pair hij]

theorem critFeasible_card_le (hN : 2 ≤ N) (q : ι → ZMod N) (hq : ∀ i, q i = 1 ∨ q i = -1)
    (h : CritFeasible q) : Fintype.card ι ≤ N := by
  rcases critFeasible_classify hN q hq h with ⟨h, -⟩ | ⟨h, -⟩ | ⟨h, -⟩ <;> omega

lemma one_ne_zero_zmod (hN : 2 ≤ N) : (1 : ZMod N) ≠ 0 := by
  haveI : Fact (1 < N) := ⟨by omega⟩
  exact one_ne_zero

theorem critFeasible_pair (hN : 2 ≤ N) (q : ι → ZMod N) (i j : ι) (hij : i ≠ j)
    (hcard : Fintype.card ι = 2) (hi : q i = 1) (hj : q j = -1) : CritFeasible q := by
  have huniv : (Finset.univ : Finset ι) = {i, j} :=
    (Finset.eq_univ_of_card _ (by rw [Finset.card_pair hij, hcard])).symm
  refine ⟨⟨i, Finset.mem_univ _⟩, ?_, ?_⟩
  · simp only [Neutral]; rw [huniv, Finset.sum_pair hij, hi, hj, add_neg_cancel]
  · intro J hJ hJu hn
    have hsub : J ⊆ {i, j} := huniv ▸ Finset.subset_univ J
    have hcardJ : J.card < 2 := by
      have := Finset.card_lt_card (Finset.ssubset_iff_subset_ne.2 ⟨Finset.subset_univ J, hJu⟩)
      rwa [Finset.card_univ, hcard] at this
    obtain ⟨a, rfl⟩ : ∃ a, J = {a} := Finset.card_eq_one.1 (by have := hJ.card_pos; omega)
    simp only [Neutral, Finset.sum_singleton] at hn
    rcases hq' : (Finset.mem_insert.1 (hsub (Finset.mem_singleton_self a))) with e | e
    · rw [e, hi] at hn; exact one_ne_zero_zmod hN hn
    · rw [Finset.mem_singleton.1 e, hj, neg_eq_zero] at hn; exact one_ne_zero_zmod hN hn

theorem critFeasible_const (hN : 1 ≤ N) (q : ι → ZMod N) (c : ZMod N) (hc : c = 1 ∨ c = -1)
    (hq : ∀ i, q i = c) (hcard : Fintype.card ι = N) : CritFeasible q := by
  have key : ∀ J : Finset ι, (∑ i ∈ J, q i = 0 ↔ N ∣ J.card) := fun J => by
    rw [Finset.sum_congr rfl (fun i _ => hq i)]
    rcases hc with rfl | rfl
    · rw [sum_const_one, ZMod.natCast_eq_zero_iff]
    · rw [Finset.sum_neg_distrib, sum_const_one, neg_eq_zero, ZMod.natCast_eq_zero_iff]
  refine ⟨Finset.card_pos.1 (by rw [Finset.card_univ]; omega), (key _).2 (by rw [Finset.card_univ, hcard]), ?_⟩
  intro J hJ hJu hn
  have h1 := hJ.card_pos
  have h2 : J.card < N := by
    have := Finset.card_lt_card (Finset.ssubset_iff_subset_ne.2 ⟨Finset.subset_univ J, hJu⟩)
    rwa [Finset.card_univ, hcard] at this
  exact absurd (Nat.le_of_dvd h1 ((key J).1 hn)) (by omega)

end Clusters

/-! ## C.4: exchange parity of three slots -/

section Exchange

/-- The three transpositions of `Fin 3`. -/
def T : Finset (Equiv.Perm (Fin 3)) := {Equiv.swap 0 1, Equiv.swap 0 2, Equiv.swap 1 2}

lemma braid : ∀ a ∈ T, ∀ b ∈ T, a ≠ b → a * b * a = b * a * b := by decide

lemma third : ∀ a ∈ T, ∀ b ∈ T, a ≠ b → ∀ c ∈ T, c = a ∨ c = b ∨ c = a * b * a := by decide

variable {V : Type} [AddCommGroup V] [Module ℂ V] (ρ : Representation ℂ (Equiv.Perm (Fin 3)) V)

/-- Joint eigenvectors of two distinct transpositions, with eigenvalues `±1`, have equal
    eigenvalues. -/
theorem exch_eigen_eq {a b : Equiv.Perm (Fin 3)} (ha : a ∈ T) (hb : b ∈ T) (hab : a ≠ b)
    {ψ : V} (hψ : ψ ≠ 0) {s t : ℂ} (hs : s = 1 ∨ s = -1) (ht : t = 1 ∨ t = -1)
    (hsa : ρ a ψ = s • ψ) (htb : ρ b ψ = t • ψ) : s = t := by
  have e1 : ρ (a * b * a) ψ = (s * t * s) • ψ := by
    simp only [map_mul, Module.End.mul_apply, hsa, htb, map_smul, smul_smul]
    congr 1; ring
  have e2 : ρ (b * a * b) ψ = (t * s * t) • ψ := by
    simp only [map_mul, Module.End.mul_apply, hsa, htb, map_smul, smul_smul]
    congr 1; ring
  rw [braid a ha b hb hab, e2] at e1
  have := smul_left_injective ℂ hψ e1
  rcases hs with rfl | rfl <;> rcases ht with rfl | rfl <;> first | rfl | (norm_num at this)

variable {D : Type} [Fintype D] [DecidableEq D]

/-- Achievable sets of constraints (copied from `NLemma.lean`). -/
def Achievable {X : Type} (σ : X → Finset D) (A : Finset D) : Prop := ∃ x, A ⊆ σ x

def IsNLemma {X : Type} (σ : X → Finset D) : Prop :=
  ¬ Achievable σ Finset.univ ∧ ∀ i : D, Achievable σ (Finset.univ.erase i)

/-- Constraint `d` asks slot exchange `τ d` to act by the sign `s d`; alternatives are nonzero
    vectors. -/
noncomputable def exchσ (τ : D → Equiv.Perm (Fin 3)) (s : D → ℂ) (ψ : {v : V // v ≠ 0}) :
    Finset D := by
  classical
  exact Finset.univ.filter fun d => ρ (τ d) ψ.1 = s d • ψ.1

omit [DecidableEq D] in
lemma mem_exchσ (τ : D → Equiv.Perm (Fin 3)) (s : D → ℂ) (ψ : {v : V // v ≠ 0}) (d : D) :
    d ∈ exchσ ρ τ s ψ ↔ ρ (τ d) ψ.1 = s d • ψ.1 := by
  classical
  unfold exchσ; simp

/-- Pairwise compatibility of exchange-parity constraints implies compatibility of all of them. -/
theorem exch_pairwise_all [Nonempty D] (τ : D → Equiv.Perm (Fin 3)) (hτ : ∀ d, τ d ∈ T)
    (s : D → ℂ) (hs : ∀ d, s d = 1 ∨ s d = -1)
    (hpair : ∀ d e, Achievable (exchσ ρ τ s) {d, e}) : Achievable (exchσ ρ τ s) Finset.univ := by
  -- all signs agree
  have hsame : ∀ d e, s d = s e := by
    intro d e
    obtain ⟨ψ, hψ⟩ := hpair d e
    have hd := (mem_exchσ ρ τ s ψ d).1 (hψ (by simp))
    have he := (mem_exchσ ρ τ s ψ e).1 (hψ (by simp))
    by_cases hde : τ d = τ e
    · rw [hde, he] at hd; exact (smul_left_injective ℂ ψ.2 hd).symm
    · exact exch_eigen_eq ρ (hτ d) (hτ e) hde ψ.2 (hs d) (hs e) hd he
  obtain ⟨d0⟩ := ‹Nonempty D›
  by_cases hall : ∀ d e, τ d = τ e
  · obtain ⟨ψ, hψ⟩ := hpair d0 d0
    have h0 := (mem_exchσ ρ τ s ψ d0).1 (hψ (by simp))
    refine ⟨ψ, fun d _ => (mem_exchσ ρ τ s ψ d).2 ?_⟩
    rw [hall d d0, h0, hsame d0 d]
  · push Not at hall
    obtain ⟨d, e, hde⟩ := hall
    obtain ⟨ψ, hψ⟩ := hpair d e
    have hd := (mem_exchσ ρ τ s ψ d).1 (hψ (by simp))
    have he := (mem_exchσ ρ τ s ψ e).1 (hψ (by simp))
    have hsq : s d * s d = 1 := by rcases hs d with h | h <;> rw [h] <;> norm_num
    refine ⟨ψ, fun c _ => (mem_exchσ ρ τ s ψ c).2 ?_⟩
    rcases third (τ d) (hτ d) (τ e) (hτ e) hde (τ c) (hτ c) with h | h | h
    · rw [h, hd, hsame d c]
    · rw [h, he, hsame e c]
    · rw [h]
      simp only [map_mul, Module.End.mul_apply, hd, he, map_smul, smul_smul]
      rw [← hsame d e, hsq, mul_one, hsame d c]

/-- Proposition C.4: no exchange-parity n-lemma with `n ≥ 3`. -/
theorem exch_not_nlemma (hD : 3 ≤ Fintype.card D) (τ : D → Equiv.Perm (Fin 3))
    (hτ : ∀ d, τ d ∈ T) (s : D → ℂ) (hs : ∀ d, s d = 1 ∨ s d = -1) :
    ¬ IsNLemma (exchσ ρ τ s) := by
  rintro ⟨h1, h2⟩
  have : Nonempty D := Fintype.card_pos_iff.1 (by omega)
  apply h1 (exch_pairwise_all ρ τ hτ s hs fun d e => ?_)
  -- `{d, e}` misses some third constraint
  obtain ⟨f, hf⟩ : ∃ f, f ∉ ({d, e} : Finset D) := by
    by_contra hc; push Not at hc
    have : Finset.univ ⊆ ({d, e} : Finset D) := fun x _ => hc x
    have := (Finset.card_le_card this).trans (Finset.card_le_two)
    rw [Finset.card_univ] at this; omega
  obtain ⟨ψ, hψ⟩ := h2 f
  exact ⟨ψ, fun x hx => hψ (Finset.mem_erase.2 ⟨fun e' => hf (e' ▸ hx), Finset.mem_univ _⟩)⟩

end Exchange

/-! ## C.5: the determinant bridge -/

theorem det_closure {n : Type} [Fintype n] [DecidableEq n] (Ψ : Matrix n n ℂ) :
    (Ψ * Ψᴴ).det = (Complex.normSq Ψ.det : ℂ) := by
  rw [Matrix.det_mul, Matrix.det_conjTranspose, Complex.star_def, Complex.mul_conj]

theorem det_diag_carrier_ne_zero_iff {n : Type} [Fintype n] [DecidableEq n] (δ : n → ℂ)
    (hδ : ∀ i, δ i = 0 ∨ δ i = 1) : (Matrix.diagonal δ).det ≠ 0 ↔ ∀ i, δ i = 1 := by
  rw [Matrix.det_diagonal, Finset.prod_ne_zero_iff]
  exact ⟨fun h i => (hδ i).resolve_left (h i (Finset.mem_univ _)),
    fun h i _ => by rw [h i]; exact one_ne_zero⟩

end Colour

#print axioms Colour.scalar_mem_SU
#print axioms Colour.no_singlet
#print axioms Colour.det_singlet
#print axioms Colour.det_singlet_ne_zero
#print axioms Colour.critFeasible_classify
#print axioms Colour.critFeasible_card_le
#print axioms Colour.critFeasible_pair
#print axioms Colour.critFeasible_const
#print axioms Colour.braid
#print axioms Colour.third
#print axioms Colour.exch_eigen_eq
#print axioms Colour.exch_pairwise_all
#print axioms Colour.exch_not_nlemma
#print axioms Colour.det_closure
#print axioms Colour.det_diag_carrier_ne_zero_iff
