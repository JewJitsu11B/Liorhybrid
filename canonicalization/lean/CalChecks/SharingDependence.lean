/-
Dependence, selection and interference, for docs/papers/gaza_information_asymmetry.
Clause index.
  D1  n groups whose glow values and whose cost values are the same increasing list x.  Only the pairing σ
      (the empirical copula) is free.  The number with glow ≥ cost can be every j in 1..n:       pairing_range
      and is never 0:                                                                          pairing_pos
  D2  bounds on the share with both of two traits, given each share; all attained:             overlap_bounds, overlap_attained
  D3  the odds ratio of two traits among sharers is the population odds ratio times
      (s11 s00)/(s10 s01), with s the sharing rates:                                           selected_odds
      with independence in the population, only the second factor is left:                      selected_odds_indep
  D4  within one market credibility is common, so arms do not differ in it, while switching
      all N sharers changes it by N δ / a:                                                     interference
-/
import Mathlib

namespace SharingDependence

open Finset

/-- (D1) Every count from 1 to n is reached by some pairing of the same two lists. -/
theorem pairing_range {n : ℕ} (x : Fin n → ℝ) (hx : StrictMono x) (j : ℕ) (h1 : 1 ≤ j) (hn : j ≤ n) :
    ∃ σ : Equiv.Perm (Fin n), (univ.filter (fun i => x (σ i) ≤ x i)).card = j := by
  have : NeZero n := ⟨by omega⟩
  refine ⟨Equiv.addRight (Fin.ofNat n j), ?_⟩
  have key : ∀ i : Fin n, x ((Equiv.addRight (Fin.ofNat n j)) i) ≤ x i ↔ n - j ≤ i.val := by
    intro i
    rw [hx.le_iff_le, Fin.le_def]
    have hi := i.isLt
    have e : ((Equiv.addRight (Fin.ofNat n j)) i).val = (i.val + j) % n := by
      simp [Fin.val_add, Fin.ofNat]
    rw [e]
    by_cases hc : i.val + j < n
    · rw [Nat.mod_eq_of_lt hc]; omega
    · have : (i.val + j) % n = i.val + j - n := by
        rw [Nat.mod_eq_sub_mod (by omega)]
        by_cases hz : i.val + j - n < n
        · exact Nat.mod_eq_of_lt hz
        · omega
      rw [this]; omega
  simp only [key]
  have himg : (univ.filter (fun i : Fin n => n - j ≤ i.val)).map Fin.valEmbedding = Finset.Ico (n - j) n := by
    ext k
    simp only [mem_map, mem_filter, mem_univ, true_and, Fin.valEmbedding_apply, mem_Ico]
    constructor
    · rintro ⟨i, hi, rfl⟩; exact ⟨hi, i.isLt⟩
    · rintro ⟨h, hk⟩; exact ⟨⟨k, hk⟩, h, rfl⟩
  rw [← Finset.card_map Fin.valEmbedding, himg, Nat.card_Ico]
  omega

/-- (D1) No pairing gives 0. -/
theorem pairing_pos {n : ℕ} (hn : 0 < n) (x : Fin n → ℝ) (σ : Equiv.Perm (Fin n)) :
    0 < (univ.filter (fun i => x (σ i) ≤ x i)).card := by
  rw [Finset.card_pos]
  by_contra h
  rw [Finset.not_nonempty_iff_eq_empty, Finset.filter_eq_empty_iff] at h
  have : Nonempty (Fin n) := ⟨⟨0, hn⟩⟩
  have hlt : ∑ i, x i < ∑ i, x (σ i) :=
    Finset.sum_lt_sum_of_nonempty univ_nonempty (fun i hi => not_le.mp (h hi))
  rw [Equiv.sum_comp σ x] at hlt
  exact lt_irrefl _ hlt

/-- (D2) p11 is the share with both traits. -/
theorem overlap_bounds (p11 p10 p01 p00 : ℝ) (h11 : 0 ≤ p11) (h10 : 0 ≤ p10) (h01 : 0 ≤ p01) (h00 : 0 ≤ p00)
    (hs : p11 + p10 + p01 + p00 = 1) :
    max 0 ((p11 + p10) + (p11 + p01) - 1) ≤ p11 ∧ p11 ≤ min (p11 + p10) (p11 + p01) :=
  ⟨max_le h11 (by linarith), le_min (by linarith) (by linarith)⟩

/-- (D2) Every value between the bounds is possible. -/
theorem overlap_attained (p q x : ℝ) (h1 : max 0 (p + q - 1) ≤ x) (h2 : x ≤ min p q) :
    ∃ p11 p10 p01 p00 : ℝ, 0 ≤ p11 ∧ 0 ≤ p10 ∧ 0 ≤ p01 ∧ 0 ≤ p00 ∧ p11 + p10 + p01 + p00 = 1 ∧
      p11 + p10 = p ∧ p11 + p01 = q ∧ p11 = x := by
  have a1 := le_trans (le_max_left 0 (p + q - 1)) h1
  have a2 := le_trans (le_max_right 0 (p + q - 1)) h1
  have a3 := le_trans h2 (min_le_left p q)
  have a4 := le_trans h2 (min_le_right p q)
  exact ⟨x, p - x, q - x, 1 - p - q + x, a1, by linarith, by linarith, by linarith, by ring, by ring, by ring, rfl⟩

/-- (D3) Odds ratio among sharers. -/
theorem selected_odds (p11 p10 p01 p00 s11 s10 s01 s00 : ℝ) (hp10 : p10 ≠ 0) (hp01 : p01 ≠ 0)
    (hs10 : s10 ≠ 0) (hs01 : s01 ≠ 0) :
    (p11 * s11) * (p00 * s00) / ((p10 * s10) * (p01 * s01))
      = (p11 * p00 / (p10 * p01)) * (s11 * s00 / (s10 * s01)) := by
  field_simp

/-- (D3) Independent traits with shares p and q. -/
theorem selected_odds_indep (p q s11 s10 s01 s00 : ℝ) (hp : p ∈ Set.Ioo (0:ℝ) 1) (hq : q ∈ Set.Ioo (0:ℝ) 1)
    (hs10 : 0 < s10) (hs01 : 0 < s01) :
    (p * q * s11) * ((1 - p) * (1 - q) * s00) / ((p * (1 - q) * s10) * ((1 - p) * q * s01))
        = s11 * s00 / (s10 * s01) ∧
      ((p * q * s11) * ((1 - p) * (1 - q) * s00) / ((p * (1 - q) * s10) * ((1 - p) * q * s01)) < 1
        ↔ s11 * s00 < s10 * s01) := by
  have a1 : p ≠ 0 := hp.1.ne'
  have a2 : q ≠ 0 := hq.1.ne'
  have a3 : 1 - p ≠ 0 := (sub_pos.2 hp.2).ne'
  have a4 : 1 - q ≠ 0 := (sub_pos.2 hq.2).ne'
  have e : (p * q * s11) * ((1 - p) * (1 - q) * s00) / ((p * (1 - q) * s10) * ((1 - p) * q * s01))
        = s11 * s00 / (s10 * s01) := by
    have := hs10.ne'
    have := hs01.ne'
    field_simp
  exact ⟨e, by rw [e, div_lt_one (mul_pos hs10 hs01)]⟩

/-- (D4) Credibility as a function of the number `k` of unchecked sharers. -/
noncomputable def cred (a m δ : ℝ) (k : ℕ) : ℝ := 1 - (m + δ * k) / a

/-- (D4) Every player sees the same credibility, so the difference between the mean over any treated group `T`
and the mean over any control group `U` is 0; treating all N instead of none changes it by N δ / a. -/
theorem interference {N : ℕ} (a m δ : ℝ) (k : ℕ) (T U : Finset (Fin N)) (hT : T.Nonempty) (hU : U.Nonempty) :
    (∑ _i ∈ T, cred a m δ k) / T.card - (∑ _i ∈ U, cred a m δ k) / U.card = 0 ∧
      cred a m δ 0 - cred a m δ N = N * δ / a := by
  have t : (T.card : ℝ) ≠ 0 := by exact_mod_cast hT.card_pos.ne'
  have u : (U.card : ℝ) ≠ 0 := by exact_mod_cast hU.card_pos.ne'
  constructor
  · rw [Finset.sum_const, Finset.sum_const, nsmul_eq_mul, nsmul_eq_mul, mul_div_cancel_left₀ _ t,
      mul_div_cancel_left₀ _ u, sub_self]
  · unfold cred
    push_cast
    ring

end SharingDependence

#print axioms SharingDependence.pairing_range
#print axioms SharingDependence.pairing_pos
#print axioms SharingDependence.overlap_bounds
#print axioms SharingDependence.overlap_attained
#print axioms SharingDependence.selected_odds
#print axioms SharingDependence.selected_odds_indep
#print axioms SharingDependence.interference
