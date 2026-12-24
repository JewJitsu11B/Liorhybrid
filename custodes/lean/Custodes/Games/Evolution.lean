import Custodes.Games.Normal
import Custodes.Matrix.Transport
import Mathlib.Algebra.BigOperators.Field

/-! # Evolutionary stability (family F2-evo, first part)

A symmetric game is one matrix `A`: `A a b` is what strategy `a` earns against `b`, for both players. A mixture `x` that a
large population plays is evolutionarily stable if no other mixture, played by a small group, can enter: it earns less
against `x`, or as much against `x` and less than `x` against itself.

* `checkESS_sound`: a certificate that passes proves this for `x`, against every **real** mixture. The certificate lists all
  best replies to `x` and shows by exact factors that the tangent matrix is positive definite.
* `checkNotESS_sound`: one named mixture that can enter proves that `x` is not stable. `x` may still be an equilibrium.
* `rps_no_ess`: rock, paper, scissors with equal win and loss has no stable mixture.
* `outside_ess`, `outside_no_certificate`: a stable strategy for which no certificate exists. The certificate is
  sufficient, not necessary: a missing certificate never means that a mixture is not stable.

Nothing is said about how a population moves, about several populations, or about where the payoffs come from.
-/

namespace Custodes.Games

open Finset Matrix

section Generic
variable {n : ℕ} {K : Type*} [Field K] [LinearOrder K] [IsStrictOrderedRing K]

/-- What a player who mixes by `x` earns on average against one who mixes by `y`; `A a b` is what `a` earns
against `b`. The same matrix serves both players: the game is symmetric. -/
def earn (A : Matrix (Fin n) (Fin n) K) (x y : Fin n → K) : K := x ⬝ᵥ A *ᵥ y

/-- `x` is evolutionarily stable: every other mixture earns less against `x`, or earns the same against `x` and
less than `x` against itself. -/
def IsESS (A : Matrix (Fin n) (Fin n) K) (x : Fin n → K) : Prop :=
  IsDist x ∧ ∀ y, IsDist y → y ≠ x →
    earn A y x < earn A x x ∨ (earn A y x = earn A x x ∧ earn A y y < earn A x y)

omit [IsStrictOrderedRing K] in
/-- A stable mixture is a best reply to itself. -/
theorem IsESS.best_reply {A : Matrix (Fin n) (Fin n) K} {x y : Fin n → K} (h : IsESS A x) (hy : IsDist y) :
    earn A y x ≤ earn A x x := by
  by_cases hne : y = x
  · rw [hne]
  · rcases h.2 y hy hne with h1 | h1
    · exact h1.le
    · exact h1.1.le

end Generic

variable {n m : ℕ}

/-- Minus the symmetric part of `A` in the directions `e (r i) - e o`. -/
def tangent (A : Matrix (Fin n) (Fin n) ℚ) (o : Fin n) (r : Fin m → Fin n) : Matrix (Fin m) (Fin m) ℚ :=
  of fun i j => -((A (r i) (r j) + A (r j) (r i)) - (A (r i) o + A o (r i)) - (A o (r j) + A (r j) o)
    + (A o o + A o o)) / 2

/-- `x` is a mixture; nothing earns more against it; the strategies that earn as much are exactly `o` and the `r i`;
and the tangent matrix is `L diag(d) Lᵀ` with `L` unit lower triangular and `d` positive. -/
def checkESS (A : Matrix (Fin n) (Fin n) ℚ) (x : Fin n → ℚ) (o : Fin n) (r : Fin m → Fin n)
    (L : Matrix (Fin m) (Fin m) ℚ) (dv : Fin m → ℚ) : Bool :=
  decide (IsDist x) && decide (∀ a, (A *ᵥ x) a ≤ earn A x x) &&
    decide (∀ a, (A *ᵥ x) a = earn A x x ↔ a = o ∨ ∃ i, r i = a) &&
    Custodes.Cert.checkLDL_Q (tangent A o r) L dv

/-- The entries of `A *ᵥ x` over the reals are those over the rationals. -/
theorem mulVec_cast (A : Matrix (Fin n) (Fin n) ℚ) (x : Fin n → ℚ) (a : Fin n) :
    (A.map (Rat.cast : ℚ → ℝ) *ᵥ fun a => (x a : ℝ)) a = ((A *ᵥ x) a : ℚ) := by
  simp [Matrix.mulVec, dotProduct]

/-- The average payoff over the reals is the one over the rationals. -/
theorem earn_cast (A : Matrix (Fin n) (Fin n) ℚ) (x y : Fin n → ℚ) :
    earn (A.map (Rat.cast : ℚ → ℝ)) (fun a => (x a : ℝ)) (fun a => (y a : ℝ)) = (earn A x y : ℚ) := by
  simp [earn, Matrix.mulVec, dotProduct]

/-- A certificate that passes shows that `x` is stable against every real mixture. If `y` earns as much against `x`, both
use only the listed strategies; `z = y - x` is then a combination of the directions `e (r i) - e o`, and
`earn x y - earn y y = -(z ⬝ᵥ A *ᵥ z)` is the positive quadratic form of the tangent matrix. The list `r` repeats nothing,
since the difference of two equal directions would give 0. -/
theorem checkESS_sound {A : Matrix (Fin n) (Fin n) ℚ} {x : Fin n → ℚ} {o : Fin n} {r : Fin m → Fin n}
    {L : Matrix (Fin m) (Fin m) ℚ} {dv : Fin m → ℚ} (h : checkESS A x o r L dv = true) :
    IsESS (A.map (Rat.cast : ℚ → ℝ)) fun a => (x a : ℝ) := by
  simp only [checkESS, Bool.and_eq_true, decide_eq_true_eq] at h
  obtain ⟨⟨⟨hx, hle⟩, hB⟩, hL⟩ := h
  have hP := Custodes.Cert.posDef_R hL
  set M : Matrix (Fin m) (Fin m) ℝ := (tangent A o r).map (Rat.cast : ℚ → ℝ) with hM
  have hinj : Function.Injective r := by
    intro i j hij
    by_contra hne
    have hz : M *ᵥ (Pi.single i 1 - Pi.single j 1) = 0 := by
      rw [Matrix.mulVec_sub, Matrix.mulVec_single_one, Matrix.mulVec_single_one]
      funext k
      simp [hM, tangent, Matrix.col, hij]
    have hv : (Pi.single i 1 - Pi.single j 1 : Fin m → ℝ) ≠ 0 := by
      intro hc
      have := congrFun hc i
      simp [hne] at this
    have := hP.dotProduct_mulVec_pos hv
    rw [hz] at this
    simp at this
  set X : Fin n → ℝ := fun a => (x a : ℝ) with hX
  set A' := A.map (Rat.cast : ℚ → ℝ) with hA'
  have e0 : ∀ a, (A' *ᵥ X) a = ((A *ᵥ x) a : ℚ) := mulVec_cast A x
  have ev : earn A' X X = (earn A x x : ℚ) := earn_cast A x x
  have k1 : IsDist X := isDist_cast x hx
  have k2 : ∀ a, (A' *ᵥ X) a ≤ earn A' X X := fun a => by rw [e0, ev]; exact Rat.cast_le.2 (hle a)
  have k3 : ∀ a, (A' *ᵥ X) a = earn A' X X → a = o ∨ ∃ i, r i = a := fun a ha => by
    rw [e0, ev] at ha; exact (hB a).1 (Rat.cast_injective ha)
  refine ⟨k1, fun y hy hne => ?_⟩
  have lin : ∀ u : Fin n → ℝ, earn A' u X = ∑ a, u a * (A' *ᵥ X) a := fun u => rfl
  have gap : ∀ u : Fin n → ℝ, IsDist u → ∑ a, u a * (earn A' X X - (A' *ᵥ X) a) = earn A' X X - earn A' u X := by
    intro u hu
    simp only [mul_sub, sum_sub_distrib]
    rw [← sum_mul, hu.2, one_mul, ← lin]
  have nn : ∀ u : Fin n → ℝ, IsDist u → ∀ a ∈ univ, 0 ≤ u a * (earn A' X X - (A' *ᵥ X) a) :=
    fun u hu a _ => mul_nonneg (hu.1 a) (sub_nonneg.2 (k2 a))
  have le1 : earn A' y X ≤ earn A' X X := by
    have := sum_nonneg (nn y hy)
    rw [gap y hy] at this; linarith
  rcases le1.lt_or_eq with hlt | heq
  · exact Or.inl hlt
  · refine Or.inr ⟨heq, ?_⟩
    have sup : ∀ u : Fin n → ℝ, IsDist u → earn A' u X = earn A' X X → ∀ a, u a ≠ 0 → a = o ∨ ∃ i, r i = a := by
      intro u hu he a ha
      have h0 := (sum_eq_zero_iff_of_nonneg (nn u hu)).1 (by rw [gap u hu, he, sub_self]) a (mem_univ a)
      rcases mul_eq_zero.1 h0 with h1 | h1
      · exact absurd h1 ha
      · exact k3 a (by linarith)
    let z : Fin n → ℝ := fun a => y a - X a
    have hzs : ∑ a, z a = 0 := by
      simp only [z, sum_sub_distrib]; rw [hy.2, k1.2]; ring
    have hz0 : ∀ a, a ≠ o → (∀ i, r i ≠ a) → z a = 0 := by
      intro a ha hr
      have p1 : y a = 0 := by
        by_contra hc
        rcases sup y hy heq a hc with h1 | ⟨i, hi⟩
        · exact ha h1
        · exact hr i hi
      have p2 : X a = 0 := by
        by_contra hc
        rcases sup X k1 rfl a hc with h1 | ⟨i, hi⟩
        · exact ha h1
        · exact hr i hi
      show y a - X a = 0
      rw [p1, p2]; ring
    have T : ∀ F : Fin n → ℝ, ∑ a, z a * F a = ∑ i, z (r i) * (F (r i) - F o) := by
      intro F
      have s1 : ∑ a, z a * F a = ∑ a, z a * (F a - F o) := by
        simp only [mul_sub, sum_sub_distrib]; rw [← sum_mul, hzs]; ring
      have s0 : ∑ a ∈ univ.image r, z a * (F a - F o) = ∑ i, z (r i) * (F (r i) - F o) :=
        sum_image (fun i _ j _ h => hinj h)
      rw [s1, ← s0]
      refine (sum_subset (subset_univ _) fun a _ ha => ?_).symm
      by_cases hao : a = o
      · rw [hao]; ring
      · rw [hz0 a hao (fun i hi => ha (mem_image.2 ⟨i, mem_univ i, hi⟩)), zero_mul]
    let N : Fin m → Fin m → ℝ := fun i j => A' (r i) (r j) - A' (r i) o - A' o (r j) + A' o o
    have Q1 : z ⬝ᵥ A' *ᵥ z = ∑ i, ∑ j, z (r i) * (z (r j) * N i j) := by
      have s2 : ∀ a, (A' *ᵥ z) a = ∑ j, z (r j) * (A' a (r j) - A' a o) := by
        intro a
        rw [← T (fun b => A' a b)]
        simp only [Matrix.mulVec, dotProduct]
        exact sum_congr rfl fun b _ => mul_comm _ _
      have s3 : z ⬝ᵥ A' *ᵥ z = ∑ a, z a * (A' *ᵥ z) a := rfl
      rw [s3, T]
      refine sum_congr rfl fun i _ => ?_
      rw [s2, s2, ← sum_sub_distrib, mul_sum]
      refine sum_congr rfl fun j _ => ?_
      simp only [N]; ring
    let w : Fin m → ℝ := fun i => z (r i)
    have Q2 : w ⬝ᵥ M *ᵥ w = -(z ⬝ᵥ A' *ᵥ z) := by
      have s4 : w ⬝ᵥ M *ᵥ w = ∑ i, ∑ j, w i * (w j * M i j) := by
        simp only [Matrix.mulVec, dotProduct, mul_sum]
        exact sum_congr rfl fun i _ => sum_congr rfl fun j _ => by ring
      have s5 : ∀ i j, M i j = -(N i j + N j i) / 2 := by
        intro i j
        simp only [hM, tangent, N, hA', Matrix.map_apply, Matrix.of_apply]; push_cast; ring
      have s6 : ∑ i, ∑ j, w i * (w j * N j i) = ∑ i, ∑ j, w i * (w j * N i j) := by
        rw [sum_comm]; exact sum_congr rfl fun i _ => sum_congr rfl fun j _ => by ring
      have s7 : ∑ i, ∑ j, w i * (w j * M i j) =
          -(∑ i, ∑ j, w i * (w j * N i j) + ∑ i, ∑ j, w i * (w j * N j i)) / 2 := by
        rw [← sum_add_distrib, neg_div, sum_div, ← sum_neg_distrib]
        refine sum_congr rfl fun i _ => ?_
        rw [← sum_add_distrib, sum_div, ← sum_neg_distrib]
        refine sum_congr rfl fun j _ => ?_
        rw [s5]; ring
      rw [s4, s7, s6, Q1]
      show -(∑ i, ∑ j, z (r i) * (z (r j) * N i j) + ∑ i, ∑ j, z (r i) * (z (r j) * N i j)) / 2 = _
      ring
    have hw : w ≠ 0 := by
      intro hc
      have c1 : ∀ i, z (r i) = 0 := fun i => congrFun hc i
      have c2 : ∀ a, a ≠ o → z a = 0 := by
        intro a ha
        by_cases he : ∃ i, r i = a
        · obtain ⟨i, rfl⟩ := he; exact c1 i
        · exact hz0 a ha (fun i hi => he ⟨i, hi⟩)
      have c3 : z o = 0 := by
        rw [← hzs]; exact (sum_eq_single o (fun a _ ha => c2 a ha) (fun h => absurd (mem_univ _) h)).symm
      apply hne
      funext a
      have c4 : y a - X a = 0 := by
        by_cases ha : a = o
        · rw [ha]; exact c3
        · exact c2 a ha
      linarith
    have pos := hP.dotProduct_mulVec_pos hw
    have pos' : 0 < w ⬝ᵥ M *ᵥ w := by simpa using pos
    rw [Q2] at pos'
    have f1 : z ⬝ᵥ A' *ᵥ z = earn A' y y - earn A' X y - earn A' y X + earn A' X X := by
      have e1 : z = y - X := rfl
      rw [e1]; simp only [earn, Matrix.mulVec_sub, dotProduct_sub, sub_dotProduct]; ring
    rw [f1, heq] at pos'
    linarith

/-- `x` and `y` are two different mixtures, and `y` earns more against `x`, or as much against `x` and at least as much
against `y`. -/
def checkNotESS (A : Matrix (Fin n) (Fin n) ℚ) (x y : Fin n → ℚ) : Bool :=
  decide (IsDist x) && decide (IsDist y) && decide (y ≠ x) &&
    decide (earn A x x < earn A y x ∨ (earn A y x = earn A x x ∧ earn A x y ≤ earn A y y))

/-- A certificate that passes shows that `x` is a mixture and not stable. -/
theorem checkNotESS_sound {A : Matrix (Fin n) (Fin n) ℚ} {x y : Fin n → ℚ} (h : checkNotESS A x y = true) :
    IsDist (fun a => (x a : ℝ)) ∧ ¬ IsESS (A.map (Rat.cast : ℚ → ℝ)) fun a => (x a : ℝ) := by
  simp only [checkNotESS, Bool.and_eq_true, decide_eq_true_eq] at h
  obtain ⟨⟨⟨hx, hy⟩, hne⟩, hr⟩ := h
  refine ⟨isDist_cast x hx, fun hs => ?_⟩
  have hne' : (fun a => (y a : ℝ)) ≠ fun a => (x a : ℝ) := by
    intro hc; apply hne; funext a; exact_mod_cast congrFun hc a
  have h1 := hs.2 _ (isDist_cast y hy) hne'
  simp only [earn_cast] at h1
  norm_cast at h1
  rcases hr with h2 | ⟨h2, h3⟩ <;> rcases h1 with h4 | ⟨h4, h5⟩ <;> linarith

/-- Rock, paper, scissors with win 1 and loss 1 has no stable mixture at all. -/
def rps : Matrix (Fin 3) (Fin 3) ℚ := !![0, -1, 1; 1, 0, -1; -1, 1, 0]

theorem rps_no_ess : ∀ x : Fin 3 → ℝ, ¬ IsESS (rps.map (Rat.cast : ℚ → ℝ)) x := by
  intro x hx
  have hd := hx.1
  have hs := hd.2
  rw [Fin.sum_univ_three] at hs
  have E : ∀ a b : Fin 3 → ℝ, earn (rps.map (Rat.cast : ℚ → ℝ)) a b =
      a 0 * (-b 1 + b 2) + a 1 * (b 0 - b 2) + a 2 * (-b 0 + b 1) := by
    intro a b; simp [earn, rps, Matrix.mulVec, dotProduct, Fin.sum_univ_three]; ring_nf; simp
  by_cases hu : x = ![1/3, 1/3, 1/3]
  · have hy : IsDist (![1, 0, 0] : Fin 3 → ℝ) := by
      constructor
      · intro a; fin_cases a <;> norm_num
      · simp [Fin.sum_univ_three]
    have hne : (![1, 0, 0] : Fin 3 → ℝ) ≠ x := by
      rw [hu]; intro hc; have := congrFun hc 1; norm_num at this
    rcases hx.2 _ hy hne with h | ⟨_, h⟩
    · rw [hu, E, E] at h; simp only [Matrix.cons_val] at h; norm_num at h
    · rw [hu, E, E] at h; simp only [Matrix.cons_val] at h; norm_num at h
  · have hy : IsDist (![1/3, 1/3, 1/3] : Fin 3 → ℝ) := by
      constructor
      · intro a; fin_cases a <;> norm_num
      · simp [Fin.sum_univ_three]; norm_num
    have a1 : earn (rps.map (Rat.cast : ℚ → ℝ)) ![1/3, 1/3, 1/3] x = earn (rps.map (Rat.cast : ℚ → ℝ)) x x := by
      rw [E, E]; simp only [Matrix.cons_val]; ring
    have a2 : earn (rps.map (Rat.cast : ℚ → ℝ)) ![1/3, 1/3, 1/3] ![1/3, 1/3, 1/3] =
        earn (rps.map (Rat.cast : ℚ → ℝ)) x ![1/3, 1/3, 1/3] := by
      rw [E, E]; simp only [Matrix.cons_val]; ring
    rcases hx.2 _ hy (Ne.symm hu) with h | ⟨_, h⟩
    · rw [a1] at h; exact lt_irrefl _ h
    · rw [a2] at h; exact lt_irrefl _ h

/-- A stable strategy for which no certificate of this kind exists: strategy 0 has to be named first and the other two best
replies after it, and with that list no factors pass. -/
def outside : Matrix (Fin 3) (Fin 3) ℚ := !![0, 0, 0; 0, -1, -2; 0, -2, -1]

theorem outside_ess : IsESS (outside.map (Rat.cast : ℚ → ℝ)) ![1, 0, 0] := by
  constructor
  · constructor
    · intro a; fin_cases a <;> norm_num
    · simp [Fin.sum_univ_three]
  · intro y hy hne
    right
    have h0 := hy.1 0
    have h1 := hy.1 1
    have h2 := hy.1 2
    have hs := hy.2
    rw [Fin.sum_univ_three] at hs
    have e1 : earn (outside.map (Rat.cast : ℚ → ℝ)) y ![1, 0, 0] = 0 := by
      simp [earn, outside, Matrix.mulVec, dotProduct, Fin.sum_univ_three]
    have e2 : earn (outside.map (Rat.cast : ℚ → ℝ)) ![1, 0, 0] ![1, 0, 0] = 0 := by
      simp [earn, outside, Matrix.mulVec, dotProduct, Fin.sum_univ_three]
    have e3 : earn (outside.map (Rat.cast : ℚ → ℝ)) ![1, 0, 0] y = 0 := by
      simp [earn, outside, Matrix.mulVec, dotProduct, Fin.sum_univ_three]
    have e4 : earn (outside.map (Rat.cast : ℚ → ℝ)) y y = -(y 1 ^ 2 + 4 * (y 1 * y 2) + y 2 ^ 2) := by
      simp [earn, outside, Matrix.mulVec, dotProduct, Fin.sum_univ_three]; ring
    refine ⟨by rw [e1, e2], ?_⟩
    rw [e3, e4]
    have hp : 0 < y 1 + y 2 := by
      rcases lt_or_eq_of_le (add_nonneg h1 h2) with h | h
      · exact h
      · exfalso; apply hne
        have a1 : y 1 = 0 := by linarith
        have a2 : y 2 = 0 := by linarith
        have a0 : y 0 = 1 := by linarith
        funext a; fin_cases a <;> simp [a0, a1, a2]
    nlinarith [mul_nonneg h1 h2, mul_pos hp hp]

/-- With the strategies 1 and 2 as directions the tangent matrix is `!![1, 2; 2, 1]`, and `(1, -1)` gives -2. -/
theorem outside_not_posDef : ¬ ((tangent outside 0 ![1, 2]).map (Rat.cast : ℚ → ℝ)).PosDef := by
  intro h
  have h1 := h.dotProduct_mulVec_pos (x := ![1, -1]) (by intro hc; have := congrFun hc 0; simp at this)
  have e : tangent outside 0 ![1, 2] = !![1, 2; 2, 1] := by decide +kernel
  rw [e] at h1
  norm_num [Matrix.mulVec, dotProduct, Fin.sum_univ_two] at h1

/-- No factors pass for the full list of its best replies. -/
theorem outside_no_certificate : ∀ L dv, checkESS outside ![1, 0, 0] 0 ![1, 2] L dv = false := by
  intro L dv
  by_contra hc
  simp only [Bool.not_eq_false, checkESS, Bool.and_eq_true] at hc
  exact outside_not_posDef (Custodes.Cert.posDef_R hc.2)

end Custodes.Games
