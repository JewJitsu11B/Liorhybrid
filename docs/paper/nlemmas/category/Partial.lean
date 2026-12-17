import Mathlib

/-!
# Partial (continuous) trilemma: resolution preorder on the budget polytope `P`
and on the union-of-three-faces set `Q`.
Resolution moves raise one coordinate (monotone axis-parallel segment) and must stay in the set;
since both sets are down-closed inside the cube, a segment stays in the set iff its endpoint does,
so the discrete step relation `RStep` models monotone PL axis-parallel paths exactly.
-/

namespace TrilemmaPartial

noncomputable section

abbrev V := Fin 3 → ℝ

def tot (x : V) : ℝ := x 0 + x 1 + x 2
def Box (x : V) : Prop := ∀ i, 0 ≤ x i ∧ x i ≤ 1
def Pset : Set V := {x | Box x ∧ tot x ≤ 2}
def Qset : Set V := {x | Box x ∧ (x 0 = 0 ∨ x 1 = 0 ∨ x 2 = 0)}

def DownClosed (A : Set V) : Prop := ∀ x y, y ∈ A → Box x → x ≤ y → x ∈ A

theorem le_iff (x y : V) : x ≤ y ↔ x 0 ≤ y 0 ∧ x 1 ≤ y 1 ∧ x 2 ≤ y 2 := by
  constructor
  · intro h; exact ⟨h 0, h 1, h 2⟩
  · rintro ⟨a, b, c⟩ i; fin_cases i <;> assumption

theorem P_down : DownClosed Pset := by
  intro x y hy hx hxy
  obtain ⟨-, hy2⟩ := hy
  rw [le_iff] at hxy
  exact ⟨hx, by unfold tot at *; linarith [hxy.1, hxy.2.1, hxy.2.2]⟩

theorem Q_down : DownClosed Qset := by
  intro x y hy hx hxy
  obtain ⟨-, hy2⟩ := hy
  refine ⟨hx, ?_⟩
  rcases hy2 with h | h | h
  · left; linarith [hxy 0, (hx 0).1]
  · right; left; linarith [hxy 1, (hx 1).1]
  · right; right; linarith [hxy 2, (hx 2).1]

/-- one resolution step: raise coordinate `i` (others fixed), staying inside `A`. -/
def RStep (A : Set V) (x y : V) : Prop :=
  x ∈ A ∧ y ∈ A ∧ ∃ i, x i ≤ y i ∧ ∀ j, j ≠ i → y j = x j

def RReach (A : Set V) : V → V → Prop := Relation.ReflTransGen (RStep A)

theorem step_le {A : Set V} {x y : V} (h : RStep A x y) : x ≤ y := by
  obtain ⟨-, -, i, hi, hj⟩ := h
  intro j
  by_cases hji : j = i
  · subst hji; exact hi
  · exact (hj j hji).ge

/-- **Resolution preorder = product order restricted to A** (for any down-closed A). -/
theorem reach_iff_le (A : Set V) (hA : DownClosed A) (x y : V) (hx : x ∈ A) (hy : y ∈ A)
    (hxb : Box x) (hyb : Box y) : RReach A x y ↔ x ≤ y := by
  constructor
  · intro h
    clear hy hyb hx hxb
    induction h with
    | refl => exact le_rfl
    | tail _ hs ih => exact ih.trans (step_le hs)
  · intro hxy
    have hl := (le_iff x y).mp hxy
    let z1 : V := ![y 0, x 1, x 2]
    let z2 : V := ![y 0, y 1, x 2]
    have hz1 : z1 ≤ y := (le_iff _ _).mpr ⟨le_rfl, hl.2.1, hl.2.2⟩
    have hz2 : z2 ≤ y := (le_iff _ _).mpr ⟨le_rfl, le_rfl, hl.2.2⟩
    have bz1 : Box z1 := by
      intro i; fin_cases i
      · exact hyb 0
      · exact hxb 1
      · exact hxb 2
    have bz2 : Box z2 := by
      intro i; fin_cases i
      · exact hyb 0
      · exact hyb 1
      · exact hxb 2
    have mz1 := hA _ _ hy bz1 hz1
    have mz2 := hA _ _ hy bz2 hz2
    have s1 : RStep A x z1 := ⟨hx, mz1, 0, hl.1, by
      intro j hj; fin_cases j
      · exact absurd rfl hj
      · rfl
      · rfl⟩
    have s2 : RStep A z1 z2 := ⟨mz1, mz2, 1, hl.2.1, by
      intro j hj; fin_cases j
      · rfl
      · exact absurd rfl hj
      · rfl⟩
    have hy' : y = ![y 0, y 1, y 2] := by
      funext i; fin_cases i <;> rfl
    have s3 : RStep A z2 y := ⟨mz2, hy, 2, by simpa [z2] using hl.2.2, by
      intro j hj; fin_cases j
      · rfl
      · rfl
      · exact absurd rfl hj⟩
    exact (Relation.ReflTransGen.single s1).tail s2 |>.tail s3

/-! ## Maximal elements of P: exactly the face tot = 2 -/

theorem tot_update (x : V) (i : Fin 3) (v : ℝ) :
    tot (Function.update x i v) = tot x + (v - x i) := by
  fin_cases i <;> simp [tot] <;> ring

theorem P_maximal_iff (x : V) : Maximal (· ∈ Pset) x ↔ x ∈ Pset ∧ tot x = 2 := by
  constructor
  · intro hm
    refine ⟨hm.1, ?_⟩
    obtain ⟨hb, ht⟩ := hm.1
    by_contra hne
    have hlt : tot x < 2 := lt_of_le_of_ne ht hne
    have : ∃ i, x i < 1 := by
      by_contra hall
      push Not at hall
      unfold tot at hlt; linarith [hall 0, hall 1, hall 2]
    obtain ⟨i, hi⟩ := this
    set t := min (1 - x i) (2 - tot x) with ht_def
    have tpos : 0 < t := lt_min (by linarith) (by linarith)
    let y := Function.update x i (x i + t)
    have hyb : Box y := by
      intro j
      by_cases hj : j = i
      · subst hj
        simp only [y, Function.update_self]
        exact ⟨by linarith [(hb j).1], by linarith [min_le_left (1 - x j) (2 - tot x)]⟩
      · simp only [y, Function.update_of_ne hj]; exact hb j
    have hyt : tot y ≤ 2 := by
      simp only [y, tot_update]; linarith [min_le_right (1 - x i) (2 - tot x)]
    have hxy : x ≤ y := by
      intro j
      by_cases hj : j = i
      · subst hj; simp [y]; linarith
      · simp [y, Function.update_of_ne hj]
    have := hm.2 ⟨hyb, hyt⟩ hxy (i := i)
    simp [y] at this; linarith
  · rintro ⟨hx, h2⟩
    refine ⟨hx, fun y hy hxy => ?_⟩
    have hl := (le_iff x y).mp hxy
    obtain ⟨-, hyt⟩ := hy
    unfold tot at h2 hyt
    exact (le_iff y x).mpr ⟨by linarith, by linarith, by linarith⟩

def bary : V := ![2/3, 2/3, 2/3]

theorem bary_maximal : Maximal (· ∈ Pset) bary := by
  rw [P_maximal_iff]
  refine ⟨⟨?_, ?_⟩, ?_⟩
  · intro i; fin_cases i <;> norm_num [bary]
  · norm_num [tot, bary]
  · norm_num [tot, bary]

def r1 : V := ![0, 1, 1]
def r2 : V := ![1, 0, 1]
def r3 : V := ![1, 1, 0]

theorem rows_maximal_P : Maximal (· ∈ Pset) r1 ∧ Maximal (· ∈ Pset) r2 ∧ Maximal (· ∈ Pset) r3 := by
  refine ⟨?_, ?_, ?_⟩ <;> rw [P_maximal_iff] <;> refine ⟨⟨?_, ?_⟩, ?_⟩ <;>
    first
    | (intro i; fin_cases i <;> norm_num [r1, r2, r3])
    | norm_num [tot, r1, r2, r3]

/-- no terminal object (greatest element) in P; in fact r1, r2 have no common upper bound. -/
theorem rows_no_upper_bound (A : Set V) (hA : A ⊆ Pset) :
    ¬ ∃ u ∈ A, r1 ≤ u ∧ r2 ≤ u := by
  rintro ⟨u, hu, h1, h2⟩
  obtain ⟨-, ht⟩ := hA hu
  have a := h1 1; have b := h1 2; have c := h2 0
  simp [r1, r2] at a b c
  unfold tot at ht; linarith

theorem P_no_top : ¬ ∃ t ∈ Pset, ∀ x ∈ Pset, x ≤ t := by
  rintro ⟨t, ht, h⟩
  exact rows_no_upper_bound Pset le_rfl
    ⟨t, ht, h r1 (rows_maximal_P.1.1), h r2 (rows_maximal_P.2.1.1)⟩

/-! ## Joins: in any down-closed A, x,y have an upper bound in A iff x ⊔ y ∈ A,
and then x ⊔ y is their join in A. -/

theorem box_sup {x y : V} (hx : Box x) (hy : Box y) : Box (x ⊔ y) := by
  intro i
  simp only [Pi.sup_apply]
  exact ⟨le_sup_of_le_left (hx i).1, sup_le (hx i).2 (hy i).2⟩

theorem join_iff (A : Set V) (hA : DownClosed A) (hAb : ∀ z ∈ A, Box z) (x y : V)
    (hx : x ∈ A) (hy : y ∈ A) :
    (∃ u ∈ A, x ≤ u ∧ y ≤ u) ↔ x ⊔ y ∈ A := by
  constructor
  · rintro ⟨u, hu, h1, h2⟩
    exact hA _ _ hu (box_sup (hAb x hx) (hAb y hy)) (sup_le h1 h2)
  · intro h; exact ⟨_, h, le_sup_left, le_sup_right⟩

/-- when it exists in A, x ⊔ y is the least upper bound of x, y inside A (the join in A). -/
theorem join_isLeast (A : Set V) (x y : V) (h : x ⊔ y ∈ A) :
    IsLeast {z | z ∈ A ∧ x ≤ z ∧ y ≤ z} (x ⊔ y) :=
  ⟨⟨h, le_sup_left, le_sup_right⟩, fun _ ⟨_, h1, h2⟩ => sup_le h1 h2⟩

/-! ## Q: union of three faces -/

theorem Q_maximal_iff (x : V) : Maximal (· ∈ Qset) x ↔ x = r1 ∨ x = r2 ∨ x = r3 := by
  have r1Q : r1 ∈ Qset := ⟨by intro i; fin_cases i <;> norm_num [r1], by norm_num [r1]⟩
  have r2Q : r2 ∈ Qset := ⟨by intro i; fin_cases i <;> norm_num [r2], by norm_num [r2]⟩
  have r3Q : r3 ∈ Qset := ⟨by intro i; fin_cases i <;> norm_num [r3], by norm_num [r3]⟩
  constructor
  · intro hm
    obtain ⟨hb, hz⟩ := hm.1
    have ext3 : ∀ a b : V, a ≤ b → b ≤ a → a = b := fun a b h1 h2 => le_antisymm h1 h2
    rcases hz with h | h | h
    · left
      have hle : x ≤ r1 := (le_iff _ _).mpr ⟨by simp [r1, h], by simp [r1, (hb 1).2],
        by simp [r1, (hb 2).2]⟩
      exact ext3 _ _ hle (hm.2 r1Q hle)
    · right; left
      have hle : x ≤ r2 := (le_iff _ _).mpr ⟨by simp [r2, (hb 0).2], by simp [r2, h],
        by simp [r2, (hb 2).2]⟩
      exact ext3 _ _ hle (hm.2 r2Q hle)
    · right; right
      have hle : x ≤ r3 := (le_iff _ _).mpr ⟨by simp [r3, (hb 0).2], by simp [r3, (hb 1).2],
        by simp [r3, h]⟩
      exact ext3 _ _ hle (hm.2 r3Q hle)
  · rintro (rfl | rfl | rfl)
    · refine ⟨r1Q, fun y ⟨hb, hz⟩ hle => ?_⟩
      have a := hle 1; have b := hle 2
      simp [r1] at a b
      rw [le_iff]; simp only [r1]
      refine ⟨?_, by simp [(hb 1).2], by simp [(hb 2).2]⟩
      rcases hz with h | h | h
      · simp [h]
      · linarith
      · linarith
    · refine ⟨r2Q, fun y ⟨hb, hz⟩ hle => ?_⟩
      have a := hle 0; have b := hle 2
      simp [r2] at a b
      rw [le_iff]; simp only [r2]
      refine ⟨by simp [(hb 0).2], ?_, by simp [(hb 2).2]⟩
      rcases hz with h | h | h
      · linarith
      · simp [h]
      · linarith
    · refine ⟨r3Q, fun y ⟨hb, hz⟩ hle => ?_⟩
      have a := hle 0; have b := hle 1
      simp [r3] at a b
      rw [le_iff]; simp only [r3]
      refine ⟨by simp [(hb 0).2], by simp [(hb 1).2], ?_⟩
      rcases hz with h | h | h
      · linarith
      · linarith
      · simp [h]

theorem bary_not_in_Q : bary ∉ Qset := by
  rintro ⟨-, h | h | h⟩ <;> norm_num [bary] at h

/-- Q is not convex: the midpoint of rows r1, r2 lies outside Q (but inside P). -/
theorem Q_not_convex : ¬ Convex ℝ Qset := by
  intro hc
  have r1Q : r1 ∈ Qset := ⟨by intro i; fin_cases i <;> norm_num [r1], by norm_num [r1]⟩
  have r2Q : r2 ∈ Qset := ⟨by intro i; fin_cases i <;> norm_num [r2], by norm_num [r2]⟩
  have := hc r1Q r2Q (by norm_num : (0:ℝ) ≤ 1/2) (by norm_num : (0:ℝ) ≤ 1/2) (by norm_num)
  obtain ⟨-, h | h | h⟩ := this <;> norm_num [r1, r2] at h

/-- P has strictly more joins than Q: x=(½,½,0), y=(0,½,½) have join (½,½,½) in P, none in Q. -/
theorem join_P_not_Q :
    let x : V := ![1/2, 1/2, 0]
    let y : V := ![0, 1/2, 1/2]
    x ∈ Qset ∧ y ∈ Qset ∧ x ⊔ y ∈ Pset ∧ ¬ ∃ u ∈ Qset, x ≤ u ∧ y ≤ u := by
  intro x y
  have hxy : x ⊔ y = ![1/2, 1/2, 1/2] := by
    funext i; fin_cases i <;> norm_num [x, y]
  refine ⟨⟨by intro i; fin_cases i <;> norm_num [x], by norm_num [x]⟩,
          ⟨by intro i; fin_cases i <;> norm_num [y], by norm_num [y]⟩, ?_, ?_⟩
  · rw [hxy]; exact ⟨by intro i; fin_cases i <;> norm_num, by norm_num [tot]⟩
  · rintro ⟨u, ⟨-, hz⟩, h1, h2⟩
    have a := h1 0; have b := h1 1; have c := h2 2
    simp [x, y] at a b c
    rcases hz with h | h | h <;> linarith

end

end TrilemmaPartial

#print axioms TrilemmaPartial.reach_iff_le
#print axioms TrilemmaPartial.P_maximal_iff
#print axioms TrilemmaPartial.bary_maximal
#print axioms TrilemmaPartial.rows_maximal_P
#print axioms TrilemmaPartial.rows_no_upper_bound
#print axioms TrilemmaPartial.P_no_top
#print axioms TrilemmaPartial.join_iff
#print axioms TrilemmaPartial.join_isLeast
#print axioms TrilemmaPartial.Q_maximal_iff
#print axioms TrilemmaPartial.bary_not_in_Q
#print axioms TrilemmaPartial.Q_not_convex
#print axioms TrilemmaPartial.join_P_not_Q
#print axioms TrilemmaPartial.P_down
#print axioms TrilemmaPartial.Q_down
