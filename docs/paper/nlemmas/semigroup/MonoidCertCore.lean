import Mathlib

/-!
# Certificate framework for the Table 2 monoid invariants

This file is the hand-written, regime-independent part. `gen_certificates.py` inlines it
verbatim (everything after `import Mathlib`) into each generated `MonoidCounts*.lean`,
because files under `docs/` are not part of a Lake library and cannot import each other.
It also compiles on its own (it contains no data and no regime-specific theorem).

Contents.
* `Trilemma.*` : verbatim copies of `St`, `Gen`, `Regime`, `feas`, `St.put`, `step` from
  `Trilemma.lean`, the state space `Ω r` (Definition 5.1), the generator maps (Definition 5.2),
  the monoids `M r` (total maps, blocked `set` = identity) and `MP r` (partial maps, blocked
  `set` = undefined) of Definition 5.3, Green's `J`-relation, and the minimal-ideal argument.
* `MonCert.*` : a self-map of a finite type `α ≃ Fin n` is encoded by a natural number whose
  base-`2^B` digits are the images of `0, …, n-1` (`dec`). A certificate (`Tab`, `JTab`) lists
  the codes of the monoid elements together with parent pointers, multiplication tables,
  `J`-class labels and witnesses; Boolean checkers (`Tab.OK`, `JTab.OK`) are evaluated by the
  kernel (`decide +kernel`, GMP-accelerated `Nat` arithmetic, loops by `Nat.rec`), and the
  soundness theorems below turn a successful check into statements about
  `Submonoid.closure` itself: its cardinality, its idempotents, and its `J`-classes.
-/

noncomputable section

namespace MonCert

/-! ## Kernel loops -/

/-- Kernel loop: every `k < N` satisfies `p`. -/
def allLt (N : ℕ) (p : ℕ → Bool) : Bool :=
  Nat.rec (motive := fun _ => Bool) true (fun k acc => p k && acc) N

theorem allLt_iff {N : ℕ} {p : ℕ → Bool} : allLt N p = true ↔ ∀ k < N, p k = true := by
  induction N with
  | zero => simp [allLt]
  | succ N ih =>
    change (p N && allLt N p) = true ↔ _
    rw [Bool.and_eq_true, ih]
    constructor
    · rintro ⟨h1, h2⟩ k hk
      rcases Nat.lt_succ_iff_lt_or_eq.1 hk with hk | rfl
      · exact h2 k hk
      · exact h1
    · intro h
      exact ⟨h N (Nat.lt_succ_self N), fun k hk => h k (Nat.lt_succ_of_lt hk)⟩

theorem allLt_add {a b : ℕ} {p : ℕ → Bool} (h1 : allLt a p = true)
    (h2 : allLt b (fun k => p (a + k)) = true) : allLt (a + b) p = true := by
  rw [allLt_iff] at *
  intro k hk
  by_cases hka : k < a
  · exact h1 k hka
  · have := h2 (k - a) (by omega)
    rwa [Nat.add_sub_cancel' (by omega)] at this

/-- Kernel loop: number of `k < N` satisfying `p`. -/
def countLt (N : ℕ) (p : ℕ → Bool) : ℕ :=
  Nat.rec (motive := fun _ => ℕ) 0 (fun k acc => acc + cond (p k) 1 0) N

theorem countLt_eq (N : ℕ) (p : ℕ → Bool) :
    countLt N p = ((Finset.range N).filter (fun k => p k = true)).card := by
  induction N with
  | zero => simp [countLt]
  | succ N ih =>
    change countLt N p + cond (p N) 1 0 = _
    rw [ih, Finset.range_add_one, Finset.filter_insert]
    cases h : p N
    · simp
    · simp

theorem card_fin_subtype (N : ℕ) (p : ℕ → Bool) :
    Nat.card {i : Fin N // p i = true} = countLt N p := by
  rw [countLt_eq, Nat.card_eq_fintype_card, Fintype.card_subtype]
  rw [← Finset.card_map Fin.valEmbedding]
  congr 1
  ext k
  simp only [Finset.mem_map, Finset.mem_filter, Finset.mem_univ, true_and, Fin.valEmbedding_apply,
    Finset.mem_range]
  constructor
  · rintro ⟨i, hi, rfl⟩; exact ⟨i.isLt, hi⟩
  · rintro ⟨hk, hp⟩; exact ⟨⟨k, hk⟩, hp, rfl⟩

/-! ## Codes of self-maps -/

/-- Digit `x` of `c` in base `2 ^ B` (written with the raw `Nat` primitives, which the kernel
evaluates by GMP without unfolding instances). -/
def fld (B c x : ℕ) : ℕ := Nat.land (Nat.shiftRight c (Nat.mul B x)) (Nat.sub (Nat.pow 2 B) 1)

theorem fld_eq (B c x : ℕ) : fld B c x = c / (2 ^ B) ^ x % 2 ^ B := by
  show (c >>> (B * x)) &&& (2 ^ B - 1) = _
  rw [Nat.and_two_pow_sub_one_eq_mod, Nat.shiftRight_eq_div_pow, ← Nat.pow_mul]

/-- `c` encodes a self-map of `Fin n`: all `n` digits are `< n`, and `c < 2 ^ (B * n)`. -/
def validB (n B c : ℕ) : Bool :=
  allLt n (fun x => Nat.blt (fld B c x) n) && Nat.blt c (Nat.pow 2 (Nat.mul B n))
/-- `c3 = c2 ∘ c1` pointwise. -/
def compB (n B c3 c2 c1 : ℕ) : Bool :=
  allLt n (fun x => Nat.beq (fld B c3 x) (fld B c2 (fld B c1 x)))
/-- `c = c1 ∘ c2 ∘ c3` pointwise. -/
def comp3B (n B c c1 c2 c3 : ℕ) : Bool :=
  allLt n (fun x => Nat.beq (fld B c x) (fld B c1 (fld B c2 (fld B c3 x))))
def isIdB (n B c : ℕ) : Bool := allLt n (fun x => Nat.beq (fld B c x) x)
def isConstB (n B c v : ℕ) : Bool := allLt n (fun x => Nat.beq (fld B c x) v)
/-- bitset inclusion `a ⊆ b` -/
def subB (a b : ℕ) : Bool := Nat.beq (a &&& b) a

theorem subB_testBit {a b j : ℕ} (h : subB a b = true) (ha : a.testBit j = true) :
    b.testBit j = true := by
  have h' : a &&& b = a := Nat.eq_of_beq_eq_true h
  rw [← h', Nat.testBit_land] at ha
  simp only [Bool.and_eq_true] at ha
  exact ha.2

section Dec
variable {α : Type*} {n : ℕ} (e : α ≃ Fin n) (B : ℕ)

/-- The self-map of `α` encoded by `c` (identity at points whose digit is out of range). -/
def dec (c : ℕ) : Function.End α := fun a =>
  if h : fld B c (e a) < n then e.symm ⟨fld B c (e a), h⟩ else a

variable {e B}

theorem valid_lt {c : ℕ} (h : validB n B c = true) {x : ℕ} (hx : x < n) : fld B c x < n := by
  simp only [validB, Bool.and_eq_true] at h
  simpa using allLt_iff.1 h.1 x hx

theorem valid_bound {c : ℕ} (h : validB n B c = true) : c < (2 ^ B) ^ n := by
  simp only [validB, Bool.and_eq_true] at h
  rw [← Nat.pow_mul]
  simpa using h.2

theorem dec_apply {c : ℕ} (h : validB n B c = true) (a : α) :
    dec e B c a = e.symm ⟨fld B c (e a), valid_lt h (e a).isLt⟩ := by
  simp [dec, valid_lt h (e a).isLt]

theorem e_dec {c : ℕ} (h : validB n B c = true) (a : α) :
    e (dec e B c a) = ⟨fld B c (e a), valid_lt h (e a).isLt⟩ := by
  rw [dec_apply h]; simp

theorem End_mul_apply (f g : Function.End α) (a : α) : (f * g) a = f (g a) := rfl

theorem dec_comp {c3 c2 c1 : ℕ} (h1 : validB n B c1 = true) (h2 : validB n B c2 = true)
    (h : compB n B c3 c2 c1 = true) : dec e B c3 = dec e B c2 * dec e B c1 := by
  funext a
  have hx := (e a).isLt
  have hf1 := valid_lt h1 hx
  have hf2 := valid_lt h2 hf1
  have h3 : fld B c3 (e a) = fld B c2 (fld B c1 (e a)) :=
    Nat.eq_of_beq_eq_true (allLt_iff.1 h _ hx)
  rw [End_mul_apply]
  apply e.injective
  rw [e_dec h2, e_dec h1]
  simp only [dec, h3, hf2, dite_eq_left, Equiv.apply_symm_apply]

theorem dec_comp3 {c c1 c2 c3 : ℕ} (h1 : validB n B c1 = true) (h2 : validB n B c2 = true)
    (h3 : validB n B c3 = true) (h : comp3B n B c c1 c2 c3 = true) :
    dec e B c = dec e B c1 * dec e B c2 * dec e B c3 := by
  funext a
  have hx := (e a).isLt
  have hf3 := valid_lt h3 hx
  have hf2 := valid_lt h2 hf3
  have hf1 := valid_lt h1 hf2
  have h0 : fld B c (e a) = fld B c1 (fld B c2 (fld B c3 (e a))) :=
    Nat.eq_of_beq_eq_true (allLt_iff.1 h _ hx)
  rw [End_mul_apply, End_mul_apply]
  apply e.injective
  rw [e_dec h1, e_dec h2, e_dec h3]
  simp only [dec, h0, hf1, dite_eq_left, Equiv.apply_symm_apply]

theorem dec_id {c : ℕ} (hc : validB n B c = true) (h : isIdB n B c = true) :
    dec e B c = 1 := by
  funext a
  apply e.injective
  rw [e_dec hc]
  have : fld B c (e a) = e a := Nat.eq_of_beq_eq_true (allLt_iff.1 h _ (e a).isLt)
  exact Fin.ext this

theorem dec_const {c v : ℕ} (hc : validB n B c = true) (hv : v < n) (h : isConstB n B c v = true) :
    dec e B c = fun _ => e.symm ⟨v, hv⟩ := by
  funext a
  apply e.injective
  rw [e_dec hc]
  have : fld B c (e a) = v := Nat.eq_of_beq_eq_true (allLt_iff.1 h _ (e a).isLt)
  simp [this]

theorem dec_fld {c d : ℕ} (hc : validB n B c = true) (hd : validB n B d = true)
    (h : dec e B c = dec e B d) : ∀ x < n, fld B c x = fld B d x := by
  intro x hx
  have := congrArg (fun f : Function.End α => e (f (e.symm ⟨x, hx⟩))) h
  simp only [e_dec hc, e_dec hd, Equiv.apply_symm_apply] at this
  exact congrArg Fin.val this

theorem mod_eq_of_digits {c d : ℕ} : ∀ n : ℕ, (∀ x < n, fld B c x = fld B d x) →
    c % (2 ^ B) ^ n = d % (2 ^ B) ^ n
  | 0, _ => by simp [Nat.mod_one]
  | n + 1, h => by
    rw [Nat.mod_pow_succ, Nat.mod_pow_succ, mod_eq_of_digits n (fun x hx => h x (by omega))]
    have := h n (by omega)
    rw [fld_eq, fld_eq] at this
    rw [this]

theorem dec_inj {c d : ℕ} (hc : validB n B c = true) (hd : validB n B d = true)
    (h : dec e B c = dec e B d) : c = d := by
  have := mod_eq_of_digits (B := B) n (dec_fld hc hd h)
  rwa [Nat.mod_eq_of_lt (valid_bound hc), Nat.mod_eq_of_lt (valid_bound hd)] at this

theorem dec_idem_iff {c : ℕ} (hc : validB n B c = true) :
    dec e B c * dec e B c = dec e B c ↔ compB n B c c c = true := by
  constructor
  · intro h
    apply allLt_iff.2
    intro x hx
    have h2 : dec e B c (dec e B c (e.symm ⟨x, hx⟩)) = dec e B c (e.symm ⟨x, hx⟩) :=
      congrArg (fun f : Function.End α => f (e.symm ⟨x, hx⟩)) h
    have h3 := congrArg (fun a => (e a).val) h2
    simp only [e_dec hc, Equiv.apply_symm_apply] at h3
    simp [h3]
  · intro h; exact (dec_comp hc hc h).symm

end Dec

/-! ## Certificates for the monoid generated by `G 0, …, G (m-1)` -/

/-- Element table: codes (strictly increasing), BFS depth, parent and parent generator
(`code i = gc (pg i) ∘ code (par i)`), and the table `R i k` with
`code (R i k) = gc k ∘ code i`. -/
structure Tab where
  N : ℕ
  m : ℕ
  i0 : ℕ
  code : ℕ → ℕ
  dep : ℕ → ℕ
  par : ℕ → ℕ
  pg : ℕ → ℕ
  R : ℕ → ℕ → ℕ
  gc : ℕ → ℕ

def Tab.elemOK (n B : ℕ) (T : Tab) (i : ℕ) : Bool :=
  validB n B (T.code i) &&
  (!(Nat.blt (i + 1) T.N) || Nat.blt (T.code i) (T.code (i + 1))) &&
  (bif Nat.beq (T.dep i) 0 then isIdB n B (T.code i) else
    (Nat.blt (T.par i) T.N && Nat.blt (T.dep (T.par i)) (T.dep i) && Nat.blt (T.pg i) T.m &&
     compB n B (T.code i) (T.gc (T.pg i)) (T.code (T.par i)))) &&
  allLt T.m (fun k => Nat.blt (T.R i k) T.N && compB n B (T.code (T.R i k)) (T.gc k) (T.code i))

def Tab.OK (n B : ℕ) (T : Tab) : Bool :=
  allLt T.m (fun k => validB n B (T.gc k)) && Nat.blt T.i0 T.N && isIdB n B (T.code T.i0) &&
  allLt T.N (T.elemOK n B)

theorem Tab.OK_of {n B : ℕ} {T : Tab}
    (h : allLt T.m (fun k => validB n B (T.gc k)) = true ∧ Nat.blt T.i0 T.N = true ∧
      isIdB n B (T.code T.i0) = true)
    (h4 : allLt T.N (T.elemOK n B) = true) : T.OK n B = true := by
  simp only [Tab.OK, h.1, h.2.1, h.2.2, h4, Bool.and_self]

section TabThms
variable {α : Type*} {n : ℕ} {e : α ≃ Fin n} {B : ℕ} {T : Tab}

theorem Tab.OK_gc (hT : T.OK n B = true) {k : ℕ} (hk : k < T.m) : validB n B (T.gc k) = true := by
  simp only [Tab.OK, Bool.and_eq_true] at hT; exact allLt_iff.1 hT.1.1.1 k hk

theorem Tab.OK_i0 (hT : T.OK n B = true) : T.i0 < T.N ∧ isIdB n B (T.code T.i0) = true := by
  simp only [Tab.OK, Bool.and_eq_true, Nat.blt_eq] at hT; exact ⟨hT.1.1.2, hT.1.2⟩

theorem Tab.OK_elem (hT : T.OK n B = true) {i : ℕ} (hi : i < T.N) : T.elemOK n B i = true := by
  simp only [Tab.OK, Bool.and_eq_true] at hT; exact allLt_iff.1 hT.2 i hi

theorem Tab.OK_valid (hT : T.OK n B = true) {i : ℕ} (hi : i < T.N) :
    validB n B (T.code i) = true := by
  have h := T.OK_elem hT hi; simp only [Tab.elemOK, Bool.and_eq_true] at h; exact h.1.1.1

theorem Tab.OK_inc (hT : T.OK n B = true) {i : ℕ} (hi : i + 1 < T.N) :
    T.code i < T.code (i + 1) := by
  have h := T.OK_elem hT (Nat.lt_of_succ_lt hi)
  simp only [Tab.elemOK, Bool.and_eq_true] at h
  have h' := h.1.1.2
  have hb : Nat.blt (i + 1) T.N = true := Nat.blt_eq.mpr hi
  rw [hb] at h'
  simpa using h'

theorem Tab.OK_dep0 (hT : T.OK n B = true) {i : ℕ} (hi : i < T.N) (hd : T.dep i = 0) :
    isIdB n B (T.code i) = true := by
  have h := T.OK_elem hT hi
  simp only [Tab.elemOK, Bool.and_eq_true, hd] at h
  simpa using h.1.2

theorem Tab.OK_par (hT : T.OK n B = true) {i : ℕ} (hi : i < T.N) (hd : T.dep i ≠ 0) :
    T.par i < T.N ∧ T.dep (T.par i) < T.dep i ∧ T.pg i < T.m ∧
      compB n B (T.code i) (T.gc (T.pg i)) (T.code (T.par i)) = true := by
  have h := T.OK_elem hT hi
  have hb : Nat.beq (T.dep i) 0 = false := by
    cases hc : Nat.beq (T.dep i) 0
    · rfl
    · exact absurd (Nat.eq_of_beq_eq_true hc) hd
  simp only [Tab.elemOK, Bool.and_eq_true, hb, Bool.cond_false, Nat.blt_eq] at h
  exact ⟨h.1.2.1.1.1, h.1.2.1.1.2, h.1.2.1.2, h.1.2.2⟩

theorem Tab.OK_R (hT : T.OK n B = true) {i : ℕ} (hi : i < T.N) {k : ℕ} (hk : k < T.m) :
    T.R i k < T.N ∧ compB n B (T.code (T.R i k)) (T.gc k) (T.code i) = true := by
  have h := T.OK_elem hT hi
  simp only [Tab.elemOK, Bool.and_eq_true] at h
  have := allLt_iff.1 h.2 k hk
  simp only [Bool.and_eq_true, Nat.blt_eq] at this
  exact this

theorem Tab.OK_strict (hT : T.OK n B = true) {i j : ℕ} (hij : i < j) (hj : j < T.N) :
    T.code i < T.code j := by
  induction j with
  | zero => omega
  | succ j ih =>
    have hs := T.OK_inc hT hj
    rcases Nat.lt_succ_iff_lt_or_eq.1 hij with h | rfl
    · exact (ih h (by omega)).trans hs
    · exact hs

/-- The generating set `{G k | k < m}`. -/
def genSet (m : ℕ) (G : ℕ → Function.End α) : Set (Function.End α) := {f | ∃ k < m, G k = f}

variable (e B T) in
/-- The submonoid generated by the `G k`, `k < T.m`. -/
abbrev Tab.Mon (G : ℕ → Function.End α) : Submonoid (Function.End α) :=
  Submonoid.closure (genSet T.m G)

variable {G : ℕ → Function.End α}

theorem Tab.mem (hT : T.OK n B = true) (hG : ∀ k < T.m, dec e B (T.gc k) = G k) :
    ∀ i < T.N, dec e B (T.code i) ∈ Submonoid.closure (genSet T.m G) := by
  suffices ∀ d, ∀ i < T.N, T.dep i = d → dec e B (T.code i) ∈ Submonoid.closure (genSet T.m G) by
    exact fun i hi => this _ i hi rfl
  intro d
  induction d using Nat.strong_induction_on with
  | _ d ih =>
    intro i hi hd
    by_cases h0 : T.dep i = 0
    · rw [dec_id (T.OK_valid hT hi) (T.OK_dep0 hT hi h0)]; exact Submonoid.one_mem _
    · obtain ⟨hp, hdp, hg, hc⟩ := T.OK_par hT hi h0
      rw [dec_comp (T.OK_valid hT hp) (T.OK_gc hT hg) hc, hG _ hg]
      exact Submonoid.mul_mem _ (Submonoid.subset_closure ⟨_, hg, rfl⟩)
        (ih _ (hd ▸ hdp) _ hp rfl)

theorem Tab.cover (hT : T.OK n B = true) (hG : ∀ k < T.m, dec e B (T.gc k) = G k) :
    ∀ y ∈ Submonoid.closure (genSet T.m G), ∃ i < T.N, dec e B (T.code i) = y := by
  intro y hy
  have key : ∀ i < T.N, ∃ j < T.N, dec e B (T.code j) = y * dec e B (T.code i) := by
    induction hy using Submonoid.closure_induction with
    | mem x hx =>
      obtain ⟨k, hk, rfl⟩ := hx
      intro i hi
      obtain ⟨hR, hc⟩ := T.OK_R hT hi hk
      exact ⟨_, hR, by rw [dec_comp (T.OK_valid hT hi) (T.OK_gc hT hk) hc, hG _ hk]⟩
    | one => intro i hi; exact ⟨i, hi, (one_mul _).symm⟩
    | mul x z _ _ ihx ihz =>
      intro i hi
      obtain ⟨j, hj, hj'⟩ := ihz i hi
      obtain ⟨l, hl, hl'⟩ := ihx j hj
      exact ⟨l, hl, by rw [hl', hj', mul_assoc]⟩
  obtain ⟨h0, hid⟩ := T.OK_i0 hT
  obtain ⟨j, hj, hj'⟩ := key _ h0
  exact ⟨j, hj, by rw [hj', dec_id (T.OK_valid hT h0) hid, mul_one]⟩

theorem Tab.inj (hT : T.OK n B = true) {i j : ℕ} (hi : i < T.N) (hj : j < T.N)
    (h : dec e B (T.code i) = dec e B (T.code j)) : i = j := by
  have hc := dec_inj (T.OK_valid hT hi) (T.OK_valid hT hj) h
  rcases Nat.lt_trichotomy i j with hij | hij | hij
  · exact absurd hc (T.OK_strict hT hij hj).ne
  · exact hij
  · exact absurd hc (T.OK_strict hT hij hi).ne'

/-- The bijection `Fin N → M` given by the table. -/
def Tab.toM (hT : T.OK n B = true) (hG : ∀ k < T.m, dec e B (T.gc k) = G k) (i : Fin T.N) :
    Submonoid.closure (genSet T.m G) :=
  ⟨dec e B (T.code i), T.mem hT hG i i.isLt⟩

theorem Tab.toM_bij (hT : T.OK n B = true) (hG : ∀ k < T.m, dec e B (T.gc k) = G k) :
    Function.Bijective (T.toM hT hG) := by
  constructor
  · intro i j h
    exact Fin.ext (T.inj hT i.isLt j.isLt (congrArg Subtype.val h))
  · rintro ⟨y, hy⟩
    obtain ⟨i, hi, rfl⟩ := T.cover hT hG y hy
    exact ⟨⟨i, hi⟩, rfl⟩

theorem Tab.card (hT : T.OK n B = true) (hG : ∀ k < T.m, dec e B (T.gc k) = G k) :
    Nat.card (Submonoid.closure (genSet T.m G)) = T.N := by
  rw [← Nat.card_eq_of_bijective _ (T.toM_bij hT hG), Nat.card_eq_fintype_card, Fintype.card_fin]

theorem Tab.card_idem (hT : T.OK n B = true) (hG : ∀ k < T.m, dec e B (T.gc k) = G k) :
    Nat.card {f : Submonoid.closure (genSet T.m G) // IsIdempotentElem f} =
      countLt T.N (fun i => compB n B (T.code i) (T.code i) (T.code i)) := by
  rw [← card_fin_subtype]
  symm
  have V := fun (i : {i : Fin T.N // compB n B (T.code i) (T.code i) (T.code i) = true}) =>
    (dec_idem_iff (e := e) (T.OK_valid hT i.1.isLt)).2 i.2
  apply Nat.card_eq_of_bijective
    (fun i => (⟨T.toM hT hG i.1, Subtype.ext (by exact V i)⟩ :
      {f : Submonoid.closure (genSet T.m G) // IsIdempotentElem f}))
  constructor
  · intro i j h
    exact Subtype.ext ((T.toM_bij hT hG).1 (congrArg Subtype.val h))
  · rintro ⟨y, hy⟩
    obtain ⟨i, rfl⟩ := (T.toM_bij hT hG).2 y
    refine ⟨⟨i, ?_⟩, rfl⟩
    have h1 : dec e B (T.code i) * dec e B (T.code i) = dec e B (T.code i) :=
      congrArg Subtype.val hy
    exact (dec_idem_iff (T.OK_valid hT i.isLt)).1 h1

end TabThms

/-! ## Green's `J`-relation -/

/-- The principal two-sided ideal `M f M` (`= M¹ f M¹`, as `M` is a monoid). -/
def Jideal {M : Type*} [Monoid M] (f : M) : Set M := {x | ∃ a b : M, x = a * f * b}

/-- Green's `J`-relation: `f ~ h ↔ M f M = M h M`. -/
def Jsetoid (M : Type*) [Monoid M] : Setoid M := Setoid.ker (Jideal (M := M))

theorem Jideal_sub {M : Type*} [Monoid M] {f h : M} (hf : f ∈ Jideal h) : Jideal f ⊆ Jideal h := by
  obtain ⟨a, b, rfl⟩ := hf
  rintro x ⟨c, d, rfl⟩
  exact ⟨c * a, b * d, by simp only [mul_assoc]⟩

theorem self_mem_Jideal {M : Type*} [Monoid M] (f : M) : f ∈ Jideal f := ⟨1, 1, by simp⟩

/-- `J`-class certificate: left table `Lf` (`code (Lf i k) = code i ∘ gc k`), class labels
`cl`, representatives `rep`, witnesses `i = ws·rep·wt`, `rep = us·i·ut`, and for each class `k`
a bitset `down k` of classes that contains `k`, is closed under one-step left/right
multiplication, and separates distinct classes. -/
structure JTab extends Tab where
  Lf : ℕ → ℕ → ℕ
  K : ℕ
  cl : ℕ → ℕ
  rep : ℕ → ℕ
  down : ℕ → ℕ
  ws : ℕ → ℕ
  wt : ℕ → ℕ
  us : ℕ → ℕ
  ut : ℕ → ℕ

def JTab.elemOK (n B : ℕ) (T : JTab) (i : ℕ) : Bool :=
  allLt T.m (fun k => Nat.blt (T.Lf i k) T.N && compB n B (T.code (T.Lf i k)) (T.code i) (T.gc k) &&
     subB (T.down (T.cl (T.R i k))) (T.down (T.cl i)) &&
     subB (T.down (T.cl (T.Lf i k))) (T.down (T.cl i))) &&
  Nat.blt (T.cl i) T.K && Nat.blt (T.ws i) T.N && Nat.blt (T.wt i) T.N &&
  Nat.blt (T.us i) T.N && Nat.blt (T.ut i) T.N &&
  comp3B n B (T.code i) (T.code (T.ws i)) (T.code (T.rep (T.cl i))) (T.code (T.wt i)) &&
  comp3B n B (T.code (T.rep (T.cl i))) (T.code (T.us i)) (T.code i) (T.code (T.ut i))

def JTab.classOK (T : JTab) (k : ℕ) : Bool :=
  Nat.blt (T.rep k) T.N && Nat.beq (T.cl (T.rep k)) k && Nat.testBit (T.down k) k &&
  allLt T.K (fun k' => (!(Nat.testBit (T.down k) k') || subB (T.down k') (T.down k)) &&
    (Nat.beq k k' || !(Nat.testBit (T.down k) k') || !(Nat.testBit (T.down k') k)))

/-- The `J`-part of the check (the `Tab` part is checked separately). -/
def JTab.OKJ (n B : ℕ) (T : JTab) : Bool :=
  allLt T.N (T.elemOK n B) && allLt T.K T.classOK

theorem JTab.OKJ_of {n B : ℕ} {T : JTab} (h1 : allLt T.N (T.elemOK n B) = true)
    (h2 : allLt T.K T.classOK = true) : T.OKJ n B = true := by
  simp only [JTab.OKJ, h1, h2, Bool.and_self]

section JThms
variable {α : Type*} {n : ℕ} {e : α ≃ Fin n} {B : ℕ} {T : JTab}
  {G : ℕ → Function.End α}

theorem JTab.OK_elem (hJ : T.OKJ n B = true) {i : ℕ} (hi : i < T.N) :
    T.elemOK n B i = true := by
  simp only [JTab.OKJ, Bool.and_eq_true] at hJ; exact allLt_iff.1 hJ.1 i hi

theorem JTab.OK_class (hJ : T.OKJ n B = true) {k : ℕ} (hk : k < T.K) : T.classOK k = true := by
  simp only [JTab.OKJ, Bool.and_eq_true] at hJ; exact allLt_iff.1 hJ.2 k hk

theorem JTab.OK_Lf (hJ : T.OKJ n B = true) {i : ℕ} (hi : i < T.N) {k : ℕ} (hk : k < T.m) :
    T.Lf i k < T.N ∧ compB n B (T.code (T.Lf i k)) (T.code i) (T.gc k) = true ∧
    subB (T.down (T.cl (T.R i k))) (T.down (T.cl i)) = true ∧
    subB (T.down (T.cl (T.Lf i k))) (T.down (T.cl i)) = true := by
  have h := T.OK_elem hJ hi
  simp only [JTab.elemOK, Bool.and_eq_true] at h
  have := allLt_iff.1 h.1.1.1.1.1.1.1 k hk
  simp only [Bool.and_eq_true, Nat.blt_eq] at this
  exact ⟨this.1.1.1, this.1.1.2, this.1.2, this.2⟩

theorem JTab.OK_wit (hJ : T.OKJ n B = true) {i : ℕ} (hi : i < T.N) :
    T.cl i < T.K ∧ T.ws i < T.N ∧ T.wt i < T.N ∧ T.us i < T.N ∧ T.ut i < T.N ∧
    comp3B n B (T.code i) (T.code (T.ws i)) (T.code (T.rep (T.cl i))) (T.code (T.wt i)) = true ∧
    comp3B n B (T.code (T.rep (T.cl i))) (T.code (T.us i)) (T.code i) (T.code (T.ut i)) = true := by
  have h := T.OK_elem hJ hi
  simp only [JTab.elemOK, Bool.and_eq_true, Nat.blt_eq] at h
  exact ⟨h.1.1.1.1.1.1.2, h.1.1.1.1.1.2, h.1.1.1.1.2, h.1.1.1.2, h.1.1.2, h.1.2, h.2⟩

theorem JTab.OK_rep (hJ : T.OKJ n B = true) {k : ℕ} (hk : k < T.K) :
    T.rep k < T.N ∧ T.cl (T.rep k) = k ∧ (T.down k).testBit k = true := by
  have h := T.OK_class hJ hk
  simp only [JTab.classOK, Bool.and_eq_true, Nat.blt_eq] at h
  exact ⟨h.1.1.1, Nat.eq_of_beq_eq_true h.1.1.2, h.1.2⟩

theorem JTab.OK_trans (hJ : T.OKJ n B = true) {k k' : ℕ} (hk : k < T.K) (hk' : k' < T.K)
    (h : (T.down k).testBit k' = true) : subB (T.down k') (T.down k) = true := by
  have h0 := T.OK_class hJ hk
  simp only [JTab.classOK, Bool.and_eq_true] at h0
  have := (allLt_iff.1 h0.2 k' hk')
  simp only [Bool.and_eq_true, Bool.or_eq_true, Bool.not_eq_true'] at this
  rcases this.1 with h1 | h1
  · rw [h] at h1; exact absurd h1 (by decide)
  · exact h1

theorem JTab.OK_sep (hJ : T.OKJ n B = true) {k k' : ℕ} (hk : k < T.K) (hk' : k' < T.K)
    (h1 : (T.down k).testBit k' = true) (h2 : (T.down k').testBit k = true) : k = k' := by
  have h0 := T.OK_class hJ hk
  simp only [JTab.classOK, Bool.and_eq_true] at h0
  have := (allLt_iff.1 h0.2 k' hk')
  simp only [Bool.and_eq_true, Bool.or_eq_true, Bool.not_eq_true'] at this
  rcases this.2 with (h3 | h3) | h3
  · exact Nat.eq_of_beq_eq_true h3
  · rw [h1] at h3; exact absurd h3 (by decide)
  · rw [h2] at h3; exact absurd h3 (by decide)

/-- index of a monoid element in the table -/
def JTab.idx (hT : T.OK n B = true) (hG : ∀ k < T.m, dec e B (T.gc k) = G k)
    (y : Submonoid.closure (genSet T.m G)) : Fin T.N :=
  (Equiv.ofBijective _ (T.toTab.toM_bij hT hG)).symm y

/-- the set `{y | class of y ∈ down k}` -/
def JTab.Iset (hT : T.OK n B = true) (hG : ∀ k < T.m, dec e B (T.gc k) = G k)
    (k : ℕ) : Set (Submonoid.closure (genSet T.m G)) :=
  {y | (T.down k).testBit (T.cl (T.idx hT hG y)) = true}

variable (hT : T.OK n B = true) (hJ : T.OKJ n B = true)
  (hG : ∀ k < T.m, dec e B (T.gc k) = G k)
include hT hJ hG

/-- element `i` of the table, as an element of the monoid -/
local notation "Lm" => T.toTab.toM hT hG

omit hJ in
theorem JTab.left_gen {i : ℕ} (hi : i < T.N) {k : ℕ} (hk : k < T.m) :
    (⟨G k, Submonoid.subset_closure ⟨k, hk, rfl⟩⟩ : Submonoid.closure (genSet T.m G)) *
      Lm ⟨i, hi⟩ = Lm ⟨T.R i k, (T.toTab.OK_R hT hi hk).1⟩ := by
  apply Subtype.ext
  obtain ⟨_, hc⟩ := T.toTab.OK_R hT hi hk
  show G k * dec e B (T.code i) = dec e B (T.code (T.R i k))
  rw [dec_comp (T.toTab.OK_valid hT hi) (T.toTab.OK_gc hT hk) hc, hG _ hk]

theorem JTab.right_gen {i : ℕ} (hi : i < T.N) {k : ℕ} (hk : k < T.m) :
    Lm ⟨i, hi⟩ * (⟨G k, Submonoid.subset_closure ⟨k, hk, rfl⟩⟩ :
      Submonoid.closure (genSet T.m G)) = Lm ⟨T.Lf i k, (T.OK_Lf hJ hi hk).1⟩ := by
  apply Subtype.ext
  obtain ⟨hL, hc, _, _⟩ := T.OK_Lf hJ hi hk
  show dec e B (T.code i) * G k = dec e B (T.code (T.Lf i k))
  rw [dec_comp (T.toTab.OK_gc hT hk) (T.toTab.OK_valid hT hi) hc, hG _ hk]

omit hJ in
theorem JTab.idx_spec (y : Submonoid.closure (genSet T.m G)) : Lm (T.idx hT hG y) = y :=
  (Equiv.ofBijective _ (T.toTab.toM_bij hT hG)).apply_symm_apply y

omit hJ in
theorem JTab.idx_L (i : Fin T.N) : T.idx hT hG (Lm i) = i :=
  (Equiv.ofBijective _ (T.toTab.toM_bij hT hG)).symm_apply_apply i

theorem JTab.Iset_left {k : ℕ} (hk : k < T.K) (a : Submonoid.closure (genSet T.m G)) :
    ∀ y ∈ T.Iset hT hG k, a * y ∈ T.Iset hT hG k := by
  obtain ⟨a, ha⟩ := a
  induction ha using Submonoid.closure_induction with
  | mem x hx =>
    obtain ⟨k', hk', rfl⟩ := hx
    intro y hy
    obtain ⟨i, rfl⟩ : ∃ i, Lm i = y := ⟨_, T.idx_spec hT hG y⟩
    simp only [JTab.Iset, Set.mem_ofPred_eq, JTab.idx_L] at hy ⊢
    rw [show (Lm i) = Lm ⟨i.1, i.2⟩ from rfl, T.left_gen hT hG i.2 hk', JTab.idx_L]
    obtain ⟨_, _, hsub, _⟩ := T.OK_Lf hJ i.2 hk'
    have hc := (T.OK_wit hJ i.2).1
    have hR := (T.toTab.OK_R hT i.2 hk').1
    have hcR := (T.OK_wit hJ hR).1
    have h1 := (T.OK_rep hJ hcR).2.2
    exact subB_testBit (T.OK_trans hJ hk hc hy) (subB_testBit hsub h1)
  | one =>
    intro y hy
    rw [show (⟨1, Submonoid.one_mem _⟩ : Submonoid.closure (genSet T.m G)) = 1 from rfl]
    simpa using hy
  | mul x z hx hz ihx ihz =>
    intro y hy
    have := ihx _ (ihz y hy)
    rw [show (⟨x * z, Submonoid.mul_mem _ hx hz⟩ : Submonoid.closure (genSet T.m G)) = ⟨x, hx⟩ * ⟨z, hz⟩ from rfl, mul_assoc]
    exact this

theorem JTab.Iset_right {k : ℕ} (hk : k < T.K) (a : Submonoid.closure (genSet T.m G)) :
    ∀ y ∈ T.Iset hT hG k, y * a ∈ T.Iset hT hG k := by
  obtain ⟨a, ha⟩ := a
  induction ha using Submonoid.closure_induction with
  | mem x hx =>
    obtain ⟨k', hk', rfl⟩ := hx
    intro y hy
    obtain ⟨i, rfl⟩ : ∃ i, Lm i = y := ⟨_, T.idx_spec hT hG y⟩
    simp only [JTab.Iset, Set.mem_ofPred_eq, JTab.idx_L] at hy ⊢
    rw [show (Lm i) = Lm ⟨i.1, i.2⟩ from rfl, T.right_gen hT hJ hG i.2 hk', JTab.idx_L]
    obtain ⟨hL, _, _, hsub⟩ := T.OK_Lf hJ i.2 hk'
    have hc := (T.OK_wit hJ i.2).1
    have hcL := (T.OK_wit hJ hL).1
    have h1 := (T.OK_rep hJ hcL).2.2
    exact subB_testBit (T.OK_trans hJ hk hc hy) (subB_testBit hsub h1)
  | one =>
    intro y hy
    rw [show (⟨1, Submonoid.one_mem _⟩ : Submonoid.closure (genSet T.m G)) = 1 from rfl]
    simpa using hy
  | mul x z hx hz ihx ihz =>
    intro y hy
    have := ihz _ (ihx y hy)
    rw [show (⟨x * z, Submonoid.mul_mem _ hx hz⟩ : Submonoid.closure (genSet T.m G)) = ⟨x, hx⟩ * ⟨z, hz⟩ from rfl, ← mul_assoc]
    exact this

theorem JTab.Jideal_sub_Iset {k : ℕ} (hk : k < T.K) :
    Jideal (Lm ⟨T.rep k, (T.OK_rep hJ hk).1⟩) ⊆ T.Iset hT hG k := by
  rintro x ⟨a, b, rfl⟩
  apply T.Iset_right hT hJ hG hk
  apply T.Iset_left hT hJ hG hk
  simp only [JTab.Iset, Set.mem_ofPred_eq, JTab.idx_L]
  rw [(T.OK_rep hJ hk).2.1]
  exact (T.OK_rep hJ hk).2.2

theorem JTab.equiv_rep (i : Fin T.N) :
    Jideal (Lm i) = Jideal (Lm ⟨T.rep (T.cl i), (T.OK_rep hJ (T.OK_wit hJ i.2).1).1⟩) := by
  obtain ⟨hc, hws, hwt, hus, hut, h1, h2⟩ := T.OK_wit hJ i.2
  have hr := (T.OK_rep hJ hc).1
  have V := fun j (hj : j < T.N) => T.toTab.OK_valid hT hj
  apply Set.Subset.antisymm
  · apply Jideal_sub
    refine ⟨Lm ⟨_, hws⟩, Lm ⟨_, hwt⟩, Subtype.ext ?_⟩
    exact dec_comp3 (V _ hws) (V _ hr) (V _ hwt) h1
  · apply Jideal_sub
    refine ⟨Lm ⟨_, hus⟩, Lm ⟨_, hut⟩, Subtype.ext ?_⟩
    exact dec_comp3 (V _ hus) (V _ i.2) (V _ hut) h2

/-- **Number of `J`-classes** of the generated monoid equals `K`. -/
theorem JTab.card_J :
    Nat.card (Quotient (Jsetoid (Submonoid.closure (genSet T.m G)))) = T.K := by
  let φ : Fin T.K → Quotient (Jsetoid (Submonoid.closure (genSet T.m G))) :=
    fun k => Quotient.mk _ (Lm ⟨T.rep k, (T.OK_rep hJ k.2).1⟩)
  have hφ : Function.Bijective φ := by
    constructor
    · intro k k' h
      have h' : Jideal (Lm ⟨T.rep k, (T.OK_rep hJ k.2).1⟩) =
          Jideal (Lm ⟨T.rep k', (T.OK_rep hJ k'.2).1⟩) := Quotient.exact h
      have m1 := T.Jideal_sub_Iset hT hJ hG k.2 (h'.symm ▸ self_mem_Jideal _)
      have m2 := T.Jideal_sub_Iset hT hJ hG k'.2 (h' ▸ self_mem_Jideal _)
      simp only [JTab.Iset, Set.mem_ofPred_eq, JTab.idx_L] at m1 m2
      rw [(T.OK_rep hJ k'.2).2.1] at m1
      rw [(T.OK_rep hJ k.2).2.1] at m2
      exact Fin.ext (T.OK_sep hJ k.2 k'.2 m1 m2)
    · intro q
      induction q using Quotient.inductionOn with
      | h y =>
        obtain ⟨i, rfl⟩ : ∃ i, Lm i = y := ⟨_, T.idx_spec hT hG y⟩
        refine ⟨⟨T.cl i, (T.OK_wit hJ i.2).1⟩, Quotient.sound ?_⟩
        exact (T.equiv_rep hT hJ hG i).symm
  rw [← Nat.card_eq_of_bijective φ hφ, Nat.card_eq_fintype_card, Fintype.card_fin]

end JThms

/-- `f` and `g` agree everywhere (decided over a finite type) -/
def agree {α : Type*} [Fintype α] [DecidableEq α] (f g : α → α) : Bool := decide (∀ a, f a = g a)

theorem agree_eq {α : Type*} [Fintype α] [DecidableEq α] {f g : α → α}
    (h : agree f g = true) : f = g :=
  funext (of_decide_eq_true h)

/-! ## Partial self-maps (Kleisli monoid of `α → Option α`) and their encoding -/

/-- Partial self-maps of `α` (`none` = undefined), as in the paper. -/
def PMap (α : Type*) := α → Option α

theorem opt_bind_assoc {β γ δ : Type*} (o : Option β) (f : β → Option γ) (g : γ → Option δ) :
    (o.bind f).bind g = o.bind (fun a => (f a).bind g) := by cases o <;> rfl

theorem opt_bind_some {β : Type*} (o : Option β) : o.bind some = o := by cases o <;> rfl

instance PMap.instMul (α : Type*) : Mul (PMap α) := ⟨fun g f => fun a => Option.bind (f a) g⟩
instance PMap.instOne (α : Type*) : One (PMap α) := ⟨fun a => some a⟩

theorem PMap.mul_apply {α : Type*} (g f : PMap α) (a : α) : (g * f) a = (f a).bind g := rfl
theorem PMap.one_apply {α : Type*} (a : α) : (1 : PMap α) a = some a := rfl

/-- Kleisli monoid of partial maps, with the same convention as `Function.End`:
`(g * f) a = (f a).bind g` ("apply `f`, then `g`"), `1 = some`. -/
instance PMap.instMonoid (α : Type*) : Monoid (PMap α) where
  mul_assoc h g f := funext fun a => (opt_bind_assoc (f a) g h).symm
  one_mul f := funext fun a => opt_bind_some (f a)
  mul_one _ := rfl

/-- The encoding of a partial map as a total self-map of `Option α` fixing `none`. -/
def PMap.toEnd (α : Type*) : PMap α →* Function.End (Option α) where
  toFun f := fun o => o.bind f
  map_one' := funext fun o => opt_bind_some o
  map_mul' g f := funext fun o => (opt_bind_assoc o f g).symm

theorem PMap.toEnd_apply {α : Type*} (f : PMap α) (o : Option α) :
    PMap.toEnd α f o = o.bind f := rfl

/-- The encoding is injective (so it is an isomorphism onto its image). -/
theorem PMap.toEnd_injective (α : Type*) : Function.Injective (PMap.toEnd α) := by
  intro f g h
  funext a
  exact congrArg (fun F : Function.End (Option α) => F (some a)) h

/-- The submonoid generated by `S` in the Kleisli monoid is isomorphic to the submonoid
generated by the encoded maps in `Function.End (Option α)`. -/
def PMap.closureEquiv {α : Type*} (S : Set (PMap α)) :
    Submonoid.closure S ≃*
      Submonoid.closure ((PMap.toEnd α) '' S) :=
  (Submonoid.equivMapOfInjective _ _ (PMap.toEnd_injective α)).trans
    (MulEquiv.submonoidCongr (MonoidHom.map_mclosure _ _))

/-! ## Data storage: a balanced tree of `Nat` chunks -/

inductive BT
  | leaf (v : ℕ)
  | node (l r : BT)

/-- chunk `k` (low bit of `k` chooses the branch) -/
def BT.get : BT → ℕ → ℕ
  | .leaf v, _ => v
  | .node l r, k => bif Nat.beq (Nat.mod k 2) 0 then l.get (Nat.div k 2) else r.get (Nat.div k 2)

end MonCert

/-! ## The trilemma moves (verbatim from `Trilemma.lean`) and the monoids of Definition 5.3 -/

namespace Trilemma

structure St where
  x0 : Bool
  x1 : Bool
  x2 : Bool
  g  : Bool
  deriving DecidableEq, Fintype, Repr

inductive Gen
  | clr (i : Fin 3)
  | set (i : Fin 3)
  | P
  | t01
  | t12
  deriving DecidableEq, Fintype, Repr

/-- `one = true`: one-state budget `S+D+H ≤ 2`; `guard = true`: guard enforced. -/
structure Regime where
  one   : Bool
  guard : Bool
  deriving DecidableEq, Fintype, Repr

def St.full (s : St) : Prop := s.x0 = true ∧ s.x1 = true ∧ s.x2 = true
instance (s : St) : Decidable s.full := by unfold St.full; infer_instance

/-- one-state feasibility: not all three satisfied (S+D+H ≤ 2). -/
def feas (r : Regime) (s : St) : Prop := r.one = true → ¬ s.full
instance (r : Regime) (s : St) : Decidable (feas r s) := by unfold feas; infer_instance

def St.put (s : St) : Fin 3 → Bool → St
  | 0, b => { s with x0 := b }
  | 1, b => { s with x1 := b }
  | 2, b => { s with x2 := b }

def step (r : Regime) : Gen → St → St
  | .clr i, s => s.put i false
  | .set i, s =>
      let y := s.put i true
      if (r.guard = false ∨ s.g = false) ∧ feas r y then y else s
  | .P,   s => { s with g := false }
  | .t01, s => { s with x0 := s.x1, x1 := s.x0 }
  | .t12, s => { s with x1 := s.x2, x2 := s.x1 }

theorem step_feas (r : Regime) : ∀ a s, feas r s → feas r (step r a s) := by
  revert r; decide

/-- Definition 5.1: the state space `Ω_s` of regime `r` (14 states for one-state, 16 for
two-state). -/
abbrev Ω (r : Regime) := {s : St // feas r s}

/-- Definition 5.2: the move `a` as a total self-map of `Ω_s` (blocked `set` = identity). -/
def genMap (r : Regime) (a : Gen) : Function.End (Ω r) := fun s => ⟨step r a s.1, step_feas r a s.1 s.2⟩

/-- `set i` is blocked at `s`. -/
def blocked (r : Regime) : Gen → St → Prop
  | .set i, s => ¬ ((r.guard = false ∨ s.g = false) ∧ feas r (s.put i true))
  | _, _ => False

instance (r : Regime) (a : Gen) (s : St) : Decidable (blocked r a s) := by
  cases a <;> unfold blocked <;> infer_instance

/-- The move `a` as a partial self-map of `Ω_s` (blocked `set` = undefined), encoded as a
self-map of `Option (Ω r)` fixing `none` (the standard embedding of partial maps into total
maps on `Ω_s ⊔ {⊥}`). -/
def genMapP (r : Regime) (a : Gen) : Function.End (Option (Ω r)) := fun o =>
  o.bind (fun s => if blocked r a s.1 then none else some (genMap r a s))

/-- Definition 5.3: `M_r`, the monoid of total self-maps of `Ω_s` generated by the moves. -/
abbrev M (r : Regime) : Submonoid (Function.End (Ω r)) := Submonoid.closure (Set.range (genMap r))

/-- Definition 5.3: `M_r^∂`, the monoid of partial self-maps generated by the moves. -/
abbrev MP (r : Regime) : Submonoid (Function.End (Option (Ω r))) :=
  Submonoid.closure (Set.range (genMapP r))

/-! ### Encodings used by the certificates -/

/-- generator order used by the certificates (same as `binary_check.py`) -/
def genOf (k : ℕ) : Gen :=
  [Gen.clr 0, .clr 1, .clr 2, .set 0, .set 1, .set 2, .P, .t01, .t12].getD k .P

theorem genOf_surj : ∀ a : Gen, ∃ k < 9, genOf k = a := by decide

theorem genSet_eq {β : Type*} (f : Gen → Function.End β) :
    MonCert.genSet 9 (fun k => f (genOf k)) = Set.range f := by
  ext x
  constructor
  · rintro ⟨k, _, rfl⟩; exact ⟨_, rfl⟩
  · rintro ⟨a, rfl⟩
    obtain ⟨k, hk, rfl⟩ := genOf_surj a
    exact ⟨k, hk, rfl⟩

def nOf (r : Regime) : ℕ := if r.one then 14 else 16

/-- index of a state: `8·S + 4·D + 2·H + g` (the order of `binary_check.py`) -/
def stIdx (s : St) : ℕ :=
  8 * (if s.x0 then 1 else 0) + 4 * (if s.x1 then 1 else 0) + 2 * (if s.x2 then 1 else 0) +
    (if s.g then 1 else 0)

def stOf (k : ℕ) : St := ⟨k / 8 % 2 == 1, k / 4 % 2 == 1, k / 2 % 2 == 1, k % 2 == 1⟩

theorem stIdx_lt (r : Regime) : ∀ s : St, feas r s → stIdx s < nOf r := by revert r; decide
theorem stOf_feas (r : Regime) : ∀ k : Fin 16, k.1 < nOf r → feas r (stOf k.1) := by
  revert r; decide
theorem stOf_stIdx : ∀ s : St, stOf (stIdx s) = s := by decide
theorem stIdx_stOf : ∀ k : Fin 16, stIdx (stOf k.1) = k.1 := by decide
theorem nOf_le (r : Regime) : nOf r ≤ 16 := by revert r; decide

/-- `Ω r ≃ Fin (nOf r)` -/
def eΩ (r : Regime) : Ω r ≃ Fin (nOf r) where
  toFun s := ⟨stIdx s.1, stIdx_lt r s.1 s.2⟩
  invFun k := ⟨stOf k.1, stOf_feas r ⟨k.1, by have := nOf_le r; omega⟩ k.2⟩
  left_inv s := Subtype.ext (stOf_stIdx s.1)
  right_inv k := Fin.ext (stIdx_stOf ⟨k.1, by have := nOf_le r; omega⟩)

/-- `Option (Ω r) ≃ Fin (nOf r + 1)`, `none ↦ nOf r` -/
def eP (r : Regime) : Option (Ω r) ≃ Fin (nOf r + 1) :=
  (Equiv.optionCongr (eΩ r)).trans finSuccEquivLast.symm

theorem stIdx_g : ∀ s : St, s.g = false → stIdx s % 2 = 0 := by decide

theorem g_idx (r : Regime) (c : Ω r) (hc : c.1.g = false) : (eΩ r c).1 % 2 = 0 :=
  stIdx_g c.1 hc

/-! ### Minimal ideal -/

/-- two-sided ideal of a monoid -/
def IsTwoSidedIdeal {N : Type*} [Monoid N] (I : Set N) : Prop := ∀ x ∈ I, ∀ a b : N, a * x * b ∈ I

/-- the constant maps onto states with `g = 0`, as a subset of `M r` -/
def Kset (r : Regime) : Set (M r) :=
  {f | ∃ c : Ω r, c.1.g = false ∧ f.1 = fun _ => c}

theorem step_g (r : Regime) : ∀ a s, s.g = false → (step r a s).g = false := by revert r; decide

theorem M_g (r : Regime) {f : Function.End (Ω r)} (hf : f ∈ M r) :
    ∀ v : Ω r, v.1.g = false → (f v).1.g = false := by
  induction hf using Submonoid.closure_induction with
  | mem x hx => obtain ⟨a, rfl⟩ := hx; intro v hv; exact step_g r a v.1 hv
  | one => intro v hv; exact hv
  | mul x y _ _ hx hy => intro v hv; exact hx _ (hy v hv)

def v0 (r : Regime) : Ω r := ⟨⟨false, false, false, false⟩, by revert r; decide⟩

/-- **Minimal ideal.** Given that every constant map onto a `g = 0` state lies in `M r`
(certified per regime), the set `Kset r` of those constants is a two-sided ideal contained in
every nonempty two-sided ideal (so it is the minimal ideal), and it consists of *all*
constant maps in `M r`. -/
theorem minIdeal (r : Regime)
    (hconst : ∀ c : Ω r, c.1.g = false → (fun _ => c : Function.End (Ω r)) ∈ M r) :
    IsTwoSidedIdeal (Kset r) ∧ (Kset r).Nonempty ∧
    (∀ I : Set (M r), IsTwoSidedIdeal I → I.Nonempty → Kset r ⊆ I) ∧
    (∀ f : M r, (∃ c : Ω r, f.1 = fun _ => c) ↔ f ∈ Kset r) := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · rintro x ⟨c, hc, hx⟩ a b
    refine ⟨a.1 c, M_g r a.2 c hc, ?_⟩
    funext y
    show a.1 (x.1 (b.1 y)) = a.1 c
    rw [hx]
  · exact ⟨⟨_, hconst (v0 r) rfl⟩, v0 r, rfl, rfl⟩
  · rintro I hI ⟨f, hf⟩ k ⟨c, hc, hk⟩
    have := hI f hf k 1
    have e1 : k * f * 1 = k := by
      apply Subtype.ext; funext y
      show k.1 (f.1 y) = k.1 y
      rw [hk]
    rwa [e1] at this
  · intro f
    constructor
    · rintro ⟨c, hc⟩
      refine ⟨c, ?_, hc⟩
      have := M_g r f.2 (v0 r) rfl
      rwa [hc] at this
    · rintro ⟨c, _, hc⟩; exact ⟨c, hc⟩

theorem card_Kset (r : Regime)
    (hconst : ∀ c : Ω r, c.1.g = false → (fun _ => c : Function.End (Ω r)) ∈ M r) :
    Nat.card (Kset r) = Nat.card {c : Ω r // c.1.g = false} := by
  symm
  apply Nat.card_eq_of_bijective (fun c => ⟨⟨fun _ => c.1, hconst c.1 c.2⟩, c.1, c.2, rfl⟩)
  constructor
  · intro c d h
    have := congrArg (fun f : Kset r => f.1.1 (v0 r)) h
    exact Subtype.ext this
  · rintro ⟨f, c, hc, hf⟩
    exact ⟨⟨c, hc⟩, Subtype.ext (Subtype.ext hf.symm)⟩

/-! ### The partial-map monoid as a monoid of partial maps -/

/-- The paper's partial move: `a` as a partial self-map of `Ω_s`, blocked = undefined. -/
def movP (r : Regime) (a : Gen) : MonCert.PMap (Ω r) := fun s =>
  if blocked r a s.1 then none else some (genMap r a s)

/-- `genMapP r a` is the encoding of the partial move `movP r a`. -/
theorem genMapP_eq (r : Regime) (a : Gen) : genMapP r a = MonCert.PMap.toEnd _ (movP r a) := rfl

/-- `M_r^∂` as the submonoid of the Kleisli monoid of partial maps generated by the partial
moves. -/
abbrev MPk (r : Regime) : Submonoid (MonCert.PMap (Ω r)) := Submonoid.closure (Set.range (movP r))

/-- The monoid of partial maps generated by the partial moves is isomorphic to `MP r`. -/
def MPk_equiv (r : Regime) : MPk r ≃* MP r :=
  (MonCert.PMap.closureEquiv (Set.range (movP r))).trans
    (MulEquiv.submonoidCongr (by rw [← Set.range_comp]; rfl))

theorem card_MPk_eq (r : Regime) : Nat.card (MPk r) = Nat.card (MP r) :=
  Nat.card_congr (MPk_equiv r).toEquiv

/-! ### The minimal ideal is a single `J`-class -/

/-- Any two elements of `Kset r` are `J`-related in `M r`; with `minIdeal` this says
`Kset r` lies in one `J`-class. -/
theorem Kset_J (r : Regime) {f g : M r} (hf : f ∈ Kset r) (hg : g ∈ Kset r) :
    (Quotient.mk (MonCert.Jsetoid (M r)) f) = Quotient.mk _ g := by
  have key : ∀ {f g : M r}, f ∈ Kset r → g ∈ Kset r → f ∈ MonCert.Jideal g := by
    rintro f g ⟨c, _, hc⟩ _
    refine ⟨f, 1, Subtype.ext ?_⟩
    funext y
    show f.1 y = f.1 (g.1 y)
    rw [hc]
  apply Quotient.sound
  show MonCert.Jideal f = MonCert.Jideal g
  exact Set.Subset.antisymm (MonCert.Jideal_sub (key hf hg)) (MonCert.Jideal_sub (key hg hf))

/-- `Kset r` is exactly one `J`-class of `M r`. -/
theorem Kset_Jclass (r : Regime)
    (hconst : ∀ c : Ω r, c.1.g = false → (fun _ => c : Function.End (Ω r)) ∈ M r)
    {f : M r} (hf : f ∈ Kset r) (h : M r) :
    Quotient.mk (MonCert.Jsetoid (M r)) h = Quotient.mk _ f ↔ h ∈ Kset r := by
  constructor
  · intro hq
    have hJ : MonCert.Jideal h = MonCert.Jideal f := Quotient.exact hq
    have hm : h ∈ MonCert.Jideal f := hJ ▸ MonCert.self_mem_Jideal h
    obtain ⟨a, b, rfl⟩ := hm
    exact (minIdeal r hconst).1 f hf a b
  · intro hh; exact Kset_J r hh hf

end Trilemma
