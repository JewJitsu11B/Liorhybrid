import Mathlib

/-!
# Binary trilemma transformation monoid

State `(S, D, H, g)`; `g = true` means "hate machine active".
Moves act on the left-to-right convention: `run r s [a₁, …, aₙ]` applies `a₁` first.
Disallowed moves act as the identity (total-map encoding).
-/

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

def run (r : Regime) : St → List Gen → St
  | s, [] => s
  | s, a :: w => run r (step r a s) w

@[simp] lemma run_nil (r : Regime) (s : St) : run r s [] = s := rfl
@[simp] lemma run_cons (r : Regime) (s : St) (a : Gen) (w : List Gen) :
    run r s (a :: w) = run r (step r a s) w := rfl

lemma run_append (r : Regime) (s : St) (u v : List Gen) :
    run r s (u ++ v) = run r (run r s u) v := by
  induction u generalizing s with
  | nil => rfl
  | cons a u ih => simp [ih]

/-- generic invariant lemma -/
lemma run_invariant (r : Regime) (I : St → Prop) (A : Gen → Prop)
    (h : ∀ a s, A a → I s → I (step r a s)) :
    ∀ w : List Gen, (∀ a ∈ w, A a) → ∀ s, I s → I (run r s w) := by
  intro w
  induction w with
  | nil => intro _ s hs; simpa using hs
  | cons a w ih =>
      intro hw s hs
      simp only [run_cons]
      exact ih (fun b hb => hw b (List.mem_cons_of_mem a hb)) _
        (h a s (hw a List.mem_cons_self) hs)

/-! ## 2. Reachability -/

/-- Every move preserves the one-state budget. -/
theorem step_feas (r : Regime) : ∀ a s, feas r s → feas r (step r a s) := by
  revert r; decide

/-- **Unreachability** (one-state, both guard settings): from any feasible state,
no word reaches `(1,1,1)`. -/
theorem one_state_unreachable (guard : Bool) (s : St) (hs : feas ⟨true, guard⟩ s)
    (w : List Gen) : ¬ (run ⟨true, guard⟩ s w).full := by
  have := run_invariant ⟨true, guard⟩ (feas ⟨true, guard⟩) (fun _ => True)
    (fun a s _ h => step_feas _ a s h) w (fun _ _ => trivial) s hs
  exact this rfl

/-- **Reachability** (two-state, both guard settings): from every state the word
`P set₀ set₁ set₂` reaches `(1,1,1)`. -/
theorem two_state_reachable (guard : Bool) (s : St) :
    (run ⟨false, guard⟩ s [.P, .set 0, .set 1, .set 2]).full := by
  revert s; revert guard; decide

/-- Without `P`, guard-active and non-full is invariant (two-state + guard). -/
theorem guarded_invariant :
    ∀ a s, a ≠ Gen.P → (s.g = true ∧ ¬ s.full) →
      ((step ⟨false, true⟩ a s).g = true ∧ ¬ (step ⟨false, true⟩ a s).full) := by
  decide

/-- **P is necessary**: in two-state + guard, every word reaching `(1,1,1)` from a
guard-active non-full state contains `P`. -/
theorem reaching_word_contains_P (s : St) (hg : s.g = true) (hs : ¬ s.full)
    (w : List Gen) (hw : (run ⟨false, true⟩ s w).full) : Gen.P ∈ w := by
  by_contra hP
  have := run_invariant ⟨false, true⟩ (fun s => s.g = true ∧ ¬ s.full) (fun a => a ≠ Gen.P)
    (fun a s ha h => guarded_invariant a s ha h) w
    (fun a ha h => hP (h ▸ ha)) s ⟨hg, hs⟩
  exact this.2 hw

/-- No move other than `P` changes the guard (any regime). -/
theorem guard_only_P (r : Regime) : ∀ a s, a ≠ Gen.P → (step r a s).g = s.g := by
  revert r; decide

/-- **P before any effective resolve**: (guard enforced, either budget) if `u` has
no `P` and starts guard-active, then a `set i` applied after `u` is the identity.
Hence in any word, every effective `set` is preceded by a `P`. -/
theorem set_inert_before_P (one : Bool) (s : St) (hg : s.g = true) (u : List Gen)
    (hu : Gen.P ∉ u) (i : Fin 3) :
    step ⟨one, true⟩ (.set i) (run ⟨one, true⟩ s u) = run ⟨one, true⟩ s u := by
  have hG : (run ⟨one, true⟩ s u).g = true :=
    run_invariant ⟨one, true⟩ (fun s => s.g = true) (fun a => a ≠ Gen.P)
      (fun a s ha h => (guard_only_P _ a s ha).trans h) u
      (fun a ha h => hu (h ▸ ha)) s hg
  generalize run ⟨one, true⟩ s u = t at hG
  revert hG; revert t; revert i; revert one; decide

/-- Same statement as a word decomposition: if `w = u ++ set i :: v` and the `set i`
actually changes the state, then `P ∈ u`. -/
theorem effective_set_preceded_by_P (one : Bool) (s : St) (hg : s.g = true)
    (u v : List Gen) (i : Fin 3)
    (heff : step ⟨one, true⟩ (.set i) (run ⟨one, true⟩ s u) ≠ run ⟨one, true⟩ s u) :
    Gen.P ∈ u := by
  by_contra h
  exact heff (set_inert_before_P one s hg u h i)

/-! ## Commutation table -/

/-- `a` and `b` commute as maps on the (feasible) state space of regime `r`. -/
def Commute (r : Regime) (a b : Gen) : Prop :=
  ∀ s, feas r s → step r a (step r b s) = step r b (step r a s)
instance (r : Regime) (a b : Gen) : Decidable (Commute r a b) := by
  unfold Commute; infer_instance

def ncOneFree : List (Gen × Gen) :=
  [(.clr 0, .set 0), (.clr 0, .set 1), (.clr 0, .set 2), (.clr 0, .t01), (.clr 1, .set 0), (.clr 1, .set 1), (.clr 1, .set 2), (.clr 1, .t01), (.clr 1, .t12), (.clr 2, .set 0), (.clr 2, .set 1), (.clr 2, .set 2), (.clr 2, .t12), (.set 0, .set 1), (.set 0, .set 2), (.set 0, .t01), (.set 1, .set 2), (.set 1, .t01), (.set 1, .t12), (.set 2, .t12), (.t01, .t12)]
def ncOneGuard : List (Gen × Gen) :=
  [(.clr 0, .set 0), (.clr 0, .set 1), (.clr 0, .set 2), (.clr 0, .t01), (.clr 1, .set 0), (.clr 1, .set 1), (.clr 1, .set 2), (.clr 1, .t01), (.clr 1, .t12), (.clr 2, .set 0), (.clr 2, .set 1), (.clr 2, .set 2), (.clr 2, .t12), (.set 0, .set 1), (.set 0, .set 2), (.set 0, .t01), (.set 1, .set 2), (.set 1, .t01), (.set 1, .t12), (.set 2, .t12), (.P, .set 0), (.P, .set 1), (.P, .set 2), (.t01, .t12)]
def ncTwoFree : List (Gen × Gen) :=
  [(.clr 0, .set 0), (.clr 0, .t01), (.clr 1, .set 1), (.clr 1, .t01), (.clr 1, .t12), (.clr 2, .set 2), (.clr 2, .t12), (.set 0, .t01), (.set 1, .t01), (.set 1, .t12), (.set 2, .t12), (.t01, .t12)]
def ncTwoGuard : List (Gen × Gen) :=
  [(.clr 0, .set 0), (.clr 0, .t01), (.clr 1, .set 1), (.clr 1, .t01), (.clr 1, .t12), (.clr 2, .set 2), (.clr 2, .t12), (.set 0, .t01), (.set 1, .t01), (.set 1, .t12), (.set 2, .t12), (.P, .set 0), (.P, .set 1), (.P, .set 2), (.t01, .t12)]

def nc : Regime → List (Gen × Gen)
  | ⟨true, false⟩ => ncOneFree
  | ⟨true, true⟩ => ncOneGuard
  | ⟨false, false⟩ => ncTwoFree
  | ⟨false, true⟩ => ncTwoGuard

/-- **Commutation table** (all four regimes, all 81 ordered pairs): `a,b` commute
iff the unordered pair is not listed (lists generated by the Python brute force). -/
theorem commutation_table :
    ∀ r a b, Commute r a b ↔ ((a, b) ∉ nc r ∧ (b, a) ∉ nc r) := by
  decide

/-- `P` commutes with `set i` iff the guard is ignored. -/
theorem P_set_commute_iff (one guard : Bool) (i : Fin 3) :
    Commute ⟨one, guard⟩ .P (.set i) ↔ guard = false := by
  revert i; revert guard; revert one; decide

/-! ## 3. Group of units = S₃ -/

def IsPermGen : Gen → Prop
  | .t01 => True
  | .t12 => True
  | _ => False
instance (a : Gen) : Decidable (IsPermGen a) := by cases a <;> unfold IsPermGen <;> infer_instance

def F (r : Regime) : Set St := {s | feas r s}

lemma step_mapsTo (r : Regime) (a : Gen) : Set.MapsTo (step r a) (F r) (F r) :=
  fun s hs => step_feas r a s hs

lemma run_mapsTo (r : Regime) (w : List Gen) : Set.MapsTo (fun s => run r s w) (F r) (F r) :=
  fun s hs => run_invariant r (feas r) (fun _ => True) (fun a s _ h => step_feas r a s h)
    w (fun _ _ => trivial) s hs

/-- Every non-permutation generator is non-injective on the feasible states. -/
theorem nonperm_collapses :
    ∀ r a, ¬ IsPermGen a → ∃ s₁ s₂, feas r s₁ ∧ feas r s₂ ∧ s₁ ≠ s₂ ∧ step r a s₁ = step r a s₂ := by
  decide

lemma nonperm_not_injOn (r : Regime) (a : Gen) (ha : ¬ IsPermGen a) :
    ¬ Set.InjOn (step r a) (F r) := by
  obtain ⟨s₁, s₂, h₁, h₂, hne, heq⟩ := nonperm_collapses r a ha
  exact fun hinj => hne (hinj h₁ h₂ heq)

/-- If `w` acts injectively on the feasible states, every letter of `w` is a
transposition. -/
theorem injective_word_is_perm_word (r : Regime) :
    ∀ w : List Gen, Set.InjOn (fun s => run r s w) (F r) → ∀ a ∈ w, IsPermGen a := by
  intro w
  induction w with
  | nil => intro _ a ha; simp at ha
  | cons a w ih =>
      intro hinj
      have hfin : (F r).Finite := Set.toFinite _
      have hg : Set.InjOn (step r a) (F r) := by
        intro x hx y hy hxy
        exact hinj hx hy (by simp only [run_cons]; rw [hxy])
      have hbij := (hfin.injOn_iff_bijOn_of_mapsTo (step_mapsTo r a)).1 hg
      have hw : Set.InjOn (fun s => run r s w) (F r) := by
        intro x hx y hy hxy
        obtain ⟨x', hx', rfl⟩ := hbij.surjOn hx
        obtain ⟨y', hy', rfl⟩ := hbij.surjOn hy
        have : x' = y' := hinj hx' hy' (by simpa using hxy)
        rw [this]
      intro b hb
      rcases List.mem_cons.1 hb with rfl | hb
      · by_contra hb'; exact nonperm_not_injOn r _ hb' hg
      · exact ih hw b hb

/-- Coordinate-permutation action of `σ ∈ S₃` (on S,D,H; guard untouched). -/
def act (σ : Equiv.Perm (Fin 3)) (s : St) : St :=
  ⟨![s.x0, s.x1, s.x2] (σ 0), ![s.x0, s.x1, s.x2] (σ 1), ![s.x0, s.x1, s.x2] (σ 2), s.g⟩

/-- The two transpositions act as the corresponding elements of `S₃`. -/
theorem t01_act (r : Regime) : ∀ s, step r .t01 s = act (Equiv.swap 0 1) s := by revert r; decide
theorem t12_act (r : Regime) : ∀ s, step r .t12 s = act (Equiv.swap 1 2) s := by revert r; decide

lemma act_mul (σ τ : Equiv.Perm (Fin 3)) : ∀ s, act σ (act τ s) = act (τ * σ) s := by
  revert σ τ; decide

/-- Every permutation word acts as some `σ ∈ S₃`. -/
theorem perm_word_acts_as_S3 (r : Regime) :
    ∀ w : List Gen, (∀ a ∈ w, IsPermGen a) → ∃ σ : Equiv.Perm (Fin 3), ∀ s, run r s w = act σ s := by
  intro w
  induction w with
  | nil => intro _; exact ⟨1, fun s => by cases s; rfl⟩
  | cons a w ih =>
      intro h
      obtain ⟨σ, hσ⟩ := ih (fun b hb => h b (List.mem_cons_of_mem a hb))
      have ha := h a List.mem_cons_self
      cases a with
      | t01 => exact ⟨Equiv.swap 0 1 * σ, fun s => by simp [hσ, t01_act, act_mul]⟩
      | t12 => exact ⟨Equiv.swap 1 2 * σ, fun s => by simp [hσ, t12_act, act_mul]⟩
      | _ => exact absurd ha (by simp [IsPermGen])

/-- Every `σ ∈ S₃` is realised by a word in the transpositions (the six words). -/
def sixWords : List (List Gen) := [[], [.t01], [.t12], [.t01, .t12], [.t12, .t01], [.t01, .t12, .t01]]

theorem S3_realised (r : Regime) :
    ∀ σ : Equiv.Perm (Fin 3), ∃ w ∈ sixWords, ∀ s, run r s w = act σ s := by
  revert r; decide

/-- `S₃` acts faithfully on the feasible states of every regime. -/
theorem act_faithful (r : Regime) :
    ∀ σ τ : Equiv.Perm (Fin 3), (∀ s, feas r s → act σ s = act τ s) → σ = τ := by
  revert r; decide

/-- `act σ` is injective (so every permutation word is a unit). -/
theorem act_injective (σ : Equiv.Perm (Fin 3)) : Function.Injective (act σ) := by
  revert σ; decide

/-- **Units = S₃**: a word acts injectively on the feasible states iff it acts as a
coordinate permutation `σ ∈ S₃`; all six occur and are distinct. -/
theorem units_eq_S3 (r : Regime) (w : List Gen) :
    Set.InjOn (fun s => run r s w) (F r) ↔ ∃ σ : Equiv.Perm (Fin 3), ∀ s, run r s w = act σ s := by
  constructor
  · intro h; exact perm_word_acts_as_S3 r w (injective_word_is_perm_word r w h)
  · rintro ⟨σ, hσ⟩ x _ y _ hxy
    simp only [hσ] at hxy
    exact act_injective σ hxy

end Trilemma

#print axioms Trilemma.one_state_unreachable
#print axioms Trilemma.two_state_reachable
#print axioms Trilemma.reaching_word_contains_P
#print axioms Trilemma.set_inert_before_P
#print axioms Trilemma.effective_set_preceded_by_P
#print axioms Trilemma.commutation_table
#print axioms Trilemma.P_set_commute_iff
#print axioms Trilemma.injective_word_is_perm_word
#print axioms Trilemma.units_eq_S3
#print axioms Trilemma.S3_realised
#print axioms Trilemma.act_faithful
#print axioms Trilemma.step_feas
#print axioms Trilemma.guard_only_P
