import Mathlib

/-!
# Category-theoretic model of the "trilemma" poster: binary case

State `(S, D, H, g)`; `g = true` means "hate machine active".
Regimes: `one` (one-state budget S+D+H ≤ 2 enforced on `set` moves) × `grd` (guard enforced).

Three categories per regime:
* `Paths (Obj r)`       : free category on the move quiver (Mathlib `Paths`).
* `Th r`                 : thin (preorder) reflection, `x ≤ y ↔ ∃ path`.
* words mod global equality of partial functions (`evW`): the action category of the
  generated partial-transformation monoid; we study its invertible morphisms.
-/

open CategoryTheory

namespace Trilemma

abbrev St := Bool × Bool × Bool × Bool

def getC (x : St) : Fin 3 → Bool := ![x.1, x.2.1, x.2.2.1]
def G (x : St) : Bool := x.2.2.2
def mk (c : Fin 3 → Bool) (g : Bool) : St := (c 0, c 1, c 2, g)
def sum (x : St) : ℕ := x.1.toNat + x.2.1.toNat + x.2.2.1.toNat
/-- deficit number -/
def N (x : St) : ℕ := 3 - sum x

def clr (i : Fin 3) (x : St) : St := mk (Function.update (getC x) i false) (G x)
def setc (i : Fin 3) (x : St) : St := mk (Function.update (getC x) i true) (G x)
def P (x : St) : St := (x.1, x.2.1, x.2.2.1, false)
def act (σ : Equiv.Perm (Fin 3)) (x : St) : St := mk (getC x ∘ σ.symm) (G x)

structure Regime where
  one : Bool
  grd : Bool

inductive Move
  | clr (i : Fin 3)
  | set (i : Fin 3)
  | P
  | perm (σ : Equiv.Perm (Fin 3))

def Move.app : Move → St → St
  | .clr i, x => Trilemma.clr i x
  | .set i, x => setc i x
  | .P, x => Trilemma.P x
  | .perm σ, x => act σ x

def Move.isSet : Move → Bool
  | .set _ => true
  | _ => false

def Move.isClr : Move → Bool
  | .clr _ => true
  | _ => false

def allowedB (r : Regime) : Move → St → Bool
  | .set i, x => (!r.grd || !G x) && (!r.one || decide (sum (setc i x) ≤ 2))
  | _, _ => true

/-! ## Free category on the move quiver -/

def Obj (_r : Regime) := St

instance (r : Regime) : Quiver (Obj r) where
  Hom x y := {m : Move // allowedB r m x = true ∧ m.app x = y}

abbrev Pth (r : Regime) (x y : St) := @Quiver.Path (Obj r) _ x y

def Reach (r : Regime) (x y : St) : Prop := Nonempty (Pth r x y)

theorem Reach.refl (r : Regime) (x : St) : Reach r x x := ⟨Quiver.Path.nil⟩
theorem Reach.trans {r : Regime} {x y z : St} (h1 : Reach r x y) (h2 : Reach r y z) :
    Reach r x z := ⟨h1.some.comp h2.some⟩

/-! ## Explicit specification of reachability -/

def baseB (r : Regime) (x y : St) : Bool :=
  if r.grd then (!G y) || (G x && G y && decide (sum y ≤ sum x)) else (!G y || G x)

def spec (r : Regime) (x y : St) : Bool :=
  (x == y) || (baseB r x y && (!r.one || decide (sum y ≤ 2) || decide (sum x = 3)))

def stepO (r : Regime) (m : Move) (x : St) : Option St :=
  if allowedB r m x then some (m.app x) else none

def evW (r : Regime) : List Move → St → Option St
  | [], x => some x
  | m :: w, x => (stepO r m x).bind (evW r w)

def clearAll : List Move := [.clr 0, .clr 1, .clr 2]
def setsOf (y : St) : List Move :=
  (if y.1 then [.set 0] else []) ++ (if y.2.1 then [.set 1] else []) ++
    (if y.2.2.1 then [.set 2] else [])
def clearsNotIn (y : St) : List Move :=
  (if y.1 then [] else [.clr 0]) ++ (if y.2.1 then [] else [.clr 1]) ++
    (if y.2.2.1 then [] else [.clr 2])
def permList : List (Equiv.Perm (Fin 3)) :=
  [1, Equiv.swap 0 1, Equiv.swap 0 2, Equiv.swap 1 2,
    Equiv.swap 0 1 * Equiv.swap 1 2, Equiv.swap 1 2 * Equiv.swap 0 1]
/-- `b ≤ a` coordinatewise on (S,D,H) -/
def coverB (a b : St) : Bool := (!b.1 || a.1) && (!b.2.1 || a.2.1) && (!b.2.2.1 || a.2.2.1)
def findPerm (x y : St) : Equiv.Perm (Fin 3) :=
  (permList.find? (fun σ => coverB (act σ x) y)).getD 1

def witness (r : Regime) (x y : St) : List Move :=
  if x = y then []
  else if (x.1, x.2.1, x.2.2.1) = (y.1, y.2.1, y.2.2.1) then [.P]
  else if !G y then clearAll ++ [.P] ++ setsOf y
  else if !r.grd then clearAll ++ setsOf y
  else [.perm (findPerm x y)] ++ clearsNotIn y

theorem witness_ok : ∀ one grd : Bool, ∀ x y : St,
    spec ⟨one, grd⟩ x y = true → evW ⟨one, grd⟩ (witness ⟨one, grd⟩ x y) x = some y := by
  decide +kernel

theorem evW_reach (r : Regime) : ∀ (w : List Move) (x y : St), evW r w x = some y → Reach r x y
  | [], x, y, h => by
      simp only [evW, Option.some.injEq] at h; subst h; exact Reach.refl r x
  | m :: w, x, y, h => by
      simp only [evW, stepO] at h
      split at h
      · rename_i hm
        simp only [Option.bind_some] at h
        obtain ⟨p⟩ := evW_reach r w _ y h
        let e : @Quiver.Hom (Obj r) _ x (m.app x) := ⟨m, hm, rfl⟩
        exact ⟨(Quiver.Path.nil.cons e).comp p⟩
      · simp at h

theorem getC_mk (c : Fin 3 → Bool) (g : Bool) : getC (mk c g) = c := by
  funext i; fin_cases i <;> rfl

theorem sum_eq (x : St) : sum x = ∑ i, (getC x i).toNat := by
  simp [sum, getC, Fin.sum_univ_three]

theorem sum_act (σ : Equiv.Perm (Fin 3)) (x : St) : sum (act σ x) = sum x := by
  rw [sum_eq, sum_eq, act, getC_mk]
  exact Equiv.sum_comp σ.symm (fun i => (getC x i).toNat)

theorem G_act (σ : Equiv.Perm (Fin 3)) (x : St) : G (act σ x) = G x := rfl

theorem spec_same : ∀ one grd : Bool, ∀ x y : St,
    G y = G x → sum y = sum x → spec ⟨one, grd⟩ x y = true := by decide +kernel

theorem spec_trans : ∀ one grd : Bool, ∀ x y z : St,
    spec ⟨one, grd⟩ x y = true → spec ⟨one, grd⟩ y z = true → spec ⟨one, grd⟩ x z = true := by
  decide +kernel

theorem spec_set : ∀ one grd : Bool, ∀ (i : Fin 3) (x : St),
    allowedB ⟨one, grd⟩ (.set i) x = true → spec ⟨one, grd⟩ x (setc i x) = true := by
  decide +kernel
theorem spec_clr : ∀ one grd : Bool, ∀ (i : Fin 3) (x : St),
    spec ⟨one, grd⟩ x (clr i x) = true := by decide +kernel
theorem spec_P : ∀ one grd : Bool, ∀ (x : St), spec ⟨one, grd⟩ x (P x) = true := by
  decide +kernel

theorem spec_edge (r : Regime) (x y : St) (e : @Quiver.Hom (Obj r) _ x y) :
    spec r x y = true := by
  obtain ⟨m, hm, rfl⟩ := e
  obtain ⟨one, grd⟩ := r
  cases m with
  | clr i => exact spec_clr one grd i x
  | set i => exact spec_set one grd i x hm
  | P => exact spec_P one grd x
  | perm σ => exact spec_same one grd x _ (G_act σ x) (sum_act σ x)

/-- **Reachability theorem**: thin hom-sets are exactly given by `spec`. -/
theorem reach_iff (r : Regime) (x y : St) : Reach r x y ↔ spec r x y = true := by
  constructor
  · rintro ⟨p⟩
    induction p with
    | nil => simp [spec]
    | cons p e ih =>
        obtain ⟨one, grd⟩ := r
        exact spec_trans one grd _ _ _ ih (spec_edge _ _ _ e)
  · intro h
    obtain ⟨one, grd⟩ := r
    exact evW_reach _ _ x y (witness_ok one grd x y h)

instance (r : Regime) (x y : St) : Decidable (Reach r x y) :=
  decidable_of_iff _ (reach_iff r x y).symm

/-! ## 2(a) Hom(row, (1,1,1)) -/

def rows (g : Bool) : List St := [(false, true, true, g), (true, false, true, g), (true, true, false, g)]
def top (g : Bool) : St := (true, true, true, g)

/-- one-state: no path (free category hom empty, hence thin hom empty) from any row to (1,1,1,g'). -/
theorem hom_row_top_empty_one (grd g g' : Bool) :
    ∀ x ∈ rows g, IsEmpty (Pth ⟨true, grd⟩ x (top g')) := by
  intro x hx
  have : ¬ Reach ⟨true, grd⟩ x (top g') := by
    rw [reach_iff]; revert x; revert g g' grd; decide
  exact ⟨fun p => this ⟨p⟩⟩

/-- two-state: every row reaches (1,1,1) with guard dismantled. -/
theorem hom_row_top_nonempty_two (grd g : Bool) :
    ∀ x ∈ rows g, Nonempty (Pth ⟨false, grd⟩ x (top false)) := by
  intro x hx; show Reach _ _ _; rw [reach_iff]; revert x; revert grd g; decide

/-- two-state + guard: (1,1,1,1) (guard still active) is reachable from NO row. -/
theorem hom_row_topActive_empty_guarded (g : Bool) :
    ∀ x ∈ rows g, ¬ Reach ⟨false, true⟩ x (top true) := by
  intro x hx; rw [reach_iff]; revert x; revert g; decide

/-- two-state, guard ignored: (1,1,1,1) IS reachable from rows with active guard. -/
theorem hom_row_topActive_unguarded : ∀ x ∈ rows true, Reach ⟨false, false⟩ x (top true) := by
  intro x hx; rw [reach_iff]; revert x; decide

/-! ## Thin category and its core -/

def Th (_r : Regime) := St

instance (r : Regime) : Preorder (Th r) where
  le x y := Reach r x y
  le_refl x := Reach.refl r x
  le_trans _ _ _ := Reach.trans

/-- thin reflection functor from the free category -/
abbrev ThIso (r : Regime) (x y : St) := Nonempty (@Iso (Th r) _ x y)

def thinReflection (r : Regime) : Paths (Obj r) ⥤ Th r :=
  Paths.lift
    { obj := fun x => (x : St)
      map := fun {x y} e => homOfLE (show Reach r x y from ⟨e.toPath⟩) }

theorem thin_iso_iff_le (r : Regime) (x y : St) :
    ThIso r x y ↔ (Reach r x y ∧ Reach r y x) :=
  ⟨fun ⟨i⟩ => ⟨i.hom.le, i.inv.le⟩,
   fun ⟨a, b⟩ => ⟨{ hom := homOfLE (show @LE.le (Th r) _ x y from a),
                    inv := homOfLE (show @LE.le (Th r) _ y x from b) }⟩⟩

/-- core of the thin category, two-state unguarded: iso ↔ same guard bit (2 classes!). -/
theorem thin_core_two_unguarded (x y : St) :
    ThIso ⟨false, false⟩ x y ↔ G x = G y := by
  rw [thin_iso_iff_le, reach_iff, reach_iff]; revert x y; decide

theorem thin_core_two_guarded (x y : St) :
    ThIso ⟨false, true⟩ x y ↔ (G x = G y ∧ (G x = false ∨ sum x = sum y)) := by
  rw [thin_iso_iff_le, reach_iff, reach_iff]; revert x y; decide

theorem thin_core_one (grd : Bool) (x y : St) :
    ThIso ⟨true, grd⟩ x y ↔ (x = y ∨ (sum x ≤ 2 ∧ sum y ≤ 2 ∧ G x = G y ∧
      (grd = false ∨ G x = false ∨ sum x = sum y))) := by
  rw [thin_iso_iff_le, reach_iff, reach_iff]; revert grd x y; decide

/-- in the two-state unguarded thin category the target (1,1,1,g) is ISOMORPHIC to a row. -/
theorem top_iso_row_unguarded (g : Bool) :
    ThIso ⟨false, false⟩ (top g) (true, true, false, g) := by
  rw [thin_iso_iff_le, reach_iff, reach_iff]; revert g; decide

/-! ## Core of the action category (words modulo global partial-function equality) -/

theorem evW_append (r : Regime) : ∀ (w w' : List Move) (x : St),
    evW r (w ++ w') x = (evW r w x).bind (evW r w')
  | [], _, _ => rfl
  | m :: w, w', x => by
      simp only [List.cons_append, evW]
      cases stepO r m x with
      | none => rfl
      | some y => exact evW_append r w w' y

def Tot (f : St → Option St) : Prop := ∀ x, f x ≠ none
def Inj (f : St → Option St) : Prop := ∀ x x' y, f x = some y → f x' = some y → x = x'

theorem act_mul (σ τ : Equiv.Perm (Fin 3)) (x : St) : act σ (act τ x) = act (σ * τ) x := by
  simp only [act, getC_mk, G]
  rfl

theorem act_one (x : St) : act 1 x = x := by
  obtain ⟨a, b, c, d⟩ := x; rfl

theorem stepO_perm (r : Regime) (σ : Equiv.Perm (Fin 3)) (x : St) :
    stepO r (.perm σ) x = some (act σ x) := rfl

/-- every non-permutation generator identifies two distinct states (all regimes) -/
theorem nonperm_collision : ∀ one grd : Bool, ∀ m : Move, (∀ σ, m ≠ .perm σ) →
    ∃ x x' : St, x ≠ x' ∧ stepO ⟨one, grd⟩ m x = stepO ⟨one, grd⟩ m x' ∧
      (stepO ⟨one, grd⟩ m x).isSome := by
  intro one grd m hm
  cases m with
  | perm σ => exact absurd rfl (hm σ)
  | clr i =>
      refine ⟨(false, false, false, false), setc i (false, false, false, false), ?_⟩
      clear hm; revert one grd i; decide
  | set i =>
      refine ⟨(false, false, false, false), setc i (false, false, false, false), ?_⟩
      clear hm; revert one grd i; decide
  | P => exact ⟨(false, false, false, false), (false, false, false, true), by
      clear hm; revert one grd; decide⟩

theorem tot_inj_perm (r : Regime) : ∀ w : List Move, Tot (evW r w) → Inj (evW r w) →
    ∃ σ : Equiv.Perm (Fin 3), ∀ x, evW r w x = some (act σ x)
  | [], _, _ => ⟨1, fun x => by simp [evW, act_one]⟩
  | m :: w, ht, hi => by
      -- the first move is injective where defined
      have hm : ∃ σ, m = .perm σ := by
        by_contra hne
        push Not at hne
        obtain ⟨one, grd⟩ := r
        obtain ⟨x, x', hxx', heq, hs⟩ := nonperm_collision one grd m hne
        obtain ⟨y, hy⟩ := Option.isSome_iff_exists.mp hs
        have h1 : evW ⟨one, grd⟩ (m :: w) x = evW ⟨one, grd⟩ w y := by simp [evW, hy]
        have h2 : evW ⟨one, grd⟩ (m :: w) x' = evW ⟨one, grd⟩ w y := by simp [evW, ← heq, hy]
        obtain ⟨z, hz⟩ := Option.ne_none_iff_exists'.mp (ht x)
        exact hxx' (hi x x' z hz (h2.trans (h1.symm.trans hz)))
      obtain ⟨σ, rfl⟩ := hm
      have hev : ∀ x, evW r (.perm σ :: w) x = evW r w (act σ x) := fun x => by
        simp [evW, stepO_perm]
      have hinv : ∀ y, act σ (act σ⁻¹ y) = y := fun y => by rw [act_mul]; simp [act_one]
      have ht' : Tot (evW r w) := fun y => by
        have := ht (act σ⁻¹ y); rwa [hev, hinv] at this
      have hi' : Inj (evW r w) := fun y1 y2 z h1 h2 => by
        have e := hi (act σ⁻¹ y1) (act σ⁻¹ y2) z (by rwa [hev, hinv]) (by rwa [hev, hinv])
        rw [← hinv y1, ← hinv y2, e]
      obtain ⟨τ, hτ⟩ := tot_inj_perm r w ht' hi'
      exact ⟨τ * σ, fun x => by rw [hev, hτ, act_mul]⟩

/-- **Core theorem**: a word is invertible (two-sided, as a global partial map) iff it acts as a
coordinate permutation. Hence the core groupoid of the action category is the S₃ action groupoid. -/
theorem word_invertible_iff (r : Regime) (w : List Move) :
    (∃ w', (∀ x, evW r (w ++ w') x = some x) ∧ (∀ x, evW r (w' ++ w) x = some x)) ↔
    ∃ σ : Equiv.Perm (Fin 3), ∀ x, evW r w x = some (act σ x) := by
  constructor
  · rintro ⟨w', h, -⟩
    apply tot_inj_perm r w
    · intro x hx; have := h x; rw [evW_append, hx] at this; simp at this
    · intro x x' y hx hx'
      have a := h x; have b := h x'
      rw [evW_append, hx] at a; rw [evW_append, hx'] at b
      simp only [Option.bind_some] at a b
      exact Option.some.inj (a.symm.trans b)
  · rintro ⟨σ, hσ⟩
    refine ⟨[.perm σ⁻¹], fun x => ?_, fun x => ?_⟩
    · rw [evW_append, hσ]; simp [evW, stepO_perm, act_mul, act_one]
    · rw [evW_append]; simp [evW, stepO_perm, hσ, act_mul, act_one]

/-- S₃ acts faithfully, so Hom_core(x,y) ≃ {σ | σ • x = y}: exactly the action groupoid. -/
theorem act_faithful (σ τ : Equiv.Perm (Fin 3)) (h : ∀ x, act σ x = act τ x) : σ = τ := by
  apply Equiv.ext; intro i
  have h1 := congrArg (fun z => getC z (σ i)) (h (mk (fun j => decide (j = i)) false))
  simp only [act, getC_mk, Function.comp, Equiv.symm_apply_apply, decide_true] at h1
  have : τ.symm (σ i) = i := of_decide_eq_true h1.symm
  calc σ i = τ (τ.symm (σ i)) := (τ.apply_symm_apply _).symm
    _ = τ i := by rw [this]

/-! ## 2(c) the deficit number N -/

theorem N_set (i : Fin 3) (x : St) : N (setc i x) ≤ N x := by revert i x; decide
theorem N_clr (i : Fin 3) (x : St) : N x ≤ N (clr i x) := by revert i x; decide
theorem N_P (x : St) : N (P x) = N x := rfl
theorem N_act (σ : Equiv.Perm (Fin 3)) (x : St) : N (act σ x) = N x := by simp [N, sum_act]

def Move.isResolve (m : Move) : Bool := !m.isClr
def Move.isSacrifice (m : Move) : Bool := !m.isSet

def ResObj (_r : Regime) := St
instance (r : Regime) : Quiver (ResObj r) where
  Hom x y := {m : Move // allowedB r m x = true ∧ m.app x = y ∧ m.isResolve = true}
def SacObj (_r : Regime) := St
instance (r : Regime) : Quiver (SacObj r) where
  Hom x y := {m : Move // allowedB r m x = true ∧ m.app x = y ∧ m.isSacrifice = true}

theorem N_res_edge (m : Move) (x : St) (h : m.isResolve = true) : N (m.app x) ≤ N x := by
  cases m with
  | clr i => simp [Move.isResolve, Move.isClr] at h
  | set i => exact N_set i x
  | P => exact (N_P x).le
  | perm σ => exact (N_act σ x).le

theorem N_sac_edge (m : Move) (x : St) (h : m.isSacrifice = true) : N x ≤ N (m.app x) := by
  cases m with
  | clr i => exact N_clr i x
  | set i => simp [Move.isSacrifice, Move.isSet] at h
  | P => exact (N_P x).ge
  | perm σ => exact (N_act σ x).ge

/-- N is a functor (resolution-generated subcategory) ⥤ (ℕ, ≥). -/
def N_res_functor (r : Regime) : Paths (ResObj r) ⥤ ℕᵒᵈ :=
  Paths.lift
    { obj := fun x => OrderDual.toDual (N (x : St))
      map := fun {x y} e => homOfLE (by
        obtain ⟨m, -, rfl, hm⟩ := e
        exact N_res_edge m x hm) }

/-- N is a functor (sacrifice-generated subcategory) ⥤ (ℕ, ≤). -/
def N_sac_functor (r : Regime) : Paths (SacObj r) ⥤ ℕ :=
  Paths.lift
    { obj := fun x => N (x : St)
      map := fun {x y} e => homOfLE (by
        obtain ⟨m, -, rfl, hm⟩ := e
        exact N_sac_edge m x hm) }

/-- on the full thin category N is neither monotone nor antitone, in every regime:
no functor C_r ⥤ (ℕ,≤) or (ℕ,≥) has object map N. -/
theorem N_not_functorial (one grd : Bool) :
    ¬ Monotone (fun x : Th ⟨one, grd⟩ => N x) ∧ ¬ Antitone (fun x : Th ⟨one, grd⟩ => N x) := by
  have r1 : Reach ⟨one, grd⟩ (false, false, false, false) (true, false, false, false) := by
    rw [reach_iff]; revert one grd; decide
  have r2 : Reach ⟨one, grd⟩ (true, false, false, false) (false, false, false, false) := by
    rw [reach_iff]; revert one grd; decide
  refine ⟨fun h => ?_, fun h => ?_⟩
  · have : N (false, false, false, false) ≤ N (true, false, false, false) := h r1
    exact absurd this (by decide)
  · have : N (false, false, false, false) ≤ N (true, false, false, false) := h r2
    exact absurd this (by decide)

/-- "contains a sacrifice" is NOT a property of morphisms in the action category:
clr₀ ; set₀ and set₀ are the same global partial map, in every regime. -/
theorem sacrifice_not_invariant (r : Regime) : evW r [.clr 0, .set 0] = evW r [.set 0] := by
  obtain ⟨one, grd⟩ := r
  funext x; revert one grd x; decide

/-! ## 3. Inclusion One-state ↪ Two-state (thin), adjoints -/

def One (_grd : Bool) := {x : St // sum x ≤ 2}

instance (grd : Bool) : Preorder (One grd) where
  le x y := Reach ⟨true, grd⟩ x.1 y.1
  le_refl x := Reach.refl _ x.1
  le_trans _ _ _ := Reach.trans

def incl (grd : Bool) : One grd → Th ⟨false, grd⟩ := fun x => x.1

theorem incl_mono (grd : Bool) : Monotone (incl grd) := by
  intro x y h
  obtain ⟨x, hx⟩ := x; obtain ⟨y, hy⟩ := y
  change Reach _ x y; change Reach _ x y at h
  rw [reach_iff] at h ⊢; revert grd x y; decide

theorem incl_reflects (grd : Bool) (x y : One grd) (h : incl grd x ≤ incl grd y) : x ≤ y := by
  obtain ⟨x, hx⟩ := x; obtain ⟨y, hy⟩ := y
  change Reach _ x y; change Reach _ x y at h
  rw [reach_iff] at h ⊢; revert grd x y; decide

instance (grd : Bool) : (incl_mono grd).functor.Full :=
  ⟨fun {x y} f => ⟨homOfLE (incl_reflects grd x y f.le), Subsingleton.elim _ _⟩⟩
instance (grd : Bool) : (incl_mono grd).functor.Faithful :=
  ⟨fun {_ _} _ _ _ => Subsingleton.elim _ _⟩

def projF (x : St) : St := if sum x ≤ 2 then x else (true, true, false, G x)
theorem projF_feas (x : St) : sum (projF x) ≤ 2 := by revert x; decide

def Lrefl (grd : Bool) : Th ⟨false, grd⟩ → One grd := fun x => ⟨projF x, projF_feas x⟩

theorem key_left (grd : Bool) : ∀ x y : St, sum y ≤ 2 →
    (Reach ⟨true, grd⟩ (projF x) y ↔ Reach ⟨false, grd⟩ x y) := by
  intro x y; rw [reach_iff, reach_iff]; revert grd x y; decide

theorem no_feasible_reaches_top1 : ∀ z : St, sum z ≤ 2 → ¬ Reach ⟨false, true⟩ z (top true) := by
  intro z; rw [reach_iff]; revert z; decide

/-- left adjoint (reflection) exists in both guard settings -/
theorem gc_left (grd : Bool) : GaloisConnection (Lrefl grd) (incl grd) := by
  intro x y
  obtain ⟨y, hy⟩ := y
  exact key_left grd x y hy

def reflection_adj (grd : Bool) :
    (gc_left grd).monotone_l.functor ⊣ (gc_left grd).monotone_u.functor :=
  (gc_left grd).adjunction

/-- right adjoint (coreflection) exists when the guard is ignored -/
theorem gc_right_unguarded : GaloisConnection (incl false) (Lrefl false) := by
  intro y x
  obtain ⟨y, hy⟩ := y
  have key : ∀ x y : St, sum y ≤ 2 →
      (Reach ⟨false, false⟩ y x ↔ Reach ⟨true, false⟩ y (projF x)) := by
    intro x y; rw [reach_iff, reach_iff]; revert x y; decide
  exact key x y hy

/-- ... and does NOT exist when the guard is enforced (obstruction at (1,1,1,1)). -/
theorem no_right_adjoint_guarded :
    ∀ R : Th ⟨false, true⟩ ⥤ One true, IsEmpty ((incl_mono true).functor ⊣ R) := by
  intro R
  refine ⟨fun adj => ?_⟩
  have gc := adj.gc
  let t : Th ⟨false, true⟩ := top true
  have h1 : R.obj t ≤ R.obj t := le_rfl
  have h2 : Reach ⟨false, true⟩ (R.obj t).1 (top true) := (gc (R.obj t) t).mpr h1
  exact no_feasible_reaches_top1 _ (R.obj t).2 h2

/-- unguarded: the inclusion is essentially surjective, hence an equivalence of categories. -/
theorem projF_iso_unguarded (y : St) : ThIso ⟨false, false⟩ (projF y) y := by
  rw [thin_iso_iff_le, reach_iff, reach_iff]; revert y; decide

instance incl_essSurj_unguarded : (incl_mono false).functor.EssSurj :=
  ⟨fun y => ⟨Lrefl false y, projF_iso_unguarded y⟩⟩

instance : (incl_mono false).functor.IsEquivalence where

theorem incl_not_essSurj_guarded :
    ¬ ∃ z : One true, Nonempty ((incl_mono true).functor.obj z ≅ (top true : Th ⟨false, true⟩)) := by
  rintro ⟨⟨z, hz⟩, ⟨i⟩⟩
  exact no_feasible_reaches_top1 z hz i.hom.le

/-! ## 4. Guard: factorisation through P -/

theorem G_move (m : Move) (x : St) (h : G (m.app x) = true) : G x = true ∧ m ≠ .P := by
  cases m with
  | P => simp [Move.app, P, G] at h
  | clr i => exact ⟨h, by simp⟩
  | set i => exact ⟨h, by simp⟩
  | perm σ => exact ⟨h, by simp⟩

def hasSet {r : Regime} {a : Obj r} : ∀ {b : Obj r}, @Quiver.Path (Obj r) _ a b → Bool
  | _, .nil => false
  | _, .cons p e => hasSet p || e.1.isSet

/-- in guarded regimes a path staying at g = 1 contains no resolution step -/
theorem no_set_while_active (r : Regime) (hg : r.grd = true) {a b : St} (p : Pth r a b)
    (hb : G b = true) : hasSet p = false := by
  induction p with
  | nil => rfl
  | @cons b c p e ih =>
      obtain ⟨m, hm, rfl⟩ := e
      have hb' := (G_move m b hb).1
      simp only [hasSet, Bool.or_eq_false_iff]
      refine ⟨ih hb', ?_⟩
      cases m with
      | set i => simp [allowedB, hg, hb'] at hm
      | _ => rfl

/-- **Factorisation**: every path from an active-guard state to a dismantled-guard state
is p₁ ≫ P ≫ p₂ with p₁ inside the g = 1 part (and, if guarded, p₁ resolves nothing). -/
theorem factor_through_P (r : Regime) {x y : St} (p : Pth r x y) (hx : G x = true)
    (hy : G y = false) :
    ∃ (a b : St) (p₁ : Pth r x a) (e : @Quiver.Hom (Obj r) _ a b) (p₂ : Pth r b y),
      e.1 = .P ∧ G a = true ∧ G b = false ∧ p = (p₁.cons e).comp p₂ ∧
      (r.grd = true → hasSet p₁ = false) := by
  induction p with
  | nil => simp_all
  | @cons b c p e ih =>
      by_cases hb : G b = false
      · obtain ⟨a, b', p₁, e', p₂, h1, h2, h3, h4, h5⟩ := ih hb
        exact ⟨a, b', p₁, e', p₂.cons e, h1, h2, h3, by rw [h4]; rfl, h5⟩
      · have hb' : G b = true := by simpa using hb
        obtain ⟨m, hm, rfl⟩ := e
        have hP : m = .P := by
          cases m with
          | P => rfl
          | clr i => simp [Move.app, clr, G, mk] at hy hb'; simp_all [G]
          | set i => simp [Move.app, setc, G, mk] at hy hb'; simp_all [G]
          | perm σ => simp [Move.app, act, G, mk] at hy hb'; simp_all [G]
        exact ⟨b, _, p, ⟨m, hm, rfl⟩, .nil, hP, hb', hy, rfl,
          fun hg => no_set_while_active r hg p hb'⟩

/-- the g = 0 part is a cosieve (up-closed), the g = 1 part a sieve: in all regimes. -/
theorem dismantled_upclosed (r : Regime) (x y : St) (h : Reach r x y) (hx : G x = false) :
    G y = false := by
  obtain ⟨one, grd⟩ := r
  rw [reach_iff] at h; revert one grd x y; decide

/-- P is a reflector onto the full subcategory g = 0, in all four regimes (thin). -/
def C0 (r : Regime) := {x : Th r // G x = false}
instance (r : Regime) : Preorder (C0 r) := Subtype.preorder _

def Pref (r : Regime) : Th r → C0 r := fun x => ⟨P x, rfl⟩

theorem P_reflector (r : Regime) : GaloisConnection (Pref r) (fun y : C0 r => y.1) := by
  intro x y
  obtain ⟨y, hy⟩ := y
  have key : ∀ one grd : Bool, ∀ x y : St, G y = false →
      (Reach ⟨one, grd⟩ (P x) y ↔ Reach ⟨one, grd⟩ x y) := by
    intro one grd x y; rw [reach_iff, reach_iff]; revert one grd x y; decide
  obtain ⟨one, grd⟩ := r
  exact key one grd x y hy

/-- ...but NOT a reflector in the action category: factorisation of P_x through P_x is not
unique, since P ; P = P globally while P ≠ id. -/
theorem P_idempotent_not_id (r : Regime) :
    evW r [.P, .P] = evW r [.P] ∧ evW r [.P] ≠ evW r [] := by
  obtain ⟨one, grd⟩ := r
  refine ⟨by funext x; revert one grd x; decide, fun h => ?_⟩
  have := congrFun h (false, false, false, true)
  revert this; revert one grd; decide

end Trilemma

#print axioms Trilemma.reach_iff
#print axioms Trilemma.hom_row_top_empty_one
#print axioms Trilemma.hom_row_top_nonempty_two
#print axioms Trilemma.hom_row_topActive_empty_guarded
#print axioms Trilemma.hom_row_topActive_unguarded
#print axioms Trilemma.thin_core_two_unguarded
#print axioms Trilemma.thin_core_two_guarded
#print axioms Trilemma.thin_core_one
#print axioms Trilemma.top_iso_row_unguarded
#print axioms Trilemma.word_invertible_iff
#print axioms Trilemma.act_faithful
#print axioms Trilemma.N_res_functor
#print axioms Trilemma.N_sac_functor
#print axioms Trilemma.N_not_functorial
#print axioms Trilemma.sacrifice_not_invariant
#print axioms Trilemma.incl_reflects
#print axioms Trilemma.gc_left
#print axioms Trilemma.reflection_adj
#print axioms Trilemma.gc_right_unguarded
#print axioms Trilemma.no_right_adjoint_guarded
#print axioms Trilemma.projF_iso_unguarded
#print axioms Trilemma.incl_essSurj_unguarded
#print axioms Trilemma.incl_not_essSurj_guarded
#print axioms Trilemma.factor_through_P
#print axioms Trilemma.dismantled_upclosed
#print axioms Trilemma.P_reflector
#print axioms Trilemma.P_idempotent_not_id
