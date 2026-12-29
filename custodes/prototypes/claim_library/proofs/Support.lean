-- Proofs behind tools/links.py. Compiled with Lean v4.35.0 and Mathlib; not refereed, not certified, not part of any gate.
import Mathlib.CategoryTheory.Functor.KanExtension.Basic
import Mathlib.CategoryTheory.Types.Basic
import Mathlib.Order.Preorder.Finite
import Mathlib.Order.CompleteLattice.Basic
import Mathlib.Data.Fintype.Powerset
import Mathlib.Data.Set.Finite.Lattice
open CategoryTheory
namespace ClaimSupport
section Kan
variable {M D : Type} [Preorder D]
/-- Is there a generator below `d`? -/
def supp (O : M → D) : D ⥤ Prop where
  obj d := ∃ m, O m ≤ d
  map f := homOfLE fun ⟨m, h⟩ => ⟨m, h.trans (leOfHom f)⟩
def suppIn (O : M → D) : Discrete.functor (fun _ : M => True) ⟶ Discrete.functor O ⋙ supp O :=
  Discrete.natTrans fun ⟨m⟩ => homOfLE fun _ => ⟨m, le_rfl⟩
/-- Support is the left Kan extension of the constant true along the generators. -/
instance supp_kan (O : M → D) : (supp O).IsLeftKanExtension (suppIn O) where
  nonempty_isUniversal := ⟨by
    refine Limits.IsInitial.ofUniqueHom (fun E => StructuredArrow.homMk
      { app := fun d => homOfLE ?_, naturality := fun _ _ _ => Subsingleton.elim _ _ } ?_) ?_
    · rintro ⟨m, h⟩
      exact leOfHom (E.right.map (homOfLE h)) (leOfHom (E.hom.app ⟨m⟩) trivial)
    · ext; exact Subsingleton.elim _ _
    · intro E k
      ext; exact Subsingleton.elim _ _⟩
/-- Which generators lie below `d`? -/
def routes (O : M → D) : D ⥤ Type where
  obj d := {m : M // O m ≤ d}
  map f := ↾fun x => ⟨x.1, x.2.trans (leOfHom f)⟩
def routesIn (O : M → D) : Discrete.functor (fun _ : M => PUnit) ⟶ Discrete.functor O ⋙ routes O :=
  Discrete.natTrans fun ⟨m⟩ => ↾fun _ => ⟨m, le_rfl⟩
/-- The routes are the left Kan extension of the one-point set along the same generators. With `M` the
minimal sets these are the routes, with `M` the proofs and `O` their premises these are the proofs. -/
instance routes_kan (O : M → D) : (routes O).IsLeftKanExtension (routesIn O) where
  nonempty_isUniversal := ⟨by
    refine Limits.IsInitial.ofUniqueHom (fun E => StructuredArrow.homMk
      { app := fun d => ↾fun x => E.right.map (homOfLE x.2) (E.hom.app ⟨x.1⟩ PUnit.unit)
        naturality := ?_ } ?_) ?_
    · intro d d' f
      ext x
      have c := ConcreteCategory.congr_hom
        (E.right.map_comp (homOfLE x.2 : O x.1 ⟶ d) f) (E.hom.app ⟨x.1⟩ PUnit.unit)
      exact c
    · ext ⟨m⟩ x
      exact ConcreteCategory.congr_hom (E.right.map_id (O m)) (E.hom.app ⟨m⟩ PUnit.unit)
    · intro E k
      ext d x
      have h := congrArg (fun t => t.app ⟨x.1⟩ PUnit.unit) (StructuredArrow.w k)
      have n := ConcreteCategory.congr_hom (k.right.naturality (homOfLE x.2))
        (⟨x.1, le_rfl⟩ : {m : M // O m ≤ O x.1})
      change k.right.app d x = E.right.map (homOfLE x.2) (E.hom.app ⟨x.1⟩ PUnit.unit)
      rw [← h]
      exact n⟩
/-- Sharp bounds for every monotone extension of what is known. -/
theorem bounds {L : Type} [CompleteLattice L] (j : M → D) (f : M → L) (g : D → L) (hg : Monotone g)
    (e : ∀ m, g (j m) = f m) (x : D) :
    (⨆ (m) (_ : j m ≤ x), f m) ≤ g x ∧ g x ≤ ⨅ (m) (_ : x ≤ j m), f m :=
  ⟨iSup₂_le fun m h => e m ▸ hg h, le_iInf₂ fun m h => e m ▸ hg h⟩
end Kan
section Sets
variable {E : Type}
def up (G : Set (Set E)) : Set (Set E) := {S | ∃ A ∈ G, A ⊆ S}
theorem up_least (G U : Set (Set E)) (hU : IsUpperSet U) : up G ⊆ U ↔ G ⊆ U :=
  ⟨fun h A a => h ⟨A, a, subset_rfl⟩, fun h _ ⟨_, a, s⟩ => hU s (h a)⟩
theorem up_union (G H : Set (Set E)) : up (G ∪ H) = up G ∪ up H := by
  ext S; simp only [up, Set.mem_union, Set.mem_ofPred_eq]; aesop
/-- Joint premises, among the consistent sets. -/
theorem up_joint (C : Set (Set E)) (hC : IsLowerSet C) (G H : Set (Set E)) :
    up {K | K ∈ C ∧ ∃ A ∈ G, ∃ B ∈ H, K = A ∪ B} ∩ C = up G ∩ up H ∩ C := by
  ext S; constructor
  · rintro ⟨⟨_, ⟨_, A, a, B, b, rfl⟩, s⟩, c⟩
    exact ⟨⟨⟨A, a, Set.subset_union_left.trans s⟩, ⟨B, b, Set.subset_union_right.trans s⟩⟩, c⟩
  · rintro ⟨⟨⟨A, a, s⟩, ⟨B, b, t⟩⟩, c⟩
    exact ⟨⟨A ∪ B, ⟨hC (Set.union_subset s t) c, A, a, B, b, rfl⟩, Set.union_subset s t⟩, c⟩
/-- A claim shown by one consistent set and refuted by another yields a smallest conflict that
crosses both. -/
theorem contested_conflict [Finite E] (C : Set (Set E)) (hC : IsLowerSet C) (P N : Set (Set E))
    (hP : IsUpperSet P) (hN : IsUpperSet N) (h : ∀ S ∈ C, ¬(S ∈ P ∧ S ∈ N))
    (A B : Set E) (a : A ∈ P) (b : B ∈ N) (ac : A ∈ C) (bc : B ∈ C) :
    ∃ K ⊆ A ∪ B, Minimal (· ∉ C) K ∧ ¬ K ⊆ A ∧ ¬ K ⊆ B := by
  have k : A ∪ B ∉ C := fun c => h _ c ⟨hP Set.subset_union_left a, hN Set.subset_union_right b⟩
  obtain ⟨K, s, m⟩ := (Set.toFinite {K : Set E | K ∉ C}).exists_le_minimal k
  exact ⟨K, s, m, fun t => m.prop (hC t ac), fun t => m.prop (hC t bc)⟩
theorem withdraw_iff_hits (G : Set (Set E)) (W : Set E) :
    Wᶜ ∉ up G ↔ ∀ A ∈ G, (A ∩ W).Nonempty := by
  simp only [up, Set.mem_ofPred_eq, not_exists, not_and, Set.subset_compl_iff_disjoint_right,
    Set.not_disjoint_iff_nonempty_inter]
end Sets
section Example
abbrev F := Finset (Fin 4)
def rts : List F := [{0, 1}, {2}]
def lem : F := {1, 2, 3}
abbrev sup (S : F) : Prop := ∃ A ∈ rts, A ⊆ S
abbrev con (S : F) : Prop := ¬ lem ⊆ S
abbrev hits (W : F) : Prop := ∀ A ∈ rts, (A ∩ W).Nonempty
theorem ex_counts : (Finset.univ.filter fun S : F => sup S ∧ con S).card = 8 ∧
    (Finset.univ.filter fun S : F => ¬ con S).card = 2 ∧
    (Finset.univ.filter fun S : F => ¬ sup S ∧ con S).card = 6 := by decide
theorem ex_lemma : ¬ con lem ∧ ∀ S : F, S ⊂ lem → con S := by decide
theorem ex_resilience : (∃ W : F, hits W ∧ W.card = 2) ∧ ∀ W : F, hits W → 2 ≤ W.card := by decide
/-- Planted faults: each of these must fail. -/
example : True := by
  fail_if_success (have : ∃ W : F, hits W ∧ W.card = 1 := by decide)
  fail_if_success (have : con lem := by decide)
  fail_if_success (have : (Finset.univ.filter fun S : F => sup S ∧ con S).card = 10 := by decide)
  trivial
end Example
end ClaimSupport
#print axioms ClaimSupport.supp_kan
#print axioms ClaimSupport.routes_kan
#print axioms ClaimSupport.bounds
#print axioms ClaimSupport.up_least
#print axioms ClaimSupport.up_union
#print axioms ClaimSupport.up_joint
#print axioms ClaimSupport.contested_conflict
#print axioms ClaimSupport.withdraw_iff_hits
#print axioms ClaimSupport.ex_counts
#print axioms ClaimSupport.ex_lemma
#print axioms ClaimSupport.ex_resilience
