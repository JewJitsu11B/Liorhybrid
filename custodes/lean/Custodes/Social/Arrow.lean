import Custodes.Social.Rup

/-! # Arrow's axioms as a CNF, generated and proved sound inside Lean (F3b, base case)

This module states Pareto, independence of irrelevant alternatives (IIA) and non-dictatorship for a
social welfare function on `n` voters and `m` alternatives, generates the propositional encoding
`arrowCNF n m` of "such a function exists" inside Lean, and proves the encoding sound:

* `arrowCNF_sound`: a social welfare function with the three properties gives a satisfying assignment
  of `arrowCNF n m`;
* `arrow_of_unsat`: so an unsatisfiable `arrowCNF n m` (for example one refuted by a checked LRAT
  proof through `Custodes.Social.Rup.check_sound`) means no social welfare function on that instance
  has the three properties.

Decision 2 (Sam, 2026-12-17): option (a), the meaning of the CNF is certified by this proof, not by a
second encoder. Decision 1 (Sam, 2026-12-17): IIA is written in the "all" encoding, for every pair of
profiles that agree on a pair of alternatives, so the clauses read as the axiom itself. The smaller
"chain" encoding (consecutive profiles of each agreement class) is not shipped.

The generator reproduces the Python encoder `docs/plans/v017_spikes/arrow_cnf.py` (Tang and Lin 2009,
citation unvalidated) clause for clause and with the same variable numbering, so the LRAT proofs the
pinned producer (CaDiCaL plus drat-trim) wrote for that encoder's `--iia all` DIMACS files refer to the same clause
ids here. `Custodes.Social.ArrowDimacs` proves the equality for the three-voter file.

Scope: the finite instance only. The step from a base case to Arrow's general theorem is a cited result
(Arrow 1951; Tang and Lin 2009 for the reduction), never certified here.

Encoding. Alternatives are `0, ..., m - 1`; a ranking is a list of them, best first. Rankings and
profiles are enumerated in lexicographic order (as `itertools.permutations` and `itertools.product`).
For profile number `r` and alternatives `x < y`, variable `var m r x y` is true when society ranks `x`
above `y` at that profile. Literals are `Nat` codes as in `Rup` (`2 v`, `2 v + 1`). Clause groups, in
order, joined with `concat`: transitivity (no social 3-cycle), Pareto (unit clauses), IIA, and one
non-dictatorship clause per voter.
-/

namespace Custodes.Social.Arrow

open Custodes.Social.Rup

noncomputable section

/-! ## The axioms -/

/-- In the ranking `l` (best first), `x` is above `y`: `y` occurs in `l` and `x` occurs before it. -/
def above (l : List Nat) (x y : Nat) : Bool := l.contains y && decide (l.idxOf x < l.idxOf y)

/-- A strict ranking of the alternatives `0, ..., m - 1`: each of them exactly once, nothing else. -/
def IsRanking (m : Nat) (l : List Nat) : Prop := l.Nodup ∧ l.length = m ∧ ∀ x, x ∈ l ↔ x < m

abbrev Ranking (m : Nat) : Type := {l : List Nat // IsRanking m l}

/-- A profile: one strict ranking per voter. -/
abbrev Profile (n m : Nat) : Type := Fin n → Ranking m

/-- A social welfare function: every profile is mapped to a strict social ranking. -/
abbrev SWF (n m : Nat) : Type := Profile n m → Ranking m

variable {n m : Nat}

/-- Pareto: if every voter ranks `x` above `y`, so does society. -/
def Pareto (F : SWF n m) : Prop :=
  ∀ (P : Profile n m) (x y : Nat), (∀ i, above (P i).1 x y = true) → above (F P).1 x y = true

/-- IIA: society's ranking of `x` against `y` depends only on the voters' rankings of `x` against `y`. -/
def IIA (F : SWF n m) : Prop :=
  ∀ (P Q : Profile n m) (x y : Nat), (∀ i, above (P i).1 x y = above (Q i).1 x y) →
    above (F P).1 x y = above (F Q).1 x y

/-- Voter `i` is a dictator: whenever `i` ranks `x` above `y`, so does society. -/
def Dictator (F : SWF n m) (i : Fin n) : Prop :=
  ∀ (P : Profile n m) (x y : Nat), above (P i).1 x y = true → above (F P).1 x y = true

def NonDictatorial (F : SWF n m) : Prop := ∀ i, ¬ Dictator F i

/-! ## The generator -/

/-- All lists of length `k` over `S`, in lexicographic order (first position most significant). -/
def allLists {α : Type} (S : List α) : Nat → List (List α)
  | 0 => [[]]
  | k + 1 => S.flatMap (fun x => (allLists S k).map (x :: ·))

def nodupB : List Nat → Bool
  | [] => true
  | x :: xs => !xs.contains x && nodupB xs

/-- The decision procedure for `IsRanking m`. -/
def isRankingB (m : Nat) (l : List Nat) : Bool :=
  nodupB l && l.length == m && (List.range m).all l.contains && l.all (fun x => decide (x < m))

/-- The `m!` strict rankings, in lexicographic order. -/
def rankings (m : Nat) : List (List Nat) := (allLists (List.range m) m).filter (isRankingB m)

/-- The profiles: every list of `n` rankings, in lexicographic order. -/
def profiles (n m : Nat) : List (List (List Nat)) := allLists (rankings m) n

/-- Unordered pairs `x < y`, in lexicographic order. -/
def pairs (m : Nat) : List (Nat × Nat) :=
  (List.range m).flatMap (fun x => ((List.range m).filter (fun y => decide (x < y))).map (fun y => (x, y)))

/-- Ordered pairs of distinct alternatives, in lexicographic order. -/
def ordPairs (m : Nat) : List (Nat × Nat) :=
  (List.range m).flatMap (fun x => ((List.range m).filter (fun y => !(x == y))).map (fun y => (x, y)))

/-- Ordered triples of distinct alternatives whose 3-cycle gets a clause. For `m = 3` the two cycles
starting at `0` cover every cyclic triple (as in the Python encoder); otherwise every ordered triple. -/
def triples (m : Nat) : List (Nat × Nat × Nat) :=
  (List.range m).flatMap (fun x => (List.range m).flatMap (fun y =>
    ((List.range m).filter (fun z => !(x == y) && !(y == z) && !(x == z) &&
      (if m == 3 then decide (x < y) && decide (x < z) else true))).map (fun z => (x, y, z))))

/-- The variable "society ranks `x` above `y` at profile `r`", for `x < y` (numbered from 1). -/
def var (m r x y : Nat) : Nat := r * (pairs m).length + (pairs m).idxOf (x, y) + 1

/-- The literal "society ranks `x` above `y` at profile `r`", for any distinct `x`, `y`. -/
def lit (m r x y : Nat) : Lit := if x < y then 2 * var m r x y else 2 * var m r y x + 1

/-- Profiles with their numbers. -/
def numbered (n m : Nat) : List (List (List Nat) × Nat) := (profiles n m).zipIdx

def transClauses (n m : Nat) : List Clause :=
  (numbered n m).flatMap (fun e => (triples m).map (fun t =>
    [neg (lit m e.2 t.1 t.2.1), neg (lit m e.2 t.2.1 t.2.2), neg (lit m e.2 t.2.2 t.1)]))

def paretoClauses (n m : Nat) : List Clause :=
  (numbered n m).flatMap (fun e =>
    ((ordPairs m).filter (fun p => e.1.all (fun b => above b p.1 p.2))).map (fun p => [lit m e.2 p.1 p.2]))

/-- How each voter ranks `x` against `y` in a profile. -/
def sig (x y : Nat) (P : List (List Nat)) : List Bool := P.map (fun b => above b x y)

/-- The distinct elements in order of first occurrence (Python's dict insertion order). -/
def dedupFirst (L : List (List Bool)) : List (List Bool) :=
  L.foldl (fun acc k => if acc.contains k then acc else acc ++ [k]) []

/-- The numbers of the profiles whose voters rank `x` against `y` as `key` says. -/
def members (n m x y : Nat) (key : List Bool) : List Nat :=
  ((numbered n m).filter (fun e => sig x y e.1 == key)).map (·.2)

/-- Every pair `(a, b)` with `a` before `b` in `l` (Python's `itertools.combinations(l, 2)`). -/
def pairsOf : List Nat → List (Nat × Nat)
  | [] => []
  | a :: t => t.map (fun b => (a, b)) ++ pairsOf t

/-- IIA, written for every pair of profiles that agree on the pair (the "all" encoding). -/
def iiaClauses (n m : Nat) : List Clause :=
  (pairs m).flatMap (fun p =>
    (dedupFirst ((profiles n m).map (sig p.1 p.2))).flatMap (fun k =>
      (pairsOf (members n m p.1 p.2 k)).flatMap (fun rr =>
        [[neg (lit m rr.1 p.1 p.2), lit m rr.2 p.1 p.2], [lit m rr.1 p.1 p.2, neg (lit m rr.2 p.1 p.2)]])))

/-- Voter `i` is not a dictator: at some profile, some pair `i` ranks `x` above `y` is not ranked so by
society. -/
def ndClause (n m i : Nat) : Clause :=
  (numbered n m).flatMap (fun e =>
    ((ordPairs m).filter (fun p => above (e.1.getD i []) p.1 p.2)).map (fun p => neg (lit m e.2 p.1 p.2)))

def ndClauses (n m : Nat) : List Clause := (List.range n).map (ndClause n m)

/-- The four axiom groups, in the encoder's order: transitivity, Pareto, IIA, non-dictatorship. -/
def arrowParts (n m : Nat) : List (List Clause) :=
  [transClauses n m, paretoClauses n m, iiaClauses n m, ndClauses n m]

/-- "A social welfare function on `n` voters and `m` alternatives with Pareto, IIA and
non-dictatorship exists", as a CNF. -/
def arrowCNF (n m : Nat) : List Clause := concat (arrowParts n m)

/-- The same CNF with axiom group `g` (0 to 3, in the order of `arrowParts`) left out. -/
def arrowCNFWithout (n m : Nat) (g : Nat) : List Clause :=
  concat ((arrowParts n m).eraseIdx g)

/-! ## Facts about rankings -/

theorem above_trans {l : List Nat} {x y z : Nat} (h1 : above l x y = true) (h2 : above l y z = true) :
    above l x z = true := by
  unfold above at *
  simp only [Bool.and_eq_true, decide_eq_true_eq] at *
  exact ⟨h2.1, Nat.lt_trans h1.2 h2.2⟩

theorem above_irrefl (l : List Nat) (x : Nat) : above l x x = false := by
  unfold above
  simp

theorem mem_of_above {l : List Nat} {x y : Nat} (h : above l x y = true) : x ∈ l ∧ y ∈ l := by
  unfold above at h
  simp only [Bool.and_eq_true, decide_eq_true_eq, List.contains_iff_mem] at h
  refine ⟨?_, h.1⟩
  have := List.idxOf_lt_length_of_mem h.1
  exact List.idxOf_lt_length_iff.mp (Nat.lt_trans h.2 this)

theorem ne_of_above {l : List Nat} {x y : Nat} (h : above l x y = true) : x ≠ y := by
  intro e; subst e; rw [above_irrefl] at h; cases h

/-- A strict ranking ranks two distinct alternatives one way or the other. -/
theorem above_flip {l : List Nat} (hR : IsRanking m l) {x y : Nat} (hx : x < m) (hy : y < m)
    (hne : x ≠ y) : above l x y = !above l y x := by
  have mx : x ∈ l := (hR.2.2 x).mpr hx
  have my : y ∈ l := (hR.2.2 y).mpr hy
  have ix := List.idxOf_lt_length_of_mem mx
  have iy := List.idxOf_lt_length_of_mem my
  have hi : l.idxOf x ≠ l.idxOf y := by
    intro e
    apply hne
    have gx := List.getElem_idxOf ix
    have gy := List.getElem_idxOf iy
    simp only [e] at gx
    exact gx.symm.trans gy
  unfold above
  have cx : l.contains x = true := List.contains_iff_mem.mpr mx
  have cy : l.contains y = true := List.contains_iff_mem.mpr my
  rw [cx, cy]
  simp only [Bool.true_and]
  have key : ∀ i j : Nat, i ≠ j → decide (i < j) = !decide (j < i) := by
    intro i j hij
    by_cases h : i < j
    · have : ¬ j < i := by omega
      simp [h, this]
    · have : j < i := by omega
      simp [h, this]
  exact key _ _ hi

theorem isRanking_range (m : Nat) : IsRanking m (List.range m) :=
  ⟨List.nodup_range, List.length_range, fun _ => List.mem_range⟩

theorem nodupB_iff : ∀ l : List Nat, nodupB l = true ↔ l.Nodup
  | [] => by simp [nodupB]
  | x :: xs => by
    simp only [nodupB, Bool.and_eq_true, Bool.not_eq_true', List.nodup_cons, ← nodupB_iff xs]
    constructor
    · rintro ⟨h1, h2⟩
      refine ⟨?_, h2⟩
      intro hm
      rw [List.contains_iff_mem.mpr hm] at h1; cases h1
    · rintro ⟨h1, h2⟩
      refine ⟨?_, h2⟩
      cases hc : xs.contains x
      · rfl
      · exact absurd (List.contains_iff_mem.mp hc) h1

theorem isRankingB_iff (m : Nat) (l : List Nat) : isRankingB m l = true ↔ IsRanking m l := by
  unfold isRankingB IsRanking
  simp only [Bool.and_eq_true, nodupB_iff, beq_iff_eq, List.all_eq_true, List.mem_range,
    List.contains_iff_mem, decide_eq_true_eq]
  constructor
  · rintro ⟨⟨⟨h1, h2⟩, h3⟩, h4⟩
    exact ⟨h1, h2, fun x => ⟨h4 x, h3 x⟩⟩
  · rintro ⟨h1, h2, h3⟩
    exact ⟨⟨⟨h1, h2⟩, fun x => (h3 x).mpr⟩, fun x => (h3 x).mp⟩

/-! ## Membership in the enumerations -/

theorem mem_allLists {α : Type} (S : List α) :
    ∀ (k : Nat) (l : List α), l ∈ allLists S k ↔ l.length = k ∧ ∀ x ∈ l, x ∈ S
  | 0, l => by
    cases l <;> simp [allLists]
  | k + 1, l => by
    cases l with
    | nil => simp [allLists]
    | cons a t =>
      simp only [allLists, List.mem_flatMap, List.mem_map, List.cons.injEq, List.length_cons,
        Nat.add_right_cancel_iff, List.mem_cons, forall_eq_or_imp]
      constructor
      · rintro ⟨x, hx, t', ht', rfl, rfl⟩
        exact ⟨((mem_allLists S k t').mp ht').1, hx, ((mem_allLists S k t').mp ht').2⟩
      · rintro ⟨hl, ha, ht⟩
        exact ⟨a, ha, t, (mem_allLists S k t).mpr ⟨hl, ht⟩, rfl, rfl⟩

theorem mem_rankings (m : Nat) (l : List Nat) : l ∈ rankings m ↔ IsRanking m l := by
  unfold rankings
  rw [List.mem_filter, mem_allLists, isRankingB_iff]
  constructor
  · exact fun h => h.2
  · intro h
    exact ⟨⟨h.2.1, fun x hx => List.mem_range.mpr ((h.2.2 x).mp hx)⟩, h⟩

theorem mem_profiles (n m : Nat) (P : List (List Nat)) :
    P ∈ profiles n m ↔ P.length = n ∧ ∀ b ∈ P, IsRanking m b := by
  unfold profiles
  rw [mem_allLists]
  simp only [mem_rankings]

theorem mem_numbered {n m : Nat} {e : List (List Nat) × Nat} (h : e ∈ numbered n m) :
    (profiles n m)[e.2]? = some e.1 := List.mem_zipIdx_iff_getElem?.mp h

theorem mem_pairs {m : Nat} {p : Nat × Nat} : p ∈ pairs m ↔ p.1 < p.2 ∧ p.2 < m := by
  unfold pairs
  simp only [List.mem_flatMap, List.mem_range, List.mem_map, List.mem_filter, decide_eq_true_eq]
  constructor
  · rintro ⟨x, _, y, ⟨hy, hxy⟩, rfl⟩
    exact ⟨hxy, hy⟩
  · intro h
    exact ⟨p.1, Nat.lt_trans h.1 h.2, p.2, ⟨h.2, h.1⟩, rfl⟩

theorem mem_ordPairs {m : Nat} {p : Nat × Nat} (h : p ∈ ordPairs m) :
    p.1 < m ∧ p.2 < m ∧ p.1 ≠ p.2 := by
  unfold ordPairs at h
  simp only [List.mem_flatMap, List.mem_range, List.mem_map, List.mem_filter, Bool.not_eq_true',
    beq_eq_false_iff_ne] at h
  obtain ⟨x, hx, y, ⟨hy, hxy⟩, rfl⟩ := h
  exact ⟨hx, hy, hxy⟩

theorem mem_ordPairs_of {m x y : Nat} (hx : x < m) (hy : y < m) (hne : x ≠ y) : (x, y) ∈ ordPairs m := by
  unfold ordPairs
  simp only [List.mem_flatMap, List.mem_range, List.mem_map, List.mem_filter, Bool.not_eq_true',
    beq_eq_false_iff_ne]
  exact ⟨x, hx, y, ⟨hy, hne⟩, rfl⟩

theorem mem_triples {m : Nat} {t : Nat × Nat × Nat} (h : t ∈ triples m) :
    t.1 < m ∧ t.2.1 < m ∧ t.2.2 < m ∧ t.1 ≠ t.2.1 ∧ t.2.1 ≠ t.2.2 ∧ t.1 ≠ t.2.2 := by
  unfold triples at h
  simp only [List.mem_flatMap, List.mem_range, List.mem_map, List.mem_filter, Bool.and_eq_true,
    Bool.not_eq_true', beq_eq_false_iff_ne] at h
  obtain ⟨x, hx, y, hy, z, ⟨hz, ⟨⟨⟨h1, h2⟩, h3⟩, _⟩⟩, rfl⟩ := h
  exact ⟨hx, hy, hz, h1, h2, h3⟩

theorem mem_pairsOf : ∀ {l : List Nat} {p : Nat × Nat}, p ∈ pairsOf l → p.1 ∈ l ∧ p.2 ∈ l
  | [], _, h => by simp [pairsOf] at h
  | a :: t, p, h => by
    simp only [pairsOf, List.mem_append, List.mem_map] at h
    rcases h with ⟨b, hb, rfl⟩ | h
    · exact ⟨List.mem_cons_self, List.mem_cons_of_mem _ hb⟩
    · have := mem_pairsOf h
      exact ⟨List.mem_cons_of_mem _ this.1, List.mem_cons_of_mem _ this.2⟩

theorem getD_of_lt {α : Type} {l : List α} {i : Nat} (h : i < l.length) {d : α} :
    l.getD i d = l[i] := by
  rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem h]; rfl

theorem litVal_two (a : Assign) (v : Nat) : litVal a (2 * v) = a v := by
  have h1 : 2 * v % 2 = 0 := by omega
  have h2 : 2 * v / 2 = v := by omega
  simp [litVal, h1, h2]

theorem litVal_two_one (a : Assign) (v : Nat) : litVal a (2 * v + 1) = !a v := by
  have h1 : (2 * v + 1) % 2 = 1 := by omega
  have h2 : (2 * v + 1) / 2 = v := by omega
  simp [litVal, h1, h2]

/-! ## The assignment a social welfare function induces -/

open Classical in
/-- `l` as a ranking, or a fixed ranking when `l` is not one (never used on a profile's entries). -/
def rankOf (m : Nat) (l : List Nat) : Ranking m :=
  if h : IsRanking m l then ⟨l, h⟩ else ⟨List.range m, isRanking_range m⟩

theorem rankOf_val {m : Nat} {l : List Nat} (h : IsRanking m l) : (rankOf m l).1 = l := by
  unfold rankOf; simp [h]

/-- A listed profile as a profile. -/
def toProfile (n m : Nat) (P : List (List Nat)) : Profile n m := fun i => rankOf m (P.getD i.1 [])

theorem toProfile_val {P : List (List Nat)} (hP : P ∈ profiles n m) (i : Fin n) :
    (toProfile n m P i).1 = P.getD i.1 [] := by
  obtain ⟨hl, hr⟩ := (mem_profiles n m P).mp hP
  have hi : i.1 < P.length := hl ▸ i.2
  apply rankOf_val
  rw [getD_of_lt hi]
  exact hr _ (List.getElem_mem hi)

/-- Society's ranking of `x` against `y` at a listed profile. -/
def soc (F : SWF n m) (P : List (List Nat)) (x y : Nat) : Bool := above (F (toProfile n m P)).1 x y

/-- The assignment: variable `var m r x y` gets society's ranking of `x` against `y` at profile `r`. -/
def assign (F : SWF n m) : Assign := fun v =>
  match (pairs m)[(v - 1) % (pairs m).length]? with
  | some p => soc F ((profiles n m).getD ((v - 1) / (pairs m).length) []) p.1 p.2
  | none => false

theorem assign_var (F : SWF n m) {e : List (List Nat) × Nat} (he : e ∈ numbered n m) {x y : Nat}
    (hxy : x < y) (hy : y < m) : assign F (var m e.2 x y) = soc F e.1 x y := by
  have hmem : (x, y) ∈ pairs m := mem_pairs.mpr ⟨hxy, hy⟩
  have hp := List.idxOf_lt_length_of_mem hmem
  have hpos : 0 < (pairs m).length := Nat.lt_of_le_of_lt (Nat.zero_le _) hp
  have hd : (var m e.2 x y - 1) / (pairs m).length = e.2 := by
    unfold var
    rw [Nat.add_sub_cancel, Nat.add_comm, Nat.add_mul_div_right _ _ hpos, Nat.div_eq_of_lt hp,
      Nat.zero_add]
  have hmod : (var m e.2 x y - 1) % (pairs m).length = (pairs m).idxOf (x, y) := by
    unfold var
    rw [Nat.add_sub_cancel, Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hp]
  unfold assign
  rw [hmod, hd, List.getElem?_eq_getElem hp, List.getElem_idxOf hp]
  simp only
  rw [List.getD_eq_getElem?_getD, mem_numbered he]
  rfl

theorem soc_flip (F : SWF n m) (P : List (List Nat)) {x y : Nat} (hx : x < m) (hy : y < m)
    (hne : x ≠ y) : soc F P x y = !soc F P y x :=
  above_flip (F (toProfile n m P)).2 hx hy hne

theorem litVal_lit (F : SWF n m) {e : List (List Nat) × Nat} (he : e ∈ numbered n m) {x y : Nat}
    (hx : x < m) (hy : y < m) (hne : x ≠ y) : litVal (assign F) (lit m e.2 x y) = soc F e.1 x y := by
  unfold lit
  by_cases hxy : x < y
  · simp only [hxy, ite_true, litVal_two]
    exact assign_var F he hxy hy
  · have hyx : y < x := by omega
    simp only [hxy, ite_false, litVal_two_one]
    rw [assign_var F he hyx hx, soc_flip F e.1 hy hx (Ne.symm hne)]
    simp

/-! ## Soundness, one axiom group at a time -/

theorem trans_sat (F : SWF n m) : ∀ c ∈ transClauses n m, clauseVal (assign F) c = true := by
  intro c hc
  unfold transClauses at hc
  simp only [List.mem_flatMap, List.mem_map] at hc
  obtain ⟨e, he, t, ht, rfl⟩ := hc
  obtain ⟨hx, hy, hz, hxy, hyz, hxz⟩ := mem_triples ht
  unfold clauseVal
  simp only [List.any_cons, List.any_nil, Bool.or_false, litVal_neg,
    litVal_lit F he hx hy hxy, litVal_lit F he hy hz hyz, litVal_lit F he hz hx (Ne.symm hxz)]
  cases h1 : soc F e.1 t.1 t.2.1 <;> cases h2 : soc F e.1 t.2.1 t.2.2 <;>
    cases h3 : soc F e.1 t.2.2 t.1 <;> simp only [Bool.not_true, Bool.not_false, Bool.or_true,
      Bool.or_false]
  unfold soc at h1 h2 h3
  have h13 := above_trans h1 h2
  have := above_trans h3 h13
  rw [above_irrefl] at this
  cases this

theorem pareto_sat (F : SWF n m) (hF : Pareto F) :
    ∀ c ∈ paretoClauses n m, clauseVal (assign F) c = true := by
  intro c hc
  unfold paretoClauses at hc
  simp only [List.mem_flatMap, List.mem_map, List.mem_filter, List.all_eq_true] at hc
  obtain ⟨e, he, p, ⟨hp, hall⟩, rfl⟩ := hc
  obtain ⟨hx, hy, hne⟩ := mem_ordPairs hp
  unfold clauseVal
  simp only [List.any_cons, List.any_nil, Bool.or_false, litVal_lit F he hx hy hne]
  have hP : e.1 ∈ profiles n m := List.mem_of_getElem? (mem_numbered he)
  apply hF
  intro i
  rw [toProfile_val hP i]
  have hl := ((mem_profiles n m e.1).mp hP).1
  have hi : i.1 < e.1.length := hl ▸ i.2
  rw [getD_of_lt hi]
  exact hall _ (List.getElem_mem hi)

theorem sig_agree {P Q : List (List Nat)} (hP : P ∈ profiles n m) (hQ : Q ∈ profiles n m) {x y : Nat}
    (h : sig x y P = sig x y Q) (i : Fin n) :
    above (toProfile n m P i).1 x y = above (toProfile n m Q i).1 x y := by
  rw [toProfile_val hP, toProfile_val hQ]
  have hPl := ((mem_profiles n m P).mp hP).1
  have hQl := ((mem_profiles n m Q).mp hQ).1
  have hiP : i.1 < P.length := hPl ▸ i.2
  have hiQ : i.1 < Q.length := hQl ▸ i.2
  rw [getD_of_lt hiP, getD_of_lt hiQ]
  have := congrArg (fun L => L[i.1]?) h
  simp only [sig, List.getElem?_map, List.getElem?_eq_getElem hiP, List.getElem?_eq_getElem hiQ,
    Option.map_some, Option.some.injEq] at this
  exact this

theorem iia_sat (F : SWF n m) (hF : IIA F) :
    ∀ c ∈ iiaClauses n m, clauseVal (assign F) c = true := by
  intro c hc
  unfold iiaClauses at hc
  simp only [List.mem_flatMap] at hc
  obtain ⟨p, hp, k, _, rr, hrr, hc⟩ := hc
  obtain ⟨hxy, hy⟩ := mem_pairs.mp hp
  have hx : p.1 < m := Nat.lt_trans hxy hy
  have hne : p.1 ≠ p.2 := Nat.ne_of_lt hxy
  obtain ⟨h1, h2⟩ := mem_pairsOf hrr
  unfold members at h1 h2
  simp only [List.mem_map, List.mem_filter, beq_iff_eq] at h1 h2
  obtain ⟨e1, ⟨he1, hk1⟩, hr1⟩ := h1
  obtain ⟨e2, ⟨he2, hk2⟩, hr2⟩ := h2
  have hP1 : e1.1 ∈ profiles n m := List.mem_of_getElem? (mem_numbered he1)
  have hP2 : e2.1 ∈ profiles n m := List.mem_of_getElem? (mem_numbered he2)
  have heq : soc F e1.1 p.1 p.2 = soc F e2.1 p.1 p.2 :=
    hF _ _ _ _ (sig_agree hP1 hP2 (hk1.trans hk2.symm))
  have l1 := litVal_lit F he1 hx hy hne
  have l2 := litVal_lit F he2 hx hy hne
  rw [hr1] at l1
  rw [hr2] at l2
  simp only [List.mem_cons, List.mem_nil_iff, or_false] at hc
  unfold clauseVal
  rcases hc with rfl | rfl <;>
    simp only [List.any_cons, List.any_nil, Bool.or_false, litVal_neg, l1, l2, heq] <;>
    cases soc F e2.1 p.1 p.2 <;> rfl

theorem nd_sat (F : SWF n m) (hF : NonDictatorial F) :
    ∀ c ∈ ndClauses n m, clauseVal (assign F) c = true := by
  intro c hc
  unfold ndClauses at hc
  simp only [List.mem_map, List.mem_range] at hc
  obtain ⟨i, hi, rfl⟩ := hc
  have hnd := hF ⟨i, hi⟩
  unfold Dictator at hnd
  simp only [Classical.not_forall, Bool.not_eq_true] at hnd
  obtain ⟨Q, x, y, hq, hfq⟩ := hnd
  -- the listed form of `Q` and its number
  let L : List (List Nat) := List.ofFn (fun j => (Q j).1)
  have hL : L ∈ profiles n m := by
    rw [mem_profiles]
    refine ⟨List.length_ofFn, ?_⟩
    intro b hb
    obtain ⟨j, rfl⟩ := List.mem_ofFn.mp hb
    exact (Q j).2
  have hLQ : toProfile n m L = Q := by
    funext j
    apply Subtype.ext
    rw [toProfile_val hL j]
    have hj : j.1 < L.length := by simp [L]
    rw [getD_of_lt hj]
    simp [L]
  obtain ⟨r, hr⟩ := List.mem_iff_getElem?.mp hL
  have he : (L, r) ∈ numbered n m := List.mem_zipIdx_iff_getElem?.mpr hr
  obtain ⟨mx, my⟩ := mem_of_above hq
  have hx : x < m := ((Q ⟨i, hi⟩).2.2.2 x).mp mx
  have hy : y < m := ((Q ⟨i, hi⟩).2.2.2 y).mp my
  have hne := ne_of_above hq
  have hmem : neg (lit m r x y) ∈ ndClause n m i := by
    unfold ndClause
    simp only [List.mem_flatMap, List.mem_map, List.mem_filter]
    refine ⟨(L, r), he, (x, y), ⟨mem_ordPairs_of hx hy hne, ?_⟩, rfl⟩
    have := toProfile_val hL ⟨i, hi⟩
    rw [hLQ] at this
    simp only at this ⊢
    rw [← this]; exact hq
  unfold clauseVal
  apply List.any_eq_true.mpr
  refine ⟨_, hmem, ?_⟩
  have := litVal_lit F he hx hy hne
  simp only at this
  rw [litVal_neg, this]
  unfold soc
  rw [hLQ, hfq]
  rfl

/-! ## The encoding theorem -/

theorem sat_of_parts {a : Assign} {parts : List (List Clause)}
    (h : ∀ part ∈ parts, ∀ c ∈ part, clauseVal a c = true) : Sat a (concat parts) := by
  intro c hc
  rw [concat_eq, List.mem_flatten] at hc
  obtain ⟨part, hp, hc⟩ := hc
  exact h part hp c hc

/-- Soundness of the encoding: a social welfare function with Pareto, IIA and non-dictatorship gives a
satisfying assignment of `arrowCNF n m`. -/
theorem arrowCNF_sound (n m : Nat) :
    (∃ F : SWF n m, Pareto F ∧ IIA F ∧ NonDictatorial F) → ∃ a, Sat a (arrowCNF n m) := by
  rintro ⟨F, hP, hI, hN⟩
  refine ⟨assign F, sat_of_parts ?_⟩
  intro part hp
  simp only [arrowParts, List.mem_cons, List.mem_nil_iff, or_false] at hp
  rcases hp with rfl | rfl | rfl | rfl
  · exact trans_sat F
  · exact pareto_sat F hP
  · exact iia_sat F hI
  · exact nd_sat F hN

/-- An unsatisfiable `arrowCNF n m` means no social welfare function on `n` voters and `m`
alternatives satisfies Pareto, IIA and non-dictatorship. Finite instance only. -/
theorem arrow_of_unsat {n m : Nat} (h : Unsat (arrowCNF n m)) :
    ¬ ∃ F : SWF n m, Pareto F ∧ IIA F ∧ NonDictatorial F := by
  intro hF
  obtain ⟨a, ha⟩ := arrowCNF_sound n m hF
  exact h a ha

/-! ## Satisfiability witnesses

A CNF with an assignment that satisfies it has no refutation: `check_sound` would give `Unsat`. Used by
the planted faults (an axiom group left out leaves a satisfiable CNF, so no theorem can follow). -/

/-- Decision procedure for `Sat`. -/
def satB (a : Assign) (f : List Clause) : Bool := f.all (clauseVal a)

theorem sat_of_satB {a : Assign} {f : List Clause} (h : satB a f = true) : Sat a f := by
  intro c hc
  exact List.all_eq_true.mp h c hc

/-- An assignment written as a bit set: variable `v` is true when bit `v` of `A` is set. -/
def bitsAssign (A : Nat) : Assign := fun v => A.testBit v

theorem no_refutation_of_sat {f : List Clause} {a : Assign} (hs : Sat a f) (steps : List Step) :
    check f steps = false := by
  cases h : check f steps
  · rfl
  · exact absurd hs (check_sound f steps h a)

end

end Custodes.Social.Arrow
