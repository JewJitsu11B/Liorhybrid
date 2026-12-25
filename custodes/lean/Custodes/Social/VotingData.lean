import Custodes.Social.Voting

/-! # Voting data as written (family F3)

A certificate writes alternatives and voters as plain numbers. Written straight into `Fin n`, a number outside
the range would be read as its remainder, so ballot entry 5 would count as alternative 2 when `n = 3`. The
definitions here take the plain numbers together with a proof that a `Bool` test on them holds. Without that
proof the profile of an emitted certificate does not exist, so Lean itself refuses the data.

What each test guarantees:

* `profileOK`, `countedOK`: at least one alternative, at least one voter, every ballot entry below `n`, and one
  count per ballot. `profileOf_val` and `countedProfileOf_val`: the profile holds exactly the written numbers;
  `profileOf_length` and `countedProfileOf_length`: how many voters it has.
* `altsOK`: `altsOf_val`, the list holds exactly the written numbers (tie-break order, misreport).
* `winnersOK`: the same, and no winner is listed twice (`winnersOf_val`, `winnersOf_nodup`).
* `pairsOK`: `defeater_as_written`, every written pair `[x, d]` is the one the defeater map uses for `x`.
* `dictatorOf`: the dictator is a voter of the profile (`dictator_is_voter`).

Whether a ballot is a permutation is still tested by the checkers of `Voting.lean`. Core Lean only.
-/

namespace Custodes.Social.Voting

variable {n : Nat}

/-! ### Lists of alternatives -/

/-- Every written number names an alternative. -/
def altsOK (n : Nat) (l : List Nat) : Bool := l.all fun a => decide (a < n)

theorem altsOK_iff {l : List Nat} : altsOK n l = true ↔ ∀ a ∈ l, a < n := by
  simp [altsOK]

/-- The written numbers as alternatives. -/
def altsOf (n : Nat) (l : List Nat) (h : altsOK n l = true) : List (Fin n) :=
  l.pmap (fun a ha => ⟨a, ha⟩) (altsOK_iff.mp h)

theorem altsOf_val (l : List Nat) (h : altsOK n l = true) : (altsOf n l h).map Fin.val = l := by
  simp [altsOf, List.map_pmap]

/-- Every written number names an alternative, and none is written twice. -/
def winnersOK (n : Nat) (l : List Nat) : Bool := altsOK n l && decide l.Nodup

/-- A winner list as written. -/
def winnersOf (n : Nat) (l : List Nat) (h : winnersOK n l = true) : List (Fin n) :=
  altsOf n l (Bool.and_eq_true_iff.mp h).1

theorem winnersOf_val (l : List Nat) (h : winnersOK n l = true) : (winnersOf n l h).map Fin.val = l :=
  altsOf_val l _

theorem winnersOf_nodup (l : List Nat) (h : winnersOK n l = true) : (winnersOf n l h).Nodup := by
  have hd : l.Nodup := of_decide_eq_true (Bool.and_eq_true_iff.mp h).2
  rw [← winnersOf_val l h] at hd
  exact List.Pairwise.of_map Fin.val (fun _ _ hne he => hne (congrArg Fin.val he)) hd

/-! ### Profiles -/

/-- Every entry of every ballot names an alternative. -/
def ballotsOK (n : Nat) (bs : List (List Nat)) : Bool := bs.all (altsOK n)

theorem ballotsOK_iff {bs : List (List Nat)} : ballotsOK n bs = true ↔ ∀ b ∈ bs, altsOK n b = true := by
  simp [ballotsOK]

/-- The written ballots. -/
def ballotsOf (n : Nat) (bs : List (List Nat)) (h : ballotsOK n bs = true) : List (Ballot n) :=
  bs.pmap (fun b hb => altsOf n b hb) (ballotsOK_iff.mp h)

theorem ballotsOf_val (bs : List (List Nat)) (h : ballotsOK n bs = true) :
    (ballotsOf n bs h).map (List.map Fin.val) = bs := by
  simp [ballotsOf, List.map_pmap, altsOf_val]

theorem ballotsOf_length (bs : List (List Nat)) (h : ballotsOK n bs = true) :
    (ballotsOf n bs h).length = bs.length := by
  simp [ballotsOf]

/-- One ballot per voter: an alternative, a voter, and every entry in range. -/
def profileOK (n : Nat) (bs : List (List Nat)) : Bool :=
  ballotsOK n bs && decide (0 < n ∧ 0 < bs.length)

/-- The profile as written, one ballot per voter. -/
def profileOf (n : Nat) (bs : List (List Nat)) (h : profileOK n bs = true) : Profile n :=
  ballotsOf n bs (Bool.and_eq_true_iff.mp h).1

theorem profileOf_val (bs : List (List Nat)) (h : profileOK n bs = true) :
    (profileOf n bs h).map (List.map Fin.val) = bs :=
  ballotsOf_val bs _

theorem profileOf_length (bs : List (List Nat)) (h : profileOK n bs = true) :
    (profileOf n bs h).length = bs.length ∧ 0 < (profileOf n bs h).length := by
  have hp := of_decide_eq_true (Bool.and_eq_true_iff.mp h).2
  have hl : (profileOf n bs h).length = bs.length := ballotsOf_length bs _
  exact ⟨hl, hl ▸ hp.2⟩

/-- Ballots with counts: one count per ballot, an alternative, a voter, and every entry in range. -/
def countedOK (n : Nat) (bs : List (List Nat)) (cs : List Nat) : Bool :=
  ballotsOK n bs && decide (0 < n ∧ cs.length = bs.length ∧ 0 < cs.sum)

/-- The profile as written, ballot `k` cast by `cs[k]` voters. -/
def countedProfileOf (n : Nat) (bs : List (List Nat)) (cs : List Nat) (h : countedOK n bs cs = true) :
    Profile n :=
  Profile.ofCounts (cs.zip (ballotsOf n bs (Bool.and_eq_true_iff.mp h).1))

theorem ofCounts_length (l : List (Nat × Ballot n)) :
    (Profile.ofCounts l).length = (l.map Prod.fst).sum := by
  induction l with
  | nil => rfl
  | cons cb r ih =>
    have ih' : (List.flatMap (fun cb : Nat × Ballot n => List.replicate cb.1 cb.2) r).length =
        (r.map Prod.fst).sum := ih
    simp only [Profile.ofCounts, List.flatMap_cons, List.length_append, List.length_replicate,
      List.map_cons, List.sum_cons, ih']

theorem countedProfileOf_val (bs : List (List Nat)) (cs : List Nat) (h : countedOK n bs cs = true) :
    (countedProfileOf n bs cs h).map (List.map Fin.val) =
      (cs.zip bs).flatMap fun cb => List.replicate cb.1 cb.2 := by
  have hv := ballotsOf_val bs (Bool.and_eq_true_iff.mp h).1
  conv => rhs; rw [← hv]
  simp only [countedProfileOf, Profile.ofCounts, List.map_flatMap, List.map_replicate, List.zip_map_right,
    List.flatMap_map, Prod.map, id]

theorem countedProfileOf_length (bs : List (List Nat)) (cs : List Nat) (h : countedOK n bs cs = true) :
    (countedProfileOf n bs cs h).length = cs.sum ∧ 0 < (countedProfileOf n bs cs h).length := by
  have hp := of_decide_eq_true (Bool.and_eq_true_iff.mp h).2
  have hl : (countedProfileOf n bs cs h).length = cs.sum := by
    rw [countedProfileOf, ofCounts_length, List.map_fst_zip]
    rw [ballotsOf_length]
    exact Nat.le_of_eq hp.2.1
  exact ⟨hl, hl ▸ hp.2.2⟩

/-! ### Defeaters -/

/-- Every written pair names two alternatives, and no alternative has two entries. -/
def pairsOK (n : Nat) (l : List (Nat × Nat)) : Bool :=
  (l.all fun p => decide (p.1 < n ∧ p.2 < n)) && decide (l.map Prod.fst).Nodup

theorem pairsOK_range {l : List (Nat × Nat)} (h : pairsOK n l = true) : ∀ p ∈ l, p.1 < n ∧ p.2 < n := by
  have := (Bool.and_eq_true_iff.mp h).1
  simpa using this

/-- The written defeater pairs. -/
def pairsOf (n : Nat) (l : List (Nat × Nat)) (h : pairsOK n l = true) : List (Fin n × Fin n) :=
  l.pmap (fun p hp => (⟨p.1, hp.1⟩, ⟨p.2, hp.2⟩)) (pairsOK_range h)

theorem lookup_of_mem {α β : Type} [BEq α] [LawfulBEq α] :
    ∀ {l : List (α × β)}, (l.map Prod.fst).Nodup → ∀ {a b}, (a, b) ∈ l → l.lookup a = some b
  | [], _, _, _, hm => by cases hm
  | (x, y) :: r, hd, a, b, hm => by
    simp only [List.map_cons, List.nodup_cons] at hd
    rcases List.mem_cons.mp hm with he | hr
    · cases he; simp [List.lookup]
    · have hne : (a == x) = false := by
        apply beq_eq_false_iff_ne.mpr
        intro he
        exact hd.1 (he ▸ List.mem_map.mpr ⟨(a, b), hr, rfl⟩)
      simp only [List.lookup, hne]
      exact lookup_of_mem hd.2 hr

/-- The defeater map uses every written pair as written: no pair is shadowed by an earlier one. -/
theorem defeater_as_written (l : List (Nat × Nat)) (h : pairsOK n l = true) {x d : Nat} (hm : (x, d) ∈ l) :
    ∃ hx : x < n, (defeatersOfList (pairsOf n l h) ⟨x, hx⟩).val = d := by
  have hr := pairsOK_range h (x, d) hm
  refine ⟨hr.1, ?_⟩
  have hk : ((pairsOf n l h).map Prod.fst).Nodup := by
    have hd : (l.map Prod.fst).Nodup := of_decide_eq_true (Bool.and_eq_true_iff.mp h).2
    have hv : ((pairsOf n l h).map Prod.fst).map Fin.val = l.map Prod.fst := by
      simp only [pairsOf, List.map_pmap]
      simp
    rw [← hv] at hd
    exact List.Pairwise.of_map Fin.val (fun _ _ hne he => hne (congrArg Fin.val he)) hd
  have hmem : ((⟨x, hr.1⟩ : Fin n), (⟨d, hr.2⟩ : Fin n)) ∈ pairsOf n l h := by
    simp only [pairsOf, List.mem_pmap]
    exact ⟨(x, d), hm, rfl⟩
  simp [defeatersOfList, lookup_of_mem hk hmem]

/-! ### The dictator -/

/-- The rule of dictator `j`, who must be a voter of the profile. -/
def dictatorOf (P : Profile n) (j : Nat) (_h : j < P.length) : Rule := .dictator j

/-- The rule elects the first choice of a ballot that is in the profile. -/
theorem dictator_is_voter (P : Profile n) (j : Nat) (h : j < P.length) (x : Fin n) :
    (dictatorOf P j h).score P x = if (P[j]).head? = some x then 1 else 0 := by
  simp [dictatorOf, Rule.score, List.getD, List.getElem?_eq_getElem h]

/-! ### Planted faults, each refused -/

section Examples

example : profileOK 3 [[0, 1, 2], [1, 2, 0]] = true := by decide
-- entry 5 would be read as alternative 2
example : profileOK 3 [[0, 1, 5]] = false := by decide
example : (([0, 1, 5] : Ballot 3) = [0, 1, 2]) := by decide
-- no voter: every score is 0, and `checkPlurality` alone accepts the set of all alternatives
example : profileOK 2 [] = false := by decide
example : checkPlurality ([] : Profile 2) [0, 1] = true := by decide
example : countedOK 2 [[0, 1], [1, 0]] [0, 0] = false := by decide
-- a count too few or too many
example : countedOK 2 [[0, 1], [1, 0]] [3] = false := by decide
example : countedOK 2 [[0, 1]] [3, 1] = false := by decide
example : countedOK 2 [[0, 1], [1, 0]] [3, 0] = true := by decide
-- a winner or a defeater entry written twice, or out of range
example : winnersOK 3 [0, 0] = false := by decide
example : winnersOK 3 [3] = false := by decide
example : pairsOK 3 [(0, 1), (0, 2)] = false := by decide
example : pairsOK 3 [(0, 4)] = false := by decide

end Examples

end Custodes.Social.Voting
