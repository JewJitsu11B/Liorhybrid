/-
Narrowing a set of candidate explanations by rounds of qualitative findings.

A world `w` is one complete explanation: mechanism, people, times, and the size of the effect. A finding is
the set of the worlds in which it can stand. Every input can be wrong, the list of candidates included.

Clause index:

* RO1  `mem_after`, `after_congr`, `after_anti`, `range_anti`, `bounds`, `widen`
                               rounds only remove; order and repetition do not matter; the bounds close in;
                               a longer list of candidates only widens
* RO2  `range_eq_iff`          when a finding leaves the range of answers as it was
* RO3  `truth_survives`, `empty_iff`, `blame`, `blame_not_which`
                               the truth survives when the list has it and the findings are right; an empty
                               set shows that some input is wrong and in general cannot show which
* RO4  `exists_core`, `core_blame`, `parts_not_enough`, `repair_iff`
                               the smallest conflict; no number of partial checks is enough in general; what
                               has to be withdrawn
* RO5  `tolerant_zero`, `tolerant_mono`, `tolerant_anti`, `tolerant_iff`, `tolerant_truth`,
       `tolerant_all`, `tolerant_nonempty`
                               survivors when at most `r` findings are wrong
* RO6  `silent_iff`, `settles_iff`, `partition`, `needed_iff`, `telling_iff`
                               which record is worth looking for
* RO7  `support_mono`, `support_lt`, `support_all`, `support_none`, `support_shared`
                               each further element adds support; a shared one leaves the ratio
* RO8  `nobody_harmed`, `harm_bound`
                               a qualitative finding that fixes a quantity no table of rates fixes
* RO9  `keeps_iff`, `three_ways`, `no_new_refutation`, `shows_chain`, `provenance_needed`
                               what a withdrawal does to conclusions already drawn
* RO10 `forgets`, `file_minimal`, `carry`, `carry_iff`, `late_finding`, `order_matters`, `fading_iff`, `forgiven`
                               logic with a memory: what has to be kept, how it is carried and how it may fade
* RO11 `route_iff`, `routes_agree`, `route_conflict`, `loops_fixed`, `counts_iff`, `code_order`, `loops_joint`
                               the route by which a finding is carried, loops and their holonomy
-/
import Mathlib

namespace CausalRounds

variable {W T V ι : Type*}

/-! ### RO1: rounds -/

/-- The candidates left after `k` rounds: start with the list `H`, keep what can stand with each finding. -/
def after (H : Set W) (C : ℕ → Set W) : ℕ → Set W
  | 0 => H
  | k + 1 => after H C k ∩ C k

theorem mem_after {H : Set W} {C : ℕ → Set W} {k : ℕ} {w : W} :
    w ∈ after H C k ↔ w ∈ H ∧ ∀ i < k, w ∈ C i := by
  induction k with
  | zero => simp [after]
  | succ k ih => rw [after, Set.mem_inter_iff, ih, Nat.forall_lt_succ_right, and_assoc]

/-- Only the collection of findings matters, not their order and not how often one was used. -/
theorem after_congr (H : Set W) {C C' : ℕ → Set W} {k k' : ℕ} (h : C '' Set.Iio k = C' '' Set.Iio k') :
    after H C k = after H C' k' := by
  have key : ∀ (D : ℕ → Set W) (n : ℕ) (w : W), (∀ i < n, w ∈ D i) ↔ ∀ S ∈ D '' Set.Iio n, w ∈ S := by
    intro D n w
    simp
  ext w
  rw [mem_after, mem_after, key C k w, key C' k' w, h]

theorem after_anti (H : Set W) (C : ℕ → Set W) : Antitone (after H C) :=
  antitone_nat_of_succ_le fun _ => Set.inter_subset_left

/-- The range of answers never grows from one round to a later one. -/
theorem range_anti (H : Set W) (C : ℕ → Set W) (θ : W → T) {k l : ℕ} (h : k ≤ l) :
    θ '' after H C l ⊆ θ '' after H C k := Set.image_mono (after_anti H C h)

/-- While a candidate is left and the answers on the list are bounded, the lower bound can only rise and the upper bound
can only fall. -/
theorem bounds {H : Set W} {C : ℕ → Set W} {θ : W → ℝ} (hb : BddBelow (θ '' H)) (ha : BddAbove (θ '' H))
    {k l : ℕ} (h : k ≤ l) (hne : (after H C l).Nonempty) :
    sInf (θ '' after H C k) ≤ sInf (θ '' after H C l) ∧
      sInf (θ '' after H C l) ≤ sSup (θ '' after H C l) ∧
      sSup (θ '' after H C l) ≤ sSup (θ '' after H C k) := by
  have h0 : ∀ n, θ '' after H C n ⊆ θ '' H := fun n => range_anti H C θ (Nat.zero_le n)
  have hn : (θ '' after H C l).Nonempty := hne.image θ
  obtain ⟨x, hx⟩ := id hn
  exact ⟨csInf_le_csInf (hb.mono (h0 k)) hn (range_anti H C θ h),
    (csInf_le (hb.mono (h0 l)) hx).trans (le_csSup (ha.mono (h0 l)) hx), csSup_le_csSup (ha.mono (h0 k)) hn (range_anti H C θ h)⟩

/-- Reopening the list with more candidates keeps every survivor and can only widen the range. -/
theorem widen {H H' : Set W} (C : ℕ → Set W) (h : H ⊆ H') (k : ℕ) : after H C k ⊆ after H' C k :=
  fun _ hw => mem_after.2 ⟨h (mem_after.1 hw).1, (mem_after.1 hw).2⟩

/-! ### RO2: a finding can remove candidates and leave the answer where it was -/

theorem range_eq_iff (H C : Set W) (θ : W → T) :
    θ '' (H ∩ C) = θ '' H ↔ ∀ w ∈ H, ∃ w' ∈ H ∩ C, θ w' = θ w := by
  constructor
  · intro h w hw
    exact h.symm.subset (Set.mem_image_of_mem θ hw)
  · intro h
    refine (Set.image_mono Set.inter_subset_left).antisymm ?_
    rintro _ ⟨w, hw, rfl⟩
    exact h w hw

/-! ### RO3: the truth, and the empty set -/

/-- If the actual world is on the list and every finding is right, its answer stays in the range. -/
theorem truth_survives {H : Set W} {C : ℕ → Set W} {k : ℕ} {w : W} (hw : w ∈ H) (hC : ∀ i < k, w ∈ C i)
    (θ : W → T) : w ∈ after H C k ∧ θ w ∈ θ '' after H C k :=
  ⟨mem_after.2 ⟨hw, hC⟩, Set.mem_image_of_mem θ (mem_after.2 ⟨hw, hC⟩)⟩

theorem empty_iff {H : Set W} {C : ℕ → Set W} {k : ℕ} : after H C k = ∅ ↔ ∀ w ∈ H, ∃ i < k, w ∉ C i := by
  simp only [Set.eq_empty_iff_forall_notMem, mem_after, not_and, not_forall, exists_prop]

/-- **Nothing left.** Then the actual world was not on the list or one of the findings is wrong. -/
theorem blame {H : Set W} {C : ℕ → Set W} {k : ℕ} (h : after H C k = ∅) (w : W) : w ∉ H ∨ ∃ i < k, w ∉ C i := by
  by_cases hw : w ∈ H
  · exact Or.inr (empty_iff.1 h w hw)
  · exact Or.inl hw

/-- **It cannot always say which.** One list, one finding, nothing left: in one actual world the finding is right and the list
is short, in the other the list is complete and the finding is wrong. -/
theorem blame_not_which : ∃ (H : Set Bool) (C : ℕ → Set Bool), after H C 1 = ∅ ∧
    (∃ w, w ∉ H ∧ ∀ i < 1, w ∈ C i) ∧ ∃ w, w ∈ H ∧ ∃ i < 1, w ∉ C i := by
  refine ⟨{false}, fun _ => {true}, ?_, ⟨true, by simp, by simp⟩, ⟨false, rfl, 0, one_pos, by simp⟩⟩
  rw [empty_iff]
  rintro w rfl
  exact ⟨0, one_pos, by simp⟩

/-! ### RO4: conflicts and withdrawals

Here the inputs are one family `C : ι → Set W`; the list of candidates can be one of them. Statements about smallest conflicts
need finitely many inputs: infinitely many can be a conflict that contains no smallest one. -/

/-- The inputs in `S` can all stand in one world. -/
def Fits (C : ι → Set W) (S : Set ι) : Prop := ∃ w, ∀ i ∈ S, w ∈ C i

/-- Finitely many inputs that do not fit together contain a smallest conflict: every smaller part of it fits. -/
theorem exists_core {C : ι → Set W} {S : Set ι} (hS : S.Finite) (h : ¬Fits C S) :
    ∃ K ⊆ S, ¬Fits C K ∧ ∀ U ⊂ K, Fits C U := by
  have hf : {K | K ⊆ S ∧ ¬Fits C K}.Finite := hS.finite_subsets.subset fun _ h => h.1
  obtain ⟨K, hK⟩ := hf.exists_minimal ⟨S, subset_rfl, h⟩
  refine ⟨K, hK.prop.1, hK.prop.2, fun U hU => ?_⟩
  by_contra hn
  exact hU.2 (hK.le_of_le ⟨hU.1.trans hK.prop.1, hn⟩ hU.1)

/-- Whatever the actual world is, some input of a conflict is wrong in it. -/
theorem core_blame {C : ι → Set W} {K : Set ι} (h : ¬Fits C K) (w : W) : ∃ i ∈ K, w ∉ C i := by
  by_contra hn
  push Not at hn
  exact h ⟨w, hn⟩

/-- For every `n` there are `n` inputs that do not fit together although every smaller group does. -/
theorem parts_not_enough (n : ℕ) : ¬Fits (fun i : Fin n => {w : Fin n | w ≠ i}) Set.univ ∧
    ∀ U ⊂ (Set.univ : Set (Fin n)), Fits (fun i : Fin n => {w : Fin n | w ≠ i}) U := by
  constructor
  · rintro ⟨w, hw⟩
    exact hw w trivial rfl
  · intro U hU
    obtain ⟨w, -, hw⟩ := Set.exists_of_ssubset hU
    exact ⟨w, fun i hi h => hw (h ▸ hi)⟩

/-- **What has to be withdrawn.** If the inputs are finitely many, taking back those in `D` makes the rest fit exactly when
`D` contains an input of every smallest conflict. -/
theorem repair_iff {C : ι → Set W} {S : Set ι} (hS : S.Finite) (D : Set ι) :
    Fits C (S \ D) ↔ ∀ K ⊆ S, ¬Fits C K → (∀ U ⊂ K, Fits C U) → (K ∩ D).Nonempty := by
  constructor
  · rintro ⟨w, hw⟩ K hK hn -
    obtain ⟨i, hi, hwi⟩ := core_blame hn w
    exact ⟨i, hi, by_contra fun hD => hwi (hw i ⟨hK hi, hD⟩)⟩
  · intro h
    by_contra hn
    obtain ⟨K, hK, hc, hm⟩ := exists_core (hS.subset fun _ h => h.1) hn
    obtain ⟨i, hi, hD⟩ := h K (fun _ hx => (hK hx).1) hc hm
    exact (hK hi).2 hD

/-! ### RO5: bounds that survive wrong findings -/

open Classical in
/-- The candidates that contradict at most `r` of the first `k` findings. -/
def tolerant (H : Set W) (C : ℕ → Set W) (k r : ℕ) : Set W :=
  {w | w ∈ H ∧ ((Finset.range k).filter fun i => w ∉ C i).card ≤ r}

theorem tolerant_zero (H : Set W) (C : ℕ → Set W) (k : ℕ) : tolerant H C k 0 = after H C k := by
  ext w
  simp [tolerant, mem_after, Finset.filter_eq_empty_iff]

theorem tolerant_mono (H : Set W) (C : ℕ → Set W) (k : ℕ) {r s : ℕ} (h : r ≤ s) :
    tolerant H C k r ⊆ tolerant H C k s := fun _ hw => ⟨hw.1, hw.2.trans h⟩

open Classical in
/-- For a fixed tolerance, too, further findings only remove. -/
theorem tolerant_anti (H : Set W) (C : ℕ → Set W) (r : ℕ) {k l : ℕ} (h : k ≤ l) :
    tolerant H C l r ⊆ tolerant H C k r := fun _ hw =>
  ⟨hw.1, (Finset.card_le_card (Finset.filter_subset_filter _ (Finset.range_mono h))).trans hw.2⟩

open Classical in
/-- Tolerating `r` errors is the same as taking back any `r` findings: the survivors are those left by some withdrawal
of at most `r` of the first `k`. -/
theorem tolerant_iff {H : Set W} {C : ℕ → Set W} {k r : ℕ} {w : W} : w ∈ tolerant H C k r ↔
    ∃ D ⊆ Finset.range k, D.card ≤ r ∧ w ∈ H ∧ ∀ i < k, i ∉ D → w ∈ C i := by
  constructor
  · rintro ⟨hw, hr⟩
    refine ⟨_, Finset.filter_subset _ _, hr, hw, fun i hi hD => ?_⟩
    by_contra hn
    exact hD (Finset.mem_filter.2 ⟨Finset.mem_range.2 hi, hn⟩)
  · rintro ⟨D, -, hr, hw, h⟩
    refine ⟨hw, (Finset.card_le_card fun i hi => ?_).trans hr⟩
    by_contra hD
    exact (Finset.mem_filter.1 hi).2 (h i (Finset.mem_range.1 (Finset.mem_filter.1 hi).1) hD)

open Classical in
/-- **The truth survives wrong findings** as long as no more than `r` of them are wrong and the list has it. -/
theorem tolerant_truth {H : Set W} {C : ℕ → Set W} {k r : ℕ} {w : W} (hw : w ∈ H)
    (h : ((Finset.range k).filter fun i => w ∉ C i).card ≤ r) (θ : W → T) : θ w ∈ θ '' tolerant H C k r :=
  Set.mem_image_of_mem θ ⟨hw, h⟩

open Classical in
/-- Tolerating as many errors as there are findings means having learned nothing. -/
theorem tolerant_all (H : Set W) (C : ℕ → Set W) {k r : ℕ} (h : k ≤ r) : tolerant H C k r = H :=
  Set.Subset.antisymm (fun _ hw => hw.1) fun _ hw =>
    ⟨hw, ((Finset.card_filter_le _ _).trans (Finset.card_range k).le).trans h⟩

/-- A nonempty list survives some tolerance; the least one says how many findings have to be wrong if the list is right. -/
theorem tolerant_nonempty {H : Set W} (C : ℕ → Set W) (k : ℕ) (hH : H.Nonempty) :
    ∃ r ≤ k, (tolerant H C k r).Nonempty ∧ ∀ s < r, tolerant H C k s = ∅ := by
  classical
  have hex : ∃ r, (tolerant H C k r).Nonempty := ⟨k, by rwa [tolerant_all H C le_rfl]⟩
  refine ⟨Nat.find hex, Nat.find_min' hex (by rwa [tolerant_all H C le_rfl]), Nat.find_spec hex, fun s hs => ?_⟩
  exact Set.not_nonempty_iff_eq_empty.1 (Nat.find_min hex hs)

/-! ### RO9: what a withdrawal does to conclusions already drawn

`Shows C S Q`: the inputs in `S` can all be right together, and whenever they are, `Q` holds. The first half matters:
without it a contradiction would show everything. -/

/-- The inputs in `S` fit together and leave only worlds in which `Q` holds. -/
def Shows (C : ι → Set W) (S : Set ι) (Q : Set W) : Prop := Fits C S ∧ ∀ w, (∀ i ∈ S, w ∈ C i) → w ∈ Q

/-- **When a conclusion survives the withdrawal of `D`.** If the inputs left fit together, exactly when some of the inputs
show it without any help from `D`. -/
theorem keeps_iff {C : ι → Set W} {S D : Set ι} {Q : Set W} (h : Fits C (S \ D)) :
    Shows C (S \ D) Q ↔ ∃ K ⊆ S, Disjoint K D ∧ Shows C K Q := by
  constructor
  · intro hs
    exact ⟨S \ D, fun _ hx => hx.1, Set.disjoint_left.2 fun _ hx => hx.2, hs⟩
  · rintro ⟨K, hK, hd, hs⟩
    exact ⟨h, fun w hw => hs.2 w fun i hi => hw i ⟨hK hi, Set.disjoint_left.1 hd hi⟩⟩

/-- Inputs that fit together never show a statement and its negation, and they leave it open exactly when a world of
each kind is left. -/
theorem three_ways {C : ι → Set W} {S : Set ι} (Q : Set W) (h : Fits C S) :
    ¬(Shows C S Q ∧ Shows C S Qᶜ) ∧ ((¬Shows C S Q ∧ ¬Shows C S Qᶜ) ↔
      (∃ w, (∀ i ∈ S, w ∈ C i) ∧ w ∈ Q) ∧ ∃ w, (∀ i ∈ S, w ∈ C i) ∧ w ∉ Q) := by
  refine ⟨fun ⟨a, b⟩ => ?_, fun ⟨a, b⟩ => ⟨?_, ?_⟩, fun ⟨⟨v, hv, hq⟩, w, hw, hn⟩ => ⟨fun a => hn (a.2 w hw), fun b => b.2 v hv hq⟩⟩
  · obtain ⟨w, hw⟩ := h
    exact b.2 w hw (a.2 w hw)
  · by_contra hn
    exact b ⟨h, fun w hw hq => hn ⟨w, hw, hq⟩⟩
  · by_contra hn
    exact a ⟨h, fun w hw => by_contra fun hq => hn ⟨w, hw, hq⟩⟩

/-- **Losing the support is not a refutation**: what was shown is never refuted by a withdrawal alone. -/
theorem no_new_refutation {C : ι → Set W} {S : Set ι} {Q : Set W} (h : Shows C S Q) (D : Set ι) :
    ¬Shows C (S \ D) Qᶜ := by
  intro hr
  obtain ⟨w, hw⟩ := h.1
  exact hr.2 w (fun i hi => hw i hi.1) (h.2 w hw)

/-- Dependencies add up: what follows from conclusions is shown by the union of the inputs that show them, if these fit
together. It may need fewer. -/
theorem shows_chain {J : Type*} {C : ι → Set W} {K : J → Set ι} {R : J → Set W} {Q : Set W}
    (h : ∀ j, Shows C (K j) (R j)) (hQ : ⋂ j, R j ⊆ Q) (hf : Fits C (⋃ j, K j)) : Shows C (⋃ j, K j) Q :=
  ⟨hf, fun w hw => hQ (Set.mem_iInter.2 fun j => (h j).2 w fun i hi => hw i (Set.mem_iUnion.2 ⟨j, hi⟩))⟩

/-- **The result does not say what it rests on**: two files of evidence with the same worlds left and the same
conclusion; the same finding is withdrawn from both; one keeps the conclusion, in the other it is open. -/
theorem provenance_needed : ∃ (C C' : Bool → Set Bool) (Q : Set Bool), C true = C' true ∧
    (∀ w, (∀ i, w ∈ C i) ↔ ∀ i, w ∈ C' i) ∧ Shows C Set.univ Q ∧ Shows C' Set.univ Q ∧
    Shows C (Set.univ \ {true}) Q ∧ ¬Shows C' (Set.univ \ {true}) Q ∧ ¬Shows C' (Set.univ \ {true}) Qᶜ := by
  refine ⟨fun _ => {true}, fun i => if i then {true} else Set.univ, {true}, ?_⟩
  simp [Shows, Fits]

/-! ### RO10: logic with a memory

Fixed findings that are only added need no memory: the worlds left and the new finding give the next round. Withdrawals,
findings that depend on earlier ones and weights that fade need one in general, and a late finding cannot be applied to the
present states alone. -/

/-- **The worlds left forget**: no rule gets the worlds back from the worlds left and the finding withdrawn. -/
theorem forgets : ¬∃ g : Set Bool → Set Bool → Set Bool, ∀ A B, g (A ∩ B) A = B := by
  rintro ⟨g, hg⟩
  have h1 := hg {true} {true}
  have h2 := hg {true} Set.univ
  rw [Set.inter_self] at h1
  rw [Set.inter_univ, h1] at h2
  have : false ∈ ({true} : Set Bool) := h2 ▸ Set.mem_univ false
  simp at this

/-- **Nothing less than the file will do**: two files leave the same worlds after every withdrawal exactly when each
finding cuts the list in the same way in both. -/
theorem file_minimal {H : Set W} {C C' : ι → Set W} :
    (∀ D : Set ι, {w ∈ H | ∀ i ∉ D, w ∈ C i} = {w ∈ H | ∀ i ∉ D, w ∈ C' i}) ↔ ∀ i, H ∩ C i = H ∩ C' i := by
  constructor
  · intro h i
    have := h {j | j ≠ i}
    simpa [Set.ext_iff] using this
  · intro h D
    ext w
    refine and_congr_right fun hw => forall₂_congr fun i _ => ?_
    have := Set.ext_iff.1 (h i) w
    simpa [hw] using this

/-- Findings carried to another time and joined there leave at least what is left if they are joined first. -/
theorem carry (T : W → V) (A B : Set W) : T '' (A ∩ B) ⊆ T '' A ∩ T '' B := Set.image_inter_subset T A B

/-- **Carrying loses nothing** for all pairs of findings exactly when no two worlds are carried to the same place. -/
theorem carry_iff (T : W → V) : (∀ A B : Set W, T '' (A ∩ B) = T '' A ∩ T '' B) ↔ Function.Injective T := by
  refine ⟨fun h x y hxy => ?_, fun h A B => Set.image_inter h⟩
  by_contra hne
  have hm : T x ∈ T '' ({x} ∩ {y}) := by
    rw [h]
    exact ⟨⟨x, rfl, rfl⟩, ⟨y, rfl, hxy.symm⟩⟩
  obtain ⟨z, ⟨rfl, hz⟩, -⟩ := hm
  exact hne hz

/-- **A late finding**: two sets of histories (past, present) with the same present states; the same finding about the
past leaves one present state in the first and the other in the second. -/
theorem late_finding : ∃ L L' : Set (Bool × Bool), Prod.snd '' L = Prod.snd '' L' ∧
    Prod.snd '' (L ∩ {h | h.1 = true}) = {true} ∧ Prod.snd '' (L' ∩ {h | h.1 = true}) = {false} := by
  refine ⟨{h | h.2 = h.1}, {h | h.2 = !h.1}, ?_, ?_, ?_⟩ <;> ext b <;> cases b <;> simp

/-- If what a finding says may depend on the findings before it, the order can matter. -/
theorem order_matters : ∃ c : List Bool → Bool → Set Bool,
    c [] true ∩ c [true] false = {true} ∧ c [] false ∩ c [false] true = {false} := by
  refine ⟨fun h _ => {w | ∀ q ∈ h, w = q}, ?_, ?_⟩ <;> ext b <;> cases b <;> simp

/-- The weighted misfit of a world: the newest finding first, the one of `n` rounds ago with weight `κ n`. -/
def score : (ℕ → ℝ) → List ℝ → ℝ
  | _, [] => 0
  | κ, a :: l => κ 0 * a + score (fun n => κ (n + 1)) l

lemma score_mul (c : ℝ) (l : List ℝ) : ∀ κ : ℕ → ℝ, score (fun n => c * κ n) l = c * score κ l := by
  induction l with
  | nil => intro κ; simp [score]
  | cons a l ih => intro κ; simp only [score]; rw [ih fun n => κ (n + 1)]; ring

lemma score_one (a : ℝ) (n : ℕ) : ∀ κ : ℕ → ℝ, score κ (List.replicate n 0 ++ [a]) = κ n * a := by
  induction n with
  | zero => intro κ; simp [score]
  | succ n ih => intro κ; rw [List.replicate_succ, List.cons_append, score, ih]; ring

/-- **The score alone is enough exactly for geometric fading**: the next score is a function of the present score and the new
misfit, for all files of nonnegative misfits, if and only if every round fades the past by the same factor. -/
theorem fading_iff {κ : ℕ → ℝ} (h0 : κ 0 = 1) (hκ : ∀ n, 0 ≤ κ n) :
    (∃ u : ℝ → ℝ → ℝ, ∀ a l, 0 ≤ a → (∀ x ∈ l, 0 ≤ x) → score κ (a :: l) = u (score κ l) a) ↔ ∀ n, κ n = κ 1 ^ n := by
  constructor
  · rintro ⟨u, hu⟩
    have key : ∀ n a, 0 ≤ a → κ (n + 1) * a = u (κ n * a) 0 := by
      intro n a ha
      have := hu 0 (List.replicate n 0 ++ [a]) le_rfl (by
        intro x hx
        rcases List.mem_append.1 hx with hx | hx
        · exact (List.eq_of_mem_replicate hx).ge
        · exact (List.mem_singleton.1 hx) ▸ ha)
      rw [score_one] at this
      rw [← this, ← List.cons_append, ← List.replicate_succ, score_one]
    intro n
    induction n with
    | zero => simpa using h0
    | succ n ih =>
      have h1 := key n 1 zero_le_one
      have h2 := key 0 (κ n) (hκ n)
      rw [h0, one_mul] at h2
      rw [mul_one, mul_one, ← h2] at h1
      rw [h1, pow_succ, ← ih]
      ring
  · intro h
    refine ⟨fun s a => a + κ 1 * s, fun a l _ _ => ?_⟩
    have : (fun n => κ (n + 1)) = fun n => κ 1 * κ n := by
      funext n
      rw [h (n + 1), h n, pow_succ]
      ring
    rw [score, h0, one_mul, this, score_mul]

/-- **Forgetting is not repairing**: if the weights tend to zero, every single misfit falls below any positive
tolerance after enough rounds, whether or not the finding was wrong. -/
theorem forgiven {κ : ℕ → ℝ} (hκ : Filter.Tendsto κ Filter.atTop (nhds 0)) {r : ℝ} (hr : 0 < r) (a : ℝ) :
    ∃ N, ∀ n ≥ N, κ n * a ≤ r := by
  have h := hκ.mul_const a
  rw [zero_mul] at h
  obtain ⟨N, hN⟩ := Filter.eventually_atTop.1 (h.eventually (gt_mem_nhds hr))
  exact ⟨N, fun n hn => (hN n hn).le⟩

/-! ### RO11: the route matters

Findings are carried by one-to-one maps, so carrying loses nothing. Two routes to the same place can still disagree. Going
out by one and back by the other is a loop; what it does to the worlds is its holonomy. -/

section Routes
open Equiv

/-- Two routes carry a finding to the same place exactly when the loop they form gives the finding back. -/
theorem route_iff (f g : W ≃ V) (A : Set W) : f '' A = g '' A ↔ (f.trans g.symm) '' A = A := by
  rw [Equiv.coe_trans, Set.image_comp]
  constructor
  · intro h
    rw [h, ← Set.image_comp]
    simp
  · intro h
    conv_rhs => rw [← h]
    rw [← Set.image_comp]
    simp

/-- Two routes agree on all findings only if they are the same map. -/
theorem routes_agree (f g : W ≃ V) : (∀ A : Set W, f '' A = g '' A) ↔ f = g := by
  refine ⟨fun h => Equiv.ext fun x => ?_, fun h A => by rw [h]⟩
  have := h {x}
  simpa using this

/-- **A contradiction made by the route**: one finding, carried along two routes, contradicts itself exactly when the
loop moves it off itself. -/
theorem route_conflict (f g : W ≃ V) (A : Set W) : f '' A ∩ g '' A = ∅ ↔ (f.trans g.symm) '' A ∩ A = ∅ := by
  have h : g '' ((f.trans g.symm) '' A ∩ A) = f '' A ∩ g '' A := by
    rw [Set.image_inter g.injective, ← Set.image_comp]
    congr 1
    ext y
    simp
  rw [← h, Set.image_eq_empty]

/-- A finding that every loop of a set gives back is given back by every product of these loops and their inverses. -/
theorem loops_fixed (S : Set (Perm W)) (A : Set W) :
    (∀ h ∈ Subgroup.closure S, h '' A = A) ↔ ∀ h ∈ S, h '' A = A := by
  refine ⟨fun H h hh => H h (Subgroup.subset_closure hh), fun H h hh => ?_⟩
  induction hh using Subgroup.closure_induction with
  | mem x hx => exact H x hx
  | one => simp
  | mul x y _ _ hx hy => rw [Perm.coe_mul, Set.image_comp, hy, hx]
  | inv x _ hx =>
    conv_lhs => rw [← hx]
    rw [← Set.image_comp, ← Perm.coe_mul, inv_mul_cancel]
    simp

/-- **When counting is enough**: the result of a sequence of steps depends only on how often each step occurs, for all
sequences, exactly when the steps commute. -/
theorem counts_iff (s : ι → Perm W) :
    (∀ l l' : List ι, l.Perm l' → (l.map s).prod = (l'.map s).prod) ↔ ∀ i j, Commute (s i) (s j) := by
  constructor
  · intro h i j
    have := h [i, j] [j, i] (List.Perm.swap j i [])
    simp only [List.map_cons, List.map_nil, List.prod_cons, List.prod_nil, mul_one] at this
    exact this
  · intro h l l' hl
    induction hl with
    | nil => rfl
    | cons x _ ih => simp [ih]
    | swap x y l => simp only [List.map_cons, List.prod_cons, ← mul_assoc]; rw [(h y x).eq]
    | trans _ _ h1 h2 => exact h1.trans h2

/-- Two exchanges of three codes: what the first code becomes depends on their order, and the loop out by one order and
back by the other gives no code back. -/
theorem code_order : swap (1 : Fin 3) 2 (swap 0 1 0) = 2 ∧ swap (0 : Fin 3) 1 (swap 1 2 0) = 1 ∧
    ∀ x : Fin 3, ((swap 0 1).trans (swap 1 2)).trans ((swap 1 2).trans (swap 0 1)).symm x ≠ x := by decide

/-- **Each loop spares something, together they spare nothing**: the only sets that both exchanges give back are the
empty one and the whole list. -/
theorem loops_joint : (swap (0 : Fin 3) 1) '' {2} = {2} ∧ (swap (1 : Fin 3) 2) '' {0} = {0} ∧
    ∀ A : Set (Fin 3), (swap 0 1) '' A = A → (swap 1 2) '' A = A → A = ∅ ∨ A = Set.univ := by
  refine ⟨by simp [Set.image_singleton, swap_apply_of_ne_of_ne], by simp [Set.image_singleton, swap_apply_of_ne_of_ne], ?_⟩
  intro A h1 h2
  have e1 : (0 : Fin 3) ∈ A ↔ 1 ∈ A := by
    constructor <;> intro h
    · rw [← h1]; exact ⟨0, h, by decide⟩
    · rw [← h1]; exact ⟨1, h, by decide⟩
  have e2 : (1 : Fin 3) ∈ A ↔ 2 ∈ A := by
    constructor <;> intro h
    · rw [← h2]; exact ⟨1, h, by decide⟩
    · rw [← h2]; exact ⟨2, h, by decide⟩
  by_cases h : (0 : Fin 3) ∈ A
  · right; ext x; fin_cases x <;> simp [h, e1.1 h, e2.1 (e1.1 h)]
  · left; ext x; fin_cases x
    · simpa using h
    · simpa using fun h' => h (e1.2 h')
    · simpa using fun h' => h (e1.2 (e2.2 h'))

end Routes

/-! ### RO6: which record is worth looking for

A record is a function `X` of the world; seeing the value `v` keeps the candidates with `X w = v`. -/

/-- A record removes nothing, whatever it shows, exactly when all candidates predict the same. -/
theorem silent_iff (H : Set W) (X : W → V) :
    (∀ w ∈ H, H ∩ X ⁻¹' {X w} = H) ↔ ∀ w ∈ H, ∀ w' ∈ H, X w' = X w := by
  simp only [Set.inter_eq_left]
  exact Iff.rfl

/-- A record settles the question, whatever it shows, exactly when candidates that predict the same agree on the answer. -/
theorem settles_iff (H : Set W) (X : W → V) (θ : W → T) :
    (∀ w ∈ H, (θ '' (H ∩ X ⁻¹' {X w})).Subsingleton) ↔ ∀ w ∈ H, ∀ w' ∈ H, X w' = X w → θ w' = θ w := by
  constructor
  · intro h w hw w' hw' hX
    exact h w hw ⟨w', ⟨hw', hX⟩, rfl⟩ ⟨w, ⟨hw, rfl⟩, rfl⟩
  · rintro h w hw _ ⟨a, ⟨ha, hXa⟩, rfl⟩ _ ⟨b, ⟨hb, hXb⟩, rfl⟩
    exact (h w hw a ha hXa).trans (h w hw b hb hXb).symm

/-- The possible results of a record share the candidates out among themselves, each to one result. -/
theorem partition [DecidableEq V] (H : Finset W) (X : W → V) :
    ∑ v ∈ H.image X, (H.filter fun w => X w = v).card = H.card :=
  (Finset.card_eq_sum_card_image X H).symm

/-- **A needed sign.** Its absence removes the explanation `A` exactly when every candidate of `A` predicts it. -/
theorem needed_iff (H A X : Set W) : (H ∩ Xᶜ) ∩ A = ∅ ↔ H ∩ A ⊆ X := by
  constructor
  · intro h w hw
    by_contra hn
    exact (h.subset ⟨⟨hw.1, hn⟩, hw.2⟩ : w ∈ (∅ : Set W))
  · intro h
    ext w
    simp only [Set.mem_inter_iff, Set.mem_compl_iff, Set.mem_empty_iff_false, iff_false, not_and, and_imp]
    exact fun hw hn hA => hn (h ⟨hw, hA⟩)

/-- **A telling sign.** Its presence leaves only `A` exactly when no other candidate predicts it. -/
theorem telling_iff (H A X : Set W) : H ∩ X ⊆ A ↔ H ∩ Aᶜ ⊆ Xᶜ :=
  ⟨fun h _ hw hX => hw.2 (h ⟨hw.1, hX⟩), fun h _ hw => by_contra fun hA => h ⟨hw.1, hA⟩ hw.2⟩

/-! ### RO7: support, when there are weights -/

section Support

variable [DecidableEq W] (m : W → ℝ) {H E F : Finset W}

/-- The share of the weight of `E` that lies in `H`. -/
noncomputable def support (m : W → ℝ) (H E : Finset W) : ℝ := (∑ w ∈ H ∩ E, m w) / ∑ w ∈ E, m w

/-- If the explanation needs `E` and `F`, finding `F` as well never lowers its probability. -/
theorem support_mono (hm : ∀ w, 0 ≤ m w) (hE : H ⊆ E) (hF : H ⊆ F) (h0 : 0 < ∑ w ∈ E ∩ F, m w) :
    support m H E ≤ support m H (E ∩ F) := by
  rw [support, support, Finset.inter_eq_left.2 hE, Finset.inter_eq_left.2 (Finset.subset_inter hE hF)]
  exact div_le_div_of_nonneg_left (Finset.sum_nonneg fun w _ => hm w) h0
    (Finset.sum_le_sum_of_subset_of_nonneg Finset.inter_subset_left fun w _ _ => hm w)

/-- It raises it, unless the explanation was impossible or the further element was already certain. -/
theorem support_lt (hE : H ⊆ E) (hF : H ⊆ F) (hH : 0 < ∑ w ∈ H, m w) (h0 : 0 < ∑ w ∈ E ∩ F, m w)
    (h : ∑ w ∈ E ∩ F, m w < ∑ w ∈ E, m w) : support m H E < support m H (E ∩ F) := by
  rw [support, support, Finset.inter_eq_left.2 hE, Finset.inter_eq_left.2 (Finset.subset_inter hE hF)]
  exact div_lt_div_of_pos_left hH h0 h

theorem support_all (h0 : 0 < ∑ w ∈ H, m w) : support m H H = 1 := by
  rw [support, Finset.inter_self, div_self h0.ne']

theorem support_none (h : Disjoint H E) : support m H E = 0 := by
  rw [support, Finset.disjoint_iff_inter_eq_empty.1 h, Finset.sum_empty, zero_div]

/-- An element that two rivals share leaves the ratio of their probabilities as it was. -/
theorem support_shared {G : Finset W} (hE : H ⊆ E) (hF : H ⊆ F) (gE : G ⊆ E) (gF : G ⊆ F) :
    support m H (E ∩ F) * support m G E = support m G (E ∩ F) * support m H E := by
  rw [support, support, support, support, Finset.inter_eq_left.2 hE, Finset.inter_eq_left.2 gE,
    Finset.inter_eq_left.2 (Finset.subset_inter hE hF), Finset.inter_eq_left.2 (Finset.subset_inter gE gF)]
  ring

end Support

/-! ### RO8: a finding without a number that fixes a number

`j a b` is the share of people with outcome `a` under treatment and `b` without it; `p` and `q` are the two rates. -/

/-- If nobody is harmed, the share of people helped is the difference of the two rates. -/
theorem nobody_harmed {p q : ℝ} {j : Bool → Bool → ℝ} (hp : j true true + j true false = p)
    (hq : j true true + j false true = q) (h : j false true = 0) :
    j true false = p - q := by
  linarith

/-- If at most a share `e` is harmed, the share helped exceeds the difference by at most `e`, and is never below it. -/
theorem harm_bound {p q e : ℝ} {j : Bool → Bool → ℝ} (hp : j true true + j true false = p)
    (hq : j true true + j false true = q) (h0 : 0 ≤ j false true)
    (h : j false true ≤ e) : p - q ≤ j true false ∧ j true false ≤ p - q + e := by
  constructor <;> linarith

end CausalRounds

#print axioms CausalRounds.mem_after
#print axioms CausalRounds.after_congr
#print axioms CausalRounds.after_anti
#print axioms CausalRounds.range_anti
#print axioms CausalRounds.bounds
#print axioms CausalRounds.widen
#print axioms CausalRounds.range_eq_iff
#print axioms CausalRounds.truth_survives
#print axioms CausalRounds.empty_iff
#print axioms CausalRounds.blame
#print axioms CausalRounds.blame_not_which
#print axioms CausalRounds.exists_core
#print axioms CausalRounds.core_blame
#print axioms CausalRounds.parts_not_enough
#print axioms CausalRounds.repair_iff
#print axioms CausalRounds.tolerant_zero
#print axioms CausalRounds.tolerant_mono
#print axioms CausalRounds.tolerant_anti
#print axioms CausalRounds.tolerant_iff
#print axioms CausalRounds.tolerant_truth
#print axioms CausalRounds.tolerant_all
#print axioms CausalRounds.tolerant_nonempty
#print axioms CausalRounds.keeps_iff
#print axioms CausalRounds.three_ways
#print axioms CausalRounds.no_new_refutation
#print axioms CausalRounds.shows_chain
#print axioms CausalRounds.provenance_needed
#print axioms CausalRounds.forgets
#print axioms CausalRounds.file_minimal
#print axioms CausalRounds.carry
#print axioms CausalRounds.carry_iff
#print axioms CausalRounds.late_finding
#print axioms CausalRounds.order_matters
#print axioms CausalRounds.fading_iff
#print axioms CausalRounds.forgiven
#print axioms CausalRounds.route_iff
#print axioms CausalRounds.routes_agree
#print axioms CausalRounds.route_conflict
#print axioms CausalRounds.loops_fixed
#print axioms CausalRounds.counts_iff
#print axioms CausalRounds.code_order
#print axioms CausalRounds.loops_joint
#print axioms CausalRounds.silent_iff
#print axioms CausalRounds.settles_iff
#print axioms CausalRounds.partition
#print axioms CausalRounds.needed_iff
#print axioms CausalRounds.telling_iff
#print axioms CausalRounds.support_mono
#print axioms CausalRounds.support_lt
#print axioms CausalRounds.support_all
#print axioms CausalRounds.support_none
#print axioms CausalRounds.support_shared
#print axioms CausalRounds.nobody_harmed
#print axioms CausalRounds.harm_bound
