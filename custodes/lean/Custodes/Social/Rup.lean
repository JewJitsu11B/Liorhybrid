/-! # An owned RUP checker for LRAT refutations (F3b)

The toolchain's own LRAT checker is proved sound, but its bodies are not exposed to the kernel, so it
runs only through compiled evaluation, which adds a trusted assumption per use and is refused by the
gate. This checker is written so that `decide +kernel` can evaluate it, and is proved sound here with
the standard axioms only.

Built from the spike `docs/plans/v017_spikes/Rup.lean` (plain lists, `Int` literals, a linear clause
database), which was sound but too slow for the three-voter Arrow instance. What changed, and why:

* **Literals are `Nat`s**: `2 v` is the variable `v`, `2 v + 1` its negation. The kernel reduces `Nat`
  arithmetic on literals with big-number primitives; `Int` goes through its definitions.
* **The assumed literals are a bit set** `τ : Nat`: membership is `Nat.testBit`, insertion is `|||` with
  a shifted one. Both are kernel primitives, so a membership test costs a few reductions however many
  literals are assumed (the spike's `List.contains` was linear in a set that reaches 486 literals).
* **The clause database is a binary trie keyed by clause id** (`Trie`): a lookup walks about `log₂ id`
  nodes instead of the whole database. The input clauses are placed in one pass (`build`, a Braun
  tree); only derived clauses are inserted one at a time (`Trie.ins`).
* **Proofs can be chunked.** `stepsOk t s₁ = true` and `stepsOk (addAll t s₁) s₂ = true` give
  `stepsOk t (s₁ ++ s₂) = true` (`stepsOk_append_of`), so a long proof is checked by several
  `decide +kernel` theorems, each its own declaration, composed by a lemma that recomputes nothing.
* **The hot loops are written with recursors** (`halves`, `build`, `propagate`, `concat`). A function
  defined by structural recursion reaches the kernel through `brecOn`, which builds a `below` tuple
  per list cell; a recursor is reduced by iota directly. Measured on the three-voter IIA-all
  instance: 17.1 s and 3.4 GB before, 11.4 s and 2.0 GB after.
* **Large CNFs are joined with `concat`**, never with a chain of `++`: `++` nests to the left, and the
  kernel then re-walks every earlier part for each later one (8.7 GB on 545 parts).

Scope: RUP steps only (no RAT). Deletions are dropped by the producer; dropping a deletion only keeps
more clauses available as hints, which is sound. A step whose id is reused overwrites the earlier entry,
which is also sound: every entry in the database is a clause that was checked or given.

DIMACS input: `ofInt` maps a DIMACS literal to its `Nat` code, and `unsatZ_of_unsat` carries
unsatisfiability back to the `Int` reading of the same CNF.
-/

namespace Custodes.Social.Rup

/- Only the kernel evaluates this checker. The compiler does not accept recursors, so definitions
that depend on `halves`, `build`, `propagate` or `concat` are left noncomputable (compiled evaluation
is not a route a certificate may take in any case). -/
noncomputable section

/-- A literal: `2 v` is the variable `v`, `2 v + 1` is its negation. -/
abbrev Lit := Nat
abbrev Clause := List Lit
abbrev Assign := Nat → Bool

/-- Value of a literal under an assignment. -/
def litVal (a : Assign) (l : Lit) : Bool := if l % 2 = 0 then a (l / 2) else !a (l / 2)

def clauseVal (a : Assign) (c : Clause) : Bool := c.any (litVal a)

/-- `a` satisfies every clause of `f`. -/
def Sat (a : Assign) (f : List Clause) : Prop := ∀ c ∈ f, clauseVal a c = true

/-- No assignment satisfies `f`. This is the whole claim an LRAT certificate makes. -/
def Unsat (f : List Clause) : Prop := ∀ a, ¬ Sat a f

/-- The complementary literal. -/
def neg (l : Lit) : Lit := if l % 2 = 0 then l + 1 else l - 1

theorem litVal_neg (a : Assign) (l : Nat) : litVal a (neg l) = !litVal a l := by
  unfold litVal neg
  by_cases h : l % 2 = 0
  · have h1 : (l + 1) % 2 = 1 := by omega
    have h2 : (l + 1) / 2 = l / 2 := by omega
    simp [h, h1, h2]
  · have h1 : (l - 1) % 2 = 0 := by omega
    have h2 : (l - 1) / 2 = l / 2 := by omega
    simp [h, h1, h2]

/-! ## The assumed literals: a bit set -/

/-- `l` is in the bit set `τ`. -/
def mem (τ : Nat) (l : Lit) : Bool := τ.testBit l

/-- Add `l` to the bit set `τ`. -/
def add (τ : Nat) (l : Lit) : Nat := τ ||| (1 <<< l)

theorem mem_add {τ l x : Nat} (h : mem (add τ l) x = true) : x = l ∨ mem τ x = true := by
  unfold mem add at h
  rw [Nat.testBit_or, Nat.one_shiftLeft, Nat.testBit_two_pow] at h
  simp only [Bool.or_eq_true, decide_eq_true_eq] at h
  rcases h with h | h
  · exact Or.inr h
  · exact Or.inl h.symm

theorem mem_zero (x : Nat) : mem 0 x = false := Nat.zero_testBit x

/-- Every literal in `τ` is true under `a`. -/
def Good (a : Assign) (τ : Nat) : Prop := ∀ x, mem τ x = true → litVal a x = true

theorem good_add {a : Assign} {τ l : Nat} (hg : Good a τ) (hl : litVal a l = true) :
    Good a (add τ l) := by
  intro x hx
  rcases mem_add hx with h | h
  · rw [h]; exact hl
  · exact hg x h

/-! ## The clause database: a binary trie keyed by id -/

inductive Trie where
  | leaf : Trie
  | node : Option Clause → Trie → Trie → Trie

namespace Trie

def val : Trie → Option Clause
  | leaf => none
  | node v _ _ => v

def left : Trie → Trie
  | leaf => leaf
  | node _ l _ => l

def right : Trie → Trie
  | leaf => leaf
  | node _ _ r => r

/-- Key `0` is the root; an odd key `k` goes left with `(k - 1) / 2`, an even key `k ≥ 2` goes right
with `(k - 2) / 2`. Every key has exactly one path. -/
def find? : Trie → Nat → Option Clause
  | leaf, _ => none
  | node v l r, k =>
    if k = 0 then v else if k % 2 = 1 then find? l ((k - 1) / 2) else find? r ((k - 2) / 2)

theorem find?_eq (t : Trie) (k : Nat) :
    t.find? k = if k = 0 then t.val else if k % 2 = 1 then t.left.find? ((k - 1) / 2)
      else t.right.find? ((k - 2) / 2) := by
  cases t with
  | leaf => simp [find?, val, left, right]
  | node v l r => simp [find?, val, left, right]

/-- Store `c` under key `k`. `fuel` bounds the depth; a key deeper than the fuel is not stored, which
only leaves the database smaller and is therefore sound. -/
def ins : Nat → Trie → Nat → Clause → Trie
  | 0, t, _, _ => t
  | fuel + 1, t, k, c =>
    if k = 0 then node (some c) t.left t.right
    else if k % 2 = 1 then node t.val (ins fuel t.left ((k - 1) / 2) c) t.right
    else node t.val t.left (ins fuel t.right ((k - 2) / 2) c)

/-- Whatever a lookup returns after an insertion was either inserted or there before. -/
theorem find?_ins {c h : Clause} : ∀ (fuel : Nat) (t : Trie) (k j : Nat),
    (ins fuel t k c).find? j = some h → h = c ∨ t.find? j = some h := by
  intro fuel
  induction fuel with
  | zero => intro t k j hf; exact Or.inr hf
  | succ n ih =>
    intro t k j hf
    rw [find?_eq t j]
    by_cases hk : k = 0
    · simp only [ins, hk, ite_true, find?] at hf
      by_cases hj : j = 0
      · simp only [hj, ite_true, Option.some.injEq] at hf
        exact Or.inl hf.symm
      · simp only [hj, ite_false] at hf ⊢
        exact Or.inr hf
    · by_cases hko : k % 2 = 1
      · simp only [ins, hk, hko, ite_false, ite_true, find?] at hf
        by_cases hj : j = 0
        · simp only [hj, ite_true] at hf ⊢; exact Or.inr hf
        · simp only [hj, ite_false] at hf ⊢
          by_cases hjo : j % 2 = 1
          · simp only [hjo, ite_true] at hf ⊢
            exact ih _ _ _ hf
          · simp only [hjo, ite_false] at hf ⊢; exact Or.inr hf
      · simp only [ins, hk, hko, ite_false, find?] at hf
        by_cases hj : j = 0
        · simp only [hj, ite_true] at hf ⊢; exact Or.inr hf
        · simp only [hj, ite_false] at hf ⊢
          by_cases hjo : j % 2 = 1
          · simp only [hjo, ite_true] at hf ⊢; exact Or.inr hf
          · simp only [hjo, ite_false] at hf ⊢
            exact ih _ _ _ hf

end Trie

/-- Depth bound for the trie: ids below `2 ^ 64` are stored. -/
def fuel : Nat := 64

/-- Every clause in the database is true under `a`. -/
def DBSat (a : Assign) (t : Trie) : Prop := ∀ k c, t.find? k = some c → clauseVal a c = true

theorem dbSat_ins {a : Assign} {t : Trie} {c : Clause} (k : Nat) (hdb : DBSat a t)
    (hc : clauseVal a c = true) : DBSat a (Trie.ins fuel t k c) := by
  intro j h hf
  rcases Trie.find?_ins fuel t k j hf with e | e
  · rw [e]; exact hc
  · exact hdb j h e

/-- The elements at even positions and at odd positions. -/
noncomputable def halves {α : Type} (l : List α) : List α × List α :=
  List.rec ([], []) (fun x _ ih => (x :: ih.2, ih.1)) l

theorem halves_nil {α : Type} : halves ([] : List α) = ([], []) := rfl
theorem halves_cons {α : Type} (x : α) (xs : List α) :
    halves (x :: xs) = (x :: (halves xs).2, (halves xs).1) := rfl

theorem mem_halves {α : Type} : ∀ (l : List α) (x : α),
    (x ∈ (halves l).1 → x ∈ l) ∧ (x ∈ (halves l).2 → x ∈ l)
  | [], _ => by simp [halves_nil]
  | y :: ys, x => by
    have ih := mem_halves ys x
    simp only [halves_cons, List.mem_cons]
    exact ⟨fun h => h.elim Or.inl (fun h' => Or.inr (ih.2 h')), fun h => Or.inr (ih.1 h)⟩

/-- The trie holding `L[k]` under key `k`, built in one pass (a Braun tree): the root holds `L[0]`, the
left subtree the odd positions, the right subtree the even positions from 2 on. Building it directly,
instead of by one insertion per clause, keeps the kernel's work and memory near linear. -/
noncomputable def build (n : Nat) : List Clause → Trie :=
  Nat.rec (fun _ => .leaf)
    (fun _ ih L => List.casesOn L .leaf
      (fun c cs => .node (some c) (ih (halves cs).1) (ih (halves cs).2))) n

theorem build_zero (L : List Clause) : build 0 L = .leaf := rfl
theorem build_nil (n : Nat) : build (n + 1) [] = .leaf := rfl
theorem build_cons (n : Nat) (c : Clause) (cs : List Clause) :
    build (n + 1) (c :: cs) = .node (some c) (build n (halves cs).1) (build n (halves cs).2) := rfl

/-- Whatever the built trie returns is an element of the list. Only this direction matters for
soundness; that keys land where DIMACS numbers them is what makes the hints of a real proof resolve. -/
theorem find?_build : ∀ (n : Nat) (L : List Clause) (j : Nat) (h : Clause),
    (build n L).find? j = some h → h ∈ L
  | 0, _, _, _, hf => by simp [build_zero, Trie.find?] at hf
  | _ + 1, [], _, _, hf => by simp [build_nil, Trie.find?] at hf
  | n + 1, c :: cs, j, h, hf => by
    simp only [build_cons, Trie.find?] at hf
    by_cases hj : j = 0
    · simp only [hj, ite_true, Option.some.injEq] at hf
      rw [← hf]; exact List.mem_cons_self
    · simp only [hj, ite_false] at hf
      apply List.mem_cons_of_mem
      by_cases hjo : j % 2 = 1
      · simp only [hjo, ite_true] at hf
        exact (mem_halves cs _).1 (find?_build n _ _ h hf)
      · simp only [hjo, ite_false] at hf
        exact (mem_halves cs _).2 (find?_build n _ _ h hf)

/-- The input database: clause `i` of `f` (counting from 1) under id `i`, as in DIMACS and LRAT.
Key `0` is empty; the keys `1, 2, ...` hold `f` as `build` places a list whose head is key `0`. -/
def initDB (f : List Clause) : Trie := .node none (build fuel (halves f).1) (build fuel (halves f).2)

theorem dbSat_initDB {a : Assign} {f : List Clause} (hs : Sat a f) : DBSat a (initDB f) := by
  intro j h hf
  simp only [initDB, Trie.find?] at hf
  by_cases hj : j = 0
  · simp [hj] at hf
  · simp only [hj, ite_false] at hf
    by_cases hjo : j % 2 = 1
    · simp only [hjo, ite_true] at hf
      exact hs h ((mem_halves f _).1 (find?_build fuel _ _ h hf))
    · simp only [hjo, ite_false] at hf
      exact hs h ((mem_halves f _).2 (find?_build fuel _ _ h hf))

/-- `List.flatten`, written with recursors so the kernel reduces it by iota directly. Certificates
join the parts of a large CNF with it. -/
noncomputable def concat {α : Type} (ls : List (List α)) : List α :=
  List.rec [] (fun l _ ih => List.rec ih (fun x _ r => x :: r) l) ls

theorem concat_eq {α : Type} (ls : List (List α)) : concat ls = ls.flatten := by
  have inner : ∀ (l acc : List α), List.rec (motive := fun _ => List α) acc (fun x _ r => x :: r) l
      = l ++ acc := by
    intro l acc
    induction l with
    | nil => rfl
    | cons x l ih => exact congrArg (x :: ·) ih
  induction ls with
  | nil => rfl
  | cons l ls ih =>
    show List.rec (motive := fun _ => List α) (concat ls) (fun x _ r => x :: r) l = (l :: ls).flatten
    rw [inner, ih, List.flatten_cons]

/-! ## Unit propagation -/

/-- Unit propagation along the hint list. `τ` holds the literals assumed true. Succeeds when some
hint clause has every literal falsified by `τ`; a hint clause with exactly one literal not falsified
adds that literal; anything else fails. -/
noncomputable def propagate (t : Trie) (τ : Nat) (hs : List Nat) : Bool :=
  List.rec (motive := fun _ => Nat → Bool) (fun _ => false)
    (fun i _ ih σ =>
      match t.find? i with
      | none => false
      | some h =>
        match h.filter (fun l => !mem σ (neg l)) with
        | [] => true
        | [l] => ih (add σ l)
        | _ :: _ :: _ => false) hs τ

theorem propagate_nil (t : Trie) (τ : Nat) : propagate t τ [] = false := rfl

theorem propagate_cons (t : Trie) (τ i : Nat) (hs : List Nat) :
    propagate t τ (i :: hs) =
      match t.find? i with
      | none => false
      | some h =>
        match h.filter (fun l => !mem τ (neg l)) with
        | [] => true
        | [l] => propagate t (add τ l) hs
        | _ :: _ :: _ => false := rfl

theorem propagate_sound (a : Assign) (t : Trie) (hdb : DBSat a t) :
    ∀ (hs : List Nat) (τ : Nat), propagate t τ hs = true → Good a τ → False := by
  intro hs
  induction hs with
  | nil => intro τ hp; rw [propagate_nil] at hp; cases hp
  | cons i hs ih =>
    intro τ hp hτ
    rw [propagate_cons] at hp
    split at hp
    · simp at hp
    · rename_i h hlk
      have hsat : clauseVal a h = true := hdb i h hlk
      unfold clauseVal at hsat
      obtain ⟨l0, hl0, hv0⟩ := List.any_eq_true.mp hsat
      -- every literal of `h` dropped by the filter is false under `a`
      have hfalse : ∀ l ∈ h, mem τ (neg l) = true → litVal a l = false := by
        intro l _ hc
        have := hτ (neg l) hc
        rw [litVal_neg] at this
        simpa using this
      have hin : l0 ∈ h.filter (fun l => !mem τ (neg l)) := by
        rw [List.mem_filter]
        refine ⟨hl0, ?_⟩
        cases hc : mem τ (neg l0)
        · rfl
        · have := hfalse l0 hl0 hc; rw [hv0] at this; cases this
      split at hp
      · rename_i hf
        rw [hf] at hin
        simp at hin
      · rename_i l hf
        rw [hf] at hin
        simp only [List.mem_singleton] at hin
        apply ih (add τ l) hp
        apply good_add hτ
        rw [← hin]; exact hv0
      · simp at hp

/-! ## RUP steps -/

/-- The bit set of the negations of the literals of `c`, added to `τ`. -/
def negAll (τ : Nat) (c : Clause) : Nat := c.foldl (fun σ l => add σ (neg l)) τ

theorem good_negAll {a : Assign} : ∀ (c : Clause) (τ : Nat), Good a τ →
    (∀ l ∈ c, litVal a l = false) → Good a (negAll τ c)
  | [], _, hg, _ => hg
  | l :: c, τ, hg, hc => by
    unfold negAll
    simp only [List.foldl_cons]
    apply good_negAll c (add τ (neg l))
    · apply good_add hg
      rw [litVal_neg, hc l List.mem_cons_self]; rfl
    · intro x hx; exact hc x (List.mem_cons_of_mem _ hx)

theorem good_zero (a : Assign) : Good a 0 := by
  intro x hx; rw [mem_zero] at hx; cases hx

/-- RUP check of clause `c` against the database with the given hints. -/
def checkRup (t : Trie) (c : Clause) (hints : List Nat) : Bool :=
  propagate t (negAll 0 c) hints

theorem checkRup_sound {a : Assign} {t : Trie} {c : Clause} {hints : List Nat}
    (hdb : DBSat a t) (hc : checkRup t c hints = true) : clauseVal a c = true := by
  cases hv : clauseVal a c
  · exfalso
    apply propagate_sound a t hdb hints _ hc
    apply good_negAll c 0 (good_zero a)
    intro l hl
    unfold clauseVal at hv
    have := List.any_eq_false.mp hv l hl
    simpa using this
  · rfl

/-- One LRAT addition step: (new id, clause, RUP hints). -/
abbrev Step := Nat × Clause × List Nat

def addStep (t : Trie) (s : Step) : Trie := Trie.ins fuel t s.1 s.2.1

/-- The database after the steps. -/
def addAll (t : Trie) (ss : List Step) : Trie := ss.foldl addStep t

/-- Every step is a checked RUP consequence of the database before it. -/
def stepsOk : Trie → List Step → Bool
  | _, [] => true
  | t, s :: rest => checkRup t s.2.1 s.2.2 && stepsOk (addStep t s) rest

theorem stepsOk_sound {a : Assign} : ∀ (ss : List Step) (t : Trie), DBSat a t →
    stepsOk t ss = true → DBSat a (addAll t ss) ∧ ∀ s ∈ ss, clauseVal a s.2.1 = true
  | [], _, hdb, _ => ⟨hdb, fun _ h => by cases h⟩
  | s :: rest, t, hdb, h => by
    simp only [stepsOk, Bool.and_eq_true] at h
    obtain ⟨hr, hrest⟩ := h
    have hcv := checkRup_sound hdb hr
    have hdb' : DBSat a (addStep t s) := dbSat_ins s.1 hdb hcv
    obtain ⟨hfin, hall⟩ := stepsOk_sound rest (addStep t s) hdb' hrest
    refine ⟨hfin, ?_⟩
    intro s' hs'
    rcases List.mem_cons.mp hs' with e | e
    · rw [e]; exact hcv
    · exact hall s' e

/-- Composition of chunks: two checked runs, the second from the database the first leaves, make one
checked run. Nothing is recomputed. -/
theorem stepsOk_append_of : ∀ {t : Trie} {s₁ s₂ : List Step},
    stepsOk t s₁ = true → stepsOk (addAll t s₁) s₂ = true → stepsOk t (s₁ ++ s₂) = true
  | _, [], _, _, h2 => h2
  | t, s :: rest, s₂, h1, h2 => by
    simp only [stepsOk, Bool.and_eq_true] at h1
    simp only [List.cons_append, stepsOk, Bool.and_eq_true]
    exact ⟨h1.1, stepsOk_append_of h1.2 h2⟩

/-- Some step derives the empty clause. -/
def derivesEmpty (ss : List Step) : Bool := ss.any (fun s => s.2.1.isEmpty)

/-- The checker: an LRAT (RUP-only) refutation of `f`. -/
def check (f : List Clause) (steps : List Step) : Bool :=
  stepsOk (initDB f) steps && derivesEmpty steps

/-- From checked steps and a derived empty clause. This is the form chunked certificates use. -/
theorem unsat_of_steps {f : List Clause} {steps : List Step}
    (h : stepsOk (initDB f) steps = true) (he : derivesEmpty steps = true) : Unsat f := by
  intro a hsat
  obtain ⟨_, hall⟩ := stepsOk_sound steps (initDB f) (dbSat_initDB hsat) h
  obtain ⟨s, hs, hemp⟩ := List.any_eq_true.mp he
  have hv := hall s hs
  rw [List.isEmpty_iff.mp hemp] at hv
  simp [clauseVal] at hv

/-- Soundness: if the checker accepts, the CNF is unsatisfiable. -/
theorem check_sound (f : List Clause) (steps : List Step) (h : check f steps = true) : Unsat f := by
  simp only [check, Bool.and_eq_true] at h
  exact unsat_of_steps h.1 h.2

/-! ## DIMACS literals -/

/-- Value of a DIMACS literal (a nonzero `Int`; `0` reads as a negative literal of variable `0`). -/
def litValZ (a : Assign) (l : Int) : Bool := if 0 < l then a l.natAbs else !(a l.natAbs)

def SatZ (a : Assign) (f : List (List Int)) : Prop := ∀ c ∈ f, c.any (litValZ a) = true

def UnsatZ (f : List (List Int)) : Prop := ∀ a, ¬ SatZ a f

/-- The `Nat` code of a DIMACS literal. -/
def ofInt (l : Int) : Lit := if 0 < l then 2 * l.natAbs else 2 * l.natAbs + 1

def ofDimacs (f : List (List Int)) : List Clause := f.map (fun c => c.map ofInt)

theorem litVal_ofInt (a : Assign) (l : Int) : litVal a (ofInt l) = litValZ a l := by
  unfold litVal ofInt litValZ
  by_cases h : 0 < l
  · have h1 : 2 * l.natAbs % 2 = 0 := by omega
    have h2 : 2 * l.natAbs / 2 = l.natAbs := by omega
    simp [h, h1, h2]
  · have h1 : (2 * l.natAbs + 1) % 2 = 1 := by omega
    have h2 : (2 * l.natAbs + 1) / 2 = l.natAbs := by omega
    simp [h, h1, h2]

theorem unsatZ_of_unsat {f : List (List Int)} (h : Unsat (ofDimacs f)) : UnsatZ f := by
  intro a hs
  apply h a
  intro c hc
  unfold ofDimacs at hc
  obtain ⟨c0, hc0, rfl⟩ := List.mem_map.mp hc
  have := hs c0 hc0
  unfold clauseVal
  rw [List.any_map]
  have e : (litVal a ∘ ofInt) = litValZ a := funext (litVal_ofInt a)
  rw [e]; exact this

/-! ## Proof of concept and planted faults

`(x1 ∨ x2) (¬x1 ∨ x2) (¬x2 ∨ x3) (¬x2 ∨ ¬x3)`; in `Nat` codes `x1 = 2`, `¬x1 = 3`, `x2 = 4`,
`¬x2 = 5`, `x3 = 6`, `¬x3 = 7`. LRAT text: `5 2 0 1 2 0` then `6 0 5 3 4 0`. -/

def cnf3 : List Clause := [[2, 4], [3, 4], [5, 6], [5, 7]]

def lrat3 : List Step := [(5, [4], [1, 2]), (6, [], [5, 3, 4])]

theorem cnf3_unsat : Unsat cnf3 := check_sound cnf3 lrat3 (by decide +kernel)

/-- The same refutation in two chunks, composed by `stepsOk_append_of`. -/
theorem cnf3_chunk0 : stepsOk (initDB cnf3) [(5, [4], [1, 2])] = true := by decide +kernel
theorem cnf3_chunk1 :
    stepsOk (addAll (initDB cnf3) [(5, [4], [1, 2])]) [(6, [], [5, 3, 4])] = true := by
  decide +kernel
theorem cnf3_unsat_chunked : Unsat cnf3 :=
  unsat_of_steps (stepsOk_append_of cnf3_chunk0 cnf3_chunk1) (by decide +kernel)

/-- The DIMACS reading of the same CNF. -/
theorem cnf3_unsatZ : UnsatZ [[1, 2], [-1, 2], [-2, 3], [-2, -3]] :=
  unsatZ_of_unsat (check_sound _ lrat3 (by decide +kernel))

/-- Planted fault, bad hint: a hint list that does not propagate to a conflict is refused. -/
theorem fault_bad_hint : check cnf3 [(5, [], [1, 3])] = false := by decide +kernel

/-- Planted fault, satisfiable CNF: drop the last clause and the same proof is refused. -/
theorem fault_satisfiable_cnf : check [[2, 4], [3, 4], [5, 6]] lrat3 = false := by decide +kernel

/-- Planted fault, tampered input clause: `¬x1 ∨ x2` changed to `¬x1 ∨ x3`. -/
theorem fault_tampered_input : check [[2, 4], [3, 6], [5, 6], [5, 7]] lrat3 = false := by
  decide +kernel

/-- Planted fault, tampered step clause: the first step claims `¬x2` instead of `x2`. -/
theorem fault_tampered_step : check cnf3 [(5, [5], [1, 2]), (6, [], [5, 3, 4])] = false := by
  decide +kernel

/-- Planted fault, a hint pointing at a later clause (id 6 is not in the database at step 5). -/
theorem fault_forward_hint : check cnf3 [(5, [4], [1, 6]), (6, [], [5, 3, 4])] = false := by
  decide +kernel

/-- Planted fault, the empty clause is never derived. -/
theorem fault_no_empty : check cnf3 [(5, [4], [1, 2])] = false := by decide +kernel

end

end Custodes.Social.Rup
