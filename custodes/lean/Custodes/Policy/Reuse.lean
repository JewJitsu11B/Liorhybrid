/-!
# When a checked declaration, or a whole unit, may be used again (v0.1.9.1, order 1)

G3 gives every declaration a key that covers its content and the keys of all it uses. A key that was certified in an
earlier run need not be checked again. This file holds that decision: `plan` for the keys of one unit, `unitReusable`
for a unit whose record names its keys, `cachedReusable` for the stored export of such a unit, and `keysStand` for the
last look of a release. `UnitRecord.state` tells a record that was altered, which is a finding, from one that is absent.

A key is used again only if the ledger certifies it, nobody has revoked it, its certificate file is the recorded one,
and every key it uses is used again too and was certified on no later line. `hit_all_below` states what follows at any
depth: nothing below a reused key is uncertified, revoked or without its file.

What is proved is the decision on given facts. Not covered: that the list names every dependency, that the hashes were
taken from the right files, that the ledger's signature was checked. A unit record stores its keys without their
dependencies, so for a whole unit every named key is good, and nothing is said about keys the record does not name.

`python/custodes_cert/declledger.py` and `gates/g3_replay.py` collect the facts. The program `custodes-decide`
(lean/CustodesDecide.lean) runs these functions.

Lean core only. Expected axioms: none beyond propext, Classical.choice, Quot.sound.
-/

namespace Custodes.Policy.Reuse

/-! ## Files -/

def isHexDigit (c : Char) : Bool := ('0' ≤ c && c ≤ '9') || ('a' ≤ c && c ≤ 'f')

/-- A sha256 as it is written everywhere here: 64 digits, small letters. -/
def isHash (s : String) : Bool := s.length == 64 && s.toList.all isHexDigit

/-- One file: the hash that was recorded for it and the hash it has now. `none`: there is no such hash (nothing was
recorded, or the file is missing or cannot be read). -/
structure File where
  recorded : Option String
  found : Option String
  deriving DecidableEq, Repr

/-- The file is there and is the recorded one. Two missing hashes are not equal, and neither are two empty texts. -/
def File.intact (f : File) : Bool :=
  match f.recorded, f.found with
  | some r, some g => isHash r && r == g
  | _, _ => false

theorem File.intact_iff (f : File) :
    f.intact = true ↔ ∃ h, isHash h = true ∧ f.recorded = some h ∧ f.found = some h := by
  obtain ⟨r, g⟩ := f
  cases r with
  | none => simp [File.intact]
  | some r =>
    cases g with
    | none => simp [File.intact]
    | some g =>
      simp only [File.intact, Bool.and_eq_true, beq_iff_eq, Option.some.injEq]
      constructor
      · rintro ⟨h, rfl⟩; exact ⟨r, h, rfl, rfl⟩
      · rintro ⟨h, hh, rfl, rfl⟩; exact ⟨hh, rfl⟩

/-- Both hashes are there and they differ: the file is not the one that was recorded. -/
def File.altered (f : File) : Bool :=
  match f.recorded, f.found with
  | some r, some g => r != g
  | _, _ => false

theorem File.altered_iff (f : File) :
    f.altered = true ↔ ∃ r g, f.recorded = some r ∧ f.found = some g ∧ r ≠ g := by
  obtain ⟨r, g⟩ := f
  cases r <;> cases g <;> simp [File.altered]

/-- A set of stored files that may stand in for new ones: there is at least one, and each is the recorded one. -/
def allIntact (fs : List File) : Bool := !fs.isEmpty && fs.all File.intact

theorem allIntact_iff (fs : List File) : allIntact fs = true ↔ fs ≠ [] ∧ ∀ f ∈ fs, f.intact = true := by
  simp [allIntact]

/-! ## Keys -/

/-- One key. `line`: the ledger line that certifies it, `none` if none does. `file`: the place of its certificate file
in the list of files, `none` if the ledger names no file for it. `deps`: the places of the keys it uses. -/
structure Node where
  line : Option Nat
  revoked : Bool
  file : Option Nat
  deps : List Nat
  deriving DecidableEq, Repr

/-- What becomes of a key: used again (with its ledger line), or the reason why it is not. `plan` never answers
`withheld`; that is for a run that takes less than the plan allows (`ReleaseReuse.lean`). -/
inductive Answer where
  | hit (line : Nat)
  | withheld
  | notCertified
  | revoked
  | depNotListed (dep : Nat)
  | depNotReusable (dep : Nat)
  | depLate (dep : Nat)
  | file
  deriving DecidableEq, Repr

def Answer.isHit : Answer → Bool
  | .hit _ => true
  | _ => false

/-- `intact` holds, for each file, whether it is the recorded one. -/
def fileOk (intact : Array Bool) (n : Node) : Bool :=
  match n.file with
  | some i => intact[i]? == some true
  | none => false

/-- The first of the keys `ds` that is not listed before this one, or is not used again. -/
def firstDead (done : Array Answer) : List Nat → Option Answer
  | [] => none
  | d :: ds => match done[d]? with
    | none => some (.depNotListed d)
    | some (.hit _) => firstDead done ds
    | some _ => some (.depNotReusable d)

/-- The first of the keys `ds` that was certified after line `l`. -/
def firstLate (done : Array Answer) (l : Nat) : List Nat → Option Answer
  | [] => none
  | d :: ds => match done[d]? with
    | some (.hit l') => if l' ≤ l then firstLate done l ds else some (.depLate d)
    | _ => some (.depNotReusable d)

/-- The answer for one key, given the answers for all keys before it. -/
def answer (intact : Array Bool) (done : Array Answer) (n : Node) : Answer :=
  match n.line with
  | none => .notCertified
  | some l =>
    if n.revoked then .revoked else
    match firstDead done n.deps with
    | some a => a
    | none => match firstLate done l n.deps with
      | some a => a
      | none => if fileOk intact n then .hit l else .file

def step (intact : Array Bool) (done : Array Answer) (n : Node) : Array Answer := done.push (answer intact done n)

/-- The answer for every key of a unit, dependencies listed first. -/
def plan (files : Array File) (ns : List Node) : Array Answer := ns.foldl (step (files.map File.intact)) #[]

/-- A certificate file that is missing or altered, met at a key that would have been used again: a finding. -/
def brokenFile (p : Array Answer) : Bool := p.any (· == .file)

/-! ### What the answer for one key means -/

/-- The certificate file of `n` is in the list and is the recorded one. -/
def Backed (files : Array File) (n : Node) : Prop := ∃ i f, n.file = some i ∧ files[i]? = some f ∧ f.intact = true

theorem fileOk_iff (files : Array File) (n : Node) : fileOk (files.map File.intact) n = true ↔ Backed files n := by
  unfold fileOk Backed
  cases h : n.file with
  | none => simp
  | some i => simp

theorem firstDead_none_iff (done : Array Answer) (ds : List Nat) :
    firstDead done ds = none ↔ ∀ d ∈ ds, ∃ l, done[d]? = some (.hit l) := by
  induction ds with
  | nil => simp [firstDead]
  | cons d ds ih =>
    simp only [firstDead, List.forall_mem_cons]
    split <;> rename_i h
    · simp [h]
    · simp [h, ih]
    · rename_i hn
      simp only [reduceCtorEq, false_iff, not_and]
      rintro ⟨l, hl⟩
      rw [h] at hl
      exact absurd (Option.some.inj hl) (hn l)

theorem firstDead_ne_hit (done : Array Answer) (l : Nat) (ds : List Nat) : firstDead done ds ≠ some (.hit l) := by
  induction ds with
  | nil => simp [firstDead]
  | cons d ds ih => simp only [firstDead]; split <;> simp_all

theorem firstLate_none_iff (done : Array Answer) (l : Nat) (ds : List Nat) :
    firstLate done l ds = none ↔ ∀ d ∈ ds, ∃ l' ≤ l, done[d]? = some (.hit l') := by
  induction ds with
  | nil => simp [firstLate]
  | cons d ds ih =>
    simp only [firstLate, List.forall_mem_cons]
    split
    · rename_i l' h
      by_cases hl : l' ≤ l <;> simp [h, hl, ih]
    · rename_i hn
      simp only [reduceCtorEq, false_iff, not_and]
      rintro ⟨l', _, hl⟩
      exact absurd hl (hn l')

theorem firstLate_ne_hit (done : Array Answer) (l m : Nat) (ds : List Nat) :
    firstLate done l ds ≠ some (.hit m) := by
  induction ds with
  | nil => simp [firstLate]
  | cons d ds ih =>
    simp only [firstLate]
    split
    · split <;> simp_all
    · simp

theorem answer_hit_iff (ok : Array Bool) (done : Array Answer) (n : Node) (l : Nat) :
    answer ok done n = .hit l ↔ n.line = some l ∧ n.revoked = false ∧ fileOk ok n = true ∧
      ∀ d ∈ n.deps, ∃ l' ≤ l, done[d]? = some (.hit l') := by
  unfold answer
  cases hl : n.line with
  | none => simp
  | some m =>
    cases hr : n.revoked with
    | true => simp
    | false =>
      simp only [Bool.false_eq_true, ite_false, Option.some.injEq, true_and]
      cases hd : firstDead done n.deps with
      | some a =>
        have hne := firstDead_ne_hit done l n.deps
        have hx : ¬ ∀ d ∈ n.deps, ∃ l, done[d]? = some (.hit l) := by
          rw [← firstDead_none_iff, hd]; simp
        constructor
        · intro h; simp only at h; rw [hd, h] at hne; exact absurd rfl hne
        · rintro ⟨_, _, h⟩
          exact absurd (fun d m => let ⟨l', _, e⟩ := h d m; ⟨l', e⟩) hx
      | none =>
        cases ht : firstLate done m n.deps with
        | some a =>
          have hne := firstLate_ne_hit done m l n.deps
          have hx := mt (firstLate_none_iff done m n.deps).mpr (by rw [ht]; simp)
          constructor
          · intro h; simp only at h; rw [ht, h] at hne; exact absurd rfl hne
          · rintro ⟨rfl, _, h⟩; exact absurd h hx
        | none =>
          have hx := (firstLate_none_iff done m n.deps).mp ht
          cases hf : fileOk ok n with
          | true =>
            simp only [ite_true, Answer.hit.injEq, true_and]
            exact ⟨fun e => ⟨e, e ▸ hx⟩, fun e => e.1⟩
          | false => simp

/-! ### What the plan means -/

theorem size_foldl (ok : Array Bool) (ns : List Node) :
    ∀ a : Array Answer, (ns.foldl (step ok) a).size = a.size + ns.length := by
  induction ns with
  | nil => simp
  | cons n ns ih => intro a; simp only [List.foldl_cons, ih, step, Array.size_push, List.length_cons]; omega

/-- Every key gets one answer. -/
theorem plan_size (files : Array File) (ns : List Node) : (plan files ns).size = ns.length := by
  simp [plan, size_foldl]

theorem foldl_prefix (ok : Array Bool) (ns : List Node) : ∀ (a : Array Answer) (i : Nat), i < a.size →
    (ns.foldl (step ok) a)[i]? = a[i]? := by
  induction ns with
  | nil => simp
  | cons n ns ih =>
    intro a i h
    simp only [List.foldl_cons]
    rw [ih _ _ (by simp [step]; omega)]
    simp [step, Array.getElem?_push, Nat.ne_of_lt h]

/-- A key is used again exactly when its own three facts hold (certified, not revoked, its file the recorded one) and
every key it uses stands earlier in the list, is used again, and was certified on no later line. -/
theorem plan_hit_iff (files : Array File) (ns : List Node) (i l : Nat) :
    (plan files ns)[i]? = some (.hit l) ↔ ∃ n, ns[i]? = some n ∧ n.line = some l ∧ n.revoked = false ∧
      Backed files n ∧ ∀ d ∈ n.deps, d < i ∧ ∃ l' ≤ l, (plan files ns)[d]? = some (.hit l') := by
  by_cases hi : i < ns.length
  · have split : ns = ns.take i ++ ns[i] :: ns.drop (i + 1) := by simp
    have hsz : (plan files (ns.take i)).size = i := by rw [plan_size]; simp; omega
    have pre : ∀ d, d < i → (plan files ns)[d]? = (plan files (ns.take i))[d]? := by
      intro d hd
      conv => lhs; rw [split]
      simp only [plan, List.foldl_append]
      exact foldl_prefix _ _ _ _ (by simpa [plan] using (by omega : d < (plan files (ns.take i)).size))
    have at_i : (plan files ns)[i]? = some (answer (files.map File.intact) (plan files (ns.take i)) ns[i]) := by
      conv => lhs; rw [split]
      have hs := hsz
      simp only [plan] at hs
      simp only [plan, List.foldl_append, List.foldl_cons]
      rw [foldl_prefix _ _ _ _ (by simp only [step, Array.size_push]; omega)]
      rw [step, Array.getElem?_push, ite_eq_left hs.symm]
    have hdone : ∀ d l', (plan files (ns.take i))[d]? = some (.hit l') ↔
        d < i ∧ (plan files ns)[d]? = some (.hit l') := by
      intro d l'
      constructor
      · intro h
        have hd : d < i := by
          have := (Array.getElem?_eq_some_iff.mp h).1; omega
        exact ⟨hd, by rw [pre d hd]; exact h⟩
      · rintro ⟨hd, h⟩; rw [← pre d hd]; exact h
    rw [at_i, Option.some.injEq, answer_hit_iff, fileOk_iff]
    constructor
    · rintro ⟨h1, h2, h3, h4⟩
      refine ⟨ns[i], by simp [hi], h1, h2, h3, fun d hd => ?_⟩
      obtain ⟨l', hl', hx⟩ := h4 d hd
      exact ⟨((hdone d l').mp hx).1, l', hl', ((hdone d l').mp hx).2⟩
    · rintro ⟨n, hn, h1, h2, h3, h4⟩
      have hnn : ns[i] = n := by simpa [hi] using hn
      rw [hnn]
      refine ⟨h1, h2, h3, fun d hd => ?_⟩
      obtain ⟨hdi, l', hl', hx⟩ := h4 d hd
      exact ⟨l', hl', (hdone d l').mpr ⟨hdi, hx⟩⟩
  · constructor
    · intro h
      have := (Array.getElem?_eq_some_iff.mp h).1; rw [plan_size] at this; omega
    · rintro ⟨n, hn, _⟩
      have := (List.getElem?_eq_some_iff.mp hn).1; omega

/-- `Under ns i j`: `j` is `i`, or a key that `i` uses, over any number of steps. -/
inductive Under (ns : List Node) : Nat → Nat → Prop
  | self (i) : Under ns i i
  | dep {i d j n} : ns[i]? = some n → d ∈ n.deps → Under ns d j → Under ns i j

/-- Whatever lies below a key that is used again, at any depth, is certified, not revoked and backed by its file. -/
theorem hit_all_below {files : Array File} {ns : List Node} {i j : Nat} (u : Under ns i j) :
    ∀ l, (plan files ns)[i]? = some (.hit l) →
      ∃ n l', ns[j]? = some n ∧ n.line = some l' ∧ l' ≤ l ∧ n.revoked = false ∧ Backed files n := by
  induction u with
  | self i =>
    intro l h
    obtain ⟨n, h0, h1, h2, h3, _⟩ := (plan_hit_iff files ns i l).mp h
    exact ⟨n, l, h0, h1, Nat.le_refl l, h2, h3⟩
  | dep hn hd _ ih =>
    intro l h
    obtain ⟨n', h0, _, _, _, h4⟩ := (plan_hit_iff files ns _ l).mp h
    rw [hn] at h0; cases h0
    obtain ⟨_, l', hl', hx⟩ := h4 _ hd
    obtain ⟨m, k, h1, h2, h3, h5, h6⟩ := ih l' hx
    exact ⟨m, k, h1, h2, Nat.le_trans h3 hl', h5, h6⟩

/-! ## Whole units -/

/-- The key's own three facts, without its dependencies: certified, not revoked, its file the recorded one. -/
def good (intact : Array Bool) (n : Node) : Bool := n.line.isSome && !n.revoked && fileOk intact n

theorem good_iff (files : Array File) (n : Node) : good (files.map File.intact) n = true ↔
    (∃ l, n.line = some l) ∧ n.revoked = false ∧ Backed files n := by
  simp only [good, Bool.and_eq_true, fileOk_iff, Option.isSome_iff_exists, Bool.not_eq_true', and_assoc]

/-- For a key listed without dependencies the plan and `good` say the same. -/
theorem answer_isHit (ok : Array Bool) (done : Array Answer) (n : Node) (h : n.deps = []) :
    (answer ok done n).isHit = good ok n := by
  unfold answer good
  rw [h]
  cases n.line <;> cases n.revoked <;> cases fileOk ok n <;> simp [firstDead, firstLate, Answer.isHit]

/-- There is at least one key, and each is good. Also the last look of a release at the keys of a unit. -/
def keysStand (files : Array File) (keys : List Node) : Bool :=
  let intact := files.map File.intact
  !keys.isEmpty && keys.all (good intact)

theorem keysStand_iff (files : Array File) (keys : List Node) : keysStand files keys = true ↔
    keys ≠ [] ∧ ∀ n ∈ keys, (∃ l, n.line = some l) ∧ n.revoked = false ∧ Backed files n := by
  simp only [keysStand, Bool.and_eq_true, Bool.not_eq_true', List.isEmpty_eq_false_iff, List.all_eq_true, good_iff]

/-- The ledger's record of a whole unit: its line, whether it is revoked, and the file that lists the unit's keys. -/
structure UnitRecord where
  line : Option Nat
  revoked : Bool
  file : File
  deriving DecidableEq, Repr

def UnitRecord.alive (u : UnitRecord) : Bool := u.line.isSome && !u.revoked && u.file.intact

theorem UnitRecord.alive_iff (u : UnitRecord) :
    u.alive = true ↔ (∃ l, u.line = some l) ∧ u.revoked = false ∧ u.file.intact = true := by
  simp only [UnitRecord.alive, Bool.and_eq_true, Bool.not_eq_true', Option.isSome_iff_exists, and_assoc]

/-- What a run learns of the record of a unit. `altered` is a finding and fails the unit. `no`: there is no record that
counts, and that alone is no finding (not in the ledger, revoked, or its file missing or unreadable). -/
inductive RecordState where
  | alive
  | altered
  | no
  deriving DecidableEq, Repr

/-- A revoked record is not asked for its file, so one that is revoked and altered is `no`. -/
def UnitRecord.state (u : UnitRecord) : RecordState :=
  if u.alive then .alive else if u.line.isSome && !u.revoked && u.file.altered then .altered else .no

theorem UnitRecord.state_alive_iff (u : UnitRecord) : u.state = .alive ↔ u.alive = true := by
  unfold UnitRecord.state
  split
  · simp [*]
  · split <;> simp [*]

/-- The finding: the ledger holds the record, nobody has revoked it, and its file has another hash than recorded. -/
theorem UnitRecord.state_altered_iff (u : UnitRecord) : u.state = .altered ↔
    (∃ l, u.line = some l) ∧ u.revoked = false ∧
      ∃ r g, u.file.recorded = some r ∧ u.file.found = some g ∧ r ≠ g := by
  have h : (u.line.isSome && !u.revoked && u.file.altered) = true ↔ (∃ l, u.line = some l) ∧ u.revoked = false ∧
      ∃ r g, u.file.recorded = some r ∧ u.file.found = some g ∧ r ≠ g := by
    simp only [Bool.and_eq_true, Bool.not_eq_true', Option.isSome_iff_exists, File.altered_iff, and_assoc]
  rw [← h]
  unfold UnitRecord.state
  split
  · rename_i ha
    obtain ⟨_, _, hi⟩ := (UnitRecord.alive_iff u).mp ha
    obtain ⟨x, _, hr, hg⟩ := (File.intact_iff _).mp hi
    have : u.file.altered = false := by simp [File.altered, hr, hg]
    simp [this]
  · split <;> simp [*]

/-- A unit is used again as a whole: the run is not cold, its record is alive, and its keys stand. -/
def unitReusable (cold : Bool) (u : UnitRecord) (files : Array File) (keys : List Node) : Bool :=
  !cold && u.alive && keysStand files keys

theorem unitReusable_iff (cold : Bool) (u : UnitRecord) (files : Array File) (keys : List Node) :
    unitReusable cold u files keys = true ↔
      cold = false ∧ (∃ l, u.line = some l) ∧ u.revoked = false ∧ u.file.intact = true ∧ keys ≠ [] ∧
        ∀ n ∈ keys, (∃ l, n.line = some l) ∧ n.revoked = false ∧ Backed files n := by
  simp only [unitReusable, UnitRecord.alive, Bool.and_eq_true, Bool.not_eq_true', Option.isSome_iff_exists,
    keysStand_iff, and_assoc]

/-- The stored export of a unit may stand in for a new one: the run is not cold, the unit's record is alive (the hashes
of the stored files stand in it), and the files are the recorded ones. The keys of the unit do not matter here: the
export is what they are checked from again. A release asks more (`ReleaseReuse.cachedInRun`). -/
def cachedReusable (cold : Bool) (u : UnitRecord) (cached : List File) : Bool :=
  !cold && u.alive && allIntact cached

theorem cachedReusable_iff (cold : Bool) (u : UnitRecord) (cached : List File) :
    cachedReusable cold u cached = true ↔
      cold = false ∧ (∃ l, u.line = some l) ∧ u.revoked = false ∧ u.file.intact = true ∧ cached ≠ [] ∧
        ∀ f ∈ cached, f.intact = true := by
  simp only [cachedReusable, Bool.and_eq_true, Bool.not_eq_true', UnitRecord.alive_iff, allIntact_iff, and_assoc]

/-- The text of this file, by which `custodes-decide` shows what it was built from. -/
def source : String := include_str "Reuse.lean"

end Custodes.Policy.Reuse
