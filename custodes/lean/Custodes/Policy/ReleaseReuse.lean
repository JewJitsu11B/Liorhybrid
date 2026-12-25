import Custodes.Policy.Reuse

/-!
# What a release run takes of the reuse plan (v0.1.9.1)

An ordinary run and a warm release use what `Reuse.plan` allows. A cold release, asked for by name, uses nothing
(`cold_iff`, `narrow_cold`). The stored export of a unit is used in a release only if every key of the unit's record is
certified and not revoked (`cachedInRun_iff`).
This file can only take reuse away (`withholdCold_hit`, `narrow_unit`, `narrow_cached`): whatever it says, what `Reuse.lean`
refuses to an ordinary run stays refused. It is apart from `Reuse.lean` for that reason: a change here cannot make a
result count that an ordinary run would not use.

Lean core only. Expected axioms: none beyond propext, Classical.choice, Quot.sound.
-/

namespace Custodes.Policy.ReleaseReuse
open Custodes.Policy.Reuse

/-- `release`: this is a release run. `coldAsked`: a cold release was asked for, which means nothing in another run. -/
structure Run where
  release : Bool
  coldAsked : Bool
  deriving DecidableEq, Repr

/-- No earlier result counts in this run. -/
def Run.cold (r : Run) : Bool := r.release && r.coldAsked

/-- A run is cold exactly if it is a release and a cold one was asked for. -/
theorem cold_iff (r : Run) : r.cold = true ↔ r.release = true ∧ r.coldAsked = true := by
  simp [Run.cold]

def withhold : Answer → Answer
  | .hit _ => .withheld
  | a => a

/-- The plan as this run uses it. -/
def withholdCold (r : Run) (p : Array Answer) : Array Answer := if r.cold then p.map withhold else p

theorem withhold_ne_hit (a : Answer) (l : Nat) : withhold a ≠ .hit l := by cases a <;> simp [withhold]

/-- Every key a run uses again is one the plan allows, with the same ledger line. -/
theorem withholdCold_hit (r : Run) (p : Array Answer) (i l : Nat) (h : (withholdCold r p)[i]? = some (.hit l)) :
    p[i]? = some (.hit l) := by
  unfold withholdCold at h
  split at h
  · rw [Array.getElem?_map] at h
    cases hp : p[i]? with
    | none => simp [hp] at h
    | some a => rw [hp] at h; exact absurd (Option.some.inj h) (withhold_ne_hit a l)
  · exact h

/-- No answer is lost. -/
theorem withholdCold_size (r : Run) (p : Array Answer) : (withholdCold r p).size = p.size := by
  unfold withholdCold; split <;> simp

/-- A cold release uses no key again. -/
theorem narrow_cold (r : Run) (h : r.cold = true) (p : Array Answer) (i l : Nat) :
    (withholdCold r p)[i]? ≠ some (.hit l) := by
  intro e
  rw [withholdCold, ite_eq_left h, Array.getElem?_map] at e
  cases hp : p[i]? with
  | none => simp [hp] at e
  | some a => rw [hp] at e; exact absurd (Option.some.inj e) (withhold_ne_hit a l)

/-- A unit that this run uses again as a whole is one that an ordinary run could use again. -/
theorem narrow_unit (r : Run) (u : UnitRecord) (files : Array File) (keys : List Node)
    (h : unitReusable r.cold u files keys = true) : unitReusable false u files keys = true := by
  rw [unitReusable_iff] at h ⊢
  exact ⟨rfl, h.2⟩

/-- What a release asks of a key before it uses the stored export of a unit: certified and not revoked. Its certificate
file is not asked for: a key whose file is broken is checked again, from that export. -/
def counts (n : Node) : Bool := n.line.isSome && !n.revoked

/-- This run may use the stored export of a unit. The condition on the keys is an `and` to what `Reuse.lean` allows, so
it stands here and not there. -/
def cachedInRun (r : Run) (u : UnitRecord) (cached : List File) (keys : List Node) : Bool :=
  cachedReusable r.cold u cached && (!r.release || keys.all counts)

theorem cachedInRun_iff (r : Run) (u : UnitRecord) (cached : List File) (keys : List Node) :
    cachedInRun r u cached keys = true ↔
      ¬(r.release = true ∧ r.coldAsked = true) ∧ (∃ l, u.line = some l) ∧ u.revoked = false ∧ u.file.intact = true ∧
        cached ≠ [] ∧ (∀ f ∈ cached, f.intact = true) ∧
        (r.release = true → ∀ n ∈ keys, (∃ l, n.line = some l) ∧ n.revoked = false) := by
  have hk : (!r.release || keys.all counts) = true ↔
      (r.release = true → ∀ n ∈ keys, (∃ l, n.line = some l) ∧ n.revoked = false) := by
    cases r.release <;> simp [counts, Option.isSome_iff_exists]
  rw [cachedInRun, Bool.and_eq_true, cachedReusable_iff, hk, ← cold_iff, Bool.not_eq_true]
  simp only [and_assoc]

/-- A stored export that this run uses is one that an ordinary run could use. -/
theorem narrow_cached (r : Run) (u : UnitRecord) (cached : List File) (keys : List Node)
    (h : cachedInRun r u cached keys = true) : cachedReusable false u cached = true := by
  rw [cachedInRun, Bool.and_eq_true, cachedReusable_iff] at h
  rw [cachedReusable_iff]
  exact ⟨rfl, h.1.2⟩

/-- The text of this file, by which `custodes-decide` shows what it was built from. -/
def source : String := include_str "ReleaseReuse.lean"

end Custodes.Policy.ReleaseReuse
