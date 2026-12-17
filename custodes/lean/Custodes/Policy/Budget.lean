/-! # The memory-budget scheduler's grant decision, with its safety properties

Lean core only, no Mathlib. `mayGo` is the decision `python/custodes_cert/membudget.py` (`_may_go`) makes on
every poll; the Python is checked against this function, compiled, over every small case.

* `grant_safe`: granting never makes the reserved total exceed the pool.
* `release_safe`: removing reservations never increases the total.
* `fitting_ahead_first`: a waiter ahead in line that fits is never overtaken.
* `aged_not_overtaken`: a waiter ahead in line that has waited at least `bypass` is never overtaken.
* `head_goes`: a waiter that fits, with no other waiter ahead of it, is granted. -/

namespace Custodes.Budget

structure Job where
  id : Nat
  gb : Nat
  prio : Nat
  since : Nat
  deriving Repr, DecidableEq

/-- `w` is ahead of `me`: higher priority (smaller number), or the same priority and earlier. -/
def ahead (w me : Job) : Bool :=
  decide (w.prio < me.prio) || (decide (w.prio = me.prio) && decide (w.since < me.since))

/-- `w` keeps `me` waiting: another job, ahead of it, that either fits now or has waited at least `bypass`. -/
def blocks (w me : Job) (free now bypass : Nat) : Bool :=
  decide (w.id ≠ me.id) && ahead w me && (decide (w.gb ≤ free) || decide (bypass ≤ now - w.since))

/-- The grant decision: `me` fits in the free memory and no waiter blocks it. -/
def mayGo (me : Job) (ws : List Job) (free now bypass : Nat) : Bool :=
  decide (me.gb ≤ free) && ws.all (fun w => !blocks w me free now bypass)

structure State where
  pool : Nat
  granted : List Job

def used (s : State) : Nat := (s.granted.map Job.gb).sum

/-- One poll for `me`: granted if `mayGo` holds against the memory still free. -/
def grant (s : State) (me : Job) (ws : List Job) (now bypass : Nat) : State :=
  if mayGo me ws (s.pool - used s) now bypass then { s with granted := me :: s.granted } else s

/-- Releasing: keep only the reservations `keep` selects. -/
def release (s : State) (keep : Job → Bool) : State := { s with granted := s.granted.filter keep }

theorem mayGo_fits {me : Job} {ws : List Job} {free now bypass : Nat}
    (h : mayGo me ws free now bypass = true) : me.gb ≤ free := by
  unfold mayGo at h
  simp only [Bool.and_eq_true, decide_eq_true_eq] at h
  exact h.1

theorem grant_safe (s : State) (me : Job) (ws : List Job) (now bypass : Nat) (h : used s ≤ s.pool) :
    used (grant s me ws now bypass) ≤ (grant s me ws now bypass).pool := by
  unfold grant
  split
  · rename_i hg
    have hf := mayGo_fits hg
    simp only [used, List.map_cons, List.sum_cons] at hf h ⊢
    omega
  · exact h

theorem sum_filter_le (p : Job → Bool) : ∀ l : List Job, ((l.filter p).map Job.gb).sum ≤ (l.map Job.gb).sum
  | [] => by simp
  | j :: l => by
    have ih := sum_filter_le p l
    cases hp : p j <;> simp [hp] <;> omega

theorem release_safe (s : State) (keep : Job → Bool) : used (release s keep) ≤ used s :=
  sum_filter_le keep s.granted

theorem fitting_ahead_first {me w : Job} {ws : List Job} {free now bypass : Nat}
    (hw : w ∈ ws) (hne : w.id ≠ me.id) (ha : ahead w me = true) (hfit : w.gb ≤ free) :
    mayGo me ws free now bypass = false := by
  unfold mayGo
  have hb : blocks w me free now bypass = true := by
    simp [blocks, hne, ha, hfit]
  have : ws.all (fun w => !blocks w me free now bypass) = false := by
    rw [List.all_eq_false]
    exact ⟨w, hw, by simp [hb]⟩
  simp [this]

theorem aged_not_overtaken {me w : Job} {ws : List Job} {free now bypass : Nat}
    (hw : w ∈ ws) (hne : w.id ≠ me.id) (ha : ahead w me = true) (haged : bypass ≤ now - w.since) :
    mayGo me ws free now bypass = false := by
  unfold mayGo
  have hb : blocks w me free now bypass = true := by
    simp [blocks, hne, ha, haged]
  have : ws.all (fun w => !blocks w me free now bypass) = false := by
    rw [List.all_eq_false]
    exact ⟨w, hw, by simp [hb]⟩
  simp [this]

theorem head_goes {me : Job} {ws : List Job} {free now bypass : Nat} (hfit : me.gb ≤ free)
    (hhead : ∀ w ∈ ws, w.id ≠ me.id → ahead w me = false) : mayGo me ws free now bypass = true := by
  unfold mayGo
  simp only [Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true]
  refine ⟨hfit, fun w hw => ?_⟩
  by_cases hne : w.id = me.id
  · simp [blocks, hne]
  · simp [blocks, hne, hhead w hw hne]

end Custodes.Budget
