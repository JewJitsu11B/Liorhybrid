import Custodes.Optimization.LP

/-! # Shortest paths, and the absence of any path, from linear-programming certificates

A graph has nodes `0` to `n`, node 0 is the start, and `m` edges with lengths. Its linear program has one variable for
each node but the start (the potential of the node) and one row for each edge: the potential of the end minus the
potential of the start is at most the length. The objective is the potential of one node, the target.

* `le_walk`: along a walk no feasible potential grows by more than the length of the walk.
* `shortest_of_optimal`: a certificate of optimality with value `v` shows that every walk from the start to the target
  has length at least `v`, also a walk that uses an edge twice.
* `unreachable_of_unbounded`: a certificate of unboundedness shows that there is no walk to the target.
* `shortest`, `no_way`: one graph with five edges, and the same graph without its last two edges.

What this does not say: that an optimal program always has a walk of that length (the walk is given separately), or how
to find a walk or a certificate. Potentials are at least 0, as in every program of family F1. With a negative length a
certificate can be missing; none that passes is false.
-/

namespace Custodes.LP.ShortestPath
open Matrix

/-- Edge number `e` is `(a, b, w)`: from node `a` to node `b`, of length `w`. Node 0 is the start. -/
abbrev Edges (m n : ℕ) := Fin m → Fin (n + 1) × Fin (n + 1) × ℚ

variable {m n : ℕ}

/-- The edges numbered by the list lead one after the other from the first node to the last. -/
def IsWalk (E : Edges m n) : Fin (n + 1) → List (Fin m) → Fin (n + 1) → Prop
  | a, [], b => a = b
  | a, e :: p, b => (E e).1 = a ∧ IsWalk E (E e).2.1 p b

instance decWalk (E : Edges m n) : ∀ a p b, Decidable (IsWalk E a p b)
  | a, [], b => inferInstanceAs (Decidable (a = b))
  | a, e :: p, b => haveI := decWalk E (E e).2.1 p b; inferInstanceAs (Decidable ((E e).1 = a ∧ IsWalk E (E e).2.1 p b))

/-- The sum of the lengths of the edges. -/
def length (E : Edges m n) (p : List (Fin m)) : ℚ := (p.map fun e => (E e).2.2).sum

/-- The linear program of the graph: one potential per node other than the start, one row per edge. -/
def rows (E : Edges m n) : Matrix (Fin m) (Fin n) ℚ := Matrix.of fun e j =>
  (if (E e).2.1 = j.succ then 1 else 0) - (if (E e).1 = j.succ then 1 else 0)

/-- The right-hand side of the program: the lengths. -/
def cost (E : Edges m n) : Fin m → ℚ := fun e => (E e).2.2

/-- The objective: the potential of node `t + 1`. -/
def target (t : Fin n) : Fin n → ℚ := fun j => if j = t then 1 else 0

/-- The potentials with 0 at the start. -/
def pot (x : Fin n → ℝ) : Fin (n + 1) → ℝ := vecCons 0 x

/-- The sum that picks one node gives its potential, and 0 at the start. -/
theorem sum_ite_pot (x : Fin n → ℝ) (v : Fin (n + 1)) :
    ∑ j, (if v = j.succ then (1 : ℝ) else 0) * x j = pot x v := by
  refine Fin.cases ?_ (fun i => ?_) v
  · have h : ∀ j : Fin n, (0 : Fin (n + 1)) ≠ j.succ := fun j => (Fin.succ_ne_zero j).symm
    simp [pot, h]
  · simp [pot, Fin.succ_inj]

/-- A row of the program is the difference of the potentials at the two ends of its edge. -/
theorem row_eq (E : Edges m n) (x : Fin n → ℝ) (e : Fin m) :
    (rm (rows E) *ᵥ x) e = pot x (E e).2.1 - pot x (E e).1 := by
  simp only [rm, rows, Matrix.mulVec, dotProduct, Matrix.map_apply, Matrix.of_apply, Rat.cast_sub,
    apply_ite (Rat.cast : ℚ → ℝ), Rat.cast_one, Rat.cast_zero, sub_mul, Finset.sum_sub_distrib, sum_ite_pot]

/-- Along a walk a feasible potential grows by at most the length of the walk. -/
theorem le_walk (E : Edges m n) {x : Fin n → ℝ} (hx : Feasible (rm (rows E)) (rv (cost E)) x) :
    ∀ (p : List (Fin m)) (a b : Fin (n + 1)), IsWalk E a p b → pot x b ≤ pot x a + ((length E p : ℚ) : ℝ)
  | [], a, b, h => by
    have h' : a = b := h
    subst h'; simp [length]
  | e :: p, a, b, h => by
    obtain ⟨h1, h2⟩ := h
    have ih := le_walk E hx p _ b h2
    have r := hx.1 e
    rw [row_eq] at r
    have l : length E (e :: p) = cost E e + length E p := by simp [length, cost]
    have r' : pot x (E e).2.1 - pot x (E e).1 ≤ (cost E e : ℝ) := r
    rw [l, ← h1]; push_cast; linarith

/-- The value of an optimal program is a lower bound for the length of every walk to the target. -/
theorem shortest_of_optimal {E : Edges m n} {t : Fin n} {x : Fin n → ℚ} {y : Fin m → ℚ} {v : ℚ}
    (h : checkOptimal (rows E) (cost E) (target t) x y v = true) (p : List (Fin m)) (hp : IsWalk E 0 p t.succ) :
    v ≤ length E p := by
  obtain ⟨⟨x', hx', hv⟩, -⟩ := optimal_sound h
  have w := le_walk E hx' p 0 t.succ hp
  have e0 : pot x' 0 = 0 := rfl
  have e1 : pot x' t.succ = x' t := rfl
  have e2 : rv (target t) ⬝ᵥ x' = x' t := by
    simp only [rv, target, dotProduct, apply_ite (Rat.cast : ℚ → ℝ), Rat.cast_one, Rat.cast_zero]
    simp
  rw [e0, e1, ← e2, hv, zero_add] at w
  exact_mod_cast w

/-- If the program is unbounded, no walk leads to the target. -/
theorem unreachable_of_unbounded {E : Edges m n} {t : Fin n} {x r : Fin n → ℚ}
    (h : checkUnbounded (rows E) (cost E) (target t) x r = true) (p : List (Fin m)) : ¬ IsWalk E 0 p t.succ := by
  intro hp
  obtain ⟨x', hx', hM⟩ := unbounded_sound h ((length E p : ℚ) : ℝ)
  have w := le_walk E hx' p 0 t.succ hp
  have e0 : pot x' 0 = 0 := rfl
  have e1 : pot x' t.succ = x' t := rfl
  have e2 : rv (target t) ⬝ᵥ x' = x' t := by
    simp only [rv, target, dotProduct, apply_ite (Rat.cast : ℚ → ℝ), Rat.cast_one, Rat.cast_zero]
    simp
  rw [e0, e1, zero_add] at w
  rw [e2] at hM
  exact absurd w (not_le.2 hM)

/-! ## One graph, and the graph without its last two edges

The certificates shortest_path_optimal and shortest_path_unreachable of python/corpus/heldout hold these programs. -/

/-- Four nodes and five edges. -/
def graph : Edges 5 3 := ![(0, 1, 1), (0, 2, 4), (1, 2, 2), (1, 3, 6), (2, 3, 3)]

/-- The first three edges of `graph`. -/
def cut : Edges 3 3 := ![(0, 1, 1), (0, 2, 4), (1, 2, 2)]

/-- The program of `graph` with node 3 as target, as the certificate holds it. -/
theorem graph_program : rows graph = !![1, 0, 0; 0, 1, 0; -1, 1, 0; -1, 0, 1; 0, -1, 1] ∧
    cost graph = ![1, 4, 2, 6, 3] ∧ target (2 : Fin 3) = ![0, 0, 1] := by decide +kernel

/-- The program of `cut`, as the certificate holds it. -/
theorem cut_program : rows cut = !![1, 0, 0; 0, 1, 0; -1, 1, 0] ∧ cost cut = ![1, 4, 2] := by decide +kernel

/-- The edges 0, 2, 4 lead to node 3 with length 6, and no walk to node 3 is shorter. -/
theorem shortest : IsWalk graph 0 [0, 2, 4] 3 ∧ length graph [0, 2, 4] = 6 ∧
    ∀ p, IsWalk graph 0 p 3 → 6 ≤ length graph p :=
  ⟨by decide +kernel, by decide +kernel, fun p hp =>
    shortest_of_optimal (t := 2) (x := ![1, 3, 6]) (y := ![1, 0, 1, 0, 1]) (by decide +kernel) p hp⟩

/-- Without the last two edges no walk leads to node 3. -/
theorem no_way : ∀ p, ¬ IsWalk cut 0 p 3 := fun p hp =>
  unreachable_of_unbounded (t := 2) (x := ![0, 0, 0]) (r := ![0, 0, 1]) (by decide +kernel) p hp

end Custodes.LP.ShortestPath
