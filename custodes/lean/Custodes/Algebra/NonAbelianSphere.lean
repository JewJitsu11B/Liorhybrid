import Custodes.Algebra.NonAbelian
import Custodes.Algebra.NonAbelianExamples

/-! # Nonabelian gluing on a simply connected nerve: every flat bundle is trivial

The nonabelian analogue of "every consistent family glues on a simply connected space", as a
checkable certificate.

## The certificate (`SCCert`)

* `root` and an ordered list `tree` of oriented edges `(a, b)`. From it `growPaths` builds, for each
  vertex `v`, a word `path v` (a list of steps as in `hol`): `path root = []`, and a tree edge whose
  end `a` (resp. `b`) is already reached and whose other end is new extends the word of the reached
  end by one step across that edge. Entries that attach no new vertex are skipped by `growPaths`; the
  checker does not trust the construction and re-checks its outcome (below).
* an ordered list `closes` of pairs `(e, t)`: the edge `e` is closed by the triangle `t ∈ N.tris`, in
  which `e` occupies any of the three positions `(i,j)`, `(j,k)`, `(i,k)` of `t = (i,j,k)` and whose
  other two edges are already handled (tree edges, or edges closed earlier in the list).

`checkSC N C : Bool` checks, all by `decide`:
1. every vertex `v` is reached: `endpt root (path v) = v`;
2. every tree edge `(a, b)` is an edge of `N` and its two words differ by that one edge:
   `path b = path a ++ [(b, true)]` or `path a = path b ++ [(a, false)]`;
3. the closing list is valid in order (`checkCloses`);
4. every edge of `N` is a tree edge or a closed edge.

## What is proved

* `trivial_of_simplyConnected`: if `checkSC N C = true`, then for **every** group `G` (any universe,
  finite or not) and **every** cocycle `g` (`IsCocycle N g`), `IsTrivial N g`. The gauge is
  `h v = (hol g root (path v))⁻¹`; on tree edges `g = h h⁻¹` holds by `hol_append`, and the cocycle
  identity on the closing triangle propagates it to each closed edge, by induction along the list.
  (The proof uses checks 1, 2, 3, 4; it does not use that tree edges are edges of `N`, which is
  checked only so that the certificate is honestly a spanning tree of the 1-skeleton.)
* `octahedron_simply_connected`: the check passes for the octahedral 2-sphere (6/12/8 cells), and
  `octahedron_every_bundle_trivial`: on it every flat `G`-bundle, for every group `G : Type`, is
  trivial.
* Contrast, the 3×3 torus of `NonAbelianExamples`: `torus_candidate_rejected` shows that the natural
  candidate (BFS tree from `0`, then the maximal greedy closure, then the 11 stuck edges each paired
  with a triangle containing it) is rejected. Moreover `torus_no_certificate` proves that **no**
  certificate for the torus passes the check: this is not a search, it follows from soundness and
  the nontrivial flat `S₃`-bundle `torus_g1` (`torus_g1_flat`, `torus_g1_obstructed`).

## What is not proved

The certificate is sufficient, not necessary, for "every cocycle is trivial": nothing here says that
a nerve on which every flat bundle is trivial (e.g. one with trivial `π₁` of its realisation) must
have a certificate, nor anything about `π₁` of a geometric realisation. The statements are about
1-cochains on the listed edges and the cocycle condition on the listed triangles only. -/

namespace Custodes.NonAbelian

variable {n : ℕ}

/-- Holonomy of a concatenated path. -/
theorem hol_append {G : Type*} [Group G] (g : Fin n → Fin n → G) :
    ∀ (a : Fin n) (p q : List (Fin n × Bool)),
      hol g a (p ++ q) = hol g a p * hol g (endpt a p) q
  | a, [], q => by simp [hol, endpt]
  | a, (b, f) :: p, q => by
    simp only [List.cons_append, hol, endpt, hol_append g b p q, mul_assoc]

/-- A simple-connectivity certificate: a rooted spanning tree (ordered edge list) and an ordered list
of edges, each closed by a triangle. -/
structure SCCert (n : ℕ) where
  root : Fin n
  tree : List (Fin n × Fin n)
  closes : List ((Fin n × Fin n) × (Fin n × Fin n × Fin n))

/-- Grow the table of tree words along the ordered tree edge list. -/
def growPaths : List (Fin n × Fin n) → List (Fin n × List (Fin n × Bool)) →
    List (Fin n × List (Fin n × Bool))
  | [], acc => acc
  | (a, b) :: rest, acc =>
    match acc.lookup a, acc.lookup b with
    | some pa, none => growPaths rest ((b, pa ++ [(b, true)]) :: acc)
    | none, some pb => growPaths rest ((a, pb ++ [(a, false)]) :: acc)
    | _, _ => growPaths rest acc

/-- The tree word of a vertex (`[]` if the vertex is not reached; check 1 rules that out). -/
def SCCert.path (C : SCCert n) (v : Fin n) : List (Fin n × Bool) :=
  ((growPaths C.tree [(C.root, [])]).lookup v).getD []

/-- The words of the two ends of a tree edge differ by a step across that edge. -/
abbrev TreeRel (P : Fin n → List (Fin n × Bool)) (e : Fin n × Fin n) : Prop :=
  P e.2 = P e.1 ++ [(e.2, true)] ∨ P e.1 = P e.2 ++ [(e.1, false)]

/-- `e` is one edge of the triangle `t` and the other two are in `H`. -/
def closesOk (H : List (Fin n × Fin n)) (e : Fin n × Fin n) (t : Fin n × Fin n × Fin n) : Bool :=
  (decide (e = (t.1, t.2.1)) && decide ((t.2.1, t.2.2) ∈ H) && decide ((t.1, t.2.2) ∈ H)) ||
  (decide (e = (t.2.1, t.2.2)) && decide ((t.1, t.2.1) ∈ H) && decide ((t.1, t.2.2) ∈ H)) ||
  (decide (e = (t.1, t.2.2)) && decide ((t.1, t.2.1) ∈ H) && decide ((t.2.1, t.2.2) ∈ H))

/-- Check the closing list in order; `H` is the list of edges handled so far. -/
def checkCloses (N : Nerve n) : List (Fin n × Fin n) →
    List ((Fin n × Fin n) × (Fin n × Fin n × Fin n)) → Bool
  | _, [] => true
  | H, (e, t) :: rest => decide (t ∈ N.tris) && closesOk H e t && checkCloses N (e :: H) rest

/-- **The simple-connectivity check.** -/
def checkSC (N : Nerve n) (C : SCCert n) : Bool :=
  decide (∀ v : Fin n, endpt C.root (C.path v) = v) &&
  decide (∀ e ∈ C.tree, e ∈ N.edges ∧ TreeRel C.path e) &&
  checkCloses N C.tree C.closes &&
  decide (∀ e ∈ N.edges, e ∈ C.tree ∨ e ∈ C.closes.map Prod.fst)

section Soundness

variable {G : Type*} [Group G]

/-- On a flat triangle, `g = h h⁻¹` on two edges forces it on the third. -/
theorem good_of_tri {g : Fin n → Fin n → G} {h : Fin n → G} {i j k : Fin n}
    (hc : g i j * g j k = g i k) {H : List (Fin n × Fin n)}
    (hH : ∀ e ∈ H, g e.1 e.2 = h e.1 * (h e.2)⁻¹) {e : Fin n × Fin n}
    (ho : closesOk H e (i, j, k) = true) : g e.1 e.2 = h e.1 * (h e.2)⁻¹ := by
  simp only [closesOk, Bool.or_eq_true, Bool.and_eq_true, decide_eq_true_eq, or_assoc,
    and_assoc] at ho
  rcases ho with ⟨rfl, h1, h2⟩ | ⟨rfl, h1, h2⟩ | ⟨rfl, h1, h2⟩
  · have a := hH _ h1; have b := hH _ h2
    simp only at a b ⊢
    have : g i j = g i k * (g j k)⁻¹ := by rw [← hc]; group
    rw [this, a, b]; group
  · have a := hH _ h1; have b := hH _ h2
    simp only at a b ⊢
    have : g j k = (g i j)⁻¹ * g i k := by rw [← hc]; group
    rw [this, a, b]; group
  · have a := hH _ h1; have b := hH _ h2
    simp only at a b ⊢
    rw [← hc, a, b]; group

/-- Soundness of the closing list: by induction along it. -/
theorem checkCloses_sound {N : Nerve n} {g : Fin n → Fin n → G} (hg : IsCocycle N g)
    (h : Fin n → G) :
    ∀ (H : List (Fin n × Fin n)) (cl : List ((Fin n × Fin n) × (Fin n × Fin n × Fin n))),
      checkCloses N H cl = true → (∀ e ∈ H, g e.1 e.2 = h e.1 * (h e.2)⁻¹) →
      ∀ e ∈ cl.map Prod.fst, g e.1 e.2 = h e.1 * (h e.2)⁻¹
  | _, [], _, _ => by simp
  | H, (e, t) :: rest, hc, hH => by
    simp only [checkCloses, Bool.and_eq_true, decide_eq_true_eq] at hc
    obtain ⟨⟨ht, ho⟩, hrest⟩ := hc
    have he : g e.1 e.2 = h e.1 * (h e.2)⁻¹ := by
      obtain ⟨i, j, k⟩ := t
      exact good_of_tri (hg _ ht) hH ho
    have ih := checkCloses_sound hg h (e :: H) rest hrest (by
      intro x hx
      rcases List.mem_cons.1 hx with rfl | hx
      · exact he
      · exact hH x hx)
    intro x hx
    simp only [List.map_cons, List.mem_cons] at hx
    rcases hx with rfl | hx
    · exact he
    · exact ih x hx

/-- **Soundness.** A passing simple-connectivity certificate makes every cocycle, with values in any
group, gauge trivial. -/
theorem trivial_of_simplyConnected {N : Nerve n} {C : SCCert n} (hC : checkSC N C = true)
    (G : Type*) [Group G] (g : Fin n → Fin n → G) (hg : IsCocycle N g) : IsTrivial N g := by
  simp only [checkSC, Bool.and_eq_true, decide_eq_true_eq] at hC
  obtain ⟨⟨⟨hend, htree⟩, hcl⟩, hall⟩ := hC
  let h : Fin n → G := fun v => (hol g C.root (C.path v))⁻¹
  have htreeGood : ∀ e ∈ C.tree, g e.1 e.2 = h e.1 * (h e.2)⁻¹ := by
    rintro ⟨a, b⟩ he
    rcases (htree _ he).2 with hr | hr
    · simp only at hr ⊢
      simp only [h, inv_inv]
      rw [hr, hol_append, hend a]
      simp [hol, step]
    · simp only at hr ⊢
      simp only [h, inv_inv]
      rw [hr, hol_append, hend b]
      simp [hol, step]
  have hclGood := checkCloses_sound hg h C.tree C.closes hcl htreeGood
  refine ⟨h, fun e he => ?_⟩
  rw [mul_one]
  rcases hall e he with ht | hc
  · exact htreeGood e ht
  · exact hclGood e hc

end Soundness

/-! ## The octahedral sphere

Vertices `0, 1, 2, 3, 4, 5` are `+e₁, −e₁, +e₂, −e₂, +e₃, −e₃`. Edges: all pairs `i < j` except the
antipodal pairs `(0,1), (2,3), (4,5)`. Triangles: one per octant, `(a, b, c)` with `a ∈ {0,1}`,
`b ∈ {2,3}`, `c ∈ {4,5}`. -/

namespace SphereExamples

open Custodes.NonAbelian.Examples

def octahedron : Nerve 6 := ⟨[(0, 2), (0, 3), (0, 4), (0, 5), (1, 2), (1, 3), (1, 4), (1, 5), (2, 4), (2, 5), (3, 4), (3, 5)], [(0, 2, 4), (0, 2, 5), (0, 3, 4), (0, 3, 5), (1, 2, 4), (1, 2, 5), (1, 3, 4), (1, 3, 5)]⟩

theorem octahedron_wf : octahedron.WellFormed := wf_of_check (by decide +kernel)

/-- Tree: the star of `+e₁` plus the edge `(−e₁, +e₂)`. Seven closures; the octant `(1, 3, 5)` is
not used (it is the one triangle left over: `χ = 6 − 12 + 8 = 2`). -/
def octahedron_cert : SCCert 6 where
  root := 0
  tree := [(0, 2), (0, 3), (0, 4), (0, 5), (1, 2)]
  closes := [((2, 4), (0, 2, 4)), ((2, 5), (0, 2, 5)), ((3, 4), (0, 3, 4)), ((3, 5), (0, 3, 5)), ((1, 4), (1, 2, 4)), ((1, 5), (1, 2, 5)), ((1, 3), (1, 3, 4))]

theorem octahedron_simply_connected : checkSC octahedron octahedron_cert = true := by
  decide +kernel

/-- **Every flat bundle on the octahedral sphere is trivial**, for every group `G`. -/
theorem octahedron_every_bundle_trivial : ∀ (G : Type) [Group G] (g : Fin 6 → Fin 6 → G),
    IsCocycle octahedron g → IsTrivial octahedron g :=
  fun G _ g hg => trivial_of_simplyConnected octahedron_simply_connected G g hg

/-! ## Contrast: the 3×3 torus -/

/-- A natural candidate: BFS tree from `0`, the maximal greedy closure (8 edges), then each of the
11 edges the closure cannot reach paired with some triangle containing it. -/
def torus_candidate : SCCert 9 where
  root := 0
  tree := [(0, 1), (0, 2), (0, 3), (0, 4), (0, 6), (0, 8), (1, 5), (1, 7)]
  closes := [((1, 4), (0, 1, 4)), ((1, 6), (0, 1, 6)), ((2, 3), (0, 2, 3)), ((2, 8), (0, 2, 8)), ((3, 4), (0, 3, 4)), ((6, 8), (0, 6, 8)), ((4, 5), (1, 4, 5)), ((6, 7), (1, 6, 7)), ((1, 2), (1, 2, 5)), ((2, 5), (1, 2, 5)), ((2, 7), (1, 2, 7)), ((3, 5), (2, 3, 5)), ((3, 6), (3, 5, 6)), ((3, 7), (3, 4, 7)), ((4, 7), (3, 4, 7)), ((4, 8), (4, 5, 8)), ((5, 6), (3, 5, 6)), ((5, 8), (4, 5, 8)), ((7, 8), (2, 7, 8))]

theorem torus_candidate_rejected : checkSC torus torus_candidate = false := by decide +kernel

/-- **No certificate exists for the torus.** Not a search: if one passed, soundness would trivialize
the flat `S₃`-bundle `torus_g1`, which has holonomy `r 1 ≠ 1` (`torus_g1_obstructed`). -/
theorem torus_no_certificate (C : SCCert 9) : checkSC torus C = false := by
  cases hc : checkSC torus C
  · rfl
  · exact absurd (trivial_of_simplyConnected hc _ torus_g1 torus_g1_flat) torus_g1_obstructed

end SphereExamples

end Custodes.NonAbelian

#print axioms Custodes.NonAbelian.trivial_of_simplyConnected
#print axioms Custodes.NonAbelian.SphereExamples.octahedron_simply_connected
#print axioms Custodes.NonAbelian.SphereExamples.octahedron_every_bundle_trivial
#print axioms Custodes.NonAbelian.SphereExamples.torus_candidate_rejected
#print axioms Custodes.NonAbelian.SphereExamples.torus_no_certificate
