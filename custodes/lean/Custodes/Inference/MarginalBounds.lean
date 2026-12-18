import Custodes.Algebra.Marginal
import Custodes.Optimization.LP
import Custodes.Inference.KanBounds

/-! # Marginal problems: what the marginals allow

Variables `0 .. n-1` take values in `{0, .., ar_i - 1}` (`ar` lists the arities). A *joint cell* is an
index `g < ∏ ar_i`, read in mixed radix with variable `0` fastest. A *scope* is a list of distinct
variables; its cells are read in mixed radix in the listed order, first variable fastest. A cover `sc` is
a list of scopes, and the marginal data `q` give one rational per (scope, cell) pair, scopes in order.

`margM ar sc k c` is the marginalization matrix: row `(S, o)`, column `g` is `1` iff the joint cell `g`
restricts to the cell `o` of `S`. It is defined from that meaning. For binary variables and scopes of two
variables it is the matrix `margMat` of `Algebra/Marginal.lean` (checked below on Specker's triangle and
the CHSH square), and the Farkas and global-distribution checkers of that file are reused here.

The *Fréchet class* `InClass M q` is the set of real joint distributions `p` (nonnegative, total mass
one) with `M p = q`: every joint law that matches the given tables. Bounds on a linear target
`φ p = cf ⬝ p` over the class are linear programs; F1's weak duality certifies them.

* `upper_sound`, `lower_sound`: a dual vector `y` (`Mᵀ y ≥ cf`, resp. `≤`) with `y ⬝ q = u` bounds `φ` on
  the whole class, and an attaining joint `p⋆` in the class with `φ p⋆ = u` shows the class is nonempty
  and the bound sharp. A bound over an empty class is true of nothing, so `p⋆` is required (vacuity rule).
* `verdict_sound`: from a lower and an upper certificate, the verdict against `τ` (accept iff `τ < L`,
  reject iff `U < τ`, abstain otherwise; equality abstains, as in `KanBounds.decide`) is exactly what
  holds across the whole class: accept iff every member exceeds `τ`, reject iff every member is below,
  abstain iff members on both sides (at or below, at or above) exist.
* `two_joints_sound`: two members with different targets, so the target is not identified by the tables.
* `no_joint_sound`: a Farkas vector (`Marginal.checkFarkas`) shows the class is empty.

Scope: a bound states what the given tables allow, nothing about whether the tables are right; it is not a
causal claim and chooses no dependence structure (no copula); adding a table can only narrow the range;
discrete variables only.
-/

namespace Custodes.MarginalBounds

open Matrix
open Custodes.LP (rv rm rv_dot rm_mulVec rm_vecMul)
open Custodes.Inference (Verdict)

/-! ## The marginalization matrix -/

/-- Arity of variable `i` (`1` outside the list, so a missing variable contributes nothing). -/
def arity (ar : List ℕ) (i : ℕ) : ℕ := ar.getD i 1

/-- Value of variable `i` in the joint cell `g`: mixed radix, variable `0` fastest. -/
def valAt (ar : List ℕ) (g i : ℕ) : ℕ := g / (ar.take i).prod % arity ar i

/-- The cell of scope `S` that the joint cell `g` restricts to (mixed radix over `S`, first fastest). -/
def loc (ar : List ℕ) (S : List ℕ) (g : ℕ) : ℕ :=
  S.foldr (fun v acc => valAt ar g v + arity ar v * acc) 0

/-- Number of cells of scope `S`. -/
def scopeCells (ar : List ℕ) (S : List ℕ) : ℕ := (S.map (arity ar)).prod

/-- Row labels: each scope with each of its cells, scopes in order. -/
def rows (ar : List ℕ) (sc : List (List ℕ)) : List (List ℕ × ℕ) :=
  sc.flatMap fun S => (List.range (scopeCells ar S)).map fun o => (S, o)

/-- Marginalization: row `(S, o)`, column `g` is `1` iff `g` restricted to `S` is `o`. -/
def margM (ar : List ℕ) (sc : List (List ℕ)) (k c : ℕ) : Matrix (Fin k) (Fin c) ℚ :=
  Matrix.of fun r g =>
    match (rows ar sc)[(r : ℕ)]? with
    | some (S, o) => if loc ar S (g : ℕ) = o then 1 else 0
    | none => 0

/-- Well-formed data: every arity is positive, `c` is the number of joint cells, `k` the number of
marginal cells, the cover is nonempty, and every scope lists distinct variables in range. -/
def shapeOk (ar : List ℕ) (sc : List (List ℕ)) (k c : ℕ) : Bool :=
  decide (∀ a ∈ ar, 1 ≤ a) && decide (c = ar.prod) && decide ((rows ar sc).length = k) &&
    decide (sc ≠ []) && decide (∀ S ∈ sc, S.Nodup ∧ ∀ v ∈ S, v < ar.length)

/-! ## The Fréchet class and its checkers -/

variable {k c : ℕ}

/-- `p` is a real joint distribution matching every table: `p ≥ 0`, `∑ p = 1`, `M p = q`. -/
def InClass (M : Matrix (Fin k) (Fin c) ℚ) (q : Fin k → ℚ) (p : Fin c → ℝ) : Prop :=
  (∀ j, 0 ≤ p j) ∧ ∑ j, p j = 1 ∧ rm M *ᵥ p = rv q

/-- A rational joint distribution matching every table (reuses `Marginal.checkGlobal`). -/
def checkJoint (M : Matrix (Fin k) (Fin c) ℚ) (q : Fin k → ℚ) (p : Fin c → ℚ) : Bool :=
  Marginal.checkGlobal M q p && decide (∑ j, p j = 1)

/-- Sharp upper bound `u` on `cf ⬝ p`: dual `Mᵀ y ≥ cf` with `y ⬝ q = u`, and an attaining joint `p`. -/
def checkUpper (M : Matrix (Fin k) (Fin c) ℚ) (q : Fin k → ℚ) (cf : Fin c → ℚ) (u : ℚ)
    (y : Fin k → ℚ) (p : Fin c → ℚ) : Bool :=
  decide (∀ j, cf j ≤ (y ᵥ* M) j) && decide (y ⬝ᵥ q = u) && checkJoint M q p && decide (cf ⬝ᵥ p = u)

/-- Sharp lower bound `l` on `cf ⬝ p`: dual `Mᵀ y ≤ cf` with `y ⬝ q = l`, and an attaining joint `p`. -/
def checkLower (M : Matrix (Fin k) (Fin c) ℚ) (q : Fin k → ℚ) (cf : Fin c → ℚ) (l : ℚ)
    (y : Fin k → ℚ) (p : Fin c → ℚ) : Bool :=
  decide (∀ j, (y ᵥ* M) j ≤ cf j) && decide (y ⬝ᵥ q = l) && checkJoint M q p && decide (cf ⬝ᵥ p = l)

/-- The verdict from exact bounds: accept iff `τ < l`, reject iff `u < τ`, abstain otherwise. -/
def verdictQ (l u τ : ℚ) : Verdict :=
  if τ < l then .accept else if u < τ then .reject else .abstain

/-- Both bound certificates and the verdict `v` against `τ`. -/
def checkVerdict (M : Matrix (Fin k) (Fin c) ℚ) (q : Fin k → ℚ) (cf : Fin c → ℚ) (l u τ : ℚ)
    (yl : Fin k → ℚ) (pl : Fin c → ℚ) (yu : Fin k → ℚ) (pu : Fin c → ℚ) (v : Verdict) : Bool :=
  checkLower M q cf l yl pl && checkUpper M q cf u yu pu && decide (verdictQ l u τ = v)

/-- Two joints in the class with different targets. -/
def checkTwoJoints (M : Matrix (Fin k) (Fin c) ℚ) (q : Fin k → ℚ) (cf : Fin c → ℚ)
    (p p' : Fin c → ℚ) : Bool :=
  checkJoint M q p && checkJoint M q p' && decide (cf ⬝ᵥ p ≠ cf ⬝ᵥ p')

/-! ## Soundness, over the reals -/

lemma joint_real {M : Matrix (Fin k) (Fin c) ℚ} {q : Fin k → ℚ} {p : Fin c → ℚ}
    (h : checkJoint M q p = true) : InClass M q (rv p) := by
  simp only [checkJoint, Marginal.checkGlobal, Bool.and_eq_true, decide_eq_true_eq] at h
  obtain ⟨⟨h0, hM⟩, hs⟩ := h
  refine ⟨fun j => by exact_mod_cast h0 j, ?_, by rw [rm_mulVec, hM]⟩
  have h' : ((∑ j, p j : ℚ) : ℝ) = ∑ j, rv p j := by
    simp only [rv]; exact (map_sum (Rat.castHom ℝ) _ _).trans (by simp)
  rw [← h', hs, Rat.cast_one]

lemma le_of_dual {M : Matrix (Fin k) (Fin c) ℚ} {q : Fin k → ℚ} {cf : Fin c → ℚ} {y : Fin k → ℚ}
    (h1 : ∀ j, cf j ≤ (y ᵥ* M) j) {x : Fin c → ℝ} (hx : InClass M q x) :
    rv cf ⬝ᵥ x ≤ ((y ⬝ᵥ q : ℚ) : ℝ) := by
  have e1 : rv cf ⬝ᵥ x ≤ (rv y ᵥ* rm M) ⬝ᵥ x :=
    Finset.sum_le_sum fun j _ =>
      mul_le_mul_of_nonneg_right (by rw [rm_vecMul]; exact_mod_cast h1 j) (hx.1 j)
  rwa [← dotProduct_mulVec, hx.2.2, rv_dot] at e1

lemma ge_of_dual {M : Matrix (Fin k) (Fin c) ℚ} {q : Fin k → ℚ} {cf : Fin c → ℚ} {y : Fin k → ℚ}
    (h1 : ∀ j, (y ᵥ* M) j ≤ cf j) {x : Fin c → ℝ} (hx : InClass M q x) :
    ((y ⬝ᵥ q : ℚ) : ℝ) ≤ rv cf ⬝ᵥ x := by
  have e1 : (rv y ᵥ* rm M) ⬝ᵥ x ≤ rv cf ⬝ᵥ x :=
    Finset.sum_le_sum fun j _ =>
      mul_le_mul_of_nonneg_right (by rw [rm_vecMul]; exact_mod_cast h1 j) (hx.1 j)
  rwa [← dotProduct_mulVec, hx.2.2, rv_dot] at e1

/-- **Sharp upper bound.** No joint law matching the tables has target above `u`, and one has exactly `u`
(so the class is nonempty and the bound cannot be improved). -/
theorem upper_sound {M : Matrix (Fin k) (Fin c) ℚ} {q : Fin k → ℚ} {cf : Fin c → ℚ} {u : ℚ}
    {y : Fin k → ℚ} {p : Fin c → ℚ} (h : checkUpper M q cf u y p = true) :
    (∀ x, InClass M q x → rv cf ⬝ᵥ x ≤ u) ∧ ∃ x, InClass M q x ∧ rv cf ⬝ᵥ x = u := by
  simp only [checkUpper, Bool.and_eq_true, decide_eq_true_eq] at h
  obtain ⟨⟨⟨h1, h2⟩, hj⟩, h3⟩ := h
  refine ⟨fun x hx => ?_, rv p, joint_real hj, by rw [rv_dot, h3]⟩
  have := le_of_dual h1 hx
  rwa [h2] at this

/-- **Sharp lower bound**, the mirror image. -/
theorem lower_sound {M : Matrix (Fin k) (Fin c) ℚ} {q : Fin k → ℚ} {cf : Fin c → ℚ} {l : ℚ}
    {y : Fin k → ℚ} {p : Fin c → ℚ} (h : checkLower M q cf l y p = true) :
    (∀ x, InClass M q x → (l : ℝ) ≤ rv cf ⬝ᵥ x) ∧ ∃ x, InClass M q x ∧ rv cf ⬝ᵥ x = l := by
  simp only [checkLower, Bool.and_eq_true, decide_eq_true_eq] at h
  obtain ⟨⟨⟨h1, h2⟩, hj⟩, h3⟩ := h
  refine ⟨fun x hx => ?_, rv p, joint_real hj, by rw [rv_dot, h3]⟩
  have := ge_of_dual h1 hx
  rwa [h2] at this

/-- **The verdict is exactly what holds across the class.** The target lies in `[l, u]` for every joint
law matching the tables; the verdict is accept iff every such law has target above `τ`, reject iff every
one has it below `τ`, and abstain iff one at or below and one at or above both exist. -/
theorem verdict_sound {M : Matrix (Fin k) (Fin c) ℚ} {q : Fin k → ℚ} {cf : Fin c → ℚ} {l u τ : ℚ}
    {yl : Fin k → ℚ} {pl : Fin c → ℚ} {yu : Fin k → ℚ} {pu : Fin c → ℚ} {v : Verdict}
    (h : checkVerdict M q cf l u τ yl pl yu pu v = true) :
    (∀ x, InClass M q x → (l : ℝ) ≤ rv cf ⬝ᵥ x ∧ rv cf ⬝ᵥ x ≤ u) ∧
    (v = .accept ↔ ∀ x, InClass M q x → (τ : ℝ) < rv cf ⬝ᵥ x) ∧
    (v = .reject ↔ ∀ x, InClass M q x → rv cf ⬝ᵥ x < τ) ∧
    (v = .abstain ↔ (∃ x, InClass M q x ∧ rv cf ⬝ᵥ x ≤ τ) ∧ ∃ x, InClass M q x ∧ (τ : ℝ) ≤ rv cf ⬝ᵥ x) := by
  simp only [checkVerdict, Bool.and_eq_true, decide_eq_true_eq] at h
  obtain ⟨⟨hl, hu⟩, hv⟩ := h
  obtain ⟨Lb, xl, hxl, exl⟩ := lower_sound hl
  obtain ⟨Ub, xu, hxu, exu⟩ := upper_sound hu
  refine ⟨fun x hx => ⟨Lb x hx, Ub x hx⟩, ?_⟩
  subst hv
  unfold verdictQ
  split_ifs with h1 h2
  · have h1' : (τ : ℝ) < l := by exact_mod_cast h1
    refine ⟨iff_of_true rfl fun x hx => lt_of_lt_of_le h1' (Lb x hx), iff_of_false (by decide) ?_,
      iff_of_false (by decide) ?_⟩
    · intro hall
      have := hall xl hxl
      linarith
    · rintro ⟨⟨x, hx, hle⟩, -⟩
      have := Lb x hx
      linarith
  · have h2' : (u : ℝ) < τ := by exact_mod_cast h2
    refine ⟨iff_of_false (by decide) ?_, iff_of_true rfl fun x hx => lt_of_le_of_lt (Ub x hx) h2',
      iff_of_false (by decide) ?_⟩
    · intro hall
      have := hall xu hxu
      linarith
    · rintro ⟨-, ⟨x, hx, hge⟩⟩
      have := Ub x hx
      linarith
  · have h1' : (l : ℝ) ≤ τ := by exact_mod_cast not_lt.1 h1
    have h2' : (τ : ℝ) ≤ u := by exact_mod_cast not_lt.1 h2
    refine ⟨iff_of_false (by decide) ?_, iff_of_false (by decide) ?_, iff_of_true rfl
      ⟨⟨xl, hxl, by rw [exl]; exact h1'⟩, ⟨xu, hxu, by rw [exu]; exact h2'⟩⟩⟩
    · intro hall
      have := hall xl hxl
      linarith
    · intro hall
      have := hall xu hxu
      linarith

/-- **Not identified.** Two joint laws match every table and disagree on the target. -/
theorem two_joints_sound {M : Matrix (Fin k) (Fin c) ℚ} {q : Fin k → ℚ} {cf p p' : Fin c → ℚ}
    (h : checkTwoJoints M q cf p p' = true) :
    ∃ x x', InClass M q x ∧ InClass M q x' ∧ rv cf ⬝ᵥ x ≠ rv cf ⬝ᵥ x' := by
  simp only [checkTwoJoints, Bool.and_eq_true, decide_eq_true_eq] at h
  obtain ⟨⟨hp, hp'⟩, hne⟩ := h
  refine ⟨rv p, rv p', joint_real hp, joint_real hp', ?_⟩
  rw [rv_dot, rv_dot]
  exact_mod_cast hne

/-- **No joint law.** A Farkas vector of `Marginal.checkFarkas` excludes every real nonnegative `x` with
`M x = q`, whatever its total mass. -/
theorem no_measure_of_farkas {M : Matrix (Fin k) (Fin c) ℚ} {q y : Fin k → ℚ}
    (h : Marginal.checkFarkas M q y = true) : ¬ ∃ x : Fin c → ℝ, (∀ j, 0 ≤ x j) ∧ rm M *ᵥ x = rv q := by
  rintro ⟨x, hx, hM⟩
  obtain ⟨h1, h2⟩ := of_decide_eq_true h
  have e1 : 0 ≤ (rv y ᵥ* rm M) ⬝ᵥ x :=
    Finset.sum_nonneg fun j _ => mul_nonneg (by rw [rm_vecMul]; exact_mod_cast h1 j) (hx j)
  rw [← dotProduct_mulVec, hM, rv_dot] at e1
  have h2' : ((y ⬝ᵥ q : ℚ) : ℝ) < 0 := by exact_mod_cast h2
  linarith

/-- **The Fréchet class is empty**: no joint distribution matches the tables. -/
theorem no_joint_sound {M : Matrix (Fin k) (Fin c) ℚ} {q y : Fin k → ℚ}
    (h : Marginal.checkFarkas M q y = true) : ¬ ∃ x, InClass M q x := fun ⟨x, hx⟩ =>
  no_measure_of_farkas h ⟨x, hx.1, hx.2.2⟩

/-! ## Certificate checkers: the matrix built from the variables and the cover -/

section Certificates

variable (ar : List ℕ) (sc : List (List ℕ)) (k c : ℕ)

/-- `Q.marg_upper`. -/
def checkMargUpper (q : Fin k → ℚ) (cf : Fin c → ℚ) (u : ℚ) (y : Fin k → ℚ) (p : Fin c → ℚ) : Bool :=
  shapeOk ar sc k c && checkUpper (margM ar sc k c) q cf u y p

/-- `Q.marg_lower`. -/
def checkMargLower (q : Fin k → ℚ) (cf : Fin c → ℚ) (l : ℚ) (y : Fin k → ℚ) (p : Fin c → ℚ) : Bool :=
  shapeOk ar sc k c && checkLower (margM ar sc k c) q cf l y p

/-- `Q.marg_verdict`. -/
def checkMargVerdict (q : Fin k → ℚ) (cf : Fin c → ℚ) (l u τ : ℚ) (yl : Fin k → ℚ) (pl : Fin c → ℚ)
    (yu : Fin k → ℚ) (pu : Fin c → ℚ) (v : Verdict) : Bool :=
  shapeOk ar sc k c && checkVerdict (margM ar sc k c) q cf l u τ yl pl yu pu v

/-- `Q.marg_nonidentified`. -/
def checkMargTwo (q : Fin k → ℚ) (cf p p' : Fin c → ℚ) : Bool :=
  shapeOk ar sc k c && checkTwoJoints (margM ar sc k c) q cf p p'

/-- `Q.marg_no_joint`. -/
def checkMargNoJoint (q y : Fin k → ℚ) : Bool :=
  shapeOk ar sc k c && Marginal.checkFarkas (margM ar sc k c) q y

variable {ar sc k c}

theorem margUpper_sound {q : Fin k → ℚ} {cf : Fin c → ℚ} {u : ℚ} {y : Fin k → ℚ} {p : Fin c → ℚ}
    (h : checkMargUpper ar sc k c q cf u y p = true) :
    (∀ x, InClass (margM ar sc k c) q x → rv cf ⬝ᵥ x ≤ u) ∧
      ∃ x, InClass (margM ar sc k c) q x ∧ rv cf ⬝ᵥ x = u := by
  simp only [checkMargUpper, Bool.and_eq_true] at h
  exact upper_sound h.2

theorem margLower_sound {q : Fin k → ℚ} {cf : Fin c → ℚ} {l : ℚ} {y : Fin k → ℚ} {p : Fin c → ℚ}
    (h : checkMargLower ar sc k c q cf l y p = true) :
    (∀ x, InClass (margM ar sc k c) q x → (l : ℝ) ≤ rv cf ⬝ᵥ x) ∧
      ∃ x, InClass (margM ar sc k c) q x ∧ rv cf ⬝ᵥ x = l := by
  simp only [checkMargLower, Bool.and_eq_true] at h
  exact lower_sound h.2

theorem margVerdict_sound {q : Fin k → ℚ} {cf : Fin c → ℚ} {l u τ : ℚ} {yl : Fin k → ℚ}
    {pl : Fin c → ℚ} {yu : Fin k → ℚ} {pu : Fin c → ℚ} {v : Verdict}
    (h : checkMargVerdict ar sc k c q cf l u τ yl pl yu pu v = true) :
    (∀ x, InClass (margM ar sc k c) q x → (l : ℝ) ≤ rv cf ⬝ᵥ x ∧ rv cf ⬝ᵥ x ≤ u) ∧
    (v = .accept ↔ ∀ x, InClass (margM ar sc k c) q x → (τ : ℝ) < rv cf ⬝ᵥ x) ∧
    (v = .reject ↔ ∀ x, InClass (margM ar sc k c) q x → rv cf ⬝ᵥ x < τ) ∧
    (v = .abstain ↔ (∃ x, InClass (margM ar sc k c) q x ∧ rv cf ⬝ᵥ x ≤ τ) ∧
      ∃ x, InClass (margM ar sc k c) q x ∧ (τ : ℝ) ≤ rv cf ⬝ᵥ x) := by
  simp only [checkMargVerdict, Bool.and_eq_true] at h
  exact verdict_sound h.2

theorem margTwo_sound {q : Fin k → ℚ} {cf p p' : Fin c → ℚ}
    (h : checkMargTwo ar sc k c q cf p p' = true) :
    ∃ x x', InClass (margM ar sc k c) q x ∧ InClass (margM ar sc k c) q x' ∧
      rv cf ⬝ᵥ x ≠ rv cf ⬝ᵥ x' := by
  simp only [checkMargTwo, Bool.and_eq_true] at h
  exact two_joints_sound h.2

theorem margNoJoint_sound {q y : Fin k → ℚ} (h : checkMargNoJoint ar sc k c q y = true) :
    ¬ ∃ x, InClass (margM ar sc k c) q x := by
  simp only [checkMargNoJoint, Bool.and_eq_true] at h
  exact no_joint_sound h.2

end Certificates

/-! ## The matrix of `Algebra/Marginal.lean` is the binary, two-variable case -/

/-- Two matrices agree when an entrywise `Bool` comparison over every row and column says so. -/
theorem eq_of_all {k c : ℕ} {A B : Matrix (Fin k) (Fin c) ℚ}
    (h : ((List.finRange k).all fun r => (List.finRange c).all fun g => A r g == B r g) = true) : A = B := by
  simp only [List.all_eq_true, List.mem_finRange, forall_const, beq_iff_eq] at h
  funext r g
  exact h r g

/-- Specker's triangle: `margM` on three binary variables with the pair cover `XY, YZ, XZ` is `margMat`. -/
theorem margM_tri : margM [2, 2, 2] [[0, 1], [1, 2], [0, 2]] 12 8 = Marginal.margMat 12 8 Marginal.triCtx :=
  eq_of_all (by decide +kernel)

/-- The CHSH square: the same agreement on four binary variables. -/
theorem margM_chsh :
    margM [2, 2, 2, 2] [[0, 2], [0, 3], [1, 2], [1, 3]] 16 16 = Marginal.margMat 16 16 Marginal.chshCtx :=
  eq_of_all (by decide +kernel)

/-- Specker's triangle as a marginal problem: the class is empty, by the Farkas witness already certified
in `Algebra/Marginal.lean` (reused through `margM_tri`, not recomputed). -/
theorem specker_no_joint :
    ¬ ∃ x, InClass (margM [2, 2, 2] [[0, 1], [1, 2], [0, 2]] 12 8) Marginal.tri_p x :=
  no_joint_sound (by rw [margM_tri]; exact Marginal.tri_farkas)

/-- The PR box likewise. -/
theorem prbox_no_joint :
    ¬ ∃ x, InClass (margM [2, 2, 2, 2] [[0, 2], [0, 3], [1, 2], [1, 3]] 16 16) Marginal.pr_p x :=
  no_joint_sound (by rw [margM_chsh]; exact Marginal.pr_farkas)

/-! ## Examples and planted faults

Two binary events, `P(A) = 3/5`, `P(B) = 2/5` (the 60 / 40 example): joint cells `g = A + 2 B`, tables
`[P(A=0), P(A=1)]` and `[P(B=0), P(B=1)]`, target `P(A ∧ B)`. Fréchet: `max(0, a + b - 1) = 0 ≤ P(A ∧ B) ≤
min(a, b) = 2/5`. -/

section Examples

private def ar2 : List ℕ := [2, 2]
private def sc2 : List (List ℕ) := [[0], [1]]
private def q64 : Fin 4 → ℚ := ![2/5, 3/5, 3/5, 2/5]
private def both : Fin 4 → ℚ := ![0, 0, 0, 1]
-- the upper bound 2/5: B inside A
private def yU : Fin 4 → ℚ := ![0, 0, 0, 1]
private def pU : Fin 4 → ℚ := ![2/5, 1/5, 0, 2/5]
-- the lower bound 0: A and B disjoint
private def yL : Fin 4 → ℚ := ![0, 0, 0, 0]
private def pL : Fin 4 → ℚ := ![0, 3/5, 2/5, 0]

example : shapeOk ar2 sc2 4 4 = true := by decide +kernel
example : checkMargUpper ar2 sc2 4 4 q64 both (2/5) yU pU = true := by decide +kernel
example : checkMargLower ar2 sc2 4 4 q64 both 0 yL pL = true := by decide +kernel
-- verdicts: tau = 1/10 abstains, 1/2 rejects, tau = L = 0 and tau = U = 2/5 abstain (equality)
example : checkMargVerdict ar2 sc2 4 4 q64 both 0 (2/5) (1/10) yL pL yU pU .abstain = true := by decide +kernel
example : checkMargVerdict ar2 sc2 4 4 q64 both 0 (2/5) (1/2) yL pL yU pU .reject = true := by decide +kernel
example : checkMargVerdict ar2 sc2 4 4 q64 both 0 (2/5) 0 yL pL yU pU .abstain = true := by decide +kernel
example : checkMargVerdict ar2 sc2 4 4 q64 both 0 (2/5) (2/5) yL pL yU pU .abstain = true := by decide +kernel
example : checkMargTwo ar2 sc2 4 4 q64 both pL pU = true := by decide +kernel

-- planted faults, each refused
-- a dual violating Mᵀ y ≥ c in one cell by one unit of the denominator (cell A ∧ B gets 4/5 < 1)
example : checkMargUpper ar2 sc2 4 4 q64 both (2/5) ![0, 0, 0, 4/5] pU = false := by decide +kernel
-- u one unit below the true maximum: no attaining joint, and the dual value is not u
example : checkMargUpper ar2 sc2 4 4 q64 both (1/5) yU pU = false := by decide +kernel
-- an attaining joint that misses one table entry by one unit
example : checkMargUpper ar2 sc2 4 4 q64 both (2/5) yU ![1/5, 2/5, 0, 2/5] = false := by decide +kernel
-- an attaining joint with a negative cell (it matches every table and has mass one)
-- (the dual -1/5 on both cells of the first table is valid for the value -1/5, so only the sign fails)
example : checkMargLower ar2 sc2 4 4 q64 both (-1/5) ![-1/5, -1/5, 0, 0] ![-1/5, 4/5, 3/5, -1/5] = false := by
  decide +kernel
example : checkLower (margM ar2 sc2 4 4) q64 both (-1/5) ![-1/5, -1/5, 0, 0] ![1/5, 2/5, 1/5, 1/5] =
    false := by decide +kernel
-- p' equal to p: not two different targets
example : checkMargTwo ar2 sc2 4 4 q64 both pU pU = false := by decide +kernel
-- ACCEPT at L = tau must abstain
example : checkMargVerdict ar2 sc2 4 4 q64 both 0 (2/5) 0 yL pL yU pU .accept = false := by decide +kernel
-- a bound over inconsistent tables: P(A=1) = 3/5 in one table, 1/2 in another (vacuity)
private def scA : List (List ℕ) := [[0], [0, 1]]
private def qBad : Fin 6 → ℚ := ![2/5, 3/5, 1/4, 1/4, 1/4, 1/4]
example : checkMargUpper ar2 scA 6 4 qBad both (1/4) ![0, 0, 0, 0, 0, 1] ![1/4, 1/4, 1/4, 1/4] = false := by
  decide +kernel
-- the same tables are certifiably inconsistent: [first table at A=1] - [pair table at A=1]
example : checkMargNoJoint ar2 scA 6 4 qBad ![0, -1, 0, 1, 0, 1] = true := by decide +kernel
-- a shape that does not match the cover is refused
example : shapeOk ar2 sc2 4 3 = false := by decide +kernel
example : shapeOk ar2 [[0, 0]] 4 4 = false := by decide +kernel

end Examples

end Custodes.MarginalBounds
