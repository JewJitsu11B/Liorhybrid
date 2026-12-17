import Mathlib.Data.Matrix.Mul
import Mathlib.Data.Fin.VecNotation
import Mathlib.Tactic.Linarith

/-! # The marginal problem: when do local distributions glue?

Binary variables `0, …, n-1`; a global assignment is `g : Fin (2^n)` (bit `i` of `g` is variable
`i`). A *context* is a pair of variables `(a, b)`; its local outcomes are `Fin 4` (bit 0 = value of
`a`, bit 1 = value of `b`). An empirical model `p` gives a distribution on each context. It *glues*
if one global distribution `q` on assignments has all of them as marginals: `q ≥ 0` and
`margMat ctxs *ᵥ q = p`, with `margMat` defined from its meaning (restriction of an assignment).

* `glues_of_check`: a certified global distribution.
* `no_glue_of_farkas`: a Farkas witness `y` with `yᵀ M ≥ 0` and `y ⬝ p < 0` shows no global
  distribution exists. A Bell inequality and its violation is exactly such a witness.

Vorob'ev (1962): every consistent family glues iff the cover of variables is acyclic. The examples
are the two sides of that: a cyclic cover (triangle, CHSH square) with no gluing, and an acyclic
one that glues. -/

namespace Custodes.Marginal

open Matrix

/-- Bit `i` of `g`. -/
def bit (g i : ℕ) : Bool := (g / 2 ^ i) % 2 == 1

/-- Marginalization: row `4k + o` (context `k`, local outcome `o`), column `g` (global
assignment) is `1` iff `g` restricted to context `k` is `o`. Sizes are explicit: `k = 4 · #contexts`
rows and `c = 2^n` columns (`n` variables). -/
def margMat (k c : ℕ) (ctxs : List (ℕ × ℕ)) : Matrix (Fin k) (Fin c) ℚ :=
  Matrix.of fun r g =>
    let c := ctxs.getD (r / 4) (0, 0)
    let o := (r : ℕ) % 4
    if bit g c.1 == bit o 0 && bit g c.2 == bit o 1 then 1 else 0

variable {r c : ℕ}

/-- A certified global distribution: `q ≥ 0` and `M q = p`. -/
def checkGlobal (M : Matrix (Fin r) (Fin c) ℚ) (p : Fin r → ℚ) (q : Fin c → ℚ) : Bool :=
  decide ((∀ j, 0 ≤ q j) ∧ M *ᵥ q = p)

theorem glues_of_check {M : Matrix (Fin r) (Fin c) ℚ} {p : Fin r → ℚ} {q : Fin c → ℚ}
    (h : checkGlobal M p q = true) : ∃ q : Fin c → ℚ, (∀ j, 0 ≤ q j) ∧ M *ᵥ q = p :=
  ⟨q, of_decide_eq_true h⟩

/-- A Farkas certificate of no gluing: `yᵀ M ≥ 0` entrywise and `y ⬝ p < 0`. -/
def checkFarkas (M : Matrix (Fin r) (Fin c) ℚ) (p y : Fin r → ℚ) : Bool :=
  decide ((∀ j, 0 ≤ (y ᵥ* M) j) ∧ y ⬝ᵥ p < 0)

/-- **No global distribution.** The functional `y` is nonnegative on every global distribution
(`yᵀ M ≥ 0`, `q ≥ 0`) but negative on the empirical model. -/
theorem no_glue_of_farkas {M : Matrix (Fin r) (Fin c) ℚ} {p y : Fin r → ℚ}
    (h : checkFarkas M p y = true) : ¬ ∃ q : Fin c → ℚ, (∀ j, 0 ≤ q j) ∧ M *ᵥ q = p := by
  rintro ⟨q, hq, rfl⟩
  obtain ⟨h1, h2⟩ := of_decide_eq_true h
  rw [dotProduct_mulVec] at h2
  have : 0 ≤ (y ᵥ* M) ⬝ᵥ q := Finset.sum_nonneg fun j _ => mul_nonneg (h1 j) (hq j)
  linarith

/-! ## Specker's triangle: a cyclic cover with no gluing

Variables `X, Y, Z`; contexts `XY, YZ, XZ`. Each pair is a valid distribution: `X = Y` and
`Y = Z` with certainty, `X ≠ Z` with certainty, each value 1/2. No global law: every assignment has
`[X=Y] + [Y=Z] + [X≠Z] ≤ 2`, the model scores 3. -/

def triCtx : List (ℕ × ℕ) := [(0, 1), (1, 2), (0, 2)]

/-- Outcomes `o = 0..3` per context: (0,0), (1,0), (0,1), (1,1) for (first, second). -/
def tri_p : Fin 12 → ℚ := ![1/2, 0, 0, 1/2,  1/2, 0, 0, 1/2,  0, 1/2, 1/2, 0]

/-- `2·[context XY] − [X=Y] − [Y=Z] − [X≠Z]`. -/
def tri_y : Fin 12 → ℚ := ![1, 2, 2, 1,  -1, 0, 0, -1,  0, -1, -1, 0]

theorem tri_farkas : checkFarkas (margMat 12 8 triCtx) tri_p tri_y = true := by decide +kernel

/-- Pairwise-consistent local distributions on the cyclic cover `XY, YZ, XZ` admit no global
distribution. -/
theorem tri_no_glue :
    ¬ ∃ q : Fin 8 → ℚ, (∀ j, 0 ≤ q j) ∧ margMat 12 8 triCtx *ᵥ q = tri_p :=
  no_glue_of_farkas tri_farkas

/-! ## The same data on the acyclic cover `XY, YZ` glues -/

def pathCtx : List (ℕ × ℕ) := [(0, 1), (1, 2)]

def path_p : Fin 8 → ℚ := ![1/2, 0, 0, 1/2,  1/2, 0, 0, 1/2]

/-- `X = Y = Z`, uniform: assignments `000` and `111`. -/
def path_q : Fin 8 → ℚ := ![1/2, 0, 0, 0, 0, 0, 0, 1/2]

theorem path_global : checkGlobal (margMat 8 8 pathCtx) path_p path_q = true := by decide +kernel

theorem path_glues :
    ∃ q : Fin 8 → ℚ, (∀ j, 0 ≤ q j) ∧ margMat 8 8 pathCtx *ᵥ q = path_p :=
  glues_of_check path_global

/-! ## CHSH: the Popescu–Rohrlich box

Variables `a₀, a₁, b₀, b₁` (0–3); contexts `a_i b_j`. The PR box: `a ⊕ b = i·j`, uniform. It is
no-signalling (each single-variable marginal is 1/2) but has no global distribution: the CHSH
functional is at most 2 on every assignment and the box reaches 4. -/

def chshCtx : List (ℕ × ℕ) := [(0, 2), (0, 3), (1, 2), (1, 3)]

/-- Per context, outcomes (a,b) = (0,0), (1,0), (0,1), (1,1). Equal for `a₀b₀, a₀b₁, a₁b₀`,
unequal for `a₁b₁`. -/
def pr_p : Fin 16 → ℚ :=
  ![1/2, 0, 0, 1/2,  1/2, 0, 0, 1/2,  1/2, 0, 0, 1/2,  0, 1/2, 1/2, 0]

/-- `2·[context a₀b₀] − (E₀₀ + E₀₁ + E₁₀ − E₁₁)` with `E = [a=b] − [a≠b]`. -/
def chsh_y : Fin 16 → ℚ :=
  ![1, 3, 3, 1,  -1, 1, 1, -1,  -1, 1, 1, -1,  1, -1, -1, 1]

theorem pr_farkas : checkFarkas (margMat 16 16 chshCtx) pr_p chsh_y = true := by decide +kernel

/-- The PR box has no global (local hidden-variable) model. -/
theorem pr_no_glue :
    ¬ ∃ q : Fin 16 → ℚ, (∀ j, 0 ≤ q j) ∧ margMat 16 16 chshCtx *ᵥ q = pr_p :=
  no_glue_of_farkas pr_farkas

end Custodes.Marginal
