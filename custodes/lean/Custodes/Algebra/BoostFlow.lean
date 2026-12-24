import Mathlib.Analysis.Calculus.Deriv.Prod
import Mathlib.Analysis.Calculus.Deriv.Star
import Mathlib.Analysis.Calculus.MeanValue
import Mathlib.Analysis.Normed.Algebra.MatrixExponential
import Mathlib.Analysis.SpecialFunctions.Exponential
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Deriv
import Mathlib.Analysis.SpecialFunctions.Trigonometric.ArctanDeriv
import Mathlib.Analysis.SpecialFunctions.Trigonometric.DerivHyp
import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus
import Custodes.Algebra.Lorentz

/-! # Motion under a boost generator, and what a biquaternion carrier keeps of it (v0.1.9 step PJ)

Units with `c = 1`; `τ` is the proper time. Hamilton's `i, j, k` are the matrices `qi, qj, qk`, the central unit `h` with
`h ^ 2 = -1` is the complex unit `I`, and a position is `t + h (x i + y j + z k)`: a Hermitian 2x2 matrix whose determinant is
`t ^ 2 - x ^ 2 - y ^ 2 - z ^ 2` (`isHermitian_iff`, `det_pos`). The matrices are the images of those of `Custodes.Pauli`
(`units_eq`), and at rational points the position is that of `Custodes.Lorentz` (`pos_rational`).

* Start at rest: `flow_eq`, `hasDerivAt_flow`, `traj_eq_integral`, `traj_eq_exp`. The four-velocity is `exp (τ K)` with
  `K = -a h k`, and for `a` other than 0 the position is its integral. For `a = 0` the formula of the position divides by 0 and
  is not the position.
* Any four-velocity `U₀` as the start: the generator acts from both sides, `2 U' = K U + U Kᴴ`. For a constant `K` with
  `Re tr K = 0`, `constant_generator` solves this by `L U₀ Lᴴ` with `L = exp (τ K / 2)`, and `two_sided_unique` says that there is
  no other solution. For a generator that varies, `transport` holds for every `L` with `L' = K L / 2`, `L 0 = 1` and
  `Re tr K = 0`. That such an `L` exists for a given `K` is a premise and is not proved here, and neither is an ordered exponential.
* One factor on the left is not enough: for `a`, `p` and `τ` above 0, `exp (τ K) U₀` with the sideways launch `U₀` has
  determinant 1 and is no four-velocity (`counterexample`). For Hermitian `K` and `U₀` it is right at all times exactly when they
  commute (`one_sided_right_iff`).
* The rate and the acceleration are two numbers: the generator has the rate `a` (`det_gen`), the proper acceleration of the
  sideways launch has the size `|a| √(1 + p ^ 2)` (`sideways_acceleration`).
* A boost along `x` times a boost along `z` is a boost times a rotation (`wigner`), and it is Hermitian only if one of the two is
  trivial (`two_boosts_isHermitian_iff`). Other pairs of axes are not treated.
* Carrier and closure: for `J' = K J / 2` the closure `J Jᴴ` obeys the two-sided law, also with a further term `J N` that
  turns `J` on the right, `N` anti-Hermitian (`hasDerivAt_closure`). It is a four-velocity exactly when `|det J| = 1`
  (`closure_fourVelocity_iff`). It does not fix an invertible carrier (`closure_eq_iff`). Two factors that are moved by different
  matrices of determinant 1 can fail to give a Hermitian product: `two_legs` is one example, and no statement about every such pair.
  That `c(L J) = L c(J) Lᴴ` for one fixed `L`, that a unitary factor on the right is not seen, and that for an invertible `J`
  nothing else is lost are not new: `born_left_congruence`, `born_right_unitary` and `closure_fibre` of
  `canonicalization/lean/CalChecks` say so already.
  New is the form that depends on `τ`. `CalChecks` is not imported; the short proofs stand here again.

What this does not say:

* The motion is that under a constant boost generator, as of a rocket or of a charge in a uniform field, in flat spacetime. A
  projectile in free fall has proper acceleration 0. The Newtonian parabola is the limit of small velocity (`height_newton`); it
  is not itself an exponential flow of this kind.
* That the order of the steps matters for the transport is not curvature of spacetime. The rotation belongs to the space of
  velocities.
* Nothing here derives or tests a statement of the causal accumulation law.
-/

namespace Custodes.BoostFlow

open Matrix NormedSpace
open Complex (I I_sq re im)

noncomputable section

/-- The 2x2 matrices over `ℂ`: the biquaternions. -/
abbrev M := Matrix (Fin 2) (Fin 2) ℂ

/-! ## Position -/

/-- Hamilton's `i`. -/
def qi : M := !![0, -I; -I, 0]
/-- Hamilton's `j`. -/
def qj : M := !![0, -1; 1, 0]
/-- Hamilton's `k`. -/
def qk : M := !![-I, 0; 0, I]

/-- Hamilton's rules. -/
theorem hamilton : qi * qi = -1 ∧ qj * qj = -1 ∧ qk * qk = -1 ∧ qi * qj * qk = -1 := by
  refine ⟨?_, ?_, ?_, ?_⟩ <;>
    (ext i j; fin_cases i <;> fin_cases j <;> simp [qi, qj, qk, Matrix.mul_apply, Fin.sum_univ_two])

lemma qi_mul_qj : qi * qj = qk := by
  ext i j; fin_cases i <;> fin_cases j <;> simp [qi, qj, qk, Matrix.mul_apply, Fin.sum_univ_two]

lemma qk_mul_qj : qk * qj = -qi := by
  ext i j; fin_cases i <;> fin_cases j <;> simp [qi, qj, qk, Matrix.mul_apply, Fin.sum_univ_two]

/-- The units are the images of those of `Custodes.Pauli` in `ℂ`. -/
theorem units_eq :
    qi = Cert.toCM Pauli.e1 ∧ qj = Cert.toCM Pauli.e2 ∧ qk = Cert.toCM Pauli.e3 := by
  refine ⟨?_, ?_, ?_⟩ <;>
    (ext i j; fin_cases i <;> fin_cases j <;>
      simp [qi, qj, qk, Pauli.e1, Pauli.e2, Pauli.e3, Pauli.σx, Pauli.σy, Pauli.σz, QI.toC, QI.I, Complex.ext_iff])

/-- The position `t + h (x i + y j + z k)`. -/
def pos (t x y z : ℝ) : M := (t : ℂ) • 1 + I • ((x : ℂ) • qi + (y : ℂ) • qj + (z : ℂ) • qk)

/-- The entries of a position. -/
theorem pos_eq (t x y z : ℝ) : pos t x y z = !![(t : ℂ) + z, x - I * y; x + I * y, t - z] := by
  ext i j
  fin_cases i <;> fin_cases j <;> simp [pos, qi, qj, qk, Complex.ext_iff, sub_eq_add_neg]

/-- A position as a combination of `1, h i, h j, h k` with real coefficients. -/
theorem pos_real (t x y z : ℝ) :
    pos t x y z = t • (1 : M) + x • (I • qi) + y • (I • qj) + z • (I • qk) := by
  simp only [pos, smul_add, smul_comm I, Complex.coe_smul, ← add_assoc]

/-- At rational points this is the Hermitian matrix of `Custodes.Lorentz`. -/
theorem pos_rational (v : Fin 4 → ℚ) :
    Cert.toCM (Lorentz.herm fun μ => (v μ : QI)) = pos (v 0) (v 1) (v 2) (v 3) := by
  rw [pos_eq, Lorentz.herm_eq]
  ext i j
  fin_cases i <;> fin_cases j <;> simp [QI.toC, QI.I, Complex.ext_iff]

/-- A position is Hermitian. -/
theorem pos_isHermitian (t x y z : ℝ) : (pos t x y z).IsHermitian := by
  rw [pos_eq]
  ext i j
  fin_cases i <;> fin_cases j <;> simp [Complex.ext_iff]

/-- The determinant of a position is the Lorentz invariant. -/
theorem det_pos (t x y z : ℝ) : (pos t x y z).det = ((t ^ 2 - x ^ 2 - y ^ 2 - z ^ 2 : ℝ) : ℂ) := by
  rw [pos_eq, det_fin_two_of]
  push_cast
  linear_combination (y : ℂ) ^ 2 * I_sq

/-- The Hermitian matrices are exactly the positions. -/
theorem isHermitian_iff (X : M) : X.IsHermitian ↔ ∃ t x y z : ℝ, X = pos t x y z := by
  constructor
  · intro h
    have h00 := congrArg im (h.apply 0 0)
    have h11 := congrArg im (h.apply 1 1)
    have hr := congrArg re (h.apply 0 1)
    have hi := congrArg im (h.apply 0 1)
    simp at h00 h11 hr hi
    refine ⟨((X 0 0).re + (X 1 1).re) / 2, (X 1 0).re, (X 1 0).im, ((X 0 0).re - (X 1 1).re) / 2, ?_⟩
    rw [pos_eq]
    ext i j
    fin_cases i <;> fin_cases j <;> simp [Complex.ext_iff] <;> constructor <;> linarith
  · rintro ⟨t, x, y, z, rfl⟩
    exact pos_isHermitian t x y z

/-- The four coordinates can be read off a position. -/
theorem pos_injective {t x y z t' x' y' z' : ℝ} (h : pos t x y z = pos t' x' y' z') :
    t = t' ∧ x = x' ∧ y = y' ∧ z = z' := by
  rw [pos_eq, pos_eq] at h
  have h00 := congrArg re (congrFun₂ h 0 0)
  have h11 := congrArg re (congrFun₂ h 1 1)
  have hr := congrArg re (congrFun₂ h 1 0)
  have hi := congrArg im (congrFun₂ h 1 0)
  simp at h00 h11 hr hi
  exact ⟨by linarith, hr, hi, by linarith⟩

/-! ## Exponentials -/

/-- The one-sided law of the exponential. -/
theorem hasDerivAt_exp (K : M) (τ : ℝ) :
    HasDerivAt (fun s : ℝ => exp (s • K)) (K * exp (τ • K)) τ := by
  open scoped Matrix.Norms.Operator in exact hasDerivAt_exp_smul_const' K τ

lemma exp_mul_exp_neg (K : M) (τ : ℝ) : exp (τ • K) * exp (τ • -K) = 1 := by
  rw [← Matrix.exp_add_of_commute _ _ (by rw [smul_neg]; exact (Commute.refl _).neg_right)]
  simp

lemma hasDerivAt_mul' {F G : ℝ → M} {F' G' : M} {τ : ℝ} (hF : HasDerivAt F F' τ)
    (hG : HasDerivAt G G' τ) : HasDerivAt (fun s => F s * G s) (F' * G τ + F τ * G') τ := by
  open scoped Matrix.Norms.Operator in exact hF.mul hG

lemma hasDerivAt_star {F : ℝ → M} {F' : M} {τ : ℝ} (hF : HasDerivAt F F' τ) :
    HasDerivAt (fun s => (F s)ᴴ) F'ᴴ τ := by
  exact hasDerivAt_pi.2 fun i => hasDerivAt_pi.2 fun j => (hasDerivAt_pi.1 (hasDerivAt_pi.1 hF j) i).star

lemma hasDerivAt_smul {c : ℝ → ℝ} {c' τ : ℝ} (hc : HasDerivAt c c' τ) (A : M) :
    HasDerivAt (fun s => c s • A) (c' • A) τ := by
  open scoped Matrix.Norms.Operator in exact hc.smul_const A

lemma hasDerivAt_fixed (A : M) (τ : ℝ) : HasDerivAt (fun _ : ℝ => A) 0 τ := by
  open scoped Matrix.Norms.Operator in exact hasDerivAt_const τ A

lemma hasDerivAt_unique {F : ℝ → M} {F' G' : M} {τ : ℝ} (hF : HasDerivAt F F' τ) (hG : HasDerivAt F G' τ) :
    F' = G' := by
  open scoped Matrix.Norms.Operator in exact hF.unique hG

lemma hasDerivAt_add {F
 G : ℝ → M} {F' G' : M} {τ : ℝ} (hF : HasDerivAt F F' τ)
    (hG : HasDerivAt G G' τ) : HasDerivAt (fun s => F s + G s) (F' + G') τ := by
  open scoped Matrix.Norms.Operator in exact hF.add hG

lemma eq_of_deriv_zero {F : ℝ → M} (h : ∀ τ, HasDerivAt F 0 τ) (τ : ℝ) : F τ = F 0 := by
  open scoped Matrix.Norms.Operator in
  exact is_const_of_deriv_eq_zero (fun s => (h s).differentiableAt) (fun s => (h s).deriv) τ 0

/-- The law `F' = K F` has one solution for each start, `exp (τ K) F 0`. -/
theorem one_sided_unique {K : M} {F : ℝ → M} (h : ∀ τ, HasDerivAt F (K * F τ) τ) (τ : ℝ) :
    F τ = exp (τ • K) * F 0 := by
  have hG : ∀ s, HasDerivAt (fun s => exp (s • -K) * F s) 0 s := fun s => by
    convert hasDerivAt_mul' (hasDerivAt_exp (-K) s) (h s) using 1
    have : -K * exp (s • -K) = exp (s • -K) * -K :=
      ((Commute.refl (-K)).smul_right s).exp_right
    rw [this]; noncomm_ring
  have := eq_of_deriv_zero hG τ
  simp only [zero_smul, exp_zero, one_mul] at this
  rw [← this, ← mul_assoc, exp_mul_exp_neg, one_mul]

/-- A generator with square 1 gives hyperbolic functions, as `h k` does. -/
theorem exp_hyperbolic {S : M} (hS : S * S = 1) (η : ℝ) :
    exp (η • S) = Real.cosh η • (1 : M) + Real.sinh η • S := by
  have h : ∀ s, HasDerivAt (fun s => Real.cosh s • (1 : M) + Real.sinh s • S)
      (S * (Real.cosh s • (1 : M) + Real.sinh s • S)) s := fun s => by
    convert hasDerivAt_add (hasDerivAt_smul (Real.hasDerivAt_cosh s) 1) (hasDerivAt_smul (Real.hasDerivAt_sinh s) S) using 1
    rw [mul_add, mul_smul_comm, mul_smul_comm, hS, mul_one, add_comm]
  simpa using (one_sided_unique h η).symm

/-- A generator with square -1 gives circular functions, as `k` does. -/
theorem exp_circular {N : M} (hN : N * N = -1) (θ : ℝ) :
    exp (θ • N) = Real.cos θ • (1 : M) + Real.sin θ • N := by
  have h : ∀ s, HasDerivAt (fun s => Real.cos s • (1 : M) + Real.sin s • N)
      (N * (Real.cos s • (1 : M) + Real.sin s • N)) s := fun s => by
    convert hasDerivAt_add (hasDerivAt_smul (Real.hasDerivAt_cos s) 1) (hasDerivAt_smul (Real.hasDerivAt_sin s) N) using 1
    rw [mul_add, mul_smul_comm, mul_smul_comm, hN, mul_one, add_comm]; simp
  simpa using (one_sided_unique h θ).symm

/-! ## Start at rest -/

lemma Iqi_mul_Iqk : (I • qi) * (I • qk) = qj := by
  ext i j; fin_cases i <;> fin_cases j <;> simp [qi, qj, qk, Matrix.mul_apply, Fin.sum_univ_two]

lemma Iqk_mul_Iqi : (I • qk) * (I • qi) = -qj := by
  ext i j; fin_cases i <;> fin_cases j <;> simp [qi, qj, qk, Matrix.mul_apply, Fin.sum_univ_two]

/-- The generator `K = -a h k` of the rate `a`, along `z` and downward for `a` above 0. -/
def gen (a : ℝ) : M := (-a) • (I • qk)

lemma Iqk_sq : (I • qk) * (I • qk) = 1 := by
  rw [smul_mul_smul_comm, hamilton.2.2.1, Complex.I_mul_I]; simp

lemma Iqi_sq : (I • qi) * (I • qi) = 1 := by
  rw [smul_mul_smul_comm, hamilton.1, Complex.I_mul_I]; simp

/-- It is Hermitian: a pure boost. -/
theorem gen_isHermitian (a : ℝ) : (gen a).IsHermitian := by
  have : gen a = pos 0 0 0 (-a) := by rw [gen, pos_real]; module
  rw [this]; exact pos_isHermitian _ _ _ _

/-- The rate of the generator: its determinant is `-a ^ 2`. -/
theorem det_gen (a : ℝ) : (gen a).det = ((-a ^ 2 : ℝ) : ℂ) := by
  rw [gen, det_fin_two]
  simp [qk]
  ring_nf

/-- The four-velocity at the proper time `τ` for a start at rest. -/
def flow (a τ : ℝ) : M := exp (τ • gen a)

/-- It is `cosh (a τ) - sinh (a τ) h k`. -/
theorem flow_eq (a τ : ℝ) : flow a τ = pos (Real.cosh (a * τ)) 0 0 (-Real.sinh (a * τ)) := by
  have h : τ • gen a = (-(a * τ)) • (I • qk) := by rw [gen, smul_smul]; congr 1; ring
  rw [flow, h, exp_hyperbolic Iqk_sq, Real.cosh_neg, Real.sinh_neg, pos_real]
  module

/-- The same as a diagonal matrix. -/
theorem flow_diag (a τ : ℝ) :
    flow a τ = !![((Real.exp (-(a * τ)) : ℝ) : ℂ), 0; 0, ((Real.exp (a * τ) : ℝ) : ℂ)] := by
  rw [flow_eq, pos_eq, ← Real.cosh_add_sinh (a * τ), ← Real.cosh_sub_sinh (a * τ)]
  ext i j
  fin_cases i <;> fin_cases j <;> simp [sub_eq_add_neg]

/-- Its determinant is 1. -/
theorem det_flow (a τ : ℝ) : (flow a τ).det = 1 := by
  rw [flow_eq, det_pos]
  rw [show Real.cosh (a * τ) ^ 2 - 0 ^ 2 - 0 ^ 2 - (-Real.sinh (a * τ)) ^ 2 = 1 by
    linear_combination Real.cosh_sq (a * τ), Complex.ofReal_one]

/-- The law `U' = K U` for the start at rest. -/
theorem hasDerivAt_flow (a τ : ℝ) : HasDerivAt (flow a) (gen a * flow a τ) τ := hasDerivAt_exp (gen a) τ

/-- For the start at rest the proper acceleration has the size `|a|`: the determinant of `U'` is `-a ^ 2`. -/
theorem det_flow_deriv (a τ : ℝ) : (gen a * flow a τ).det = ((-a ^ 2 : ℝ) : ℂ) := by
  rw [det_mul, det_flow, mul_one, det_gen]

/-- For `a` other than 0 the position for a start at rest at the height `H`. For `a = 0` Lean's division by 0 gives 0: the matrix
then stays at the start, with the time 0, and is not the position. -/
def traj (H a τ : ℝ) : M :=
  H • (I • qk) + (Real.sinh (a * τ) / a) • (1 : M) - ((Real.cosh (a * τ) - 1) / a) • (I • qk)

/-- Its coordinates. -/
theorem traj_eq_pos (H a τ : ℝ) :
    traj H a τ = pos (Real.sinh (a * τ) / a) 0 0 (H - (Real.cosh (a * τ) - 1) / a) := by
  rw [traj, pos_real]
  module

/-- It starts at the height `H`. -/
theorem traj_zero (H a : ℝ) : traj H a 0 = pos 0 0 0 H := by simp [traj_eq_pos]

/-- The form with the exponential, `X₀ + (h k / a) (1 - U)`. -/
theorem traj_eq_exp (H a τ : ℝ) :
    traj H a τ = traj H a 0 + a⁻¹ • ((I • qk) * (1 - flow a τ)) := by
  rw [traj_zero, traj_eq_pos, flow_eq, pos_real, pos_real, pos_real]
  have hS := Iqk_sq
  generalize I • qk = S at hS ⊢
  simp only [zero_smul, add_zero, mul_sub, mul_add, mul_one, mul_smul_comm, hS]
  module

/-- For `a` other than 0 its derivative is the four-velocity. -/
theorem hasDerivAt_traj (H : ℝ) {a : ℝ} (ha : a ≠ 0) (τ : ℝ) :
    HasDerivAt (traj H a) (flow a τ) τ := by
  have hs : HasDerivAt (fun s : ℝ => a * s) a τ := by simpa using (hasDerivAt_id τ).const_mul a
  have h1 := hasDerivAt_smul (hs.sinh.div_const a) (1 : M)
  have h2 := hasDerivAt_smul (((hs.cosh.sub_const 1).div_const a).const_sub H) (I • qk)
  convert hasDerivAt_add h1 h2 using 1
  · funext s; rw [traj, sub_smul]; abel
  rw [mul_div_cancel_right₀ _ ha, mul_div_cancel_right₀ _ ha, flow_eq, pos_eq]
  ext i j
  fin_cases i <;> fin_cases j <;> simp [qk, sub_eq_add_neg]

/-- For `a` other than 0 it is the start plus the integral of the four-velocity, entry by entry. -/
theorem traj_eq_integral (H : ℝ) {a : ℝ} (ha : a ≠ 0) (τ : ℝ) (i j : Fin 2) :
    traj H a τ i j = traj H a 0 i j + ∫ s in (0 : ℝ)..τ, flow a s i j := by
  have hd : ∀ s, HasDerivAt (fun s => traj H a s i j) (flow a s i j) s := fun s =>
    hasDerivAt_pi.1 (hasDerivAt_pi.1 (hasDerivAt_traj H ha s) i) j
  have hc : Continuous fun s => flow a s i j := by
    simp only [flow_diag]
    fin_cases i <;> fin_cases j <;> simp <;> fun_prop
  rw [intervalIntegral.integral_eq_sub_of_hasDerivAt (fun s _ => hd s) (hc.intervalIntegrable _ _)]
  ring

/-- For `a` above 0, with `t` the time and `z` the height, both at the proper time `τ`: the height lies between that of the
parabola and that of the parabola with `a ^ 3 t ^ 4 / 8` added. -/
theorem height_newton (H : ℝ) {a : ℝ} (ha : 0 < a) {τ t z : ℝ}
    (h : traj H a τ = pos t 0 0 z) :
    H - a * t ^ 2 / 2 ≤ z ∧ z ≤ H - a * t ^ 2 / 2 + a ^ 3 * t ^ 4 / 8 := by
  rw [traj_eq_pos] at h
  obtain ⟨rfl, -, -, rfl⟩ := pos_injective h
  have h1 := Real.one_le_cosh (a * τ)
  have h2 := Real.sinh_sq (a * τ)
  set c := Real.cosh (a * τ)
  have e1 : a * (Real.sinh (a * τ) / a) ^ 2 / 2 = (c ^ 2 - 1) / (2 * a) := by rw [div_pow, h2]; field_simp
  have e2 : a ^ 3 * (Real.sinh (a * τ) / a) ^ 4 / 8 = (c ^ 2 - 1) ^ 2 / (8 * a) := by
    rw [← h2]; field_simp
  have e3 : (c - 1) / a = 2 * (c - 1) / (2 * a) := by ring
  have e4 : (c - 1) / a = 8 * (c - 1) / (8 * a) := by ring
  have e5 : (c ^ 2 - 1) / (2 * a) = 4 * (c ^ 2 - 1) / (8 * a) := by ring
  constructor
  · have : (c - 1) / a ≤ a * (Real.sinh (a * τ) / a) ^ 2 / 2 := by
      rw [e1, e3]; gcongr; nlinarith
    linarith
  · have : a * (Real.sinh (a * τ) / a) ^ 2 / 2 - a ^ 3 * (Real.sinh (a * τ) / a) ^ 4 / 8 ≤ (c - 1) / a := by
      rw [e1, e2, e4, e5, ← sub_div]; gcongr; nlinarith [mul_nonneg (sub_nonneg.2 h1) (sub_nonneg.2 h1), sq_nonneg (c - 1), mul_nonneg (sq_nonneg (c - 1)) (sub_nonneg.2 h1)]
    linarith

/-! ## Four-velocities and transport -/

/-- What `L` does to a four-vector: `L U Lᴴ`. -/
def act (L U : M) : M := L * U * Lᴴ

/-- Positive: the real part of `v† U v` is above 0 for every vector `v` other than 0. -/
def Positive (U : M) : Prop := ∀ v : Fin 2 → ℂ, v ≠ 0 → 0 < (star v ⬝ᵥ (U *ᵥ v)).re

/-- A four-velocity: Hermitian, positive, of determinant 1. -/
def FourVelocity (U : M) : Prop := U.IsHermitian ∧ Positive U ∧ U.det = 1

/-- Hermitian stays Hermitian. -/
theorem act_isHermitian (L : M) {U : M} (hU : U.IsHermitian) : (act L U).IsHermitian :=
  isHermitian_mul_mul_conjTranspose L hU

/-- Positive stays positive for every `L` whose determinant is other than 0. -/
theorem act_positive {L : M} (hL : L.det ≠ 0) {U : M} (hU : Positive U) : Positive (act L U) := by
  intro v hv
  have h0 : Lᴴ *ᵥ v ≠ 0 := fun h => hv <| Matrix.eq_zero_of_mulVec_eq_zero
    (by rw [det_conjTranspose]; exact star_ne_zero.2 hL) h
  have := hU _ h0
  rwa [star_mulVec, conjTranspose_conjTranspose, ← dotProduct_mulVec, mulVec_mulVec, mulVec_mulVec] at this

/-- The determinant is multiplied by `|det L| ^ 2`. -/
theorem det_act (L U : M) : (act L U).det = ((‖L.det‖ ^ 2 : ℝ) : ℂ) * U.det := by
  rw [act, det_mul, det_mul, det_conjTranspose, Complex.ofReal_pow, ← Complex.mul_conj']
  change _ * (starRingEnd ℂ) L.det = _
  ring

/-- A four-velocity stays one, for every `L` with `|det L| = 1` and so for every `L` with determinant 1. -/
theorem act_fourVelocity {L : M} (hL : ‖L.det‖ = 1) {U : M} (hU : FourVelocity U) :
    FourVelocity (act L U) := by
  refine ⟨act_isHermitian L hU.1, act_positive (fun h => ?_) hU.2.1, by rw [det_act, hL, hU.2.2]; simp⟩
  rw [h, norm_zero] at hL; exact zero_ne_one hL

/-- A position with positive time and invariant 1 is a four-velocity. -/
theorem pos_fourVelocity {t x y z : ℝ} (ht : 0 < t) (h : t ^ 2 - x ^ 2 - y ^ 2 - z ^ 2 = 1) :
    FourVelocity (pos t x y z) := by
  refine ⟨pos_isHermitian _ _ _ _, fun v hv => ?_, by rw [det_pos, h, Complex.ofReal_one]⟩
  have hz : 0 < t + z := by nlinarith [sq_nonneg x, sq_nonneg y]
  have hv' : 0 < (v 0).re ^ 2 + (v 0).im ^ 2 + (v 1).re ^ 2 + (v 1).im ^ 2 := by
    by_contra hn
    refine hv (funext fun i => Complex.ext ?_ ?_) <;> fin_cases i <;> simp <;>
      nlinarith [sq_nonneg (v 0).re, sq_nonneg (v 0).im, sq_nonneg (v 1).re, sq_nonneg (v 1).im]
  have e : (t + z) * (star v ⬝ᵥ (pos t x y z *ᵥ v)).re =
      ((t + z) * (v 0).re + x * (v 1).re + y * (v 1).im) ^ 2 +
      ((t + z) * (v 0).im + x * (v 1).im - y * (v 1).re) ^ 2 + ((v 1).re ^ 2 + (v 1).im ^ 2) := by
    rw [pos_eq]
    simp [dotProduct, mulVec, Fin.sum_univ_two]
    linear_combination ((v 1).re ^ 2 + (v 1).im ^ 2) * h
  refine (mul_pos_iff_of_pos_left hz).1 ?_
  rw [e]
  rcases (add_nonneg (sq_nonneg (v 1).re) (sq_nonneg (v 1).im)).lt_or_eq with h1 | h1
  · positivity
  · have h2 : (v 1).re = 0 := by nlinarith [sq_nonneg (v 1).re, sq_nonneg (v 1).im]
    have h3 : (v 1).im = 0 := by nlinarith [sq_nonneg (v 1).re, sq_nonneg (v 1).im]
    rw [h2, h3] at hv' ⊢
    have := mul_pos (mul_pos hz hz) hv'
    linarith

/-- The four-velocities are exactly the positions with time `√(1 + x ^ 2 + y ^ 2 + z ^ 2)`. -/
theorem fourVelocity_iff (U : M) :
    FourVelocity U ↔ ∃ x y z : ℝ, U = pos (√(1 + x ^ 2 + y ^ 2 + z ^ 2)) x y z := by
  constructor
  · rintro ⟨h, hp, hd⟩
    obtain ⟨t, x, y, z, rfl⟩ := (isHermitian_iff U).1 h
    rw [det_pos] at hd
    have hd' : t ^ 2 - x ^ 2 - y ^ 2 - z ^ 2 = 1 := by exact_mod_cast hd
    have h0 := hp ![1, 0] fun h => by simpa using congrFun h 0
    have h1 := hp ![0, 1] fun h => by simpa using congrFun h 1
    rw [pos_eq] at h0 h1
    simp [dotProduct, mulVec, Fin.sum_univ_two] at h0 h1
    refine ⟨x, y, z, ?_⟩
    rw [show 1 + x ^ 2 + y ^ 2 + z ^ 2 = t ^ 2 by linarith, Real.sqrt_sq (by linarith)]
  · rintro ⟨x, y, z, rfl⟩
    have h0 : 0 < 1 + x ^ 2 + y ^ 2 + z ^ 2 := by positivity
    exact pos_fourVelocity (Real.sqrt_pos.2 h0) (by rw [Real.sq_sqrt h0.le]; ring)

/-- None of the three conditions follows from the other two. -/
theorem three_conditions :
    (∃ U : M, U.IsHermitian ∧ U.det = 1 ∧ ¬Positive U) ∧ (∃ U : M, U.IsHermitian ∧ Positive U ∧ U.det ≠ 1) ∧
      ∃ U : M, Positive U ∧ U.det = 1 ∧ ¬U.IsHermitian := by
  have hpos : ∀ v : Fin 2 → ℂ, v ≠ 0 → 0 < (v 0).re ^ 2 + (v 0).im ^ 2 + (v 1).re ^ 2 + (v 1).im ^ 2 := by
    intro v hv
    by_contra hn
    refine hv (funext fun i => Complex.ext ?_ ?_) <;> fin_cases i <;> simp <;>
      nlinarith [sq_nonneg (v 0).re, sq_nonneg (v 0).im, sq_nonneg (v 1).re, sq_nonneg (v 1).im]
  refine ⟨⟨-1, by simp [IsHermitian], by simp [det_fin_two], fun h => ?_⟩, ⟨!![2, 0; 0, 2], ?_, fun v hv => ?_, ?_⟩,
    ⟨!![1, 1; 0, 1], fun v hv => ?_, by simp [det_fin_two_of], fun h => ?_⟩⟩
  · have := h ![1, 0] fun h => by simpa using congrFun h 0
    simp [dotProduct, mulVec, Fin.sum_univ_two] at this
    linarith
  · ext i j; fin_cases i <;> fin_cases j <;> simp
  · have := hpos v hv
    simp [dotProduct, mulVec, Fin.sum_univ_two]
    linarith
  · rw [det_fin_two_of]; norm_num
  · have := hpos v hv
    simp [dotProduct, mulVec, Fin.sum_univ_two]
    nlinarith [sq_nonneg ((v 0).re + (v 1).re), sq_nonneg ((v 0).im + (v 1).im)]
  · simpa using h.apply 0 1

/-! ## Carrier and closure -/

/-- The closure `J Jᴴ` of a carrier `J`. -/
def closure (J : M) : M := J * Jᴴ

/-- The closure of `L J`, for one fixed `L`; `born_left_congruence` of `CalChecks`. -/
theorem closure_mul (L J : M) : closure (L * J) = act L (closure J) := by
  simp only [closure, act, conjTranspose_mul, mul_assoc]

/-- The determinant of the closure is `|det J| ^ 2`. -/
theorem det_closure (J : M) : (closure J).det = ((‖J.det‖ ^ 2 : ℝ) : ℂ) := by
  have := det_act J 1
  simpa [act, closure] using this

/-- Rest is a four-velocity. -/
theorem one_fourVelocity : FourVelocity 1 := by
  have : (1 : M) = pos 1 0 0 0 := by simp [pos]
  rw [this]; exact pos_fourVelocity one_pos (by norm_num)

/-- A closure is a four-velocity exactly when `|det J| = 1`. -/
theorem closure_fourVelocity_iff (J : M) : FourVelocity (closure J) ↔ ‖J.det‖ = 1 := by
  have hc : closure J = act J 1 := by simp [closure, act]
  constructor
  · intro h
    have := h.2.2
    rw [det_closure, Complex.ofReal_eq_one] at this
    exact (pow_eq_one_iff_of_nonneg (norm_nonneg _) two_ne_zero).1 this
  · intro h
    rw [hc]; exact act_fourVelocity h one_fourVelocity

/-- The closure does not fix the carrier: for invertible `L` and `J₀` the carriers with the closure `L J₀ (L J₀)ᴴ` are exactly
`L J₀ V` with `V` unitary. Read at each `τ`; for one fixed `L` this is `closure_fibre` of `CalChecks`. -/
theorem closure_eq_iff {L J₀ : M} (hL : L.det ≠ 0) (hJ : J₀.det ≠ 0) (J : M) :
    closure J = act L (closure J₀) ↔ ∃ V : M, V * Vᴴ = 1 ∧ J = L * J₀ * V := by
  rw [← closure_mul]
  have hu : IsUnit (L * J₀).det := by rw [det_mul]; exact (mul_ne_zero hL hJ).isUnit
  generalize L * J₀ = A at hu ⊢
  constructor
  · intro h
    refine ⟨A⁻¹ * J, ?_, by rw [← mul_assoc, mul_nonsing_inv _ hu, one_mul]⟩
    have hs : Aᴴ * (A⁻¹)ᴴ = 1 := by rw [← conjTranspose_mul, nonsing_inv_mul _ hu, conjTranspose_one]
    calc A⁻¹ * J * (A⁻¹ * J)ᴴ = A⁻¹ * closure J * (A⁻¹)ᴴ := by
          simp only [closure, conjTranspose_mul, mul_assoc]
      _ = A⁻¹ * A * (Aᴴ * (A⁻¹)ᴴ) := by rw [h]; simp only [closure, mul_assoc]
      _ = 1 := by rw [hs, nonsing_inv_mul _ hu, one_mul]
  · rintro ⟨V, hV, rfl⟩
    calc A * V * (A * V)ᴴ = A * (V * Vᴴ) * Aᴴ := by simp only [conjTranspose_mul, mul_assoc]
      _ = closure A := by rw [hV, mul_one, closure]

/-- One example of two legs that are moved by different matrices of determinant 1, in which the determinant of the product is 1
and the product is not Hermitian. It is not so for every such pair. -/
theorem two_legs : ∃ L₁ L₂ J₀ : M, L₁.det = 1 ∧ L₂.det = 1 ∧ J₀.det = 1 ∧
    (L₁ * J₀ * (L₂ * J₀)ᴴ).det = 1 ∧ ¬(L₁ * J₀ * (L₂ * J₀)ᴴ).IsHermitian := by
  have h1 : (!![2, 0; 0, 1 / 2] : M).det = 1 := by rw [det_fin_two_of]; norm_num
  have h2 : (!![3, 0; 0, 1 / 3] : M).det = 1 := by rw [det_fin_two_of]; norm_num
  have h3 : (!![2, 1; 1, 1] : M).det = 1 := by rw [det_fin_two_of]; norm_num
  refine ⟨_, _, _, h1, h2, h3, by rw [det_mul, det_mul, det_conjTranspose, det_mul, h1, h2, h3]; simp, fun h => ?_⟩
  have := congrArg re (h.apply 0 1)
  simp [Matrix.mul_apply, Fin.sum_univ_two] at this
  norm_num at this

/-! ## A generator that varies -/

/-- The two-sided law of the closure, for a carrier that is moved by `K / 2` on the left and turned by an anti-Hermitian `N` on
the right. The closure does not see `N`. -/
theorem hasDerivAt_closure {J K N : ℝ → M} {τ : ℝ} (hN : (N τ)ᴴ = -N τ)
    (hJ : HasDerivAt J ((1 / 2 : ℝ) • (K τ * J τ) + J τ * N τ) τ) :
    HasDerivAt (fun s => closure (J s))
      ((1 / 2 : ℝ) • (K τ * closure (J τ) + closure (J τ) * (K τ)ᴴ)) τ := by
  have h := hasDerivAt_mul' hJ (hasDerivAt_star hJ)
  have e : ((1 / 2 : ℝ) • (K τ * J τ) + J τ * N τ) * (J τ)ᴴ + J τ * ((1 / 2 : ℝ) • (K τ * J τ) + J τ * N τ)ᴴ =
      (1 / 2 : ℝ) • (K τ * closure (J τ) + closure (J τ) * (K τ)ᴴ) := by
    simp only [closure, conjTranspose_add, conjTranspose_smul, conjTranspose_mul, star_trivial, hN, smul_mul_assoc,
      mul_smul_comm, smul_add, mul_assoc, add_mul, mul_add, neg_mul, mul_neg]
    abel
  rw [e] at h
  exact h

/-- The two-sided law of `L U₀ Lᴴ`. -/
theorem hasDerivAt_act {L K : ℝ → M} {τ : ℝ} (hL : HasDerivAt L ((1 / 2 : ℝ) • (K τ * L τ)) τ) (U₀ : M) :
    HasDerivAt (fun s => act (L s) U₀)
      ((1 / 2 : ℝ) • (K τ * act (L τ) U₀ + act (L τ) U₀ * (K τ)ᴴ)) τ := by
  have h := hasDerivAt_mul' (hasDerivAt_mul' hL (hasDerivAt_fixed U₀ τ)) (hasDerivAt_star hL)
  have e : ((1 / 2 : ℝ) • (K τ * L τ) * U₀ + L τ * 0) * (L τ)ᴴ + L τ * U₀ * ((1 / 2 : ℝ) • (K τ * L τ))ᴴ =
      (1 / 2 : ℝ) • (K τ * act (L τ) U₀ + act (L τ) U₀ * (K τ)ᴴ) := by
    simp only [act, conjTranspose_smul, conjTranspose_mul, star_trivial, mul_zero, add_zero, smul_mul_assoc,
      mul_smul_comm, smul_add, mul_assoc]
  rw [e] at h
  exact h

/-- The right side of the law, split into the Hermitian part `B` of `K`, which boosts, and the anti-Hermitian part `R`, which
turns: `(B U + U B) / 2 + (R U - U R) / 2`. -/
theorem boost_and_rotation_part (K U : M) {B R : M} (hB : B = (1 / 2 : ℝ) • (K + Kᴴ))
    (hR : R = (1 / 2 : ℝ) • (K - Kᴴ)) : Bᴴ = B ∧ Rᴴ = -R ∧ K = B + R ∧
      (1 / 2 : ℝ) • (K * U + U * Kᴴ) = (1 / 2 : ℝ) • (B * U + U * B) + (1 / 2 : ℝ) • (R * U - U * R) := by
  subst hB hR
  refine ⟨?_, ?_, ?_, ?_⟩
  · simp only [conjTranspose_smul, conjTranspose_add, conjTranspose_conjTranspose, star_trivial, add_comm]
  · simp only [conjTranspose_smul, conjTranspose_sub, conjTranspose_conjTranspose, star_trivial]; module
  · module
  · simp only [smul_mul_assoc, mul_smul_comm, add_mul, mul_add, sub_mul, mul_sub]; module

/-- Under the two-sided law the determinant changes at the rate `Re tr K`. -/
theorem hasDerivAt_det {U : ℝ → M} {K : M} {τ : ℝ}
    (h : HasDerivAt U ((1 / 2 : ℝ) • (K * U τ + U τ * Kᴴ)) τ) :
    HasDerivAt (fun s => (U s).det) ((K.trace.re : ℂ) * (U τ).det) τ := by
  have he : ∀ i j, HasDerivAt (fun s => U s i j) (((1 / 2 : ℝ) • (K * U τ + U τ * Kᴴ)) i j) τ := fun i j =>
    hasDerivAt_pi.1 (hasDerivAt_pi.1 h i) j
  simp only [det_fin_two]
  convert ((he 0 0).mul (he 1 1)).sub ((he 0 1).mul (he 1 0)) using 1
  have ht : (K.trace.re : ℂ) =
      (1 / 2) * (K 0 0 + K 1 1 + (starRingEnd ℂ) (K 0 0) + (starRingEnd ℂ) (K 1 1)) := by
    rw [trace_fin_two]; apply Complex.ext <;> simp; ring
  rw [ht]
  simp [Matrix.mul_apply, Fin.sum_univ_two]
  ring

/-- For `L' = K L / 2`, `L 0 = 1` and a start of determinant 1 the determinant of `L U₀ Lᴴ` stays 1 exactly when `Re tr K` is 0 at
every time. -/
theorem det_act_const_iff {L K : ℝ → M} (hL : ∀ τ, HasDerivAt L ((1 / 2 : ℝ) • (K τ * L τ)) τ) (h0 : L 0 = 1)
    {U₀ : M} (hU : U₀.det = 1) :
    (∀ τ, (act (L τ) U₀).det = 1) ↔ ∀ τ, (K τ).trace.re = 0 := by
  have hd := fun τ => hasDerivAt_det (hasDerivAt_act (hL τ) U₀)
  constructor
  · intro h τ
    have h1 := hd τ
    simp only [h] at h1
    simpa using h1.unique (hasDerivAt_const τ (1 : ℂ))
  · intro h τ
    have hz : ∀ s, HasDerivAt (fun s => (act (L s) U₀).det) 0 s := fun s => by simpa [h s] using hd s
    rw [is_const_of_deriv_eq_zero (fun s => (hz s).differentiableAt) (fun s => (hz s).deriv) τ 0]
    simp [act, h0, hU]

/-- **A varying generator.** For every `L` with `L' = K L / 2`, `L 0 = 1` and `Re tr K = 0` and every four-velocity `U₀`, the matrix
`L U₀ Lᴴ` starts at `U₀`, is a four-velocity at every time and obeys the two-sided law. -/
theorem transport {L K : ℝ → M} (hL : ∀ τ, HasDerivAt L ((1 / 2 : ℝ) • (K τ * L τ)) τ) (h0 : L 0 = 1)
    (hK : ∀ τ, (K τ).trace.re = 0) {U₀ : M} (hU : FourVelocity U₀) :
    act (L 0) U₀ = U₀ ∧ ∀ τ, FourVelocity (act (L τ) U₀) ∧
      HasDerivAt (fun s => act (L s) U₀)
        ((1 / 2 : ℝ) • (K τ * act (L τ) U₀ + act (L τ) U₀ * (K τ)ᴴ)) τ := by
  refine ⟨by simp [act, h0], fun τ => ⟨act_fourVelocity ?_ hU, hasDerivAt_act (hL τ) U₀⟩⟩
  have := (det_act_const_iff hL h0 hU.2.2).2 hK τ
  rw [det_act, hU.2.2, mul_one, Complex.ofReal_eq_one] at this
  exact (pow_eq_one_iff_of_nonneg (norm_nonneg _) two_ne_zero).1 this

/-- For `L' = K L / 2` with `tr K = 0` the determinant of `L` itself does not change. -/
theorem det_transport {L K : ℝ → M} (hL : ∀ τ, HasDerivAt L ((1 / 2 : ℝ) • (K τ * L τ)) τ)
    (hK : ∀ τ, (K τ).trace = 0) (τ : ℝ) : (L τ).det = (L 0).det := by
  have he : ∀ s i j, HasDerivAt (fun s => L s i j) (((1 / 2 : ℝ) • (K s * L s)) i j) s := fun s i j =>
    hasDerivAt_pi.1 (hasDerivAt_pi.1 (hL s) i) j
  have hd : ∀ s, HasDerivAt (fun s => (L s).det) 0 s := fun s => by
    simp only [det_fin_two]
    convert ((he s 0 0).mul (he s 1 1)).sub ((he s 0 1).mul (he s 1 0)) using 1
    have ht := hK s
    rw [trace_fin_two] at ht
    simp [Matrix.mul_apply, Fin.sum_univ_two]
    linear_combination (-(1 / 2 : ℂ) * (L s 0 0 * L s 1 1 - L s 0 1 * L s 1 0)) * ht
  exact is_const_of_deriv_eq_zero (fun s => (hd s).differentiableAt) (fun s => (hd s).deriv) τ 0

/-! ## A constant generator and any start -/

/-- The propagator `L = exp (τ K / 2)` of a constant generator. -/
def half (K : M) (τ : ℝ) : M := exp ((τ / 2) • K)

/-- It starts at 1. -/
theorem half_zero (K : M) : half K 0 = 1 := by simp [half]

/-- Its law. -/
theorem hasDerivAt_half (K : M) (τ : ℝ) : HasDerivAt (half K) ((1 / 2 : ℝ) • (K * half K τ)) τ := by
  have := hasDerivAt_exp ((1 / 2 : ℝ) • K) τ
  convert this using 1
  · funext s; rw [half, smul_smul]; congr 2; ring
  · rw [half, smul_smul, smul_mul_assoc]; congr 4; ring

/-- Its determinant is 1 when `tr K = 0`. -/
theorem det_half {K : M} (hK : K.trace = 0) (τ : ℝ) : (half K τ).det = 1 := by
  rw [det_transport (K := fun _ => K) (hasDerivAt_half K) (fun _ => hK), half_zero, det_one]

/-- For a constant generator the two-sided law has one solution for each start. -/
theorem two_sided_unique {K : M} {U : ℝ → M}
    (h : ∀ τ, HasDerivAt U ((1 / 2 : ℝ) • (K * U τ + U τ * Kᴴ)) τ) (τ : ℝ) :
    U τ = act (half K τ) (U 0) := by
  have hc : ∀ s, half (-K) s * K = K * half (-K) s := fun s =>
    (((Commute.refl K).neg_right).smul_right (s / 2)).exp_right.eq.symm
  have hG : ∀ s, HasDerivAt (fun s => act (half (-K) s) (U s)) 0 s := fun s => by
    have h1 := hasDerivAt_half (-K) s
    have h2 := hasDerivAt_mul' (hasDerivAt_mul' h1 (h s)) (hasDerivAt_star h1)
    have e : -K * half (-K) s = half (-K) s * -K := by rw [mul_neg, neg_mul, hc]
    have e' : ((1 / 2 : ℝ) • (-K * half (-K) s) * U s + half (-K) s * ((1 / 2 : ℝ) • (K * U s + U s * Kᴴ))) *
        (half (-K) s)ᴴ + half (-K) s * U s * ((1 / 2 : ℝ) • (-K * half (-K) s))ᴴ = 0 := by
      rw [e]
      simp only [conjTranspose_smul, conjTranspose_mul, conjTranspose_neg, star_trivial, smul_mul_assoc,
        mul_smul_comm, mul_add, add_mul, mul_neg, neg_mul, mul_assoc]
      module
    rw [e'] at h2
    exact h2
  have hG' := eq_of_deriv_zero hG τ
  have hi : half K τ * half (-K) τ = 1 := exp_mul_exp_neg K (τ / 2)
  have hi' : (half (-K) τ)ᴴ * (half K τ)ᴴ = 1 := by rw [← conjTranspose_mul, hi, conjTranspose_one]
  have h0 : act (half (-K) 0) (U 0) = U 0 := by simp [act, half_zero]
  simp only [h0] at hG'
  rw [← hG', act, act]
  calc U τ = (half K τ * half (-K) τ) * U τ * ((half (-K) τ)ᴴ * (half K τ)ᴴ) := by rw [hi, hi']; simp
    _ = _ := by simp only [mul_assoc]

/-- **A constant generator** with `Re tr K = 0`, and any four-velocity as the start. -/
theorem constant_generator {K : M} (hK : K.trace.re = 0) {U₀ : M} (hU : FourVelocity U₀) :
    act (half K 0) U₀ = U₀ ∧ ∀ τ, FourVelocity (act (half K τ) U₀) ∧
      HasDerivAt (fun s => act (half K s) U₀)
        ((1 / 2 : ℝ) • (K * act (half K τ) U₀ + act (half K τ) U₀ * Kᴴ)) τ :=
  transport (K := fun _ => K) (hasDerivAt_half K) (half_zero K) (fun _ => hK) hU

/-! ## One factor on the left -/

/-- For Hermitian `K` and `U₀` one factor on the left keeps the matrix Hermitian at all times exactly when `K` and `U₀` commute. -/
theorem one_sided_right_iff {K U₀ : M} (hK : K.IsHermitian) (hU : U₀.IsHermitian) :
    (∀ τ : ℝ, (exp (τ • K) * U₀).IsHermitian) ↔ K * U₀ = U₀ * K := by
  constructor
  · intro h
    have h1 := hasDerivAt_mul' (hasDerivAt_exp K 0) (hasDerivAt_fixed U₀ 0)
    have h2 := hasDerivAt_star h1
    rw [show (fun s : ℝ => (exp (s • K) * U₀)ᴴ) = fun s : ℝ => exp (s • K) * U₀ from funext fun s => (h s).eq] at h2
    have := hasDerivAt_unique h1 h2
    simpa [conjTranspose_mul, hK.eq, hU.eq] using this
  · intro h τ
    have hc : Commute (exp (τ • K)) U₀ := ((show Commute K U₀ from h).smul_left τ).exp_left
    have he : (exp (τ • K)).IsHermitian := by
      refine Matrix.IsHermitian.exp ?_
      rw [IsHermitian, conjTranspose_smul, hK.eq, star_trivial]
    rw [IsHermitian, conjTranspose_mul, he.eq, hU.eq, hc.eq]

/-- For Hermitian `K` and `U₀` the same condition decides whether the one-sided form is the solution of the two-sided law. -/
theorem one_sided_eq_two_sided_iff {K U₀ : M} (hK : K.IsHermitian) (hU : U₀.IsHermitian) :
    (∀ τ : ℝ, exp (τ • K) * U₀ = act (half K τ) U₀) ↔ K * U₀ = U₀ * K := by
  constructor
  · intro h
    exact (one_sided_right_iff hK hU).1 fun τ => by rw [h τ]; exact act_isHermitian _ hU
  · intro h τ
    have hc : Commute (half K τ) U₀ := ((show Commute K U₀ from h).smul_left (τ / 2)).exp_left
    have he : (half K τ)ᴴ = half K τ := by
      refine Matrix.IsHermitian.exp ?_
      rw [IsHermitian, conjTranspose_smul, hK.eq, star_trivial]
    have hs : exp (τ • K) = half K τ * half K τ := by
      rw [half, ← Matrix.exp_add_of_commute _ _ (Commute.refl _), ← add_smul, add_halves]
    rw [act, he, hs, mul_assoc, mul_assoc, hc.eq]

/-- For the generator along `z` with a rate `a` other than 0 and a Hermitian start, one time other than 0 is enough: the matrix is
Hermitian there exactly when the start has no part along `x` or `y`. -/
theorem one_sided_isHermitian_iff {a τ : ℝ} (ha : a ≠ 0) (hτ : τ ≠ 0) (t x y z : ℝ) :
    (flow a τ * pos t x y z).IsHermitian ↔ x = 0 ∧ y = 0 := by
  have hne : Real.exp (-(a * τ)) - Real.exp (a * τ) ≠ 0 := by
    rw [sub_ne_zero, Ne, Real.exp_eq_exp]
    intro h; exact mul_ne_zero ha hτ (by linarith)
  rw [flow_diag, pos_eq]
  generalize Real.exp (-(a * τ)) = u at *
  generalize Real.exp (a * τ) = v at *
  constructor
  · intro h
    have hr := congrArg re (h.apply 0 1)
    have hi := congrArg im (h.apply 0 1)
    simp [Matrix.mul_apply, Fin.sum_univ_two] at hr hi
    have hvu : v ≠ u := fun e => hne (sub_eq_zero.2 e.symm)
    exact ⟨hr.resolve_left hvu, hi.resolve_left hvu⟩
  · rintro ⟨rfl, rfl⟩
    ext i j
    fin_cases i <;> fin_cases j <;> simp [Matrix.mul_apply, Fin.sum_univ_two]

/-- The start of a sideways launch, `√(1 + p ^ 2) + p h i`. -/
def launch (p : ℝ) : M := pos (√(1 + p ^ 2)) p 0 0

/-- It is a four-velocity. -/
theorem launch_fourVelocity (p : ℝ) : FourVelocity (launch p) :=
  (fourVelocity_iff _).2 ⟨p, 0, 0, by simp [launch]⟩

/-- With one factor on the left the sideways launch gets the real quaternion part `p sinh (a τ) j`. -/
theorem one_sided_launch (a p τ : ℝ) :
    flow a τ * launch p =
      pos (√(1 + p ^ 2) * Real.cosh (a * τ)) (p * Real.cosh (a * τ)) 0 (-(√(1 + p ^ 2) * Real.sinh (a * τ)))
        + (p * Real.sinh (a * τ)) • qj := by
  have h := Iqk_mul_Iqi
  rw [flow_eq, launch, pos_real, pos_real, pos_real]
  generalize I • qi = X at *
  generalize I • qk = Z at *
  simp only [zero_smul, add_zero, add_mul, mul_add, smul_mul_smul_comm, mul_one, one_mul, h]
  module

/-- **One factor on the left is wrong for a sideways launch**, for `a`, `p` and `τ` above 0, and the determinant does not show
it. -/
theorem counterexample {a p τ : ℝ} (ha : 0 < a) (hp : 0 < p) (hτ : 0 < τ) :
    (flow a τ * launch p).det = 1 ∧ ¬(flow a τ * launch p).IsHermitian := by
  refine ⟨by rw [det_mul, det_flow, (launch_fourVelocity p).2.2, one_mul], fun h => ?_⟩
  exact hp.ne' ((one_sided_isHermitian_iff ha.ne' hτ.ne' _ _ _ _).1 h).1

/-! ## A sideways launch -/

/-- The propagator of the generator along `z`. -/
theorem half_gen (a τ : ℝ) : half (gen a) τ = flow a (τ / 2) := rfl

/-- The four-velocity of the sideways launch. -/
theorem sideways (a p τ : ℝ) :
    act (half (gen a) τ) (launch p) =
      !![((√(1 + p ^ 2) * Real.exp (-(a * τ)) : ℝ) : ℂ), p; p, ((√(1 + p ^ 2) * Real.exp (a * τ) : ℝ) : ℂ)] := by
  have e1 : Real.exp (-(a * τ)) = Real.exp (-(a * (τ / 2))) * Real.exp (-(a * (τ / 2))) := by
    rw [← Real.exp_add]; congr 1; ring
  have e2 : Real.exp (a * τ) = Real.exp (a * (τ / 2)) * Real.exp (a * (τ / 2)) := by
    rw [← Real.exp_add]; congr 1; ring
  have e3 : Real.exp (-(a * (τ / 2))) * Real.exp (a * (τ / 2)) = 1 := by rw [← Real.exp_add]; simp
  rw [half_gen, act, flow_diag, launch, pos_eq, e1, e2]
  generalize Real.exp (-(a * (τ / 2))) = u at *
  generalize Real.exp (a * (τ / 2)) = v at *
  ext i j
  fin_cases i <;> fin_cases j <;>
    simp [Matrix.mul_apply, Fin.sum_univ_two, Complex.ext_iff] <;>
      first | ring1 | linear_combination p * e3

/-- The square of its proper acceleration is constant, `(a √(1 + p ^ 2)) ^ 2`, so the size is `|a| √(1 + p ^ 2)`. For `a` and `p`
other than 0 that is not the size `|a|` of the rate. -/
theorem sideways_acceleration (a p τ : ℝ) :
    ∃ A : M, HasDerivAt (fun s => act (half (gen a) s) (launch p)) A τ ∧
      -A.det = (((a * √(1 + p ^ 2)) ^ 2 : ℝ) : ℂ) := by
  have h := hasDerivAt_act (K := fun _ => gen a) (hasDerivAt_half (gen a) τ) (launch p)
  refine ⟨_, h, ?_⟩
  have e : Real.exp (-(a * τ)) * Real.exp (a * τ) = 1 := by rw [← Real.exp_add]; simp
  simp only [sideways, (gen_isHermitian a).eq]
  generalize
 Real.exp (-(a * τ)) = u at *
  generalize Real.exp (a * τ) = v at *
  generalize √(1 + p ^ 2) = g at *
  rw [det_fin_two]
  have e' : (u : ℂ) * v = 1 := by exact_mod_cast e
  simp [gen, qk]
  linear_combination ((a : ℂ) ^ 2 * g ^ 2) * e'

/-- For `a` above 0 and `p` other than 0 the acceleration of the sideways launch is larger than the rate. -/
theorem sideways_larger {a p : ℝ} (ha : 0 < a) (hp : p ≠ 0) : a < a * √(1 + p ^ 2) := by
  have : 1 < √(1 + p ^ 2) := Real.lt_sqrt_of_sq_lt (by have := pow_pos (abs_pos.2 hp) 2; rw [sq_abs] at this; linarith)
  exact lt_mul_of_one_lt_right ha this

/-! ## Two boosts -/

/-- The boost along `x` with the rapidity `ξ`. -/
def boostX (ξ : ℝ) : M := exp ((ξ / 2) • (I • qi))
/-- The boost along `z` with the rapidity `ζ`. -/
def boostZ (ζ : ℝ) : M := exp ((ζ / 2) • (I • qk))

/-- In closed form. -/
theorem boostX_eq (ξ : ℝ) : boostX ξ = pos (Real.cosh (ξ / 2)) (Real.sinh (ξ / 2)) 0 0 := by
  rw [boostX, exp_hyperbolic Iqi_sq, pos_real]
  module

/-- In closed form. -/
theorem boostZ_eq (ζ : ℝ) : boostZ ζ = pos (Real.cosh (ζ / 2)) 0 0 (Real.sinh (ζ / 2)) := by
  rw [boostZ, exp_hyperbolic Iqk_sq, pos_real]
  module

/-- Their product has the real quaternion part `sinh (ξ / 2) sinh (ζ / 2) j`. -/
theorem two_boosts (ξ ζ : ℝ) :
    boostX ξ * boostZ ζ =
      pos (Real.cosh (ξ / 2) * Real.cosh (ζ / 2)) (Real.sinh (ξ / 2) * Real.cosh (ζ / 2)) 0
        (Real.cosh (ξ / 2) * Real.sinh (ζ / 2)) + (Real.sinh (ξ / 2) * Real.sinh (ζ / 2)) • qj := by
  have h := Iqi_mul_Iqk
  rw [boostX_eq, boostZ_eq, pos_real, pos_real, pos_real]
  generalize I • qi = X at *
  generalize I • qk = Z at *
  simp only [zero_smul, add_zero, add_mul, mul_add, smul_mul_smul_comm, mul_one, one_mul, h]
  module

lemma pos_add_qj_isHermitian_iff (t x y z s : ℝ) : (pos t x y z + s • qj).IsHermitian ↔ s = 0 := by
  constructor
  · intro h
    have := congrArg re (h.apply 0 1)
    rw [pos_eq] at this
    simp [qj] at this
    linarith
  · rintro rfl
    simpa using pos_isHermitian t x y z

/-- The product of the boost along `x` and the boost along `z` is Hermitian exactly when one of them is trivial. -/
theorem two_boosts_isHermitian_iff (ξ ζ : ℝ) :
    (boostX ξ * boostZ ζ).IsHermitian ↔ ξ = 0 ∨ ζ = 0 := by
  rw [two_boosts, pos_add_qj_isHermitian_iff, mul_eq_zero, Real.sinh_eq_zero, Real.sinh_eq_zero]
  simp

/-- For a small second boost the angle grows at the rate `tanh (ξ / 2)`. Times `sinh ξ` this is `cosh ξ - 1`: the rate per angle `φ`
by which the velocity turns, if `dζ = sinh ξ dφ` is taken, which is not proved here. -/
theorem wigner_small_step (ξ : ℝ) :
    HasDerivAt (fun ζ : ℝ => 2 * Real.arctan (Real.tanh (ξ / 2) * Real.tanh (ζ / 2))) (Real.tanh (ξ / 2)) 0 ∧
      Real.tanh (ξ / 2) * Real.sinh ξ = Real.cosh ξ - 1 := by
  constructor
  · have h0 : HasDerivAt (fun ζ : ℝ => ζ / 2) (1 / 2) 0 := (hasDerivAt_id 0).div_const 2
    have h1 : HasDerivAt (fun ζ : ℝ => Real.sinh (ζ / 2) / Real.cosh (ζ / 2)) (1 / 2) 0 := by
      convert h0.sinh.div h0.cosh (Real.cosh_pos _).ne' using 1
      simp
    simp only [Real.tanh_eq_sinh_div_cosh (_ / 2)]
    convert ((h1.const_mul (Real.sinh (ξ / 2) / Real.cosh (ξ / 2))).arctan).const_mul 2 using 1
    simp
    ring
  · have h1 := Real.cosh_sq (ξ / 2)
    have h2 := (Real.cosh_pos (ξ / 2)).ne'
    have e : ξ = 2 * (ξ / 2) := by ring
    rw [Real.tanh_eq_sinh_div_cosh]
    conv_lhs => rw [show Real.sinh ξ = Real.sinh (2 * (ξ / 2)) by rw [← e], Real.sinh_two_mul]
    conv_rhs => rw [e, Real.cosh_two_mul]
    field_simp
    linarith

/-- The rotation about `y` by the angle `θ`. -/
def rotY (θ : ℝ) : M := exp ((θ / 2) • qj)

/-- In closed form. -/
theorem rotY_eq (θ : ℝ) : rotY θ = Real.cos (θ / 2) • (1 : M) + Real.sin (θ / 2) • qj :=
  exp_circular hamilton.2.1 _

/-- The product of a boost along `x` and one along `z` is a boost `B` times the rotation about `y` by `θ` with
`tan (θ / 2) = tanh (ξ / 2) tanh (ζ / 2)`. Since `B⁻¹` leads back to rest, `θ` is what the closed loop of these three boosts leaves
over. -/
theorem wigner {ξ ζ θ : ℝ} (h : θ = 2 * Real.arctan (Real.tanh (ξ / 2) * Real.tanh (ζ / 2))) :
    ∃ B : M, FourVelocity B ∧ boostX ξ * boostZ ζ = B * rotY θ := by
  have hθ : θ / 2 = Real.arctan (Real.tanh (ξ / 2) * Real.tanh (ζ / 2)) := by rw [h]; ring
  have hC : 0 < Real.cos (θ / 2) := by rw [hθ]; exact Real.cos_arctan_pos _
  have hT : Real.sin (θ / 2) = Real.tanh (ξ / 2) * Real.tanh (ζ / 2) * Real.cos (θ / 2) := by
    rw [← Real.tan_mul_cos hC.ne', hθ, Real.tan_arctan]
  have h1 := Real.cosh_sq (ξ / 2)
  have h2 := Real.cosh_sq (ζ / 2)
  have h3 := Real.sin_sq_add_cos_sq (θ / 2)
  have p1 := Real.cosh_pos (ξ / 2)
  have p2 := Real.cosh_pos (ζ / 2)
  have hJ := hamilton.2.1
  rw [two_boosts, rotY_eq, pos_real]
  rw [Real.tanh_eq_sinh_div_cosh, Real.tanh_eq_sinh_div_cosh] at hT
  generalize Real.cos (θ / 2) = C at *
  generalize Real.sin (θ / 2) = S at *
  generalize Real.cosh (ξ / 2) = c₁ at *
  generalize Real.sinh (ξ / 2) = s₁ at *
  generalize Real.cosh (ζ / 2) = c₂ at *
  generalize Real.sinh (ζ / 2) = s₂ at *
  have hS : S * (c₁ * c₂) = C * (s₁ * s₂) := by rw [hT]; field_simp
  have hXJ : (I • qi) * qj = I • qk := by
    rw [smul_mul_assoc, qi_mul_qj]
  have hZJ : (I • qk) * qj = -(I • qi) := by
    rw [smul_mul_assoc, qk_mul_qj, smul_neg]
  refine ⟨pos (C * (c₁ * c₂) + S * (s₁ * s₂)) (C * (s₁ * c₂) + S * (c₁ * s₂)) 0
    (C * (c₁ * s₂) - S * (s₁ * c₂)), pos_fourVelocity ?_ ?_, ?_⟩
  · have : S * (s₁ * s₂) * (c₁ * c₂) = C * (s₁ * s₂) ^ 2 := by linear_combination (s₁ * s₂) * hS
    have h0 : 0 ≤ S * (s₁ * s₂) :=
      nonneg_of_mul_nonneg_left (this ▸ mul_nonneg hC.le (sq_nonneg _)) (mul_pos p1 p2)
    have := mul_pos hC (mul_pos p1 p2)
    linarith
  · linear_combination (-(S * (c₁ * c₂) - C * (s₁ * s₂))) * hS +
      (c₁ ^ 2 - s₁ ^ 2) * (c₂ ^ 2 - s₂ ^ 2) * h3 + (c₂ ^ 2 - s₂ ^ 2) * h1 + h2
  · rw [pos_real]
    generalize I • qi = X at *
    generalize I • qk = Z at *
    simp only [zero_smul, add_zero, add_mul, mul_add, mul_one, one_mul, smul_mul_assoc, mul_smul_comm,
      hXJ, hZJ]
    have e1 : c₁ * c₂ = (C * (c₁ * c₂) + S * (s₁ * s₂)) * C := by
      linear_combination (-(c₁ * c₂)) * h3 + S * hS
    have e2 : s₁ * s₂ = (C * (c₁ * c₂) + S * (s₁ * s₂)) * S := by
      linear_combination (-(s₁ * s₂)) * h3 - C * hS
    have e3 : s₁ * c₂ = (C * (s₁ * c₂) + S * (c₁ * s₂)) * C - (C * (c₁ * s₂) - S * (s₁ * c₂)) * S := by
      linear_combination (-(s₁ * c₂)) * h3
    have e4 : c₁ * s₂ = (C * (s₁ * c₂) + S * (c₁ * s₂)) * S + (C * (c₁ * s₂) - S * (s₁ * c₂)) * C := by
      linear_combination (-(c₁ * s₂)) * h3
    match_scalars <;>
      first | linear_combination e1 | linear_combination e2 | linear_combination e3 | linear_combination e4

end

end Custodes.BoostFlow
