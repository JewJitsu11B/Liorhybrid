/-
The path from the closure to the Aharonov-Bohm phase.

Carrier `J ∈ M₂(ℂ)`, closure `J J†`.  The chain, label by label (sympy: `check_aharonov_bohm.py`):

* AB1 `closure_right_unitary`, `closure_fibre`
                               the closure is blind to right `U(2)`; over an invertible carrier the
                               fibre of the closure is one `U(2)` orbit
* AB2 `phase_central`, `center_ad_zero`
                               the centre `U(1)` commutes with the left (Lorentz) action and with
                               every generator, so the Killing form cannot see it
* AB3 `covariant_gauge`        `D = d/ds - i a` is covariant under a local phase, `a ↦ a + θ'`
* AB4 `transport_solves`       parallel transport is multiplication by `exp(i ∫ a)`
* AB5 `closure_phase`          one transported carrier: the closure does not move
* AB6 `closure_two_paths`, `born_two_paths`, `relative_phase`
                               two paths: the cross terms carry the relative phase and nothing else
* AB7 `flux_closed`, `flux_pullback`, `flux_tube_holonomy`
                               the flux tube: closed off the axis, loop integral `Φ`
* AB12 `flux_triple`           `tr(N X D) = 2i det[n, x, d]`: the wedge of axis, position and step
* AB9 `closure_equal_carriers`, `born_flux`, `lorentz_flux`, `conc_flux_blind`
                               equal carriers: Born `4 cos²(Φ/2)`, Lorentz its square, concurrence fixed
* AB10 `flux_periodic`, `flux_invisible_iff`
                               the flux is read modulo `2π`, and is invisible exactly on `2π ℤ`

Along a path the carrier is taken entry by entry (`ψ : ℝ → ℂ`): the phase is central, so it acts on
each matrix entry in the same way.
-/
import Mathlib
import CalChecks.Basic
import CalChecks.FeynmanAlphaTwo

open Matrix Complex

namespace CalChecks.AB

open CalChecks

/-! ### AB1: the fibre of the closure -/

/-- The closure is blind to the right action of `U(2)`. -/
theorem closure_right_unitary (J U : M2) (hU : U * Uᴴ = 1) :
    (J * U) * (J * U)ᴴ = J * Jᴴ := born_right_unitary J U hU

/-- Over an invertible carrier the fibre of the closure is exactly one right `U(2)` orbit. -/
theorem closure_fibre (J K Ji : M2) (hl : Ji * J = 1) (hr : J * Ji = 1)
    (h : K * Kᴴ = J * Jᴴ) : ∃ U : M2, U * Uᴴ = 1 ∧ K = J * U := by
  refine ⟨Ji * K, ?_, ?_⟩
  · have hJi : Jᴴ * Jiᴴ = 1 := by rw [← conjTranspose_mul, hl, conjTranspose_one]
    calc Ji * K * (Ji * K)ᴴ = Ji * (K * Kᴴ) * Jiᴴ := by
          rw [conjTranspose_mul]; simp only [Matrix.mul_assoc]
      _ = Ji * (J * Jᴴ) * Jiᴴ := by rw [h]
      _ = (Ji * J) * (Jᴴ * Jiᴴ) := by simp only [Matrix.mul_assoc]
      _ = 1 := by rw [hl, hJi, Matrix.one_mul]
  · rw [← Matrix.mul_assoc, hr, Matrix.one_mul]

/-! ### AB2: the centre -/

/-- A scalar commutes with the left action `G ·`. -/
theorem phase_central (G J : M2) (w : ℂ) : G * (w • J) = w • (G * J) := by
  rw [Matrix.mul_smul]

/-- The central generator has zero adjoint action: the Killing form cannot see it. -/
theorem center_ad_zero (B : M2) (w : ℂ) : (w • (1 : M2)) * B - B * (w • (1 : M2)) = 0 := by
  rw [Matrix.smul_mul, Matrix.mul_smul, Matrix.one_mul, Matrix.mul_one, sub_self]

/-- `e^{iθ}` is a unit complex number. -/
theorem phase_unit (θ : ℝ) : exp (θ * I) * star (exp (θ * I)) = 1 := by
  have h : star (exp (θ * I)) = (starRingEnd ℂ) (exp (θ * I)) := rfl
  rw [h, Complex.mul_conj, Complex.normSq_eq_norm_sq, Complex.norm_exp_ofReal_mul_I]
  simp

/-! ### AB5: one path -/

/-- The closure of a carrier multiplied by a unit phase is unchanged.
Special case of `CalChecks.AlphaTwo.closure_phase_invariant` (FeynmanAlphaTwo.lean). -/
theorem closure_phase (J : M2) (w : ℂ) (hw : w * star w = 1) :
    (w • J) * (w • J)ᴴ = J * Jᴴ :=
  CalChecks.AlphaTwo.closure_phase_invariant w
    (by rw [← pow_eq_one_iff_of_nonneg (norm_nonneg w) two_ne_zero, ← Complex.normSq_eq_norm_sq]
        exact_mod_cast (Complex.mul_conj w).symm.trans hw) J

/-- The closure of a transported carrier `e^{iφ} J` is the closure of `J`. -/
theorem closure_transport (J : M2) (φ : ℝ) :
    (exp (φ * I) • J) * (exp (φ * I) • J)ᴴ = J * Jᴴ :=
  closure_phase J _ (phase_unit φ)

/-! ### AB3, AB4: the connection along a path -/

/-- Covariance of `D_a = d/ds - i a` under `ψ ↦ e^{iθ} ψ`, `a ↦ a + θ'`. -/
theorem covariant_gauge (ψ : ℝ → ℂ) (θ : ℝ → ℝ) (ψ' : ℂ) (θ' a s : ℝ)
    (hψ : HasDerivAt ψ ψ' s) (hθ : HasDerivAt θ θ' s) :
    ∃ d : ℂ, HasDerivAt (fun r => exp (θ r * I) * ψ r) d s ∧
      d - I * ((a + θ' : ℝ) : ℂ) * (exp (θ s * I) * ψ s)
        = exp (θ s * I) * (ψ' - I * a * ψ s) := by
  have hθc : HasDerivAt (fun r => ((θ r : ℂ)) * I) (θ' * I) s := hθ.ofReal_comp.mul_const I
  refine ⟨_, hθc.cexp.mul hψ, ?_⟩
  push_cast
  ring

/-- Parallel transport: `ψ(s) = exp(i Θ(s)) ψ₀` with `Θ' = a` solves `ψ' = i a ψ`. -/
theorem transport_solves (Θ : ℝ → ℝ) (a s : ℝ) (ψ₀ : ℂ) (hΘ : HasDerivAt Θ a s) :
    HasDerivAt (fun r => exp (Θ r * I) * ψ₀) (I * a * (exp (Θ s * I) * ψ₀)) s := by
  have h := ((hΘ.ofReal_comp.mul_const I).cexp).mul_const ψ₀
  convert h using 1
  ring

/-! ### AB6: two paths -/

/-- The closure of a two-path sum: the cross terms carry the phase. -/
theorem closure_two_paths (J₁ J₂ : M2) (w : ℂ) (hw : w * star w = 1) :
    (J₁ + w • J₂) * (J₁ + w • J₂)ᴴ
      = J₁ * J₁ᴴ + J₂ * J₂ᴴ + star w • (J₁ * J₂ᴴ) + w • (J₂ * J₁ᴴ) := by
  have hw' : star w * w = 1 := by rw [mul_comm]; exact hw
  simp only [conjTranspose_add, conjTranspose_smul, Matrix.add_mul, Matrix.mul_add,
    Matrix.smul_mul, Matrix.mul_smul, smul_add, smul_smul, hw, hw', one_smul]
  abel

/-- Born readout of a two-path sum: the interference term is `2 Re(conj w · tr J₁J₂†)`. -/
theorem born_two_paths (J₁ J₂ : M2) (w : ℂ) (hw : w * star w = 1) :
    ((J₁ + w • J₂) * (J₁ + w • J₂)ᴴ).trace
      = (J₁ * J₁ᴴ).trace + (J₂ * J₂ᴴ).trace
        + ((2 * (star w * (J₁ * J₂ᴴ).trace).re : ℝ) : ℂ) := by
  rw [closure_two_paths J₁ J₂ w hw, trace_add, trace_add, trace_add, trace_smul, trace_smul]
  have h : (J₂ * J₁ᴴ).trace = star ((J₁ * J₂ᴴ).trace) := by
    rw [← trace_conjTranspose, conjTranspose_mul, conjTranspose_conjTranspose]
  have h2 : w * star ((J₁ * J₂ᴴ).trace) = (starRingEnd ℂ) (star w * (J₁ * J₂ᴴ).trace) := by
    simp
  rw [h, smul_eq_mul, smul_eq_mul, add_assoc, h2, Complex.add_conj]

/-- Only the relative phase of the two paths enters the closure. -/
theorem relative_phase (J₁ J₂ : M2) (w₁ w₂ : ℂ) (h₁ : w₁ * star w₁ = 1) :
    (w₁ • J₁ + w₂ • J₂) * (w₁ • J₁ + w₂ • J₂)ᴴ
      = (J₁ + (star w₁ * w₂) • J₂) * (J₁ + (star w₁ * w₂) • J₂)ᴴ := by
  have h : w₁ • J₁ + w₂ • J₂ = w₁ • (J₁ + (star w₁ * w₂) • J₂) := by
    rw [smul_add, smul_smul, ← mul_assoc, h₁, one_mul]
  rw [h, closure_phase _ _ h₁]

/-! ### AB7: the flux tube `A = (Φ/2π)(x dy - y dx)/(x² + y²)` -/

/-- Closed off the axis: `∂ₓ(x/r²) = ∂_y(-y/r²)`, both `(y² - x²)/r⁴`. -/
theorem flux_closed (x y : ℝ) (h : x ^ 2 + y ^ 2 ≠ 0) :
    HasDerivAt (fun u : ℝ => u / (u ^ 2 + y ^ 2)) ((y ^ 2 - x ^ 2) / (x ^ 2 + y ^ 2) ^ 2) x ∧
    HasDerivAt (fun v : ℝ => -v / (x ^ 2 + v ^ 2)) ((y ^ 2 - x ^ 2) / (x ^ 2 + y ^ 2) ^ 2) y := by
  constructor
  · have h1 : HasDerivAt (fun u : ℝ => u ^ 2 + y ^ 2) (2 * x) x := by
      simpa using ((hasDerivAt_id x).pow 2).add_const (y ^ 2)
    have h2 : HasDerivAt (fun u : ℝ => u / (u ^ 2 + y ^ 2))
        ((1 * (x ^ 2 + y ^ 2) - x * (2 * x)) / (x ^ 2 + y ^ 2) ^ 2) x :=
      (hasDerivAt_id' x).div h1 h
    convert h2 using 1
    ring
  · have h1 : HasDerivAt (fun v : ℝ => x ^ 2 + v ^ 2) (2 * y) y := by
      simpa using ((hasDerivAt_id y).pow 2).const_add (x ^ 2)
    have h2 : HasDerivAt (fun v : ℝ => -v / (x ^ 2 + v ^ 2))
        ((-1 * (x ^ 2 + y ^ 2) - -y * (2 * y)) / (x ^ 2 + y ^ 2) ^ 2) y :=
      ((hasDerivAt_id' y).neg).div h1 h
    convert h2 using 1
    ring

/-- Pulled back to a circle of radius `R` about the axis, the form `(x dy - y dx)/r²` is `dt`. -/
theorem flux_pullback (R t : ℝ) (hR : R ≠ 0) :
    (-(R * Real.sin t) / ((R * Real.cos t) ^ 2 + (R * Real.sin t) ^ 2)) * (-(R * Real.sin t))
      + ((R * Real.cos t) / ((R * Real.cos t) ^ 2 + (R * Real.sin t) ^ 2)) * (R * Real.cos t)
      = 1 := by
  have hc := Real.cos_sq_add_sin_sq t
  have h : (R * Real.cos t) ^ 2 + (R * Real.sin t) ^ 2 = R ^ 2 := by
    rw [mul_pow, mul_pow, ← mul_add, hc, mul_one]
  rw [h]
  field_simp
  linear_combination hc

/-- `∮ dz/z = 2πi` on a circle of any radius about the axis (Mathlib), so the loop integral of
`A = (Φ/2π) Im(dz/z)` is `Φ`. -/
theorem flux_tube_holonomy (Φ R : ℝ) (hR : R ≠ 0) :
    Φ / (2 * Real.pi) * (∮ z in C((0 : ℂ), R), z⁻¹).im = Φ := by
  have h : (∮ z in C((0 : ℂ), R), z⁻¹) = 2 * Real.pi * I := by
    simpa using circleIntegral.integral_sub_center_inv (0 : ℂ) hR
  have hpi := Real.pi_ne_zero
  rw [h]
  simp

/-- `m` turns of the circle: by `flux_pullback` the form pulled back to the circle is `(Φ/2π) dt`,
so its integral over `m` turns is `m Φ`.  The holonomy sees the loop through its winding number. -/
theorem flux_winding (Φ : ℝ) (m : ℤ) :
    ∫ _t in (0 : ℝ)..(2 * Real.pi * m), Φ / (2 * Real.pi) = m * Φ := by
  have hpi := Real.pi_ne_zero
  rw [intervalIntegral.integral_const, sub_zero, smul_eq_mul]
  field_simp

/-- The general form.  For any closed `C¹` loop `γ` that avoids the axis, `∮ dz/z ∈ 2πi ℤ`:
the winding number is an integer, with no assumption on the shape of the loop. -/
theorem loop_integral_quantized (γ γ' : ℝ → ℂ) (hγ : ∀ t, HasDerivAt γ (γ' t) t)
    (hc : Continuous γ') (h0 : ∀ t, γ t ≠ 0) (hclosed : γ 1 = γ 0) :
    ∃ m : ℤ, ∫ t in (0 : ℝ)..1, γ' t / γ t = m * (2 * Real.pi * I) := by
  have hγc : Continuous γ := continuous_iff_continuousAt.mpr fun t => (hγ t).continuousAt
  have hf : Continuous fun t => γ' t / γ t := hc.div hγc h0
  have hFd : ∀ t, HasDerivAt (fun u => ∫ t in (0 : ℝ)..u, γ' t / γ t) (γ' t / γ t) t := fun t =>
    intervalIntegral.integral_hasDerivAt_right (hf.intervalIntegrable _ _)
      (hf.stronglyMeasurableAtFilter _ _) hf.continuousAt
  have hg : ∀ t, HasDerivAt (fun u => γ u * exp (-∫ t in (0 : ℝ)..u, γ' t / γ t)) 0 t := by
    intro t
    have h1 := (hγ t).mul ((hFd t).neg.cexp)
    have h2 : γ t * (γ' t / γ t) = γ' t := mul_div_cancel₀ _ (h0 t)
    convert h1 using 1
    linear_combination (exp (-∫ t in (0 : ℝ)..t, γ' t / γ t)) * h2
  have h01 := is_const_of_deriv_eq_zero (fun t => (hg t).differentiableAt)
    (fun t => (hg t).deriv) 1 0
  simp only [intervalIntegral.integral_same, neg_zero, Complex.exp_zero, mul_one] at h01
  rw [hclosed] at h01
  have hexp : exp (-∫ t in (0 : ℝ)..1, γ' t / γ t) = 1 :=
    mul_left_cancel₀ (h0 0) (h01.trans (mul_one _).symm)
  obtain ⟨n, hn⟩ := Complex.exp_eq_one_iff.mp hexp
  refine ⟨-n, ?_⟩
  have h3 : ∫ t in (0 : ℝ)..1, γ' t / γ t = -(n * (2 * Real.pi * I)) := by rw [← hn]; ring
  rw [h3]; push_cast; ring

/-- The general form of the holonomy: for any closed `C¹` loop off the axis, the loop integral of
the flux-tube form `(Φ/2π) Im(dz/z)` is an integer multiple of `Φ`. -/
theorem flux_tube_general (Φ : ℝ) (γ γ' : ℝ → ℂ) (hγ : ∀ t, HasDerivAt γ (γ' t) t)
    (hc : Continuous γ') (h0 : ∀ t, γ t ≠ 0) (hclosed : γ 1 = γ 0) :
    ∃ m : ℤ, Φ / (2 * Real.pi) * (∫ t in (0 : ℝ)..1, γ' t / γ t).im = m * Φ := by
  obtain ⟨m, hm⟩ := loop_integral_quantized γ γ' hγ hc h0 hclosed
  refine ⟨m, ?_⟩
  have hpi := Real.pi_ne_zero
  rw [hm]
  simp
  field_simp

/-- AB12: the flux-tube numerator as a trace.  For traceless Hermitian `N, X, D` (axis, position,
step), `tr(N X D) = 2i det[n, x, d]`: the volume of the three, the dual of their wedge. -/
theorem flux_triple (n₁ n₂ n₃ x₁ x₂ x₃ d₁ d₂ d₃ : ℝ) :
    (herm 0 n₁ n₂ n₃ * herm 0 x₁ x₂ x₃ * herm 0 d₁ d₂ d₃).trace
      = 2 * I * ((n₁ * (x₂ * d₃ - x₃ * d₂) - n₂ * (x₁ * d₃ - x₃ * d₁)
          + n₃ * (x₁ * d₂ - x₂ * d₁) : ℝ) : ℂ) := by
  simp [herm, σx, σy, σz, trace_fin_two]
  ring_nf

/-! ### AB9: the readout for equal carriers -/

theorem normSq_one_add_phase (Φ : ℝ) : normSq (1 + exp (Φ * I)) = 2 + 2 * Real.cos Φ := by
  have h := Real.sin_sq_add_cos_sq Φ
  rw [Complex.exp_mul_I, normSq_apply]
  simp [← Complex.ofReal_cos, ← Complex.ofReal_sin]
  linear_combination h

theorem two_add_two_cos (Φ : ℝ) : 2 + 2 * Real.cos Φ = 4 * Real.cos (Φ / 2) ^ 2 := by
  have e : 2 * (Φ / 2) = Φ := by ring
  rw [Real.cos_sq, e]; ring

/-- Two copies of one carrier with relative phase `w`: the closure is rescaled by `|1 + w|²`. -/
theorem closure_equal_carriers (J : M2) (w : ℂ) :
    (J + w • J) * (J + w • J)ᴴ = ((normSq (1 + w) : ℝ) : ℂ) • (J * Jᴴ) := by
  have h : J + w • J = (1 + w) • J := by rw [add_smul, one_smul]
  have h2 : (1 + w) * star (1 + w) = ((normSq (1 + w) : ℝ) : ℂ) := Complex.mul_conj (1 + w)
  rw [h, conjTranspose_smul, Matrix.smul_mul, Matrix.mul_smul, smul_smul, h2]

/-- Born readout behind a flux `Φ`: `4 cos²(Φ/2)` times the single-carrier weight. -/
theorem born_flux (J : M2) (Φ : ℝ) :
    ((J + exp (Φ * I) • J) * (J + exp (Φ * I) • J)ᴴ).trace
      = ((4 * Real.cos (Φ / 2) ^ 2 : ℝ) : ℂ) * (J * Jᴴ).trace := by
  rw [closure_equal_carriers, normSq_one_add_phase, two_add_two_cos, trace_smul, smul_eq_mul]

/-- Lorentz readout behind a flux `Φ`: the square of the Born factor. -/
theorem lorentz_flux (J : M2) (Φ : ℝ) :
    ((J + exp (Φ * I) • J) * (J + exp (Φ * I) • J)ᴴ).det
      = ((4 * Real.cos (Φ / 2) ^ 2 : ℝ) : ℂ) ^ 2 * (J * Jᴴ).det := by
  rw [closure_equal_carriers, normSq_one_add_phase, two_add_two_cos, det_smul]
  simp

/-- The concurrence ratio `4 det / tr²` of equal carriers does not see the flux. -/
theorem conc_flux_blind (J : M2) (w : ℂ) :
    4 * ((J + w • J) * (J + w • J)ᴴ).det * (J * Jᴴ).trace ^ 2
      = 4 * (J * Jᴴ).det * ((J + w • J) * (J + w • J)ᴴ).trace ^ 2 := by
  rw [closure_equal_carriers, det_smul, trace_smul]
  simp only [Fintype.card_fin, smul_eq_mul]
  ring

/-! ### AB10: the flux is read modulo `2π` -/

theorem flux_periodic (Φ : ℝ) (n : ℤ) :
    exp (((Φ + 2 * Real.pi * n : ℝ) : ℂ) * I) = exp (Φ * I) := by
  have h : ((Φ + 2 * Real.pi * n : ℝ) : ℂ) * I = Φ * I + n * (2 * Real.pi * I) := by
    push_cast; ring
  rw [h, Complex.exp_add, Complex.exp_int_mul_two_pi_mul_I, mul_one]

/-- The holonomy is trivial exactly when the flux is a whole number of quanta. -/
theorem flux_invisible_iff (Φ : ℝ) : exp (Φ * I) = 1 ↔ ∃ n : ℤ, Φ = n * (2 * Real.pi) := by
  rw [Complex.exp_eq_one_iff]
  constructor
  · rintro ⟨n, h⟩
    refine ⟨n, ?_⟩
    have h2 : ((Φ : ℂ)) * I = ((n * (2 * Real.pi) : ℝ) : ℂ) * I := by
      rw [h]; push_cast; ring
    exact_mod_cast mul_right_cancel₀ I_ne_zero h2
  · rintro ⟨n, h⟩
    exact ⟨n, by rw [h]; push_cast; ring⟩

end CalChecks.AB
