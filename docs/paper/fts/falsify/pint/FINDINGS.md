# falsify/pint — dimensional analysis (pint 0.26.2, exact Fraction registry; Arb for transcendental values)

Script: `fts_pint.py` — **PASS 59 / FAIL 0** (after the mutation pass, falsify/mutmut/RESULTS.md) (exit 0). Salvo: mypy 0 errors, pyright 0 errors (one targeted
`# pyright: ignore[reportArgumentType]` on `UnitRegistry(non_int_type=Fraction)`: the stub says `type[float]`,
Fraction is supported at runtime — same as the n-lemmas pint scripts), `tools/bt_run.py` rc 0 with byte-identical
stdout. No numpy arrays (jaxtyping does not apply).

## Trigger search
The papers are written in natural units, but they contain formulas with a physical reading: the carrier
Z_a = A_a e^{−H_a/τ_E} + B_a e^{iS_a/ℏ_eff} (τ_E "thermal width", ℏ_eff "phase scale", H_a "cost", S_a "action"), the
spacetime vector X = t1 + x·σ with det X the interval, rapidity/Lorentz factor/Doppler factors, the flux tube and the
Aharonov–Bohm phase, the covariant derivative D_A = d − iA, the CAL integral over d⁴x′ with kernel k(τ; x, x′) of
proper time, and the fractional integral I^α. So pint applies; nothing was written to `falsify/NOT_APPLICABLE.md`.

## What is checked (each given SI units)
- U1 carrier: τ_E = k_B T is an energy, H_a/τ_E and S_a/ℏ_eff are dimensionless, Z_a and A_a + B_a = 1 are pure;
  e^{−H/τ_E} at H = 0.1 eV, T = 300 K enclosed in (0.02089, 0.02090).
- U2 Born: with J in an amplitude unit, c(J), det J ∝ [amplitude]²; ϱ̂, p_m, v, C = 2\|det J\|/tr JJ† dimensionless.
- U3 Lorentz: det X = c²t² − \|x\|² [m²]; v = x/(ct), γ = ct/√det X = cosh η, η = artanh(v/c), C = sech η, Doppler
  factors e^{±η}, relativistic addition 3/5 c ⊕ 5/13 c = 4/5 c (exact); C = √det X/⟨X,u⟩ pure for dimensionless u.
- U4 gauge: Φ = qΦ_B/ℏ is a pure phase and equals 2π for the flux quantum h/e, so e^{iΦ} = 1 ⇔ Φ ∈ 2πZ is flux
  quantization; A has components in 1/m, A·dx and ∮A are pure, D_A J is homogeneous, F = dA in 1/m².
- U5 CAL: homogeneity forces [k] = 1/[d⁴x′]; s^{−α} and the Riemann–Liouville kernel carry time^α; the semigroup law
  is homogeneous.
Negative controls (each raises DimensionalityError): H/T with T in kelvin as an exponent; S/ℏ with S in joules;
t + x with t in s; t² − x² with mixed units; e^{iΦ} with Φ_B in webers; tr(E c) + tr c with E in metres;
2J(x) + ∫δ(τ−τ₀)J d⁴x′; J + I^{1/2}J. On a scratch copy, replacing τ_E = k_B T by T made the script fail (exit 1).

## Findings
1. **Born-rule limit (Matrix p. 7, Category p. 7).** Printed: "Born rule (α = 2, k = δ(τ − τ₀), P → 1)" and
   T^{α=2,δ} = 2J(x) + J(x′). With k = δ(τ − τ₀) ([1/time]) the memory term ∫ δ(τ−τ₀) J(x′) d⁴x′ carries
   [J]·m⁴/s (an integral over the 3-surface τ = τ₀ of the past cone), not [J], so it cannot equal J(x′). The display
   holds for a four-dimensional delta δ⁴(x′ − x′₀) ([1/m⁴]) together with trivial Π, Φ and internal transport.
   Evidence: U5 "FINDING: with k = delta(tau - tau_0) as printed …" and the rejected control.
2. **One α for weight and order (Matrix p. 7 "One α", p. 18; Category p. 6, p. 17).** If α is also the order of the
   accumulation integral, I^α J carries [J]·time^α while αJ carries [J]; the sum is homogeneous only with proper time
   measured in a fixed scale τ₀ (τ/τ₀), which the papers do not name. Evidence: U5 "FINDING: I^alpha J carries …".
3. Everything else with a physical reading is dimensionally consistent once c = 1 is undone (det X = c²t² − \|x\|²,
   v = x/(ct)); the papers' t and x are tacitly in the same unit.
