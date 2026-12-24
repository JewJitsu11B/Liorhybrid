import CausalDynamics.Frames

/-! # The map of possible and impossible sets of requirements

Part 1: known values of a monotone property on some points of a preorder bound it on all points, from below by `lan` and from
above by `ran`; these are the two Kan extensions along the known points. Part 2: eight requirements on a set of sources with units
and a clock map. Five sets of requirements are conflicts, nine sets have an object, and these fourteen facts decide all 256 sets. -/

open Matrix Complex Custodes.BoostFlow

namespace CausalDynamics.KanMap

/-! ## Propagation of known values -/

section Propagation

variable {P K : Type*} [Preorder P] (i : K → P) (f : K → Prop)

/-- The lower bound at `A`: some known point below `A` has the property. -/
def lan (A : P) : Prop := ∃ k, i k ≤ A ∧ f k

/-- The upper bound at `A`: every known point above `A` has the property. -/
def ran (A : P) : Prop := ∀ k, A ≤ i k → f k

/-- The known values do not contradict monotonicity. -/
def Consistent : Prop := ∀ k l, i k ≤ i l → f k → f l

/-- `F` is monotone and has the known values. -/
def Extends (F : P → Prop) : Prop := Monotone F ∧ ∀ k, F (i k) ↔ f k

variable {i f}

theorem lan_monotone : Monotone (lan i f) := fun A B h =>
  show lan i f A → lan i f B from fun ⟨k, hk, hf⟩ => ⟨k, hk.trans h, hf⟩

theorem ran_monotone : Monotone (ran i f) := fun A B h =>
  show ran i f A → ran i f B from fun H k hk => H k (h.trans hk)

/-- `lan ≤ F` for every monotone `F` with the known values. -/
theorem lan_le {F : P → Prop} (hF : Extends i f F) : lan i f ≤ F := fun A =>
  show lan i f A → F A from fun ⟨k, hk, hf⟩ => (show F (i k) → F A from hF.1 hk) ((hF.2 k).2 hf)

/-- `F ≤ ran` for every monotone `F` with the known values. -/
theorem le_ran {F : P → Prop} (hF : Extends i f F) : F ≤ ran i f := fun A =>
  show F A → ran i f A from fun h k hk => (hF.2 k).1 ((show F A → F (i k) from hF.1 hk) h)

/-- For consistent data `lan` has the known values. -/
theorem lan_extends (h : Consistent i f) : Extends i f (lan i f) :=
  ⟨lan_monotone, fun l => ⟨fun ⟨k, hk, hf⟩ => h k l hk hf, fun hf => ⟨l, le_rfl, hf⟩⟩⟩

/-- For consistent data `ran` has the known values. -/
theorem ran_extends (h : Consistent i f) : Extends i f (ran i f) :=
  ⟨ran_monotone, fun l => ⟨fun H => H l le_rfl, fun hf k hk => h l k hk hf⟩⟩

/-- The data are consistent exactly if some monotone `F` has the known values. -/
theorem consistent_iff_exists_extends : Consistent i f ↔ ∃ F, Extends i f F :=
  ⟨fun h => ⟨_, lan_extends h⟩, fun ⟨F, hF⟩ k l hkl hk =>
    (hF.2 l).1 ((show F (i k) → F (i l) from hF.1 hkl) ((hF.2 k).2 hk))⟩

/-- The lower bound cannot be improved: whatever is below every monotone `F` with the known values is below `lan`. -/
theorem lan_best (h : Consistent i f) {L : P → Prop} (hL : ∀ F, Extends i f F → L ≤ F) : L ≤ lan i f :=
  hL _ (lan_extends h)

/-- The upper bound cannot be improved: whatever is above every monotone `F` with the known values is above `ran`. -/
theorem ran_best (h : Consistent i f) {U : P → Prop} (hU : ∀ F, Extends i f F → F ≤ U) : ran i f ≤ U :=
  hU _ (ran_extends h)

end Propagation

/-! ## The universe and the eight requirements -/

/-- A set of sources with units at each source, and a map `Ξ` (`clock`) from sources to matrices. -/
structure Obj extends Reading where
  /-- The map `Ξ`. -/
  clock : M → M

namespace Obj

/-- Requirement (l): every source other than 0 is light-like. -/
def LightLike (X : Obj) : Prop := ∀ J ∈ X.S, J ≠ 0 → J.det = 0

/-- Requirement (k): `Ξ(J)` is Hermitian and time-like for the sources `J ≠ 0`, and `Ξ(G J) = G Ξ(J) Gᴴ` whenever `J` and `G J`
are both sources other than 0. -/
def HasClock (X : Obj) : Prop :=
  (∀ J ∈ X.S, J ≠ 0 → TimeLike (X.clock J)) ∧
    ∀ J ∈ X.S, J ≠ 0 → ∀ G : M, G.det = 1 → G * J ∈ X.S → G * J ≠ 0 → X.clock (G * J) = G * X.clock J * Gᴴ

/-- Requirement (r): the closure relation `2J = J Jᴴ`. -/
def ClosureRel (X : Obj) : Prop := ∀ J ∈ X.S, (2 : ℂ) • J = rho J

/-- Requirement (s): every channel has modulus at most 1. -/
def SmallChannels (X : Obj) : Prop := ∀ J ∈ X.S, ∀ a, ‖X.channels J a‖ ≤ 1

end Obj

/-- The eight requirements in the order a, b, c, d, l, k, r, s. -/
def req : Fin 8 → Obj → Prop :=
  ![fun X => X.HasNonzero, fun X => X.ImBounded, fun X => X.FixedUnits, fun X => X.FrameClosed,
    Obj.LightLike, Obj.HasClock, Obj.ClosureRel, Obj.SmallChannels]

/-- No object satisfies all requirements of `A`. -/
def Impossible (A : Finset (Fin 8)) : Prop := ¬ ∃ X : Obj, ∀ i ∈ A, req i X

/-! ## The five conflicts -/

/-- Requirement (s) implies requirement (b). -/
theorem imBounded_of_small {X : Obj} (s : X.SmallChannels) : X.ImBounded :=
  ⟨1, fun J hJ a => (abs_im_le_norm _).trans (s J hJ a)⟩

/-- No clock exists at a light-like source other than 0. -/
theorem no_clock_at_null {X : Obj} (k : X.HasClock) {J : M} (hJ : J ∈ X.S) (h0 : J ≠ 0) (hd : J.det = 0) : False := by
  obtain ⟨G, hG, hGJ, hne⟩ := null_stabilizer hd (k.1 J hJ h0)
  have h := k.2 J hJ h0 G hG (by rwa [hGJ]) (by rwa [hGJ])
  rw [hGJ] at h
  exact hne h.symm

/-- The sources `2 P(n)` are light-like. -/
theorem det_two_P {n : Fin 3 → ℝ} (hn : IsUnitVec n) : ((2 : ℂ) • P n).det = 0 := by
  rw [two_smul_P, herm, det_pos, ofReal_eq_zero]
  unfold IsUnitVec at hn
  linarith

theorem conflict_abcd (X : Obj) (a : X.HasNonzero) (b : X.ImBounded) (c : X.FixedUnits) (d : X.FrameClosed) : False :=
  four_conflict eBasis X.toReading c a b d

theorem conflict_ascd (X : Obj) (a : X.HasNonzero) (s : X.SmallChannels) (c : X.FixedUnits) (d : X.FrameClosed) : False :=
  conflict_abcd X a (imBounded_of_small s) c d

theorem conflict_alk (X : Obj) (a : X.HasNonzero) (l : X.LightLike) (k : X.HasClock) : False := by
  obtain ⟨J, hJ, h0⟩ := a
  exact no_clock_at_null k hJ h0 (l J hJ h0)

theorem conflict_adr (X : Obj) (a : X.HasNonzero) (d : X.FrameClosed) (r : X.ClosureRel) : False := by
  obtain ⟨J, hJ, h0⟩ := a
  have key : ∀ G : M, G.det = 1 → G * J = J := fun G hG => (lab (r J hJ) hG).1 (r _ (d J hJ G hG))
  have h1 : ∀ j, J 1 j = 0 := fun j => by
    have h := congrFun (congrFun (key (up 1) (det_up 1)) 0) j
    simpa [up, Matrix.mul_apply, Fin.sum_univ_two] using h
  have h2 : ∀ j, J 0 j = 0 := fun j => by
    have h := congrFun (congrFun (key (lo 1) (det_lo 1)) 1) j
    simpa [lo, Matrix.mul_apply, Fin.sum_univ_two] using h
  apply h0
  ext i j
  fin_cases i
  · exact h2 j
  · exact h1 j

theorem conflict_acsrk (X : Obj) (a : X.HasNonzero) (c : X.FixedUnits) (s : X.SmallChannels) (r : X.ClosureRel)
    (k : X.HasClock) : False := by
  obtain ⟨J, hJ, h0⟩ := a
  rcases (solutions J).1 (r J hJ) with h | h | ⟨n, hn, h⟩
  · exact h0 h
  · have h1 := s J hJ 0
    rw [Reading.channels, c J hJ, eBasis_repr, h, two_eq_src, chan_src] at h1
    norm_num at h1
  · exact no_clock_at_null k hJ h0 (by rw [h]; exact det_two_P hn)

/-! ## The nine possible sets -/

/-- `Ξ = J Jᴴ / |det J|` is a clock for every set of sources with nonzero determinant. -/
theorem hasClock_of_det {X : Obj} (h : ∀ J ∈ X.S, J.det ≠ 0) (hc : X.clock = clockOf) : X.HasClock := by
  refine ⟨fun J hJ _ => ?_, fun J _ _ G hG _ _ => by rw [hc]; exact clockOf_mul hG J⟩
  have h1 := clockOf_fourVelocity (h J hJ)
  rw [hc]
  exact ⟨h1.1, by rw [h1.2.2]; simp⟩

/-- The units of `turningUnits G` are `G e_I`, for every invertible `G`. -/
theorem turningUnits_apply_of_isUnit {G : M} (h : IsUnit G.det) (a : Fin 4) : turningUnits G a = G * e a := by
  rw [turningUnits, dite_eq_left h, Module.Basis.map_apply, eBasis_apply]
  rfl

/-- In the units `G e_I` the source `G J` has the channels that `J` has in the units `e_I`. -/
theorem turningUnits_repr {G : M} (h : IsUnit G.det) (J : M) (a : Fin 4) : (turningUnits G).repr (G * J) a = chan J a := by
  rw [turningUnits, dite_eq_left h, Module.Basis.map_repr, LinearEquiv.trans_apply]
  have h1 : (leftMul G h).symm (G * J) = J := nonsing_inv_mul_cancel_left _ _ h
  rw [h1, eBasis_repr]

open Classical in
/-- The orbit of `J₀` under changes of frame, with units `G e_I` at `G J₀` for one chosen `G`, and `Ξ = J Jᴴ / |det J|`. -/
noncomputable def orbit (J₀ : M) : Obj where
  S := {J | ∃ G : M, G.det = 1 ∧ J = G * J₀}
  units J := if h : ∃ G : M, G.det = 1 ∧ J = G * J₀ then turningUnits h.choose else eBasis
  clock := clockOf

theorem orbit_channels {J₀ J : M} (hJ : J ∈ (orbit J₀).S) (a : Fin 4) : (orbit J₀).channels J a = chan J₀ a := by
  have h : ∃ G : M, G.det = 1 ∧ J = G * J₀ := hJ
  have h1 : (orbit J₀).units J = turningUnits h.choose := dite_eq_left h
  have h2 := turningUnits_repr (by rw [h.choose_spec.1]; exact isUnit_one) J₀ a (G := h.choose)
  rw [← h.choose_spec.2] at h2
  rw [Reading.channels, h1, h2]

theorem orbit_hasNonzero {J₀ : M} (h : J₀ ≠ 0) : (orbit J₀).HasNonzero :=
  ⟨J₀, ⟨1, det_one, (Matrix.one_mul _).symm⟩, h⟩

theorem orbit_frameClosed (J₀ : M) : (orbit J₀).FrameClosed := by
  rintro _ ⟨G, hG, rfl⟩ G' hG'
  exact ⟨G' * G, by rw [det_mul, hG, hG', one_mul], (Matrix.mul_assoc _ _ _).symm⟩

theorem orbit_small {J₀ : M} (h : ∀ a, ‖chan J₀ a‖ ≤ 1) : (orbit J₀).SmallChannels := fun J hJ a => by
  rw [orbit_channels hJ]; exact h a

/-- A light-like source with small channels. -/
def nullJ : M := !![1, 0; 0, 0]

theorem nullJ_ne_zero : nullJ ≠ 0 := fun h => one_ne_zero (congrFun (congrFun h 0) 0)

theorem det_nullJ : nullJ.det = 0 := by simp [nullJ, det_fin_two_of]

theorem chan_nullJ (a : Fin 4) : ‖chan nullJ a‖ ≤ 1 := by
  fin_cases a <;> simp [chan, nullJ] <;> norm_num

theorem chan_one (a : Fin 4) : ‖chan 1 a‖ ≤ 1 := by
  fin_cases a <;> simp [chan]

theorem two_ne_zero_M : (2 : ℂ) • (1 : M) ≠ 0 := smul_ne_zero two_ne_zero one_ne_zero

theorem det_two : ((2 : ℂ) • (1 : M)).det ≠ 0 := by
  rw [det_smul, det_one]; simp

theorem two_closure : (2 : ℂ) • ((2 : ℂ) • (1 : M)) = rho ((2 : ℂ) • (1 : M)) :=
  (solutions _).2 (Or.inr (Or.inl rfl))

/-- One source, with the units `u`. -/
noncomputable def single (J₀ : M) (u : Module.Basis (Fin 4) ℂ M) : Obj where
  S := {J₀}
  units _ := u
  clock := clockOf

theorem single_hasClock {J₀ : M} (h : J₀.det ≠ 0) (u : Module.Basis (Fin 4) ℂ M) : (single J₀ u).HasClock :=
  hasClock_of_det (by rintro _ rfl; exact h) rfl

theorem single_small {J₀ : M} {u : Module.Basis (Fin 4) ℂ M} (h : ∀ a, ‖u.repr J₀ a‖ ≤ 1) : (single J₀ u).SmallChannels := by
  rintro _ rfl a
  exact h a

theorem single_imBounded (J₀ : M) (u : Module.Basis (Fin 4) ℂ M) : (single J₀ u).ImBounded := by
  refine ⟨∑ a, |(u.repr J₀ a).im|, ?_⟩
  rintro _ rfl a
  exact Finset.single_le_sum (f := fun a => |(u.repr _ a).im|) (fun _ _ => abs_nonneg _) (Finset.mem_univ a)

/-- Witness: no source at all. -/
theorem possible_bcdlkrs : ∃ X : Obj, X.ImBounded ∧ X.FixedUnits ∧ X.FrameClosed ∧ X.LightLike ∧ X.HasClock ∧ X.ClosureRel ∧
    X.SmallChannels :=
  ⟨⟨⟨∅, fun _ => eBasis⟩, clockOf⟩, ⟨0, fun _ h => h.elim⟩, fun _ h => h.elim, fun _ h => h.elim, fun _ h => h.elim,
    ⟨fun _ h => h.elim, fun _ h => h.elim⟩, fun _ h => h.elim, fun _ h => h.elim⟩

/-- Witness: the orbit of a light-like source, with units that turn along. -/
theorem possible_adbsl : ∃ X : Obj, X.HasNonzero ∧ X.FrameClosed ∧ X.ImBounded ∧ X.SmallChannels ∧ X.LightLike := by
  have s := orbit_small chan_nullJ
  refine ⟨orbit nullJ, orbit_hasNonzero nullJ_ne_zero, orbit_frameClosed _, imBounded_of_small s, s, ?_⟩
  rintro _ ⟨G, _, rfl⟩ _
  rw [det_mul, det_nullJ, mul_zero]

/-- Witness: the orbit of 1, with units that turn along. Here `det J = 1`, so `Ξ = J Jᴴ`. -/
theorem possible_adbsk : ∃ X : Obj, X.HasNonzero ∧ X.FrameClosed ∧ X.ImBounded ∧ X.SmallChannels ∧ X.HasClock := by
  have s := orbit_small chan_one
  refine ⟨orbit 1, orbit_hasNonzero one_ne_zero, orbit_frameClosed _, imBounded_of_small s, s, hasClock_of_det ?_ rfl⟩
  rintro _ ⟨G, hG, rfl⟩
  rw [Matrix.mul_one, hG]
  exact one_ne_zero

/-- Witness: all sources with determinant 0. -/
theorem possible_adcl : ∃ X : Obj, X.HasNonzero ∧ X.FrameClosed ∧ X.FixedUnits ∧ X.LightLike := by
  refine ⟨⟨⟨{J | J.det = 0}, fun _ => eBasis⟩, clockOf⟩, ⟨nullJ, det_nullJ, nullJ_ne_zero⟩, ?_, fun _ _ => rfl, fun _ h _ => h⟩
  intro J hJ G _
  show (G * J).det = 0
  rw [det_mul, show J.det = 0 from hJ, mul_zero]

/-- Witness: all sources with nonzero determinant. -/
theorem possible_adck : ∃ X : Obj, X.HasNonzero ∧ X.FrameClosed ∧ X.FixedUnits ∧ X.HasClock := by
  refine ⟨⟨⟨{J | J.det ≠ 0}, fun _ => eBasis⟩, clockOf⟩, ⟨1, ?_, one_ne_zero⟩, ?_, fun _ _ => rfl,
    hasClock_of_det (fun _ h => h) rfl⟩
  · show (1 : M).det ≠ 0
    rw [det_one]
    exact one_ne_zero
  · intro J hJ G hG
    show (G * J).det ≠ 0
    rw [det_mul, hG, one_mul]
    exact hJ

/-- Witness: the one source `2 P(n)` with `n` the third axis. -/
theorem possible_abcsrl : ∃ X : Obj, X.HasNonzero ∧ X.ImBounded ∧ X.FixedUnits ∧ X.SmallChannels ∧ X.ClosureRel ∧
    X.LightLike := by
  have hn : IsUnitVec ![0, 0, 1] := by simp [IsUnitVec]
  refine ⟨single ((2 : ℂ) • P ![0, 0, 1]) eBasis, ⟨_, rfl, ?_⟩, single_imBounded _ _, fun _ _ => rfl, single_small ?_, ?_, ?_⟩
  · intro h
    have h1 := congrFun (congrArg chan h) 0
    rw [two_P_eq_src, chan_src] at h1
    simp [chan] at h1
  · intro a
    rw [eBasis_repr, two_P_eq_src, chan_src]
    fin_cases a <;> simp
  · rintro _ rfl
    exact two_P_solution hn
  · rintro _ rfl _
    exact det_two_P hn

/-- Witness: the one source 1. -/
theorem possible_abcsk : ∃ X : Obj, X.HasNonzero ∧ X.ImBounded ∧ X.FixedUnits ∧ X.SmallChannels ∧ X.HasClock :=
  ⟨single 1 eBasis, ⟨1, rfl, one_ne_zero⟩, single_imBounded _ _, fun _ _ => rfl, single_small chan_one,
    single_hasClock (by rw [det_one]; exact one_ne_zero) _⟩

/-- Witness: the one source 2. -/
theorem possible_abcrk : ∃ X : Obj, X.HasNonzero ∧ X.ImBounded ∧ X.FixedUnits ∧ X.ClosureRel ∧ X.HasClock :=
  ⟨single ((2 : ℂ) • 1) eBasis, ⟨_, rfl, two_ne_zero_M⟩, single_imBounded _ _, fun _ _ => rfl,
    by rintro _ rfl; exact two_closure, single_hasClock det_two _⟩

/-- Witness: the one source 2 with the units `2 e_I`. -/
theorem possible_absrk : ∃ X : Obj, X.HasNonzero ∧ X.ImBounded ∧ X.SmallChannels ∧ X.ClosureRel ∧ X.HasClock := by
  refine ⟨single ((2 : ℂ) • 1) (turningUnits ((2 : ℂ) • 1)), ⟨_, rfl, two_ne_zero_M⟩, single_imBounded _ _, single_small ?_,
    by rintro _ rfl; exact two_closure, single_hasClock det_two _⟩
  intro a
  have h := turningUnits_repr (isUnit_iff_ne_zero.2 det_two) 1 a
  rw [Matrix.mul_one] at h
  rw [h]
  exact chan_one a

/-! ## Nothing is open -/

/-- The five conflicts abcd, ascd, alk, adr, acsrk. -/
def conflict : Fin 5 → Finset (Fin 8) := ![{0, 1, 2, 3}, {0, 7, 2, 3}, {0, 4, 5}, {0, 3, 6}, {0, 2, 7, 6, 5}]

/-- The nine possible sets bcdlkrs, adbsl, adbsk, adcl, adck, abcsrl, abcsk, abcrk, absrk. -/
def witness : Fin 9 → Finset (Fin 8) :=
  ![{1, 2, 3, 4, 5, 6, 7}, {0, 3, 1, 7, 4}, {0, 3, 1, 7, 5}, {0, 3, 2, 4}, {0, 3, 2, 5}, {0, 1, 2, 7, 6, 4}, {0, 1, 2, 7, 5},
    {0, 1, 2, 6, 5}, {0, 1, 7, 6, 5}]

theorem conflict_impossible (j : Fin 5) : Impossible (conflict j) := by
  rintro ⟨X, h⟩
  have g : ∀ i, i ∈ conflict j → req i X := h
  fin_cases j
  · exact conflict_abcd X (g 0 (by decide)) (g 1 (by decide)) (g 2 (by decide)) (g 3 (by decide))
  · exact conflict_ascd X (g 0 (by decide)) (g 7 (by decide)) (g 2 (by decide)) (g 3 (by decide))
  · exact conflict_alk X (g 0 (by decide)) (g 4 (by decide)) (g 5 (by decide))
  · exact conflict_adr X (g 0 (by decide)) (g 3 (by decide)) (g 6 (by decide))
  · exact conflict_acsrk X (g 0 (by decide)) (g 2 (by decide)) (g 7 (by decide)) (g 6 (by decide)) (g 5 (by decide))

theorem witness_possible (j : Fin 9) : ∃ X : Obj, ∀ i ∈ witness j, req i X := by
  fin_cases j
  · show ∃ X : Obj, ∀ i ∈ ({1, 2, 3, 4, 5, 6, 7} : Finset (Fin 8)), req i X
    simp only [Finset.mem_insert, Finset.mem_singleton, forall_eq_or_imp, forall_eq]
    exact possible_bcdlkrs
  · show ∃ X : Obj, ∀ i ∈ ({0, 3, 1, 7, 4} : Finset (Fin 8)), req i X
    simp only [Finset.mem_insert, Finset.mem_singleton, forall_eq_or_imp, forall_eq]
    exact possible_adbsl
  · show ∃ X : Obj, ∀ i ∈ ({0, 3, 1, 7, 5} : Finset (Fin 8)), req i X
    simp only [Finset.mem_insert, Finset.mem_singleton, forall_eq_or_imp, forall_eq]
    exact possible_adbsk
  · show ∃ X : Obj, ∀ i ∈ ({0, 3, 2, 4} : Finset (Fin 8)), req i X
    simp only [Finset.mem_insert, Finset.mem_singleton, forall_eq_or_imp, forall_eq]
    exact possible_adcl
  · show ∃ X : Obj, ∀ i ∈ ({0, 3, 2, 5} : Finset (Fin 8)), req i X
    simp only [Finset.mem_insert, Finset.mem_singleton, forall_eq_or_imp, forall_eq]
    exact possible_adck
  · show ∃ X : Obj, ∀ i ∈ ({0, 1, 2, 7, 6, 4} : Finset (Fin 8)), req i X
    simp only [Finset.mem_insert, Finset.mem_singleton, forall_eq_or_imp, forall_eq]
    exact possible_abcsrl
  · show ∃ X : Obj, ∀ i ∈ ({0, 1, 2, 7, 5} : Finset (Fin 8)), req i X
    simp only [Finset.mem_insert, Finset.mem_singleton, forall_eq_or_imp, forall_eq]
    exact possible_abcsk
  · show ∃ X : Obj, ∀ i ∈ ({0, 1, 2, 6, 5} : Finset (Fin 8)), req i X
    simp only [Finset.mem_insert, Finset.mem_singleton, forall_eq_or_imp, forall_eq]
    exact possible_abcrk
  · show ∃ X : Obj, ∀ i ∈ ({0, 1, 7, 6, 5} : Finset (Fin 8)), req i X
    simp only [Finset.mem_insert, Finset.mem_singleton, forall_eq_or_imp, forall_eq]
    exact possible_absrk

/-- Every set of requirements contains one of the five conflicts or lies in one of the nine possible sets. -/
theorem cover : ∀ A : Finset (Fin 8), (∃ j, conflict j ⊆ A) ∨ ∃ j, A ⊆ witness j := by
  decide +kernel

theorem impossible_monotone : Monotone Impossible := fun A B h =>
  show Impossible A → Impossible B from fun hA ⟨X, hX⟩ => hA ⟨X, fun i hi => hX i (h hi)⟩

/-- The capstone: a set of requirements has no object if and only if it contains one of the five conflicts. -/
theorem impossible_iff (A : Finset (Fin 8)) : Impossible A ↔ ∃ j, conflict j ⊆ A := by
  constructor
  · intro hA
    rcases cover A with h | ⟨j, hj⟩
    · exact h
    · obtain ⟨X, hX⟩ := witness_possible j
      exact absurd ⟨X, fun i hi => hX i (hj hi)⟩ hA
  · rintro ⟨j, hj⟩ ⟨X, hX⟩
    exact conflict_impossible j ⟨X, fun i hi => hX i (hj hi)⟩

/-- Each of the five conflicts is minimal: without any one of its requirements it has an object. -/
theorem conflict_minimal (j : Fin 5) (r : Fin 8) (hr : r ∈ conflict j) : ¬ Impossible ((conflict j).erase r) := by
  have h : ∀ j, ∀ r ∈ conflict j, ∃ k, (conflict j).erase r ⊆ witness k := by decide +kernel
  obtain ⟨k, hk⟩ := h j r hr
  exact fun hA => (show Impossible _ → Impossible _ from impossible_monotone hk) hA (witness_possible k)

/-- Each of the nine possible sets is maximal: with any further requirement it has no object. -/
theorem witness_maximal (j : Fin 9) (r : Fin 8) (hr : r ∉ witness j) : Impossible (insert r (witness j)) := by
  have h : ∀ j, ∀ r, r ∉ witness j → ∃ k, conflict k ⊆ insert r (witness j) := by decide +kernel
  exact (impossible_iff _).2 (h j r hr)

/-- The fourteen known sets. -/
def known : Fin 5 ⊕ Fin 9 → Finset (Fin 8) := Sum.elim conflict witness

/-- The known values: the five conflicts are impossible, the nine others are not. -/
def value : Fin 5 ⊕ Fin 9 → Prop := Sum.elim (fun _ => True) fun _ => False

theorem impossible_extends : Extends known value Impossible := by
  refine ⟨impossible_monotone, ?_⟩
  rintro (j | j)
  · exact iff_of_true (conflict_impossible j) trivial
  · exact iff_of_false (fun h => h (witness_possible j)) id

/-- The two bounds from the fourteen known sets agree everywhere, and their common value is `Impossible`. -/
theorem lan_eq_impossible_eq_ran (A : Finset (Fin 8)) :
    (lan known value A ↔ Impossible A) ∧ (Impossible A ↔ ran known value A) := by
  have h1 : lan known value A → Impossible A := lan_le impossible_extends A
  have h2 : Impossible A → ran known value A := le_ran impossible_extends A
  have h3 : ran known value A → lan known value A := fun h => by
    rcases cover A with ⟨j, hj⟩ | ⟨j, hj⟩
    · exact ⟨Sum.inl j, hj, trivial⟩
    · exact (h (Sum.inr j) hj).elim
  exact ⟨⟨h1, fun h => h3 (h2 h)⟩, ⟨h2, fun h => h1 (h3 h)⟩⟩

end CausalDynamics.KanMap
