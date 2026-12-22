/-
Lemons market with sharers, for docs/papers/gaza_information_asymmetry (LaTeX label prop:sharing).
Parameters: a > 0 (genuine supply per unit of credibility) and m : ℝ → ℝ (volume of false clips in
circulation when clips are believed to degree c), nondecreasing on [0,1] and nonnegative there.
  Credibility map   F(c) = a c / (a c + m c)            (`shareF`)
  Sequence          c_0 in (0,1], c_{n+1} = F(c_n)      (`shareIter`)
Clause index.
  S1  a fixed point in (0,1] exists iff m 0 < a, and it is unique:   exists_fixed_iff, fixed_unique
  S2  a ≤ m 0: c_n → 0 from every start:                             iter_tendsto_zero
  S3  m 0 < a: the sequence stays above a positive bound:            iter_bounded_below
  S3  survival without convergence: an m that F takes 1/4 ↔ 1/2:     two_cycle
  S4  m c = m0 + m1 c: the fixed point is (a - m0)/(a + m1):         linear_fixed
  S5  tying a fraction ψ of m0 to truth raises it strictly:          conditional_strictMono
  S6  constant m: genuine supply at the fixed point is a - m:        displacement
-/
import Mathlib

namespace SharingMarket

/-- Credibility map when false volume depends on credibility. -/
noncomputable def shareF (a : ℝ) (m : ℝ → ℝ) (c : ℝ) : ℝ := a * c / (a * c + m c)

/-- `c_0 = c0`, `c_{n+1} = F(c_n)`. -/
noncomputable def shareIter (a : ℝ) (m : ℝ → ℝ) (c0 : ℝ) : ℕ → ℝ
  | 0 => c0
  | n + 1 => shareF a m (shareIter a m c0 n)

theorem fixed_iff (a : ℝ) (m : ℝ → ℝ) (c : ℝ) (ha : 0 < a) (hc : 0 < c) (hm : 0 ≤ m c) :
    shareF a m c = c ↔ m c = a * (1 - c) := by
  have hD : 0 < a * c + m c := by positivity
  unfold shareF
  rw [div_eq_iff hD.ne']
  constructor
  · intro h
    have h2 : a = a * c + m c := mul_left_cancel₀ hc.ne' (by linarith)
    linarith
  · intro h
    rw [h]; ring

/-- (S1, uniqueness) -/
theorem fixed_unique (a : ℝ) (m : ℝ → ℝ) (ha : 0 < a) (hmono : MonotoneOn m (Set.Icc 0 1))
    (h0 : 0 ≤ m 0) (c d : ℝ) (hc : c ∈ Set.Ioc (0:ℝ) 1) (hd : d ∈ Set.Ioc (0:ℝ) 1)
    (hcf : shareF a m c = c) (hdf : shareF a m d = d) : c = d := by
  have z : (0:ℝ) ∈ Set.Icc (0:ℝ) 1 := ⟨le_rfl, zero_le_one⟩
  have ic : c ∈ Set.Icc (0:ℝ) 1 := ⟨hc.1.le, hc.2⟩
  have id' : d ∈ Set.Icc (0:ℝ) 1 := ⟨hd.1.le, hd.2⟩
  have e1 := (fixed_iff a m c ha hc.1 (h0.trans (hmono z ic hc.1.le))).mp hcf
  have e2 := (fixed_iff a m d ha hd.1 (h0.trans (hmono z id' hd.1.le))).mp hdf
  rcases lt_trichotomy c d with h | h | h
  · have := hmono ic id' h.le
    nlinarith
  · exact h
  · have := hmono id' ic h.le
    nlinarith

/-- (S1, existence) -/
theorem exists_fixed_iff (a : ℝ) (m : ℝ → ℝ) (ha : 0 < a) (hmono : MonotoneOn m (Set.Icc 0 1))
    (hcont : ContinuousOn m (Set.Icc 0 1)) (h0 : 0 ≤ m 0) :
    (∃ c ∈ Set.Ioc (0:ℝ) 1, shareF a m c = c) ↔ m 0 < a := by
  have z : (0:ℝ) ∈ Set.Icc (0:ℝ) 1 := ⟨le_rfl, zero_le_one⟩
  constructor
  · rintro ⟨c, hc, hf⟩
    have hle := hmono z ⟨hc.1.le, hc.2⟩ hc.1.le
    have e := (fixed_iff a m c ha hc.1 (h0.trans hle)).mp hf
    nlinarith [mul_pos ha hc.1]
  · intro h
    have hg : ContinuousOn (fun c => m c - a * (1 - c)) (Set.Icc 0 1) := by fun_prop
    have hone : (1:ℝ) ∈ Set.Icc (0:ℝ) 1 := ⟨zero_le_one, le_rfl⟩
    have h1 : 0 ≤ m 1 := h0.trans (hmono z hone zero_le_one)
    obtain ⟨c, hc, he⟩ := intermediate_value_Icc zero_le_one hg
      (show (0:ℝ) ∈ Set.Icc (m 0 - a * (1 - 0)) (m 1 - a * (1 - 1)) from ⟨by linarith, by linarith⟩)
    have he' : m c = a * (1 - c) := by simpa [sub_eq_zero] using he
    have hpos : 0 < c := by
      rcases hc.1.lt_or_eq with h' | h'
      · exact h'
      · rw [← h'] at he'; linarith
    exact ⟨c, ⟨hpos, hc.2⟩, (fixed_iff a m c ha hpos (h0.trans (hmono z hc hc.1))).mpr he'⟩

theorem shareF_mem (a : ℝ) (m : ℝ → ℝ) (ha : 0 < a) (hmono : MonotoneOn m (Set.Icc 0 1))
    (h0 : 0 ≤ m 0) (c : ℝ) (hc : c ∈ Set.Ioc (0:ℝ) 1) : shareF a m c ∈ Set.Ioc (0:ℝ) 1 := by
  have hm : 0 ≤ m c := h0.trans (hmono ⟨le_rfl, zero_le_one⟩ ⟨hc.1.le, hc.2⟩ hc.1.le)
  have hac := mul_pos ha hc.1
  unfold shareF
  exact ⟨by positivity, (div_le_one (by positivity)).mpr (by linarith)⟩

theorem iter_mem (a : ℝ) (m : ℝ → ℝ) (ha : 0 < a) (hmono : MonotoneOn m (Set.Icc 0 1))
    (h0 : 0 ≤ m 0) (c0 : ℝ) (hc : c0 ∈ Set.Ioc (0:ℝ) 1) (n : ℕ) :
    shareIter a m c0 n ∈ Set.Ioc (0:ℝ) 1 := by
  induction n with
  | zero => exact hc
  | succ n ih => exact shareF_mem a m ha hmono h0 _ ih

theorem inv_ge (a : ℝ) (m : ℝ → ℝ) (ha : 0 < a) (hmono : MonotoneOn m (Set.Icc 0 1))
    (h : a ≤ m 0) (c0 : ℝ) (hc : c0 ∈ Set.Ioc (0:ℝ) 1) (n : ℕ) :
    c0⁻¹ + n ≤ (shareIter a m c0 n)⁻¹ := by
  induction n with
  | zero => simp [shareIter]
  | succ n ih =>
    have hx := iter_mem a m ha hmono (ha.le.trans h) c0 hc n
    set x := shareIter a m c0 n with hxdef
    have hmx : a ≤ m x := h.trans (hmono ⟨le_rfl, zero_le_one⟩ ⟨hx.1.le, hx.2⟩ hx.1.le)
    have hax := mul_pos ha hx.1
    have e : (shareIter a m c0 (n + 1))⁻¹ = 1 + m x / (a * x) := by
      show (shareF a m x)⁻¹ = _
      unfold shareF
      rw [inv_div, add_div, div_self hax.ne']
    have g : x⁻¹ ≤ m x / (a * x) := by
      rw [le_div_iff₀ hax]
      have hne : x ≠ 0 := hx.1.ne'
      have : x⁻¹ * (a * x) = a := by rw [mul_comm a x, inv_mul_cancel_left₀ hne]
      linarith
    rw [e]; push_cast; linarith

/-- (S2) -/
theorem iter_tendsto_zero (a : ℝ) (m : ℝ → ℝ) (ha : 0 < a) (hmono : MonotoneOn m (Set.Icc 0 1))
    (h : a ≤ m 0) (c0 : ℝ) (hc : c0 ∈ Set.Ioc (0:ℝ) 1) :
    Filter.Tendsto (shareIter a m c0) Filter.atTop (nhds 0) := by
  have h1 : Filter.Tendsto (fun n : ℕ => c0⁻¹ + (n:ℝ)) Filter.atTop Filter.atTop :=
    Filter.tendsto_atTop_add_const_left _ _ tendsto_natCast_atTop_atTop
  have h2 := (Filter.tendsto_atTop_mono (inv_ge a m ha hmono h c0 hc) h1).inv_tendsto_atTop
  exact h2.congr (fun n => by simp)

/-- (S3) -/
theorem iter_bounded_below (a : ℝ) (m : ℝ → ℝ) (ha : 0 < a) (hmono : MonotoneOn m (Set.Icc 0 1))
    (hcont : ContinuousOn m (Set.Icc 0 1)) (h0 : 0 ≤ m 0) (h : m 0 < a) (c0 : ℝ)
    (hc : c0 ∈ Set.Ioc (0:ℝ) 1) : ∃ b > 0, ∀ n, b ≤ shareIter a m c0 n := by
  obtain ⟨s, hs, hf⟩ := (exists_fixed_iff a m ha hmono hcont h0).mpr h
  have z : (0:ℝ) ∈ Set.Icc (0:ℝ) 1 := ⟨le_rfl, zero_le_one⟩
  have hone : (1:ℝ) ∈ Set.Icc (0:ℝ) 1 := ⟨zero_le_one, le_rfl⟩
  have is : s ∈ Set.Icc (0:ℝ) 1 := ⟨hs.1.le, hs.2⟩
  have es := (fixed_iff a m s ha hs.1 (h0.trans (hmono z is hs.1.le))).mp hf
  have h1 : 0 ≤ m 1 := h0.trans (hmono z hone zero_le_one)
  have has := mul_pos ha hs.1
  set d := a * s / (a * s + m 1) with hd
  have dpos : 0 < d := by positivity
  refine ⟨min c0 (min s d), lt_min hc.1 (lt_min hs.1 dpos), fun n => ?_⟩
  induction n with
  | zero => exact min_le_left _ _
  | succ n ih =>
    have hx := iter_mem a m ha hmono h0 c0 hc n
    show _ ≤ shareF a m (shareIter a m c0 n)
    set x := shareIter a m c0 n
    have ix : x ∈ Set.Icc (0:ℝ) 1 := ⟨hx.1.le, hx.2⟩
    have hax := mul_pos ha hx.1
    have hmx : 0 ≤ m x := h0.trans (hmono z ix hx.1.le)
    rcases le_total x s with hxs | hxs
    · refine ih.trans ?_
      have := hmono ix is hxs
      unfold shareF
      rw [le_div_iff₀ (by positivity)]
      nlinarith [mul_le_mul_of_nonneg_left hxs ha.le, hx.1]
    · refine ((min_le_right _ _).trans (min_le_right _ _)).trans ?_
      have hm1 := hmono ix hone hx.2
      unfold shareF
      rw [hd, div_le_div_iff₀ (by positivity) (by positivity)]
      have p1 : a * s * m x ≤ a * s * m 1 := mul_le_mul_of_nonneg_left hm1 has.le
      have p2 : a * s * m 1 ≤ a * x * m 1 :=
        mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hxs ha.le) h1
      nlinarith

/-- A continuous nondecreasing volume with `steep 0 = 1/4 < 1`. -/
noncomputable def steep (c : ℝ) : ℝ := 1 / 4 + 5 * min (max (c - 1 / 4) 0) (1 / 4)

/-- (S3) Survival does not imply convergence: with `a = 1` the map exchanges `1/4` and `1/2`. -/
theorem two_cycle : Monotone steep ∧ Continuous steep ∧ steep 0 = 1 / 4 ∧
    shareF 1 steep (1 / 4) = 1 / 2 ∧ shareF 1 steep (1 / 2) = 1 / 4 := by
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · intro x y h
    unfold steep
    gcongr
  · unfold steep; fun_prop
  all_goals norm_num [shareF, steep]

/-- (S4) -/
theorem linear_fixed (a m0 m1 : ℝ) (ha : 0 < a) (h0 : 0 ≤ m0) (h1 : 0 ≤ m1) (h : m0 < a) :
    (a - m0) / (a + m1) ∈ Set.Ioc (0:ℝ) 1 ∧
      shareF a (fun c => m0 + m1 * c) ((a - m0) / (a + m1)) = (a - m0) / (a + m1) := by
  have hD : 0 < a + m1 := by linarith
  have hc : 0 < (a - m0) / (a + m1) := div_pos (by linarith) hD
  refine ⟨⟨hc, (div_le_one hD).mpr (by linarith)⟩, ?_⟩
  refine (fixed_iff a _ _ ha hc (by positivity)).mpr ?_
  field_simp
  ring

/-- (S5) Total volume at full credibility, `m0 + m1`, does not change with `ψ`. -/
theorem conditional_strictMono (a m0 m1 : ℝ) (ha : 0 < a) (h0 : 0 < m0) (h1 : 0 ≤ m1) :
    StrictMonoOn (fun ψ : ℝ => (a - (1 - ψ) * m0) / (a + (m1 + ψ * m0))) (Set.Icc 0 1) := by
  intro x hx y hy hxy
  have hX : 0 < a + (m1 + x * m0) := by nlinarith [mul_nonneg hx.1 h0.le]
  have hY : 0 < a + (m1 + y * m0) := by nlinarith [mul_nonneg hy.1 h0.le]
  show _ / _ < _ / _
  rw [div_lt_div_iff₀ hX hY]
  nlinarith [mul_pos (mul_pos h0 (sub_pos.mpr hxy)) (by linarith : 0 < m1 + m0)]

/-- (S6) Constant false volume: genuine supply at the fixed point is `a - m`, and the pool is `a`. -/
theorem displacement (a m : ℝ) (ha : 0 < a) :
    a * (1 - m / a) = a - m ∧ a * (1 - m / a) + m = a := by
  have : a * (1 - m / a) = a - m := by field_simp
  exact ⟨this, by linarith⟩

/-- (S5) The formula with a conditional fraction `ψ` is the fixed point, and the volume at full trust is unchanged. -/
theorem conditional_fixed (a m0 m1 ψ : ℝ) (ha : 0 < a) (h0 : 0 ≤ m0) (h : (1 - ψ) * m0 < a) (h1 : 0 ≤ m1)
    (hψ : ψ ∈ Set.Icc (0:ℝ) 1) :
    (a - (1 - ψ) * m0) / (a + m1 + ψ * m0) ∈ Set.Ioc (0:ℝ) 1 ∧
      shareF a (fun c => (1 - ψ) * m0 + (m1 + ψ * m0) * c) ((a - (1 - ψ) * m0) / (a + m1 + ψ * m0))
        = (a - (1 - ψ) * m0) / (a + m1 + ψ * m0) ∧
      (1 - ψ) * m0 + (m1 + ψ * m0) * 1 = m0 + m1 := by
  have e1 : 0 ≤ (1 - ψ) * m0 := mul_nonneg (by linarith [hψ.2]) h0
  have e2 : 0 ≤ ψ * m0 := mul_nonneg hψ.1 h0
  have hd : 0 < a + m1 + ψ * m0 := by linarith
  have hn : 0 < a - (1 - ψ) * m0 := by linarith
  refine ⟨⟨div_pos hn hd, (div_le_one hd).2 (by linarith)⟩, ?_, by ring⟩
  have key : a * ((a - (1 - ψ) * m0) / (a + m1 + ψ * m0)) + ((1 - ψ) * m0
      + (m1 + ψ * m0) * ((a - (1 - ψ) * m0) / (a + m1 + ψ * m0))) = a := by
    field_simp
    ring
  unfold shareF
  simp only
  rw [key]
  field_simp

/-- (S6) Adding `e` false clips, with the total still below `a`, removes exactly `e` genuine clips. -/
theorem displacement_added (a m e : ℝ) (ha : 0 < a) (_hm : 0 < m) (_he : 0 ≤ e) (h : m + e < a) :
    shareF a (fun _ => m) (1 - m / a) = 1 - m / a ∧
      shareF a (fun _ => m + e) (1 - (m + e) / a) = 1 - (m + e) / a ∧
      a * (1 - m / a) - a * (1 - (m + e) / a) = e := by
  have k : ∀ x : ℝ, a * (1 - x / a) + x = a := fun x => by field_simp; ring
  refine ⟨?_, ?_, by field_simp; ring⟩
  · unfold shareF; simp only; rw [k]; field_simp
  · unfold shareF; simp only; rw [k]; field_simp

end SharingMarket

#print axioms SharingMarket.fixed_iff
#print axioms SharingMarket.fixed_unique
#print axioms SharingMarket.exists_fixed_iff
#print axioms SharingMarket.shareF_mem
#print axioms SharingMarket.iter_mem
#print axioms SharingMarket.inv_ge
#print axioms SharingMarket.iter_tendsto_zero
#print axioms SharingMarket.iter_bounded_below
#print axioms SharingMarket.two_cycle
#print axioms SharingMarket.linear_fixed
#print axioms SharingMarket.conditional_strictMono
#print axioms SharingMarket.displacement
#print axioms SharingMarket.conditional_fixed
#print axioms SharingMarket.displacement_added
