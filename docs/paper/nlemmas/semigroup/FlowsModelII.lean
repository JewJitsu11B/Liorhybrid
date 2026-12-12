import Mathlib

/-!
# Proposition 5.8, Model II, on and off the face

Deficit coordinates `y = 1 − z ∈ ℝ³`; the one-state constraint `Σz ≤ 2` is `Σy ≥ 1`.
Model II: `z' = ` projection of `κΓ(t)·y` onto the tangent cone of `{Σz ≤ 2}`, i.e. in
`y`-coordinates `y' = ` projection of `w = −κΓ(t)·y` onto the tangent cone `T(y)` of `C = {Σy ≥ 1}`:
`T(y) = ℝ³` if `Σy > 1`, and `T(y) = {w : Σw ≥ 0}` if `Σy = 1`.

`K t = κ ∫₀ᵗ Γ`. A *solution on `[0,∞)`* is continuous on `[0,∞)` with right derivative
`F(t, y(t))` at every `t ≥ 0` (the field is discontinuous across the face).
-/

namespace FlowsModelII

open Real Set Filter Topology

abbrev V := Fin 3 → ℝ

def sum3 (w : V) : ℝ := w 0 + w 1 + w 2

/-- squared Euclidean distance. -/
def sqd (u v : V) : ℝ := (u 0 - v 0) ^ 2 + (u 1 - v 1) ^ 2 + (u 2 - v 2) ^ 2

/-- Euclidean inner product. -/
def ip (u v : V) : ℝ := u 0 * v 0 + u 1 * v 1 + u 2 * v 2

/-- the half-space cone `{w : Σw ≥ 0}` (tangent cone of `C` on the face). -/
def cone : Set V := {w | 0 ≤ sum3 w}

/-! ## (1) The projection -/

/-- closed-form projection onto `cone`. -/
noncomputable def projCone (w : V) : V := if 0 ≤ sum3 w then w else fun i => w i - sum3 w / 3

lemma sum3_projCone (w : V) : sum3 (projCone w) = max (sum3 w) 0 := by
  by_cases h : 0 ≤ sum3 w
  · simp [projCone, h]
  · rw [projCone, if_neg h, max_eq_right (by linarith [not_le.1 h])]
    simp only [sum3]; ring

theorem projCone_mem (w : V) : projCone w ∈ cone := by
  show 0 ≤ sum3 (projCone w); rw [sum3_projCone]; exact le_max_right _ _

/-- for `Σw ≤ 0` the projection is `w − (Σw/3)·1` (for `Σw = 0` both formulas give `w`). -/
theorem projCone_of_nonpos (w : V) (h : sum3 w ≤ 0) : projCone w = fun i => w i - sum3 w / 3 := by
  unfold projCone
  split_ifs with h'
  · have : sum3 w = 0 := le_antisymm h h'
    funext i; simp [this]
  · rfl

/-- variational inequality `⟨w − p, u − p⟩ ≤ 0` for all `u ∈ cone`. -/
theorem projCone_varineq (w u : V) (hu : u ∈ cone) :
    ip (fun i => w i - projCone w i) (fun i => u i - projCone w i) ≤ 0 := by
  have hu' : 0 ≤ sum3 u := hu
  by_cases h : 0 ≤ sum3 w
  · simp [projCone, h, ip]
  · simp only [projCone, if_neg h, ip]
    simp only [sum3] at h hu' ⊢
    nlinarith

/-- minimality of the distance. -/
theorem projCone_min (w u : V) (hu : u ∈ cone) : sqd w (projCone w) ≤ sqd w u := by
  have hv := projCone_varineq w u hu
  simp only [ip] at hv
  simp only [sqd]
  nlinarith [sq_nonneg (u 0 - projCone w 0), sq_nonneg (u 1 - projCone w 1),
    sq_nonneg (u 2 - projCone w 2)]

/-- the minimiser is unique. -/
theorem projCone_unique (w u : V) (hu : u ∈ cone) (hmin : sqd w u ≤ sqd w (projCone w)) :
    u = projCone w := by
  have hv := projCone_varineq w u hu
  simp only [ip] at hv
  simp only [sqd] at hmin
  have h0 : (u 0 - projCone w 0) ^ 2 + (u 1 - projCone w 1) ^ 2 + (u 2 - projCone w 2) ^ 2 ≤ 0 := by
    nlinarith
  have e0 : (u 0 - projCone w 0) ^ 2 = 0 := by
    nlinarith [sq_nonneg (u 0 - projCone w 0), sq_nonneg (u 1 - projCone w 1),
      sq_nonneg (u 2 - projCone w 2)]
  have e1 : (u 1 - projCone w 1) ^ 2 = 0 := by
    nlinarith [sq_nonneg (u 0 - projCone w 0), sq_nonneg (u 1 - projCone w 1),
      sq_nonneg (u 2 - projCone w 2)]
  have e2 : (u 2 - projCone w 2) ^ 2 = 0 := by
    nlinarith [sq_nonneg (u 0 - projCone w 0), sq_nonneg (u 1 - projCone w 1),
      sq_nonneg (u 2 - projCone w 2)]
  funext i
  fin_cases i
  · exact sub_eq_zero.1 (pow_eq_zero_iff (n := 2) (by norm_num) |>.1 e0)
  · exact sub_eq_zero.1 (pow_eq_zero_iff (n := 2) (by norm_num) |>.1 e1)
  · exact sub_eq_zero.1 (pow_eq_zero_iff (n := 2) (by norm_num) |>.1 e2)

/-- the tangent cone of `C = {Σy ≥ 1}` at `y` (for `y ∈ C`). -/
def tcone (y : V) : Set V := if 1 < sum3 y then univ else cone

/-- `tcone y` is the cone of feasible directions of `C` at every `y ∈ C` (for the polyhedral
set `C` this is its tangent cone). -/
theorem tcone_iff_feasible (y : V) (hy : 1 ≤ sum3 y) (w : V) :
    w ∈ tcone y ↔ ∃ ε > 0, 1 ≤ sum3 (fun i => y i + ε * w i) := by
  have hs : ∀ ε : ℝ, sum3 (fun i => y i + ε * w i) = sum3 y + ε * sum3 w := fun ε => by
    simp only [sum3]; ring
  unfold tcone
  split_ifs with h
  · simp only [mem_univ, true_iff]
    refine ⟨(sum3 y - 1) / (|sum3 w| + 1), div_pos (by linarith) (by positivity), ?_⟩
    rw [hs]
    have hpos : 0 < |sum3 w| + 1 := by positivity
    have hε : (sum3 y - 1) / (|sum3 w| + 1) * (|sum3 w| + 1) = sum3 y - 1 :=
      div_mul_cancel₀ _ hpos.ne'
    have hε0 : 0 ≤ (sum3 y - 1) / (|sum3 w| + 1) := div_nonneg (by linarith) hpos.le
    have : -|sum3 w| ≤ sum3 w := neg_abs_le _
    nlinarith
  · have h1 : sum3 y = 1 := le_antisymm (not_lt.1 h) hy
    constructor
    · intro hw
      refine ⟨1, one_pos, ?_⟩
      rw [hs, h1]; have : 0 ≤ sum3 w := hw; linarith
    · rintro ⟨ε, hε, hle⟩
      rw [hs, h1] at hle
      show 0 ≤ sum3 w
      by_contra hneg
      nlinarith

/-- projection onto `tcone y`. -/
noncomputable def projT (y w : V) : V := if 1 < sum3 y then w else projCone w

theorem projT_mem (y w : V) : projT y w ∈ tcone y := by
  unfold projT tcone; split_ifs
  · exact mem_univ _
  · exact projCone_mem w

theorem projT_min (y w u : V) (hu : u ∈ tcone y) : sqd w (projT y w) ≤ sqd w u := by
  unfold projT
  unfold tcone at hu
  split_ifs at hu ⊢ with h
  · have : sqd w w = 0 := by simp [sqd]
    rw [this]; simp only [sqd]; positivity
  · exact projCone_min w u hu

/-- **Model II field** in `y`-coordinates: projection of `−κΓ(t)·y` onto `tcone y`. -/
noncomputable def F (κ : ℝ) (Γ : ℝ → ℝ) (t : ℝ) (y : V) : V :=
  projT y (fun i => -(κ * Γ t) * y i)

theorem F_inside (κ : ℝ) (Γ : ℝ → ℝ) (t : ℝ) (y : V) (h : 1 < sum3 y) :
    F κ Γ t y = fun i => -(κ * Γ t) * y i := by
  simp [F, projT, h]

/-- on the face: `F = −κΓ(y − 1/3)` (so `z' = κΓ(y − Σy/3)`), provided `κΓ(t) ≥ 0`. -/
theorem F_face (κ : ℝ) (Γ : ℝ → ℝ) (t : ℝ) (y : V) (h : sum3 y = 1) (hc : 0 ≤ κ * Γ t) :
    F κ Γ t y = fun i => -(κ * Γ t) * (y i - 1 / 3) := by
  have hw : sum3 (fun i => -(κ * Γ t) * y i) = -(κ * Γ t) := by
    simp only [sum3] at h ⊢; linear_combination (-(κ * Γ t)) * h
  rw [F, projT, if_neg (by linarith), projCone_of_nonpos _ (by rw [hw]; linarith), hw]
  funext i; ring

lemma sum3_F (κ : ℝ) (Γ : ℝ → ℝ) (t : ℝ) (y : V) :
    sum3 (F κ Γ t y) = if 1 < sum3 y then -(κ * Γ t) * sum3 y
      else max (-(κ * Γ t) * sum3 y) 0 := by
  have hw : sum3 (fun i => -(κ * Γ t) * y i) = -(κ * Γ t) * sum3 y := by simp only [sum3]; ring
  unfold F projT
  split_ifs
  · exact hw
  · rw [sum3_projCone, hw]

/-! ## Linear ODE uniqueness on an interval (right derivatives) -/

lemma linODE_Icc {A a u : ℝ → ℝ} {t0 t1 : ℝ} (h01 : t0 ≤ t1) (hA : ∀ t, HasDerivAt A (a t) t)
    (hc : ContinuousOn u (Icc t0 t1))
    (hu : ∀ t ∈ Ico t0 t1, HasDerivWithinAt u (a t * u t) (Ici t) t) :
    u t1 = u t0 * exp (A t1 - A t0) := by
  have hAc : Continuous A := continuous_iff_continuousAt.2 fun t => (hA t).continuousAt
  set g : ℝ → ℝ := fun t => u t * exp (-A t) with hg
  have hgc : ContinuousOn g (Icc t0 t1) := hc.mul ((continuous_exp.comp hAc.neg).continuousOn)
  have hgd : ∀ t ∈ Ico t0 t1, HasDerivWithinAt g 0 (Ici t) t := by
    intro t ht
    have h := (hu t ht).mul ((hA t).neg.exp.hasDerivWithinAt (s := Ici t))
    refine h.congr_deriv ?_
    ring
  have h := constant_of_has_deriv_right_zero hgc hgd t1 ⟨h01, le_rfl⟩
  simp only [hg] at h
  have e1 : u t1 = u t1 * exp (-A t1) * exp (A t1) := by
    rw [mul_assoc, ← exp_add]; simp
  rw [e1, h, mul_assoc, ← exp_add]
  ring_nf

/-! ## (2) Behaviour of an arbitrary solution -/

/-- `K t = κ ∫₀ᵗ Γ`. -/
noncomputable def K (κ : ℝ) (Γ : ℝ → ℝ) (t : ℝ) : ℝ := κ * ∫ s in (0)..t, Γ s

lemma K_hasDerivAt (κ : ℝ) {Γ : ℝ → ℝ} (hΓ : Continuous Γ) (t : ℝ) :
    HasDerivAt (K κ Γ) (κ * Γ t) t :=
  (hΓ.integral_hasStrictDerivAt 0 t).hasDerivAt.const_mul κ

lemma K_zero (κ : ℝ) (Γ : ℝ → ℝ) : K κ Γ 0 = 0 := by simp [K]

lemma K_continuous (κ : ℝ) {Γ : ℝ → ℝ} (hΓ : Continuous Γ) : Continuous (K κ Γ) :=
  continuous_iff_continuousAt.2 fun t => (K_hasDerivAt κ hΓ t).continuousAt

def vec (y : Fin 3 → ℝ → ℝ) (t : ℝ) : V := fun j => y j t
def Ssum (y : Fin 3 → ℝ → ℝ) (t : ℝ) : ℝ := y 0 t + y 1 t + y 2 t

/-- solution of Model II on `[0,∞)`. -/
structure IsSol (κ : ℝ) (Γ : ℝ → ℝ) (y : Fin 3 → ℝ → ℝ) : Prop where
  cont : ∀ i, ContinuousOn (y i) (Ici 0)
  deriv : ∀ i t, 0 ≤ t → HasDerivWithinAt (y i) (F κ Γ t (vec y t) i) (Ici t) t

section Sol

variable {κ : ℝ} {Γ : ℝ → ℝ} {y : Fin 3 → ℝ → ℝ}

lemma IsSol.S_cont (h : IsSol κ Γ y) : ContinuousOn (Ssum y) (Ici 0) :=
  ((h.cont 0).add (h.cont 1)).add (h.cont 2)

lemma IsSol.S_deriv (h : IsSol κ Γ y) (t : ℝ) (ht : 0 ≤ t) :
    HasDerivWithinAt (Ssum y) (sum3 (F κ Γ t (vec y t))) (Ici t) t :=
  ((h.deriv 0 t ht).add (h.deriv 1 t ht)).add (h.deriv 2 t ht)

/-- **(2a) `Σy` stays `≥ 1`** (no sign assumption on `κΓ` needed). -/
theorem IsSol.S_ge_one (h : IsSol κ Γ y) (h0 : 1 ≤ Ssum y 0) : ∀ t, 0 ≤ t → 1 ≤ Ssum y t := by
  intro t ht
  by_contra hlt
  push Not at hlt
  set ε := (1 - Ssum y t) / (2 * (1 + t)) with hε
  have hpos : 0 < 1 + t := by linarith
  have hε0 : 0 < ε := div_pos (by linarith) (by positivity)
  have key := image_le_of_deriv_right_lt_deriv_boundary (a := 0) (b := t)
    (f := fun x => -Ssum y x) (f' := fun x => -sum3 (F κ Γ x (vec y x)))
    (B := fun x => -1 + ε * (1 + x)) (B' := fun _ => ε)
    ((h.S_cont.mono Icc_subset_Ici_self).neg)
    (fun x hx => (h.S_deriv x hx.1).neg)
    (by show -Ssum y 0 ≤ -1 + ε * (1 + 0); linarith)
    (fun x => by simpa using (((hasDerivAt_id x).const_add 1).const_mul ε).const_add (-1))
    (by
      intro x hx hfx
      have hSx : ¬ 1 < sum3 (vec y x) := by
        show ¬ 1 < Ssum y x
        have : 0 < ε * (1 + x) := mul_pos hε0 (by linarith [hx.1])
        linarith
      rw [sum3_F, if_neg hSx]
      have := le_max_right (-(κ * Γ x) * sum3 (vec y x)) 0
      linarith)
    ⟨ht, le_rfl⟩
  have : ε * (1 + t) = (1 - Ssum y t) / 2 := by
    rw [hε]; field_simp
  linarith

lemma IsSol.sumF_nonpos (h : IsSol κ Γ y) (h0 : 1 ≤ Ssum y 0) (hΓ : ∀ t, 0 ≤ κ * Γ t)
    (t : ℝ) (ht : 0 ≤ t) : sum3 (F κ Γ t (vec y t)) ≤ 0 := by
  have hS := h.S_ge_one h0 t ht
  rw [sum3_F]
  split_ifs with h1
  · have : 0 ≤ κ * Γ t * sum3 (vec y t) := mul_nonneg (hΓ t) (by linarith)
    linarith
  · have h2 : sum3 (vec y t) = 1 := le_antisymm (not_lt.1 h1) hS
    rw [h2, max_eq_right (by linarith [hΓ t])]

/-- **(2a) `Σy` is nonincreasing.** -/
theorem IsSol.S_antitone (h : IsSol κ Γ y) (h0 : 1 ≤ Ssum y 0) (hΓ : ∀ t, 0 ≤ κ * Γ t)
    (a b : ℝ) (ha : 0 ≤ a) (hab : a ≤ b) : Ssum y b ≤ Ssum y a := by
  have := image_le_of_deriv_right_le_deriv_boundary (a := a) (b := b)
    (f := Ssum y) (f' := fun x => sum3 (F κ Γ x (vec y x)))
    (B := fun _ => Ssum y a) (B' := fun _ => 0)
    (h.S_cont.mono (Icc_subset_Ici_self.trans (Ici_subset_Ici.2 ha)))
    (fun x hx => h.S_deriv x (ha.trans hx.1)) le_rfl continuousOn_const
    (fun x _ => hasDerivWithinAt_const _ _ _)
    (fun x hx => h.sumF_nonpos h0 hΓ x (ha.trans hx.1)) ⟨hab, le_rfl⟩
  simpa using this

/-- **(2a) once on the face, always on the face.** -/
theorem IsSol.stays_on_face (h : IsSol κ Γ y) (h0 : 1 ≤ Ssum y 0) (hΓ : ∀ t, 0 ≤ κ * Γ t)
    (T : ℝ) (hT : 0 ≤ T) (hST : Ssum y T = 1) : ∀ t, T ≤ t → Ssum y t = 1 := fun t ht =>
  le_antisymm (hST ▸ h.S_antitone h0 hΓ T t hT ht) (h.S_ge_one h0 t (hT.trans ht))

/-- **(2a) before the face:** while `Σy > 1`, `y = y(0)·exp(−K)`. -/
theorem IsSol.before (h : IsSol κ Γ y) (hΓc : Continuous Γ) (t : ℝ) (ht : 0 ≤ t)
    (hgt : ∀ s ∈ Ico 0 t, 1 < Ssum y s) (i : Fin 3) :
    y i t = y i 0 * exp (-K κ Γ t) := by
  have := linODE_Icc (A := fun s => -K κ Γ s) (a := fun s => -(κ * Γ s)) (u := y i) ht
    (fun s => (K_hasDerivAt κ hΓc s).neg) ((h.cont i).mono Icc_subset_Ici_self)
    (fun s hs => by
      have hd := h.deriv i s hs.1
      rwa [F_inside κ Γ s (vec y s) (hgt s hs)] at hd)
  rw [this, K_zero]; simp

/-- **(2a) shares constant before the face.** -/
theorem IsSol.shares_before (h : IsSol κ Γ y) (hΓc : Continuous Γ)
    (t : ℝ) (ht : 0 ≤ t) (hgt : ∀ s ∈ Ico 0 t, 1 < Ssum y s) (i : Fin 3) :
    y i t / Ssum y t = y i 0 / Ssum y 0 := by
  have hS : Ssum y t = Ssum y 0 * exp (-K κ Γ t) := by
    simp only [Ssum]; rw [h.before hΓc t ht hgt 0, h.before hΓc t ht hgt 1, h.before hΓc t ht hgt 2]
    ring
  rw [hS, h.before hΓc t ht hgt i, mul_div_mul_right _ _ (exp_pos _).ne']

/-- **(2c) after the face:** `y_i − 1/3` decays like `exp(−(K t − K T))`. -/
theorem IsSol.after (h : IsSol κ Γ y) (hΓc : Continuous Γ) (hΓ : ∀ t, 0 ≤ κ * Γ t)
    (T : ℝ) (hT : 0 ≤ T) (hface : ∀ t, T ≤ t → Ssum y t = 1) (i : Fin 3) (t : ℝ) (hTt : T ≤ t) :
    y i t - 1 / 3 = (y i T - 1 / 3) * exp (-(K κ Γ t - K κ Γ T)) := by
  have := linODE_Icc (A := fun s => -K κ Γ s) (a := fun s => -(κ * Γ s))
    (u := fun s => y i s - 1 / 3) hTt
    (fun s => (K_hasDerivAt κ hΓc s).neg)
    (((h.cont i).mono (Icc_subset_Ici_self.trans (Ici_subset_Ici.2 hT))).sub continuousOn_const)
    (fun s hs => by
      have hd := (h.deriv i s (hT.trans hs.1)).sub_const (1 / 3)
      rwa [F_face κ Γ s (vec y s) (hface s hs.1) (hΓ s)] at hd)
  rw [this]; congr 2; ring

/-- **(2b) hitting time.** If `κΓ ≥ 0` and `K → ∞`, there is a first time `T ≥ 0` with
`Σy(T) = 1`; `Σy > 1` on `[0,T)`, `Σy = 1` on `[T,∞)`, `K(T) = log Σy(0)`, and `T` is also the
first time `K` reaches `log Σy(0)`. -/
theorem IsSol.hitting (h : IsSol κ Γ y) (hΓc : Continuous Γ) (hΓ : ∀ t, 0 ≤ κ * Γ t)
    (h0 : 1 ≤ Ssum y 0) (hK : Tendsto (K κ Γ) atTop atTop) :
    ∃ T, 0 ≤ T ∧ (∀ s ∈ Ico 0 T, 1 < Ssum y s) ∧ (∀ t, T ≤ t → Ssum y t = 1) ∧
      K κ Γ T = log (Ssum y 0) ∧ (∀ s ∈ Ico 0 T, K κ Γ s < log (Ssum y 0)) := by
  have hS0 : 0 < Ssum y 0 := by linarith
  -- formula for `Σy` while above the face
  have hSb : ∀ t, 0 ≤ t → (∀ s ∈ Ico 0 t, 1 < Ssum y s) →
      Ssum y t = Ssum y 0 * exp (-K κ Γ t) := by
    intro t ht hgt
    simp only [Ssum]; rw [h.before hΓc t ht hgt 0, h.before hΓc t ht hgt 1, h.before hΓc t ht hgt 2]
    ring
  -- the face is reached
  have hex : ∃ t, 0 ≤ t ∧ Ssum y t = 1 := by
    by_contra hno
    push Not at hno
    have hgt : ∀ t, 0 ≤ t → 1 < Ssum y t := fun t ht =>
      lt_of_le_of_ne (h.S_ge_one h0 t ht) (hno t ht).symm
    have hlim : Tendsto (fun t => Ssum y 0 * exp (-K κ Γ t)) atTop (𝓝 0) := by
      have := (tendsto_exp_atBot.comp (tendsto_neg_atTop_atBot.comp hK)).const_mul (Ssum y 0)
      simpa using this
    have hev := hlim.eventually (gt_mem_nhds (show (0 : ℝ) < 1 by norm_num))
    obtain ⟨t, ht1, ht0⟩ := (hev.and (eventually_ge_atTop 0)).exists
    have := hSb t ht0 (fun s hs => hgt s hs.1)
    have := hgt t ht0
    linarith
  set Z : Set ℝ := Ici 0 ∩ Ssum y ⁻¹' {1} with hZ
  have hZc : IsClosed Z := h.S_cont.preimage_isClosed_of_isClosed isClosed_Ici isClosed_singleton
  have hZne : Z.Nonempty := by obtain ⟨t, ht, h1⟩ := hex; exact ⟨t, ht, h1⟩
  have hZb : BddBelow Z := ⟨0, fun x hx => hx.1⟩
  have hTZ := hZc.csInf_mem hZne hZb
  set T := sInf Z
  have hT0 : 0 ≤ T := hTZ.1
  have hbefore : ∀ s ∈ Ico 0 T, 1 < Ssum y s := by
    intro s hs
    refine lt_of_le_of_ne (h.S_ge_one h0 s hs.1) (fun heq => ?_)
    have : T ≤ s := csInf_le hZb ⟨hs.1, heq.symm⟩
    linarith [hs.2]
  have hSTeq : Ssum y T = 1 := hTZ.2
  have hface := h.stays_on_face h0 hΓ T hT0 hSTeq
  have hlogS : ∀ t, 0 ≤ t → (∀ s ∈ Ico 0 t, 1 < Ssum y s) →
      log (Ssum y t) = log (Ssum y 0) - K κ Γ t := by
    intro t ht hgt
    rw [hSb t ht hgt, log_mul hS0.ne' (exp_pos _).ne', log_exp]; ring
  refine ⟨T, hT0, hbefore, hface, ?_, ?_⟩
  · have := hlogS T hT0 hbefore
    rw [hSTeq, log_one] at this; linarith
  · intro s hs
    have h1 := hlogS s hs.1 (fun r hr => hbefore r ⟨hr.1, hr.2.trans hs.2⟩)
    have h2 : 0 < log (Ssum y s) := log_pos (hbefore s hs)
    linarith

/-- **(2c) convergence of the shares for every start with `Σy(0) ≥ 1`.** -/
theorem IsSol.shares_tendsto (h : IsSol κ Γ y) (hΓc : Continuous Γ) (hΓ : ∀ t, 0 ≤ κ * Γ t)
    (h0 : 1 ≤ Ssum y 0) (hK : Tendsto (K κ Γ) atTop atTop) (i : Fin 3) :
    Tendsto (fun t => y i t / Ssum y t) atTop (𝓝 (1 / 3)) := by
  obtain ⟨T, hT0, -, hface, -, -⟩ := h.hitting hΓc hΓ h0 hK
  have hK' : Tendsto (fun t => K κ Γ t - K κ Γ T) atTop atTop := by
    simpa [sub_eq_add_neg] using tendsto_atTop_add_const_right _ (-K κ Γ T) hK
  have hexp : Tendsto (fun t => exp (-(K κ Γ t - K κ Γ T))) atTop (𝓝 0) :=
    tendsto_exp_atBot.comp (tendsto_neg_atTop_atBot.comp hK')
  have hlim : Tendsto (fun t => 1 / 3 + (y i T - 1 / 3) * exp (-(K κ Γ t - K κ Γ T)))
      atTop (𝓝 (1 / 3)) := by
    have := (hexp.const_mul (y i T - 1 / 3)).const_add (1 / 3)
    simp only [mul_zero, add_zero] at this
    exact this
  apply hlim.congr'
  filter_upwards [eventually_ge_atTop T] with t ht
  rw [hface t ht, div_one, ← h.after hΓc hΓ T hT0 hface i t ht]; ring

end Sol

/-! ## (3) Existence: the explicit piecewise solution -/

/-- first time `K` reaches a level `c ≥ 0`. -/
theorem exists_first_hit {κ : ℝ} {Γ : ℝ → ℝ} (hΓc : Continuous Γ)
    (hK : Tendsto (K κ Γ) atTop atTop) (c : ℝ) (hc : 0 ≤ c) :
    ∃ T, 0 ≤ T ∧ K κ Γ T = c ∧ ∀ s ∈ Ico 0 T, K κ Γ s < c := by
  have hKc := K_continuous κ hΓc
  set Z : Set ℝ := Ici 0 ∩ {t | c ≤ K κ Γ t}
  have hZc : IsClosed Z := isClosed_Ici.inter (isClosed_le continuous_const hKc)
  have hZne : Z.Nonempty := by
    obtain ⟨t, ht1, ht0⟩ := ((hK.eventually (eventually_ge_atTop c)).and
      (eventually_ge_atTop 0)).exists
    exact ⟨t, ht0, ht1⟩
  have hZb : BddBelow Z := ⟨0, fun x hx => hx.1⟩
  have hTZ := hZc.csInf_mem hZne hZb
  set T := sInf Z
  have hbefore : ∀ s ∈ Ico 0 T, K κ Γ s < c := by
    intro s hs
    by_contra hle; push Not at hle
    have : T ≤ s := csInf_le hZb ⟨hs.1, hle⟩
    linarith [hs.2]
  refine ⟨T, hTZ.1, le_antisymm ?_ hTZ.2, hbefore⟩
  by_contra hgt; push Not at hgt
  obtain ⟨s, hs, hsc⟩ := intermediate_value_Icc hTZ.1 hKc.continuousOn
    ⟨by rw [K_zero]; exact hc, hgt.le⟩
  have hsT : s ≠ T := by rintro rfl; linarith
  have := hbefore s ⟨hs.1, lt_of_le_of_ne hs.2 hsT⟩
  linarith

/-- the explicit solution: `y₀ e^{−K t}` up to `T`, then `1/3 + (y(T) − 1/3) e^{−(K t − K T)}`. -/
noncomputable def Ysol (κ : ℝ) (Γ : ℝ → ℝ) (y0 : V) (T : ℝ) (i : Fin 3) (t : ℝ) : ℝ :=
  1 / 3 + (y0 i * exp (-K κ Γ (min t T)) - 1 / 3) * exp (-(K κ Γ (max t T) - K κ Γ T))

lemma Ysol_before (κ : ℝ) (Γ : ℝ → ℝ) (y0 : V) (T : ℝ) (i : Fin 3) (t : ℝ) (ht : t ≤ T) :
    Ysol κ Γ y0 T i t = y0 i * exp (-K κ Γ t) := by
  simp [Ysol, min_eq_left ht, max_eq_right ht]

lemma Ysol_after (κ : ℝ) (Γ : ℝ → ℝ) (y0 : V) (T : ℝ) (i : Fin 3) (t : ℝ) (ht : T ≤ t) :
    Ysol κ Γ y0 T i t =
      1 / 3 + (y0 i * exp (-K κ Γ T) - 1 / 3) * exp (-(K κ Γ t - K κ Γ T)) := by
  simp [Ysol, min_eq_right ht, max_eq_left ht]

/-- **(3) Existence.** For `κΓ ≥ 0`, `Σy₀ ≥ 1` and `T` the first time with `K T = log Σy₀`,
`Ysol` is continuous, starts at `y₀`, and satisfies the Model II dynamics with a right derivative
at every `t ≥ 0` (including `t = T`, where it is in general not differentiable). -/
theorem Ysol_isSol {κ : ℝ} {Γ : ℝ → ℝ} (hΓc : Continuous Γ) (hΓ : ∀ t, 0 ≤ κ * Γ t)
    (y0 : V) (hy0 : 1 ≤ sum3 y0) (T : ℝ) (hT0 : 0 ≤ T) (hKT : K κ Γ T = log (sum3 y0))
    (hbefore : ∀ s ∈ Ico 0 T, K κ Γ s < log (sum3 y0)) :
    IsSol κ Γ (Ysol κ Γ y0 T) ∧ (∀ i, Ysol κ Γ y0 T i 0 = y0 i) ∧
      ∀ i, Continuous (Ysol κ Γ y0 T i) := by
  have hKc := K_continuous κ hΓc
  have hS0 : 0 < sum3 y0 := by linarith
  have hcont : ∀ i, Continuous (Ysol κ Γ y0 T i) := by
    intro i
    unfold Ysol
    have h1 : Continuous fun t => K κ Γ (min t T) := hKc.comp (continuous_id.min continuous_const)
    have h2 : Continuous fun t => K κ Γ (max t T) := hKc.comp (continuous_id.max continuous_const)
    fun_prop
  have hET : sum3 y0 * exp (-K κ Γ T) = 1 := by
    rw [hKT, exp_neg, exp_log hS0]; field_simp
  refine ⟨⟨fun i => (hcont i).continuousOn, ?_⟩, ?_, hcont⟩
  · intro i t ht
    rcases lt_or_ge t T with htT | htT
    · -- strictly before the face
      have hg : HasDerivAt (fun s => y0 i * exp (-K κ Γ s))
          (y0 i * (exp (-K κ Γ t) * -(κ * Γ t))) t :=
        ((K_hasDerivAt κ hΓc t).neg.exp).const_mul (y0 i)
      have hsum : 1 < sum3 (vec (Ysol κ Γ y0 T) t) := by
        have e : sum3 (vec (Ysol κ Γ y0 T) t) = sum3 y0 * exp (-K κ Γ t) := by
          simp only [sum3, vec]
          rw [Ysol_before _ _ _ _ _ _ htT.le, Ysol_before _ _ _ _ _ _ htT.le,
            Ysol_before _ _ _ _ _ _ htT.le]; ring
        rw [e]
        have hk := hbefore t ⟨ht, htT⟩
        have : exp (-log (sum3 y0)) < exp (-K κ Γ t) := exp_lt_exp.2 (by linarith)
        rw [exp_neg, exp_log hS0] at this
        have := mul_lt_mul_of_pos_left this hS0
        rwa [mul_inv_cancel₀ hS0.ne'] at this
      rw [F_inside κ Γ t _ hsum]
      simp only [vec]
      rw [Ysol_before _ _ _ _ _ _ htT.le]
      refine (hg.hasDerivWithinAt.congr_of_eventuallyEq ?_ (Ysol_before _ _ _ _ _ _ htT.le)).congr_deriv
        (by ring)
      filter_upwards [Ico_mem_nhdsGE htT] with s hs
      exact Ysol_before _ _ _ _ _ _ hs.2.le
    · -- on the face (including `t = T`)
      set c := y0 i * exp (-K κ Γ T) - 1 / 3
      have hg : HasDerivAt (fun s => 1 / 3 + c * exp (-(K κ Γ s - K κ Γ T)))
          (c * (exp (-(K κ Γ t - K κ Γ T)) * -(κ * Γ t))) t :=
        ((((K_hasDerivAt κ hΓc t).sub_const (K κ Γ T)).neg.exp).const_mul c).const_add (1 / 3)
      have hsum : sum3 (vec (Ysol κ Γ y0 T) t) = 1 := by
        simp only [sum3, vec]
        rw [Ysol_after _ _ _ _ _ _ htT, Ysol_after _ _ _ _ _ _ htT, Ysol_after _ _ _ _ _ _ htT]
        have : (y0 0 * exp (-K κ Γ T) - 1 / 3) + (y0 1 * exp (-K κ Γ T) - 1 / 3) +
            (y0 2 * exp (-K κ Γ T) - 1 / 3) = 0 := by
          simp only [sum3] at hET; linarith
        linear_combination exp (-(K κ Γ t - K κ Γ T)) * this
      rw [F_face κ Γ t _ hsum (hΓ t)]
      simp only [vec]
      rw [Ysol_after _ _ _ _ _ _ htT]
      refine (hg.hasDerivWithinAt.congr_of_eventuallyEq ?_ (Ysol_after _ _ _ _ _ _ htT)).congr_deriv
        (by ring)
      filter_upwards [self_mem_nhdsWithin] with s hs
      exact Ysol_after _ _ _ _ _ _ (htT.trans hs)
  · intro i
    rw [Ysol_before _ _ _ _ _ _ hT0, K_zero]; simp

/-- **Uniqueness.** Every solution with `y(0) = y₀` coincides with `Ysol` on `[0,∞)`, where `T`
is the first time `K` reaches `log Σy₀`. (Uniqueness comes from the monotonicity of `Σy`, not from
a Lipschitz estimate: the field is discontinuous across the face.) -/
theorem IsSol.eq_Ysol {κ : ℝ} {Γ : ℝ → ℝ} {y : Fin 3 → ℝ → ℝ} (h : IsSol κ Γ y)
    (hΓc : Continuous Γ) (hΓ : ∀ t, 0 ≤ κ * Γ t) (hK : Tendsto (K κ Γ) atTop atTop)
    (y0 : V) (hy0 : ∀ i, y i 0 = y0 i) (h0 : 1 ≤ sum3 y0)
    (T' : ℝ) (hT'0 : 0 ≤ T') (hKT' : K κ Γ T' = log (sum3 y0))
    (hbefore' : ∀ s ∈ Ico 0 T', K κ Γ s < log (sum3 y0)) :
    ∀ i t, 0 ≤ t → y i t = Ysol κ Γ y0 T' i t := by
  have hS0 : Ssum y 0 = sum3 y0 := by simp only [Ssum, sum3, hy0]
  obtain ⟨T, hT0, hgt, hface, hKT, hbefore⟩ := h.hitting hΓc hΓ (hS0 ▸ h0) hK
  rw [hS0] at hKT hbefore
  have hTT : T = T' := by
    rcases lt_trichotomy T T' with hlt | heq | hlt
    · have := hbefore' T ⟨hT0, hlt⟩; linarith
    · exact heq
    · have := hbefore T' ⟨hT'0, hlt⟩; linarith
  subst hTT
  intro i t ht
  rcases le_total t T with htT | htT
  · rw [Ysol_before _ _ _ _ _ _ htT,
      h.before hΓc t ht (fun s hs => hgt s ⟨hs.1, hs.2.trans_le htT⟩) i, hy0]
  · have hyT := h.before hΓc T hT0 hgt i
    have := h.after hΓc hΓ T hT0 hface i t htT
    rw [Ysol_after _ _ _ _ _ _ htT, ← hy0 i, ← hyT]
    linarith


/-! ## Box invariance -/

lemma K_monotone {κ : ℝ} {Γ : ℝ → ℝ} (hΓc : Continuous Γ) (hΓ : ∀ t, 0 ≤ κ * Γ t) :
    Monotone (K κ Γ) :=
  monotone_of_deriv_nonneg (fun t => (K_hasDerivAt κ hΓc t).differentiableAt)
    (fun t => by rw [(K_hasDerivAt κ hΓc t).deriv]; exact hΓ t)

/-- The explicit solution stays in the box `[0,1]³` when `y₀` does. -/
theorem Ysol_mem_box {κ : ℝ} {Γ : ℝ → ℝ} (hΓc : Continuous Γ) (hΓ : ∀ t, 0 ≤ κ * Γ t)
    (y0 : V) (hbox : ∀ i, 0 ≤ y0 i ∧ y0 i ≤ 1) (T : ℝ) (hT0 : 0 ≤ T) :
    ∀ i t, 0 ≤ t → 0 ≤ Ysol κ Γ y0 T i t ∧ Ysol κ Γ y0 T i t ≤ 1 := by
  have hmono := K_monotone hΓc hΓ
  have hK0 : ∀ t, 0 ≤ t → 0 ≤ K κ Γ t := fun t ht => K_zero κ Γ ▸ hmono ht
  intro i t ht
  obtain ⟨hy0, hy1⟩ := hbox i
  rcases le_total t T with htT | htT
  · rw [Ysol_before _ _ _ _ _ _ htT]
    have e0 : 0 < exp (-K κ Γ t) := exp_pos _
    have e1 : exp (-K κ Γ t) ≤ 1 := exp_le_one_iff.2 (by linarith [hK0 t ht])
    constructor
    · positivity
    · nlinarith
  · rw [Ysol_after _ _ _ _ _ _ htT]
    have a0 : 0 < exp (-K κ Γ T) := exp_pos _
    have a1 : exp (-K κ Γ T) ≤ 1 := exp_le_one_iff.2 (by linarith [hK0 T hT0])
    have f0 : 0 < exp (-(K κ Γ t - K κ Γ T)) := exp_pos _
    have f1 : exp (-(K κ Γ t - K κ Γ T)) ≤ 1 := exp_le_one_iff.2 (by linarith [hmono htT])
    have ha0 : 0 ≤ y0 i * exp (-K κ Γ T) := by positivity
    have ha1 : y0 i * exp (-K κ Γ T) ≤ 1 := by nlinarith
    constructor <;> nlinarith

/-- **Box invariance.** If `y(0) ∈ [0,1]³` with `Σy(0) ≥ 1`, `κΓ ≥ 0` and `K → ∞`, every solution
stays in `[0,1]³` for all `t ≥ 0` (equivalently `z = 1 − y ∈ [0,1]³`). -/
theorem IsSol.mem_box {κ : ℝ} {Γ : ℝ → ℝ} {y : Fin 3 → ℝ → ℝ} (h : IsSol κ Γ y)
    (hΓc : Continuous Γ) (hΓ : ∀ t, 0 ≤ κ * Γ t) (hK : Tendsto (K κ Γ) atTop atTop)
    (hbox : ∀ i, 0 ≤ y i 0 ∧ y i 0 ≤ 1) (h0 : 1 ≤ Ssum y 0) :
    ∀ i t, 0 ≤ t → (0 ≤ y i t ∧ y i t ≤ 1) ∧ (0 ≤ 1 - y i t ∧ 1 - y i t ≤ 1) := by
  set y0 : V := vec y 0
  have hs : sum3 y0 = Ssum y 0 := rfl
  obtain ⟨T, hT0, hKT, hbefore⟩ :=
    exists_first_hit hΓc hK (log (sum3 y0)) (log_nonneg (by rw [hs]; exact h0))
  have heq := h.eq_Ysol hΓc hΓ hK y0 (fun i => rfl) (by rw [hs]; exact h0) T hT0 hKT hbefore
  intro i t ht
  have hb := Ysol_mem_box hΓc hΓ y0 hbox T hT0 i t ht
  rw [heq i t ht]
  exact ⟨hb, by constructor <;> linarith [hb.1, hb.2]⟩


/-! ## Prop 5.8, last clause for Model II -/

lemma F_zero {κ : ℝ} {Γ : ℝ → ℝ} (t : ℝ) (hz : κ * Γ t = 0) (y : V) : F κ Γ t y = 0 := by
  have hw : (fun i => -(κ * Γ t) * y i) = 0 := by funext i; simp [hz]
  rw [F, hw]
  unfold projT projCone
  split_ifs <;> simp_all [sum3]

/-- **Fixed states.** If `κΓ ≡ 0` (e.g. guard enforced, `θ ≡ 1`, `ξ_P` not run), every solution
of Model II is constant. -/
theorem IsSol.fixed {κ : ℝ} {Γ : ℝ → ℝ} {y : Fin 3 → ℝ → ℝ} (h : IsSol κ Γ y)
    (hz : ∀ t, κ * Γ t = 0) : ∀ i t, 0 ≤ t → y i t = y i 0 := by
  intro i t ht
  refine constant_of_has_deriv_right_zero ((h.cont i).mono Icc_subset_Ici_self) (fun s hs => ?_)
    t ⟨ht, le_rfl⟩
  have := h.deriv i s hs.1
  rwa [F_zero s (hz s)] at this


/-! ## Bridge to the face model of `Flows.lean`

`yOfZ`, `ySumZ` and `ModelIIFace` below are verbatim copies of `Flows.yOf`, `Flows.ySum` and
`Flows.ModelIIFace` (the two files are compiled standalone and cannot import each other). -/

def yOfZ (z : Fin 3 → ℝ → ℝ) (i : Fin 3) (t : ℝ) : ℝ := 1 - z i t
def ySumZ (z : Fin 3 → ℝ → ℝ) (t : ℝ) : ℝ := yOfZ z 0 t + yOfZ z 1 t + yOfZ z 2 t

/-- copy of `Flows.ModelIIFace`. -/
def ModelIIFace (κ : ℝ) (Γ : ℝ → ℝ) (z : Fin 3 → ℝ → ℝ) : Prop :=
  (∀ i, ContinuousOn (z i) (Ici 0)) ∧
  ∀ i t, 0 ≤ t → HasDerivWithinAt (z i) (κ * Γ t * (yOfZ z i t - ySumZ z t / 3)) (Ici t) t

/-- **Bridge.** A Model II solution starting on the face (`Σy(0) = 1`) with `κΓ ≥ 0` satisfies the
face dynamics in `z = 1 − y` coordinates on `[0,∞)`; so the face theorems
(`Flows.modelII_face_solution`, `Flows.modelII_face_tendsto`) apply to genuine Model II
solutions. -/
theorem IsSol.face_dynamics {κ : ℝ} {Γ : ℝ → ℝ} {y : Fin 3 → ℝ → ℝ} (h : IsSol κ Γ y)
    (h0 : Ssum y 0 = 1) (hΓ : ∀ t, 0 ≤ κ * Γ t) :
    ModelIIFace κ Γ (fun i t => 1 - y i t) := by
  have hface := h.stays_on_face h0.ge hΓ 0 le_rfl h0
  refine ⟨fun i => continuousOn_const.sub (h.cont i), fun i t ht => ?_⟩
  have hd := (h.deriv i t ht).const_sub 1
  rw [F_face κ Γ t (vec y t) (hface t ht) (hΓ t)] at hd
  refine hd.congr_deriv ?_
  have hS : y 0 t + y 1 t + y 2 t = 1 := hface t ht
  simp only [yOfZ, ySumZ, vec]
  linear_combination (κ * Γ t / 3) * hS

end FlowsModelII

#print axioms FlowsModelII.projCone_mem
#print axioms FlowsModelII.projCone_of_nonpos
#print axioms FlowsModelII.projCone_varineq
#print axioms FlowsModelII.projCone_min
#print axioms FlowsModelII.projCone_unique
#print axioms FlowsModelII.tcone_iff_feasible
#print axioms FlowsModelII.projT_mem
#print axioms FlowsModelII.projT_min
#print axioms FlowsModelII.F_inside
#print axioms FlowsModelII.F_face
#print axioms FlowsModelII.linODE_Icc
#print axioms FlowsModelII.IsSol.S_ge_one
#print axioms FlowsModelII.IsSol.S_antitone
#print axioms FlowsModelII.IsSol.stays_on_face
#print axioms FlowsModelII.IsSol.before
#print axioms FlowsModelII.IsSol.shares_before
#print axioms FlowsModelII.IsSol.after
#print axioms FlowsModelII.IsSol.hitting
#print axioms FlowsModelII.IsSol.shares_tendsto
#print axioms FlowsModelII.exists_first_hit
#print axioms FlowsModelII.Ysol_isSol
#print axioms FlowsModelII.IsSol.eq_Ysol
#print axioms FlowsModelII.K_monotone
#print axioms FlowsModelII.Ysol_mem_box
#print axioms FlowsModelII.IsSol.mem_box
#print axioms FlowsModelII.F_zero
#print axioms FlowsModelII.IsSol.fixed
#print axioms FlowsModelII.IsSol.face_dynamics
