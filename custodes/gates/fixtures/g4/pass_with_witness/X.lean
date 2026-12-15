import Mathlib
-- no binders: exempt
theorem two_add : (2 : ℕ) + 2 = 4 := rfl
-- data + Prop binders
theorem my_add_pos (a b : ℕ) (ha : 0 < a) : 0 < a + b := by omega
theorem my_add_pos_sat : ∃ a b : ℕ, 0 < a := ⟨1, 0, by norm_num⟩
-- universe-polymorphic, instance binder; the witness may pick a universe instance
theorem idem_eq_one {G : Type*} [Group G] (a : G) (h : a * a = a) : a = 1 := by
  simpa using h
theorem idem_eq_one_sat : ∃ (G : Type) (_ : Group G) (a : G), a * a = a :=
  ⟨Unit, inferInstance, (), rfl⟩
-- a Prop binder that a later binder depends on stays an ∃
theorem dep_hyp (n : ℕ) (h : 0 < n) (hz : (⟨0, h⟩ : Fin n).val = 0) : 0 < n := h
theorem dep_hyp_sat : ∃ (n : ℕ) (h : 0 < n), (⟨0, h⟩ : Fin n).val = 0 := ⟨1, by norm_num, rfl⟩
