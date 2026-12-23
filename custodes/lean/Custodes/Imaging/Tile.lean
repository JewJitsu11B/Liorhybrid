import Custodes.Imaging.Grid

/-! # Equal tiles, equal image (v0.1.9 step 8)

* `checkTile`, `checkTile_sound`: two small tiles are the same, sample by sample.
* `image_eq_of_tiles`: two images that agree on every tile of a checked grid are the same image.

The kernel compares small tiles only. Whole slides are compared by the Python check, so nothing here is a statement about
a file.
-/

namespace Custodes.Imaging

/-- Two small tiles of `n` samples each are the same, sample by sample. -/
def checkTile (n : ℕ) (u v : List ℕ) : Bool := decide (u.length = n) && decide (u = v)

theorem checkTile_sound {n : ℕ} {u v : List ℕ} (h : checkTile n u v = true) :
    u.length = n ∧ v.length = n ∧ ∀ i : ℕ, u[i]? = v[i]? := by
  simp only [checkTile, Bool.and_eq_true, decide_eq_true_eq] at h
  obtain ⟨h1, rfl⟩ := h
  exact ⟨h1, h1, fun _ => rfl⟩

/-- Two images that agree on every tile of a checked grid are the same image. -/
theorem image_eq_of_tiles {W H : ℕ} {xs ys : List (ℕ × ℕ)} (hx : chainOK 0 W xs = true)
    (hy : chainOK 0 H ys = true) {α : Type*} (u v : Fin W → Fin H → α)
    (h : ∀ (i : Fin xs.length) (j : Fin ys.length) (p : Fin W) (q : Fin H),
      (xs.get i).1 ≤ (p : ℕ) → (p : ℕ) < (xs.get i).2 → (ys.get j).1 ≤ (q : ℕ) → (q : ℕ) < (ys.get j).2 →
      u p q = v p q) : u = v := by
  funext p q
  obtain ⟨i, hi, _⟩ := (chainOK_sound hx).2.2 p (Nat.zero_le _) p.isLt
  obtain ⟨j, hj, _⟩ := (chainOK_sound hy).2.2 q (Nat.zero_le _) q.isLt
  exact h i j p q hi.1 hi.2 hj.1 hj.2

/-- A tile of 4 by 4 samples against itself. -/
theorem tile_accepted : checkTile 16 (List.range 16) (List.range 16) = true := by decide +kernel
/-- The same tile with its last sample changed. -/
theorem tile_changed_refused : checkTile 16 (List.range 16) (List.range 15 ++ [16]) = false := by decide +kernel

end Custodes.Imaging
