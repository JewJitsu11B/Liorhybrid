/-
ℚ(i): exact complex rationals, computable, with a proven injective ring map into ℂ.

Mathlib's ℂ is built on ℝ, so the kernel cannot decide equalities in ℂ by evaluation. Every
certificate about complex matrices (M₂(ℂ), Pauli, SL(2,ℂ), U(2), su(2), su(3), biquaternions) is
therefore checked over `QI` and transported to ℂ along `QI.toC`, which is an injective
star-ring homomorphism (`QI.toCHom`, `QI.toC_injective`, `QI.toC_star`).
-/
import Mathlib.Algebra.Algebra.Rat
import Mathlib.Algebra.Order.Archimedean.Real.Basic
import Mathlib.Basic.Complex.Basic

namespace Custodes

/-- Gaussian rational `re + im·i`. -/
@[ext] structure QI where
  re : ℚ
  im : ℚ
deriving DecidableEq

namespace QI

instance : Zero QI := ⟨⟨0, 0⟩⟩
instance : One QI := ⟨⟨1, 0⟩⟩
instance : Add QI := ⟨fun a b => ⟨a.re + b.re, a.im + b.im⟩⟩
instance : Neg QI := ⟨fun a => ⟨-a.re, -a.im⟩⟩
instance : Sub QI := ⟨fun a b => ⟨a.re - b.re, a.im - b.im⟩⟩
instance : Mul QI := ⟨fun a b => ⟨a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re⟩⟩
instance : Inv QI := ⟨fun a => ⟨a.re / (a.re ^ 2 + a.im ^ 2), -a.im / (a.re ^ 2 + a.im ^ 2)⟩⟩
instance : Div QI := ⟨fun a b => a * b⁻¹⟩
instance : SMul ℕ QI := ⟨fun n a => ⟨n * a.re, n * a.im⟩⟩
instance : SMul ℤ QI := ⟨fun n a => ⟨n * a.re, n * a.im⟩⟩
instance : SMul ℚ≥0 QI := ⟨fun q a => ⟨q * a.re, q * a.im⟩⟩
instance : SMul ℚ QI := ⟨fun q a => ⟨q * a.re, q * a.im⟩⟩
instance : Pow QI ℕ := ⟨fun a n => npowRec n a⟩
instance : NatCast QI := ⟨fun n => ⟨n, 0⟩⟩
instance : IntCast QI := ⟨fun n => ⟨n, 0⟩⟩
instance : NNRatCast QI := ⟨fun q => ⟨q, 0⟩⟩
instance : RatCast QI := ⟨fun q => ⟨q, 0⟩⟩
instance : Star QI := ⟨fun a => ⟨a.re, -a.im⟩⟩

@[simp] lemma zero_re : (0 : QI).re = 0 := rfl
@[simp] lemma zero_im : (0 : QI).im = 0 := rfl
@[simp] lemma one_re : (1 : QI).re = 1 := rfl
@[simp] lemma one_im : (1 : QI).im = 0 := rfl
@[simp] lemma add_re (a b : QI) : (a + b).re = a.re + b.re := rfl
@[simp] lemma add_im (a b : QI) : (a + b).im = a.im + b.im := rfl
@[simp] lemma neg_re (a : QI) : (-a).re = -a.re := rfl
@[simp] lemma neg_im (a : QI) : (-a).im = -a.im := rfl
@[simp] lemma sub_re (a b : QI) : (a - b).re = a.re - b.re := rfl
@[simp] lemma sub_im (a b : QI) : (a - b).im = a.im - b.im := rfl
@[simp] lemma mul_re (a b : QI) : (a * b).re = a.re * b.re - a.im * b.im := rfl
@[simp] lemma mul_im (a b : QI) : (a * b).im = a.re * b.im + a.im * b.re := rfl
@[simp] lemma inv_re (a : QI) : (a⁻¹).re = a.re / (a.re ^ 2 + a.im ^ 2) := rfl
@[simp] lemma inv_im (a : QI) : (a⁻¹).im = -a.im / (a.re ^ 2 + a.im ^ 2) := rfl
@[simp] lemma nsmul_re (n : ℕ) (a : QI) : (n • a).re = n * a.re := rfl
@[simp] lemma nsmul_im (n : ℕ) (a : QI) : (n • a).im = n * a.im := rfl
@[simp] lemma zsmul_re (n : ℤ) (a : QI) : (n • a).re = n * a.re := rfl
@[simp] lemma zsmul_im (n : ℤ) (a : QI) : (n • a).im = n * a.im := rfl
@[simp] lemma nnqsmul_re (q : ℚ≥0) (a : QI) : (q • a).re = q * a.re := rfl
@[simp] lemma nnqsmul_im (q : ℚ≥0) (a : QI) : (q • a).im = q * a.im := rfl
@[simp] lemma qsmul_re (q : ℚ) (a : QI) : (q • a).re = q * a.re := rfl
@[simp] lemma qsmul_im (q : ℚ) (a : QI) : (q • a).im = q * a.im := rfl
@[simp] lemma natCast_re (n : ℕ) : (n : QI).re = n := rfl
@[simp] lemma natCast_im (n : ℕ) : (n : QI).im = 0 := rfl
@[simp] lemma intCast_re (n : ℤ) : (n : QI).re = n := rfl
@[simp] lemma intCast_im (n : ℤ) : (n : QI).im = 0 := rfl
@[simp] lemma nnratCast_re (q : ℚ≥0) : (q : QI).re = q := rfl
@[simp] lemma nnratCast_im (q : ℚ≥0) : (q : QI).im = 0 := rfl
@[simp] lemma ratCast_re (q : ℚ) : (q : QI).re = q := rfl
@[simp] lemma ratCast_im (q : ℚ) : (q : QI).im = 0 := rfl
@[simp] lemma star_re (a : QI) : (star a).re = a.re := rfl
@[simp] lemma star_im (a : QI) : (star a).im = -a.im := rfl

/-- The imaginary unit. -/
def I : QI := ⟨0, 1⟩

/-- The embedding into ℂ. -/
def toC (a : QI) : ℂ := ⟨a.re, a.im⟩

theorem toC_injective : Function.Injective toC := by
  intro a b h
  have h1 := congrArg Complex.re h
  have h2 := congrArg Complex.im h
  simp only [toC] at h1 h2
  ext
  · exact_mod_cast h1
  · exact_mod_cast h2

@[simp] lemma toC_re (a : QI) : (toC a).re = a.re := rfl
@[simp] lemma toC_im (a : QI) : (toC a).im = a.im := rfl

lemma toC_zero : toC 0 = 0 := by apply Complex.ext <;> simp [toC]
lemma toC_one : toC 1 = 1 := by apply Complex.ext <;> simp [toC]
lemma toC_add (a b : QI) : toC (a + b) = toC a + toC b := by
  apply Complex.ext <;> simp [toC]
lemma toC_mul (a b : QI) : toC (a * b) = toC a * toC b := by
  apply Complex.ext <;> simp [toC]
lemma toC_neg (a : QI) : toC (-a) = -toC a := by
  apply Complex.ext <;> simp [toC]
lemma toC_sub (a b : QI) : toC (a - b) = toC a - toC b := by
  apply Complex.ext <;> simp [toC]
lemma toC_inv (a : QI) : toC a⁻¹ = (toC a)⁻¹ := by
  apply Complex.ext <;> simp [toC, Complex.inv_re, Complex.inv_im, Complex.normSq_apply] <;> ring
lemma toC_div (a b : QI) : toC (a / b) = toC a / toC b := by
  rw [div_eq_mul_inv, ← toC_inv, ← toC_mul]; rfl
lemma toC_nsmul (n : ℕ) (a : QI) : toC (n • a) = n • toC a := by
  apply Complex.ext <;> simp [toC]
lemma toC_zsmul (n : ℤ) (a : QI) : toC (n • a) = n • toC a := by
  apply Complex.ext <;> simp [toC]
lemma toC_nnqsmul (q : ℚ≥0) (a : QI) : toC (q • a) = q • toC a := by
  apply Complex.ext <;> simp [toC, NNRat.smul_def]
lemma toC_qsmul (q : ℚ) (a : QI) : toC (q • a) = q • toC a := by
  apply Complex.ext <;> simp [toC, Rat.smul_def]
lemma toC_npow (a : QI) (n : ℕ) : toC (a ^ n) = toC a ^ n := by
  induction n with
  | zero => exact toC_one
  | succ n ih =>
    change toC (npowRec n a * a) = _
    rw [toC_mul, pow_succ]; exact congrArg (· * toC a) ih
lemma toC_natCast (n : ℕ) : toC n = n := by apply Complex.ext <;> simp [toC]
lemma toC_intCast (n : ℤ) : toC n = n := by apply Complex.ext <;> simp [toC]
lemma toC_nnratCast (q : ℚ≥0) : toC q = q := by
  apply Complex.ext <;> simp [toC]
lemma toC_ratCast (q : ℚ) : toC q = q := by apply Complex.ext <;> simp [toC]

instance : Pow QI ℤ := ⟨fun a n => match n with
  | .ofNat k => a ^ k
  | .negSucc k => (a ^ (k + 1))⁻¹⟩

lemma toC_zpow (a : QI) (n : ℤ) : toC (a ^ n) = toC a ^ n := by
  cases n with
  | ofNat k => exact (toC_npow a k).trans (zpow_natCast _ _).symm
  | negSucc k =>
    change toC ((a ^ (k + 1))⁻¹) = _
    rw [toC_inv, toC_npow, zpow_negSucc]

noncomputable instance instField : Field QI :=
  toC_injective.field toC toC_zero toC_one toC_add toC_mul toC_neg toC_sub toC_inv toC_div
    toC_nsmul toC_zsmul toC_nnqsmul toC_qsmul toC_npow toC_zpow toC_natCast toC_intCast
    toC_nnratCast toC_ratCast

/-- `toC` as a ring homomorphism. -/
def toCHom : QI →+* ℂ where
  toFun := toC
  map_zero' := toC_zero
  map_one' := toC_one
  map_add' := toC_add
  map_mul' := toC_mul

@[simp] lemma toCHom_apply (a : QI) : toCHom a = toC a := rfl

lemma toC_star (a : QI) : toC (star a) = star (toC a) := by
  apply Complex.ext <;> simp [toC]

instance : StarRing QI where
  star_involutive a := by ext <;> simp [star]
  star_mul a b := by
    apply toC_injective
    rw [toC_star, toC_mul, toC_mul, toC_star, toC_star, star_mul, mul_comm]
  star_add a b := by
    apply toC_injective
    rw [toC_star, toC_add, toC_add, toC_star, toC_star, star_add]

lemma toC_I : toC I = Complex.I := by apply Complex.ext <;> simp [toC, I]

instance : CharZero QI :=
  ⟨fun m n h => by simpa using congrArg QI.re h⟩

lemma I_mul_I : I * I = -1 := by ext <;> simp [I]
lemma I_sq : I ^ 2 = -1 := by rw [sq, I_mul_I]
lemma I_pow_three : I ^ 3 = -I := by rw [pow_succ, I_sq]; ring
lemma I_pow_four : I ^ 4 = 1 := by rw [show (4 : ℕ) = 2 * 2 from rfl, pow_mul, I_sq]; ring

end QI
end Custodes
