import Mathlib.Algebra.Algebra.Rat
import Mathlib.Algebra.Order.Archimedean.Real.Basic
import Mathlib.Basic.Complex.Basic
-- Challenge definitions from Custodes.Scalar.QI (bootstrapped from the library by tools/challenge_bootstrap.py;
-- proofs replaced by sorry, theorems written as lemma, cited theorems renamed *_challenge_stmt).
section
/-
ℚ(i): exact complex rationals, computable, with a proven injective ring map into ℂ.

Mathlib's ℂ is built on ℝ, so the kernel cannot decide equalities in ℂ by evaluation. Every
certificate about complex matrices (M₂(ℂ), Pauli, SL(2,ℂ), U(2), su(2), su(3), biquaternions) is
therefore checked over `QI` and transported to ℂ along `QI.toC`, which is an injective
star-ring homomorphism (`QI.toCHom`, `QI.toC_injective`, `QI.toC_star`).
-/

namespace Custodes

/-- Gaussian rational `re + im·i`. -/
@[ext] structure QI where
  re : ℚ
  im : ℚ
deriving DecidableEq

namespace QI

instance _root_.Custodes.QI.instZero : Zero QI := ⟨⟨0, 0⟩⟩
instance _root_.Custodes.QI.instOne : One QI := ⟨⟨1, 0⟩⟩
instance _root_.Custodes.QI.instAdd : Add QI := ⟨fun a b => ⟨a.re + b.re, a.im + b.im⟩⟩
instance _root_.Custodes.QI.instNeg : Neg QI := ⟨fun a => ⟨-a.re, -a.im⟩⟩
instance _root_.Custodes.QI.instSub : Sub QI := ⟨fun a b => ⟨a.re - b.re, a.im - b.im⟩⟩
instance _root_.Custodes.QI.instMul : Mul QI := ⟨fun a b => ⟨a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re⟩⟩
instance _root_.Custodes.QI.instInv : Inv QI := ⟨fun a => ⟨a.re / (a.re ^ 2 + a.im ^ 2), -a.im / (a.re ^ 2 + a.im ^ 2)⟩⟩
instance _root_.Custodes.QI.instDiv : Div QI := ⟨fun a b => a * b⁻¹⟩
instance _root_.Custodes.QI.instSMulNat : SMul ℕ QI := ⟨fun n a => ⟨n * a.re, n * a.im⟩⟩
instance _root_.Custodes.QI.instSMulInt : SMul ℤ QI := ⟨fun n a => ⟨n * a.re, n * a.im⟩⟩
instance _root_.Custodes.QI.instSMulNNRat : SMul ℚ≥0 QI := ⟨fun q a => ⟨q * a.re, q * a.im⟩⟩
instance _root_.Custodes.QI.instSMulRat : SMul ℚ QI := ⟨fun q a => ⟨q * a.re, q * a.im⟩⟩
instance _root_.Custodes.QI.instPowNat : Pow QI ℕ := ⟨fun a n => npowRec n a⟩
instance _root_.Custodes.QI.instNatCast : NatCast QI := ⟨fun n => ⟨n, 0⟩⟩
instance _root_.Custodes.QI.instIntCast : IntCast QI := ⟨fun n => ⟨n, 0⟩⟩
instance _root_.Custodes.QI.instNNRatCast : NNRatCast QI := ⟨fun q => ⟨q, 0⟩⟩
instance _root_.Custodes.QI.instRatCast : RatCast QI := ⟨fun q => ⟨q, 0⟩⟩
instance _root_.Custodes.QI.instStar : Star QI := ⟨fun a => ⟨a.re, -a.im⟩⟩

@[simp] lemma zero_re : (0 : QI).re = 0 := sorry
@[simp] lemma zero_im : (0 : QI).im = 0 := sorry
@[simp] lemma one_re : (1 : QI).re = 1 := sorry
@[simp] lemma one_im : (1 : QI).im = 0 := sorry
@[simp] lemma add_re (a b : QI) : (a + b).re = a.re + b.re := sorry
@[simp] lemma add_im (a b : QI) : (a + b).im = a.im + b.im := sorry
@[simp] lemma neg_re (a : QI) : (-a).re = -a.re := sorry
@[simp] lemma neg_im (a : QI) : (-a).im = -a.im := sorry
@[simp] lemma sub_re (a b : QI) : (a - b).re = a.re - b.re := sorry
@[simp] lemma sub_im (a b : QI) : (a - b).im = a.im - b.im := sorry
@[simp] lemma mul_re (a b : QI) : (a * b).re = a.re * b.re - a.im * b.im := sorry
@[simp] lemma mul_im (a b : QI) : (a * b).im = a.re * b.im + a.im * b.re := sorry
@[simp] lemma inv_re (a : QI) : (a⁻¹).re = a.re / (a.re ^ 2 + a.im ^ 2) := sorry
@[simp] lemma inv_im (a : QI) : (a⁻¹).im = -a.im / (a.re ^ 2 + a.im ^ 2) := sorry
@[simp] lemma nsmul_re (n : ℕ) (a : QI) : (n • a).re = n * a.re := sorry
@[simp] lemma nsmul_im (n : ℕ) (a : QI) : (n • a).im = n * a.im := sorry
@[simp] lemma zsmul_re (n : ℤ) (a : QI) : (n • a).re = n * a.re := sorry
@[simp] lemma zsmul_im (n : ℤ) (a : QI) : (n • a).im = n * a.im := sorry
@[simp] lemma nnqsmul_re (q : ℚ≥0) (a : QI) : (q • a).re = q * a.re := sorry
@[simp] lemma nnqsmul_im (q : ℚ≥0) (a : QI) : (q • a).im = q * a.im := sorry
@[simp] lemma qsmul_re (q : ℚ) (a : QI) : (q • a).re = q * a.re := sorry
@[simp] lemma qsmul_im (q : ℚ) (a : QI) : (q • a).im = q * a.im := sorry
@[simp] lemma natCast_re (n : ℕ) : (n : QI).re = n := sorry
@[simp] lemma natCast_im (n : ℕ) : (n : QI).im = 0 := sorry
@[simp] lemma intCast_re (n : ℤ) : (n : QI).re = n := sorry
@[simp] lemma intCast_im (n : ℤ) : (n : QI).im = 0 := sorry
@[simp] lemma nnratCast_re (q : ℚ≥0) : (q : QI).re = q := sorry
@[simp] lemma nnratCast_im (q : ℚ≥0) : (q : QI).im = 0 := sorry
@[simp] lemma ratCast_re (q : ℚ) : (q : QI).re = q := sorry
@[simp] lemma ratCast_im (q : ℚ) : (q : QI).im = 0 := sorry
@[simp] lemma star_re (a : QI) : (star a).re = a.re := sorry
@[simp] lemma star_im (a : QI) : (star a).im = -a.im := sorry
/-- The imaginary unit. -/
def I : QI := ⟨0, 1⟩

/-- The embedding into ℂ. -/
def toC (a : QI) : ℂ := ⟨a.re, a.im⟩

lemma toC_injective : Function.Injective toC := sorry
@[simp] lemma toC_re (a : QI) : (toC a).re = a.re := sorry
@[simp] lemma toC_im (a : QI) : (toC a).im = a.im := sorry
lemma toC_zero : toC 0 = 0 := sorry
lemma toC_one : toC 1 = 1 := sorry
lemma toC_add (a b : QI) : toC (a + b) = toC a + toC b := sorry
lemma toC_mul (a b : QI) : toC (a * b) = toC a * toC b := sorry
lemma toC_neg (a : QI) : toC (-a) = -toC a := sorry
lemma toC_sub (a b : QI) : toC (a - b) = toC a - toC b := sorry
lemma toC_inv (a : QI) : toC a⁻¹ = (toC a)⁻¹ := sorry
lemma toC_div (a b : QI) : toC (a / b) = toC a / toC b := sorry
lemma toC_nsmul (n : ℕ) (a : QI) : toC (n • a) = n • toC a := sorry
lemma toC_zsmul (n : ℤ) (a : QI) : toC (n • a) = n • toC a := sorry
lemma toC_nnqsmul (q : ℚ≥0) (a : QI) : toC (q • a) = q • toC a := sorry
lemma toC_qsmul (q : ℚ) (a : QI) : toC (q • a) = q • toC a := sorry
lemma toC_npow (a : QI) (n : ℕ) : toC (a ^ n) = toC a ^ n := sorry
lemma toC_natCast (n : ℕ) : toC n = n := sorry
lemma toC_intCast (n : ℤ) : toC n = n := sorry
lemma toC_nnratCast (q : ℚ≥0) : toC q = q := sorry
lemma toC_ratCast (q : ℚ) : toC q = q := sorry
instance _root_.Custodes.QI.instPowInt : Pow QI ℤ := ⟨fun a n => match n with
  | .ofNat k => a ^ k
  | .negSucc k => (a ^ (k + 1))⁻¹⟩

lemma toC_zpow (a : QI) (n : ℤ) : toC (a ^ n) = toC a ^ n := sorry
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

@[simp] lemma toCHom_apply (a : QI) : toCHom a = toC a := sorry
lemma toC_star (a : QI) : toC (star a) = star (toC a) := sorry
instance _root_.Custodes.QI.instStarRing : StarRing QI where
  star_involutive a := by ext <;> simp [star]
  star_mul a b := by
    apply toC_injective
    rw [toC_star, toC_mul, toC_mul, toC_star, toC_star, star_mul, mul_comm]
  star_add a b := by
    apply toC_injective
    rw [toC_star, toC_add, toC_add, toC_star, toC_star, star_add]

lemma toC_I : toC I = Complex.I := sorry
instance _root_.Custodes.QI.instCharZero : CharZero QI :=
  ⟨fun m n h => by simpa using congrArg QI.re h⟩

lemma I_mul_I : I * I = -1 := sorry
lemma I_sq : I ^ 2 = -1 := sorry
lemma I_pow_three : I ^ 3 = -I := sorry
lemma I_pow_four : I ^ 4 = 1 := sorry
end QI
end Custodes
end
