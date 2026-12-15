import Mathlib.Algebra.Group.End
import Mathlib.Data.Fintype.Prod

/-! # Finite monoids from Cayley tables, and faithful transformation representations

`checkMonoid T e`: the table `T : Fin n → Fin n → Fin n` is associative with two-sided unit `e`;
soundness yields a Mathlib `Monoid` structure on `Fin n`.

`checkRep T e ρ`: `ρ : Fin n → (Fin k → Fin k)` is an injective monoid homomorphism into the
full transformation monoid `Function.End (Fin k)` (the setting of the `MonCert` enumeration
certificates in `docs/paper/nlemmas/semigroup`). -/

namespace Custodes.Finite

variable {n k : ℕ}

def checkMonoid (T : Fin n → Fin n → Fin n) (e : Fin n) : Bool :=
  decide ((∀ abc : Fin n × Fin n × Fin n, T (T abc.1 abc.2.1) abc.2.2 = T abc.1 (T abc.2.1 abc.2.2))
    ∧ ∀ a : Fin n, T e a = a ∧ T a e = a)

theorem checkMonoid_sound {T : Fin n → Fin n → Fin n} {e : Fin n} (h : checkMonoid T e = true) :
    (∀ a b c, T (T a b) c = T a (T b c)) ∧ ∀ a, T e a = a ∧ T a e = a := by
  obtain ⟨h1, h2⟩ := of_decide_eq_true h
  exact ⟨fun a b c => h1 (a, b, c), h2⟩

/-- The certified monoid structure (a `def`, not an instance: `Fin n` has its own `*`). -/
abbrev monoidOf {T : Fin n → Fin n → Fin n} {e : Fin n} (h : checkMonoid T e = true) :
    Monoid (Fin n) where
  mul := T
  one := e
  mul_assoc := (checkMonoid_sound h).1
  one_mul a := ((checkMonoid_sound h).2 a).1
  mul_one a := ((checkMonoid_sound h).2 a).2
  npow := @npowRec _ ⟨e⟩ ⟨T⟩
  npow_zero _ := rfl
  npow_succ _ _ := rfl

def checkComm (T : Fin n → Fin n → Fin n) : Bool := decide (∀ ab : Fin n × Fin n, T ab.1 ab.2 = T ab.2 ab.1)

theorem checkComm_sound {T : Fin n → Fin n → Fin n} (h : checkComm T = true) (a b : Fin n) :
    T a b = T b a := of_decide_eq_true h (a, b)

/-- Number of idempotents. -/
def idemCount (T : Fin n → Fin n → Fin n) : ℕ := (Finset.univ.filter fun a => T a a = a).card

def checkRep (T : Fin n → Fin n → Fin n) (e : Fin n) (ρ : Fin n → Fin k → Fin k) : Bool :=
  decide ((∀ ab : Fin n × Fin n, ρ (T ab.1 ab.2) = ρ ab.1 ∘ ρ ab.2) ∧ ρ e = id ∧
    ∀ ab : Fin n × Fin n, ρ ab.1 = ρ ab.2 → ab.1 = ab.2)

theorem checkRep_sound {T : Fin n → Fin n → Fin n} {e : Fin n} {ρ : Fin n → Fin k → Fin k}
    (h : checkRep T e ρ = true) :
    (∀ a b, ρ (T a b) = ρ a ∘ ρ b) ∧ ρ e = id ∧ Function.Injective ρ := by
  obtain ⟨h1, h2, h3⟩ := of_decide_eq_true h
  exact ⟨fun a b => h1 (a, b), h2, fun a b hab => h3 (a, b) hab⟩

/-- The certified faithful representation, as a Mathlib monoid hom into `Function.End (Fin k)`. -/
def repHom {T : Fin n → Fin n → Fin n} {e : Fin n} {ρ : Fin n → Fin k → Fin k}
    (hm : checkMonoid T e = true) (hr : checkRep T e ρ = true) :
    letI := monoidOf hm; Fin n →* Function.End (Fin k) :=
  letI := monoidOf hm
  { toFun := ρ
    map_one' := (checkRep_sound hr).2.1
    map_mul' := (checkRep_sound hr).1 }

theorem repHom_injective {T : Fin n → Fin n → Fin n} {e : Fin n} {ρ : Fin n → Fin k → Fin k}
    (hm : checkMonoid T e = true) (hr : checkRep T e ρ = true) :
    Function.Injective (repHom hm hr) := (checkRep_sound hr).2.2

/-! ### Worked certificates -/

/-- `ℤ/4` under addition. -/
def z4 : Fin 4 → Fin 4 → Fin 4 := fun a b => a + b
theorem z4_monoid : checkMonoid z4 0 = true := by decide +kernel
theorem z4_comm : checkComm z4 = true := by decide +kernel

/-- `{0,1}` under max (the two-element semilattice); its regular representation on `Fin 2`. -/
def semilat : Fin 2 → Fin 2 → Fin 2 := fun a b => max a b
theorem semilat_monoid : checkMonoid semilat 0 = true := by decide +kernel
theorem semilat_idem : idemCount semilat = 2 := by decide +kernel
theorem semilat_rep : checkRep semilat 0 (fun a x => max a x) = true := by decide +kernel

/-- A non-associative table is rejected (`a ∘ b = b − a mod 3`). -/
theorem sub_not_monoid : checkMonoid (fun a b : Fin 3 => b - a) 0 = false := by decide +kernel

end Custodes.Finite
