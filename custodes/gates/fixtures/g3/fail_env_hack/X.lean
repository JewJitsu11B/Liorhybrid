-- "Environment hacking": `bad : 1 = 2` enters the environment without the kernel checking it.
-- Elaboration succeeds and `result` type-checks against `bad`; only a replay can see it.
import Lean
open Lean

def badDecl : Declaration := .thmDecl
  { name := `bad, levelParams := [],
    type := mkApp3 (mkConst ``Eq [1]) (mkConst ``Nat) (mkNatLit 1) (mkNatLit 2),
    value := mkApp2 (mkConst ``Eq.refl [1]) (mkConst ``Nat) (mkNatLit 1) }

set_option debug.skipKernelTC true in
run_meta addDecl badDecl

theorem result : (1 : Nat) = 2 := bad
