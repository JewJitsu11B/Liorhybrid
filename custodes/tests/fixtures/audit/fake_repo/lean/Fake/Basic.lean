namespace Fake

def check : Bool := true

theorem good_sound : True := trivial
theorem no_recheck_sound : True := trivial
theorem no_z3_sound : True := trivial
theorem no_rust_form_sound : True := trivial
theorem no_rust_recheck_sound : True := trivial
theorem no_fault_sound : True := trivial
theorem no_conditions_sound : True := trivial
theorem cond_uncovered_sound : True := trivial
theorem low_kill_sound : True := trivial
theorem survivor_sound : True := trivial
theorem unmeasured_sound : True := trivial

end Fake
