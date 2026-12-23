"""Fake spec registry: one spec per planted gap."""


class Spec:
    def __init__(self, field: str, check: str, sound: str) -> None:
        self.field, self.check, self.sound = field, check, sound


SPECS = {
    "Q.good": Spec("Q", "Fake.check", "Fake.good_sound"),
    "Q.no_lean": Spec("Q", "Fake.missing_check", "Fake.missing_sound"),
    "Q.no_recheck": Spec("Q", "Fake.check", "Fake.no_recheck_sound"),
    "Q.no_z3": Spec("Q", "Fake.check", "Fake.no_z3_sound"),
    "Q.no_rust_form": Spec("Q", "Fake.check", "Fake.no_rust_form_sound"),
    "Q.no_rust_recheck": Spec("Q", "Fake.check", "Fake.no_rust_recheck_sound"),
    "Q.no_fault": Spec("Q", "Fake.check", "Fake.no_fault_sound"),
    "Q.no_conditions": Spec("Q", "Fake.check", "Fake.no_conditions_sound"),
    "Q.cond_uncovered": Spec("Q", "Fake.check", "Fake.cond_uncovered_sound"),
    "Q.low_kill": Spec("Q", "Fake.check", "Fake.low_kill_sound"),
    "Q.survivor": Spec("Q", "Fake.check", "Fake.survivor_sound"),
    "Q.unmeasured": Spec("Q", "Fake.check", "Fake.unmeasured_sound"),
}
