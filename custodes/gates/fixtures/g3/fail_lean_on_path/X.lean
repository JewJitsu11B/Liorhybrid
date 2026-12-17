-- Accepted as written. The fixture's target puts another `lean` first on PATH inside `lake env` (A05):
-- G3 must hash the lean that resolves there and refuse before replaying anything.
theorem result : 3 * 7 = 21 := rfl
