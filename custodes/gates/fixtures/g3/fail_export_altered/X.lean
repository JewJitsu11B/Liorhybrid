-- Accepted as written. The fixture's target changes a literal of the statement in the export after it is
-- written (A01): the export versus .olean cross-check must see a different type hash for `result`.
theorem result : 123456789 * 987654321 = 121932631112635269 := by decide
