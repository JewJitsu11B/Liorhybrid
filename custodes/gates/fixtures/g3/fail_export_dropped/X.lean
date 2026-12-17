-- Accepted as written. The fixture's target deletes the declaration `side_fact` from the export only (A02):
-- the export versus .olean cross-check must report it missing from the export.
theorem side_fact : 2 + 2 = 4 := rfl

theorem result : (List.range 50).foldl (· + ·) 0 = 1225 := by decide
