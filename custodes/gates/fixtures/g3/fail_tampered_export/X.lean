-- Accepted as written. The fixture's target tampers the export (a changed literal), simulating an
-- environment altered after elaboration: both replays must then reject.
theorem result : 123456789 * 987654321 = 121932631112635269 := by decide
