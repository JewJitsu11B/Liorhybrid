# Referee: the Lean kernel checks each contestant's trimmed proof with the prototype checker (../Rup.lean,
# compiled as F2prep.Rup by ~/f2prep/v017/build.sh). 8G cap, 40 min each.
set -u; export PYTHONDONTWRITEBYTECODE=1
R=~/satwrestle; P=$R/proofs; I=$R/inst; K=$R/kernel; mkdir -p $K
CV="$(cd "$(dirname "$0")" && pwd)/lrat_to_lean.py"
: > $K/results.txt
for inst in ${INSTS:-arrow_2x3_chain arrow_2x3_all arrow_3x3_chain arrow_3x3_all}; do
  tag=$(echo $inst | sed 's/arrow_//; s/x3_//')
  pids=()
  for c in cad_lrat cad_drat kis_drat; do
    mod=Wr_${c//_/}_$tag
    python3 "$CV" $I/$inst.cnf $P/${c}_${inst}_0.lrat $mod >> $K/results.txt
    ( TMO=2400 bash ~/f2prep/v017/build.sh $mod > $K/$mod.log 2>&1
      echo "$mod: $(grep -E 'MODULE=' $K/$mod.log) $(grep -o 'peakRSS_KB=[0-9]*' $K/$mod.log) axioms: $(grep -o "depends on axioms.*" $K/$mod.log | cut -c1-80)" >> $K/results.txt ) &
    pids+=($!)
  done
  wait "${pids[@]}"
done
echo DONE > $K/DONE
