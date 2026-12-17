# The solver contest. Needs cadical, kissat, drat-trim in ~/satwrestle/bin. Output: ~/satwrestle/results.jsonl.
set -u
export PYTHONDONTWRITEBYTECODE=1
R=~/satwrestle; B=$R/bin; I=$R/inst; P=$R/proofs; mkdir -p $I $P
PY=~/.venvs/custodes/bin/python; SC="$(cd "$(dirname "$0")" && pwd)/lrat_score.py"
cd "$(dirname "$0")/.."   # arrow_cnf.py
for v in 2 3; do for m in all chain; do
  [ -f $I/arrow_${v}x3_$m.cnf ] || $PY -B ./arrow_cnf.py --voters $v --iia $m -o $I/arrow_${v}x3_$m.cnf >/dev/null
done; done
# planted control: drop IIA; every solver must answer SAT and produce no proof of unsat
$PY -B ./arrow_cnf.py --iia chain --drop iia -o $I/control_sat.cnf >/dev/null
: > $R/results.jsonl
bout() {  # name instance seed cmd...   (the cmd writes $P/$name.lrat)
  local name=$1 inst=$2 seed=$3; shift 3
  local t0=$(date +%s.%N)
  timeout 600 "$@" >$P/$name.out 2>&1; local rc=$?
  local t1=$(date +%s.%N)
  local secs=$(python3 -c "print(round($t1-$t0,3))")
  local score='{"valid_rup": false, "error": "no proof"}'
  [ -s $P/$name.lrat ] && score=$(timeout 900 python3 "$SC" $I/$inst.cnf $P/$name.lrat)
  local bytes=$(stat -c %s $P/$name.lrat 2>/dev/null || echo 0)
  echo "{\"bout\":\"$name\",\"instance\":\"$inst\",\"seed\":$seed,\"rc\":$rc,\"secs\":$secs,\"proof_bytes\":$bytes,\"score\":$score}" | tee -a $R/results.jsonl | cut -c1-230
}
for inst in arrow_2x3_all arrow_2x3_chain arrow_3x3_chain arrow_3x3_all; do
  for seed in 0 1 2 3 4; do
    # 1. CaDiCaL writing LRAT itself
    bout cad_lrat_${inst}_$seed $inst $seed $B/cadical --seed=$seed --lrat=true --binary=false -q $I/$inst.cnf $P/cad_lrat_${inst}_$seed.lrat
    # 2. CaDiCaL writing DRAT, drat-trim converting
    n=cad_drat_${inst}_$seed
    bout $n $inst $seed bash -c "$B/cadical --seed=$seed --binary=false -q $I/$inst.cnf $P/$n.drat; $B/drat-trim $I/$inst.cnf $P/$n.drat -L $P/$n.lrat -t 600"
    # 3. Kissat writing DRAT, drat-trim converting
    n=kis_drat_${inst}_$seed
    bout $n $inst $seed bash -c "$B/kissat --seed=$seed --no-binary -q $I/$inst.cnf $P/$n.drat; $B/drat-trim $I/$inst.cnf $P/$n.drat -L $P/$n.lrat -t 600"
  done
done
# control: each must say SATISFIABLE (exit 10) on the CNF without IIA
for s in cadical kissat; do $B/$s -q $I/control_sat.cnf >/dev/null; echo "control $s rc=$?"; done | tee $R/control.txt
rm -f $P/*.drat
echo DONE > $R/DONE
