# Tie-breaker: harder Arrow instances (4 alternatives), both drat-trim routes plus CaDiCaL LRAT, 5 seeds.
set -u; export PYTHONDONTWRITEBYTECODE=1
R=~/satwrestle; B=$R/bin; I=$R/inst; P=$R/proofs2; mkdir -p $P
PY=~/.venvs/custodes/bin/python; SC="$(cd "$(dirname "$0")" && pwd)/lrat_score.py"
cd "$(dirname "$0")/.."   # arrow_cnf.py
for spec in "2 4 chain" "2 4 all" "3 4 chain"; do set -- $spec
  f=$I/arrow_${1}x${2}_$3.cnf; [ -f $f ] || timeout 600 $PY -B ./arrow_cnf.py --voters $1 --alts $2 --iia $3 -o $f >/dev/null
  grep -m1 '^p' $f
done
: > $R/results2.jsonl
bout() { local name=$1 inst=$2 seed=$3; shift 3
  local t0=$(date +%s.%N); timeout 1800 "$@" >$P/$name.out 2>&1; local rc=$?; local t1=$(date +%s.%N)
  local score='{"valid_rup": false, "error": "no proof"}'
  [ -s $P/$name.lrat ] && score=$(timeout 1800 python3 "$SC" $I/$inst.cnf $P/$name.lrat)
  echo "{\"bout\":\"$name\",\"instance\":\"$inst\",\"seed\":$seed,\"rc\":$rc,\"secs\":$(python3 -c "print(round($t1-$t0,3))"),\"score\":$score}" | tee -a $R/results2.jsonl | cut -c1-200
  rm -f $P/$name.drat; }
for inst in arrow_2x3_chain arrow_2x3_all arrow_3x3_chain arrow_3x3_all arrow_2x4_chain arrow_2x4_all arrow_3x4_chain; do
  [ -f $I/$inst.cnf ] || continue
  for seed in 0 1 2 3 4; do
    bout cad_lrat_${inst}_$seed $inst $seed $B/cadical --seed=$seed --lrat=true --binary=false -q $I/$inst.cnf $P/cad_lrat_${inst}_$seed.lrat
    n=cad_drat_${inst}_$seed; bout $n $inst $seed bash -c "$B/cadical --seed=$seed --binary=false -q $I/$inst.cnf $P/$n.drat; $B/drat-trim $I/$inst.cnf $P/$n.drat -L $P/$n.lrat -t 1800"
    n=kis_drat_${inst}_$seed; bout $n $inst $seed bash -c "$B/kissat --seed=$seed --no-binary -q $I/$inst.cnf $P/$n.drat; $B/drat-trim $I/$inst.cnf $P/$n.drat -L $P/$n.lrat -t 1800"
  done
done
echo DONE > $R/DONE2
