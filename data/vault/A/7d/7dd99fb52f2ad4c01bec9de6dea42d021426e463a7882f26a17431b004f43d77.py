"""Coverage study for the per-stratum weighted Rogan-Gladen + cluster bootstrap (synthetic)."""
import json, random, sys, math
sys.path.insert(0, "/home/user/Liorhybrid/docs/papers/gaza_information_asymmetry/quant")
import pipeline, divergence as dv
T = ['T1','T2','T3','T4','T5','T6']
prev = {'P1|scrape':[.4,.3,.1,.1,.3,.1],'P2|scrape':[.3,.3,.1,.15,.3,.1],'P3|scrape':[.1,.1,.3,.5,.05,.3]}
nval = int(sys.argv[1]); R = int(sys.argv[2]); out = sys.argv[3]
cover = {}; dcover = {}; inad = []
for rep in range(R):
    random.seed(1000 + rep)
    rows = []; gold = []
    for k, pv in prev.items():
        pop, ds = k.split('|')
        for i in range(800):
            truth = {t: int(random.random() < p) for t, p in zip(T, pv)}
            sc = {t: (0.8 if (truth[t] and random.random() < .85) or (not truth[t] and random.random() < .08) else 0.2) for t in T}
            rid = f'{k}{i}'
            rows.append({'id': rid, 'population': pop, 'dataset': ds, 'cluster': f'{k}a{i//3}', 'scores': sc})
            if i < nval:
                gold.append({'id': rid, 'stratum': k, 'rare_cell': 0, 'weight': 800 / nval, **truth})
    d = f"{out}/r{rep}"
    open(d + "s.jsonl", "w").write("\n".join(map(json.dumps, rows)))
    open(d + "c.jsonl", "w").write("\n".join(map(json.dumps, gold)))
    import io, contextlib
    with contextlib.redirect_stdout(io.StringIO()):
        pipeline.divergence_stage(d + "s.jsonl", d + "c.jsonl", d + "o.json", B=200)
    res = json.load(open(d + "o.json"))
    for k, v in res['prevalence'].items():
        for i, t in enumerate(T):
            ci = v[t]['ci95_admissible_draws']
            cover.setdefault(t, []).append(bool(ci and ci[0] <= prev[k][i] <= ci[1]))
            inad.append(v[t]['share_draws_inadmissible'])
    keys = sorted(prev)
    for a in range(3):
        for b in range(a + 1, 3):
            true = dv.mean_binary_js(prev[keys[a]], prev[keys[b]])
            ci = res['pairs'][f"{keys[a]} vs {keys[b]}"]['D_mean_binary_JSD']['ci95']
            pi_ = res['pairs'][f"{keys[a]} vs {keys[b]}"]['D_projection_interval']
            dcover.setdefault(f"{a}{b}", []).append((bool(ci and ci[0] <= true <= ci[1]), bool(pi_ and pi_[0] <= true <= pi_[1])))
summary = {"nval_per_stratum": nval, "R": R,
           "prevalence_coverage": {t: round(sum(v) / len(v), 3) for t, v in cover.items()},
           "D_coverage_percentile_vs_projection": {k: (round(sum(x for x, _ in v) / len(v), 3), round(sum(y for _, y in v) / len(v), 3)) for k, v in dcover.items()},
           "mean_share_inadmissible": round(sum(inad) / len(inad), 4)}
json.dump(summary, open(f"{out}/summary_{nval}.json", "w"), indent=1)
print(json.dumps(summary))
