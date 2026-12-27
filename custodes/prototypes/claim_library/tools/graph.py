"""The derivation graph: import it from the signed records, and ask what falls when a claim falls.
    python tools/graph.py falls <claim id> [more ids]     python tools/graph.py family <claim id>"""
import collections, os, pathlib, sqlite3, sys
ROOT = pathlib.Path(os.environ.get('REGISTRY_ROOT') or pathlib.Path(__file__).resolve().parent.parent)
AX = ('propext', 'Classical.choice', 'Quot.sound')
def adder(R):
    c = R.c
    def add(i, concl, kind, complete, prem, cert=None, steps=None, note=None):
        R.put('derivation', 'id', id=i, conclusion=concl, kind=kind, complete=complete, certificate=cert, steps=steps, note=note)
        old = {r[0] for r in c.execute('SELECT claim FROM premise WHERE derivation=?', (i,))}; new = set(prem)
        for p in new - old: c.execute('INSERT INTO premise VALUES(?,?)', (i, p))
        for p in old - new: c.execute('DELETE FROM premise WHERE derivation=? AND claim=?', (i, p))
        if old and old != new: R.log('derivation', i, 'premises changed')
    return add
def derivations(R, signed, numbered):
    c = R.c; add = adder(R)
    for pid, recs in signed.items():
        ed = c.execute('SELECT sha256 FROM paper WHERE id=?', (pid,)).fetchone()[0]
        for a in AX:
            if c.execute('SELECT 1 FROM claim WHERE id=?', ('axiom/' + a,)).fetchone(): continue
            R.put('claim', 'id', id='axiom/' + a, paper=pid, edition=ed, place='Lean', title=a, statement=f'Axiom {a} of Lean 4', state='axiom', condition=None, method='none', evidence=None, lean=a, only_in_text=None); add('axiom/' + a, 'axiom/' + a, 'own check', 1, [])
        decl = {e['decl']: f"{pid}/lean/{e['tag']}" for r in recs.values() for e in r['reg']}; decl.update({a: 'axiom/' + a for a in AX})
        for rec, r in recs.items():
            by = {k: (n, d) for n, (k, d, _) in r['names'].items()}
            for e in r['reg']:
                # walk down the recorded uses until the next registered statement or axiom
                seen, stack, prem = set(), list(r['names'][e['decl']][1]), set()
                while stack:
                    k = stack.pop()
                    if k in seen: continue
                    seen.add(k)
                    if k not in by: raise SystemExit(f'{e["decl"]}: a used declaration is missing from the signed record')
                    n, d = by[k]
                    if n in decl: prem.add(decl[n])
                    else: stack.extend(d)
                add(f"K/{decl[e['decl']]}", decl[e['decl']], 'kernel proof', 1, prem - {decl[e['decl']]}, f'{pid}/{rec}', len(seen), 'premises read from the signed record; steps counts the unregistered declarations between')
        for n in numbered[pid]:
            i = f"{pid}/{n['kind']}-{n['n']}"
            row = c.execute('SELECT lean FROM claim WHERE id=?', (i,)).fetchone()
            if not row: continue
            add('A/' + i, i, 'assembly', 1, [f'{pid}/lean/{t}' for t in row[0].split(', ')], None, None, 'the Lean statements named in the paper; that they say the same was compared by readers')
            if n['uses']: add('P/' + i, i, 'printed proof', 0, [f"{pid}/{n['kinds'][u]}-{u}" for u in n['uses']], None, None, 'results named in the printed proof; a mention need not be a use')
    tags = {}
    for i, t in c.execute("SELECT id,title FROM claim WHERE method='signed Lean' AND id LIKE '%/lean/%'").fetchall(): tags.setdefault(t.split('.')[-1], []).append(i)
    for i, st, lean, cert in c.execute("SELECT id,state,lean,paper||'/review' FROM claim WHERE id NOT LIKE '%/lean/%' AND method<>'signed Lean' AND state<>'axiom'").fetchall():
        if st.startswith('verified'): add('C/' + i, i, 'own check', 1, [], cert)
        if st == 'refuted': add('X/' + i, None, 'refutation', 1, [i], cert, None, 'the claim as printed leads to a contradiction')
        hit = [t for x in (lean or '').split(', ') if len(m := tags.get(x.split('.')[-1], [])) == 1 for t in m]
        if hit: add('T/' + i, i, 'author tag', 0, hit, None, None, 'the paper cites these signed statements for the claim')
def load(c):
    prem = collections.defaultdict(set)
    for d, p in c.execute('SELECT derivation,claim FROM premise'): prem[d].add(p)
    return [(i, q, k, comp, prem[i]) for i, q, k, comp in c.execute('SELECT id,conclusion,kind,complete FROM derivation')]
def stands(D, dead=()):
    """Least fixed point: a claim stands if one complete derivation has all its premises standing. Circles do not support themselves."""
    dead = set(dead) | {next(iter(p)) for _, q, k, _, p in D if k == 'refutation' and len(p) == 1}; need = {}; use = collections.defaultdict(list); ok = set(); todo = []
    for i, q, k, comp, p in D:
        if q is None or not comp: continue
        need[i] = [len(p), q]
        for x in p: use[x].append(i)
        if not p: todo.append(q)
    while todo:
        x = todo.pop()
        if x in ok or x in dead: continue
        ok.add(x)
        for i in use[x]:
            need[i][0] -= 1
            if not need[i][0]: todo.append(need[i][1])
    return ok
def falls(c, dead):
    D = load(c); a, b = stands(D), stands(D, dead); lost = a - b
    weaker = {q for _, q, _, comp, p in D if q in b and p & (lost | set(dead))}
    # a killer without a checked derivation falls with what its printed proof names
    gone = lost | set(dead); more = True
    while more:
        more = {q for _, q, _, _, p in D if q and q not in a and q not in gone and p & gone}; gone |= more
    cause = collections.defaultdict(lambda: collections.defaultdict(set))
    for k, r, x in c.execute('SELECT corpse,refutation,claim FROM corpse_cause'): cause[k][r].add(x)
    paper = dict(c.execute('SELECT id,paper FROM claim')); papers = collections.defaultdict(lambda: [0, 0])
    for x in lost: papers[paper[x]][0] += 1
    for x in weaker: papers[paper[x]][1] += 1
    return dict(lost=sorted(lost - set(dead)), still_stands_check=sorted(weaker), papers=dict(papers), reopen=sorted(k for k, refs in cause.items() if all(s & gone for s in refs.values())))
def main(a):
    c = sqlite3.connect(ROOT / 'library.db')
    for x in a[1:]:
        if not c.execute('SELECT 1 FROM claim WHERE id=?', (x,)).fetchone(): print('no such claim:', x); return 1
    if a[0] == 'family':
        for (r,) in c.execute('SELECT claim FROM descendant WHERE root=? ORDER BY 1', (a[1],)): print(r)
    else:
        r = falls(c, a[1:]); print(f"falls: {len(r['lost'])}"); [print('  ', x) for x in r['lost']]
        print(f"loses one support but stands by another: {len(r['still_stands_check'])}"); [print('  ', x) for x in r['still_stands_check']]; print(f"cases to reopen (not proved, only no longer refuted): {len(r['reopen'])}"); [print('  ', x) for x in r['reopen']]; print('papers (lost, to look at):', r['papers'])
    return 0
if __name__ == '__main__': sys.exit(main(sys.argv[1:]))
