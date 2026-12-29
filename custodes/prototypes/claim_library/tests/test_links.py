"""CAN FAIL: conflicts tested in pairs only, assumptions lost along a path, candidates counted as certified (planted in FAULTS below).
Typed links: the rules hold, checked against truth tables where that is possible, and each planted fault is noticed.
Run: python tests/test_links.py (Python 3.11 or later; nothing to install)"""
import collections, itertools, json, os, pathlib, sqlite3, subprocess, sys, tempfile, types
TOOLS = pathlib.Path(__file__).resolve().parent.parent / 'tools'; SRC = (TOOLS / 'links.py').read_text(encoding='utf-8'); sys.dont_write_bytecode = True
def load(text):
    m = types.ModuleType('links_under_test'); m.__file__ = str(TOOLS / 'links.py'); sys.modules[m.__name__] = m; exec(compile(text, 'links.py', 'exec'), m.__dict__); return m
fs = frozenset
def suite(M, systems=60):
    bad = []
    def check(name, ok): ok or bad.append(name)
    def refuses(name, f):
        try: f(); bad.append(name)
        except M.Refused: pass
        except Exception as e: bad.append(f'{name} ({type(e).__name__})')
    mk = lambda i, t, a, b, k=(), s='certified', whole=True: M.make({'id': i, 'type': t, 'from': list(a), 'to': b, 'assumptions': list(k), 'status': s, 'whole': whole, 'evidence': 'x'})
    # 1. the table of types against all statements over three cases (sets of cases in which they hold)
    W = [fs(x) for n in range(4) for x in itertools.combinations(range(3), n)]
    means = {'implies': lambda a, b: a <= b, 'generalizes': lambda a, b: a <= b, 'equivalent': lambda a, b: a == b, 'contradicts': lambda a, b: not a & b, 'refutes': lambda a, b: not a & b}
    for a, b in itertools.product(means, repeat=2):
        t = M.rule(a, b); hits = [(x, z) for x, y, z in itertools.product(W, repeat=3) if means[a](x, y) and means[b](y, z)]
        if t: check(f'{a}, {b} gives {t}: true in every case', all(means[t](x, z) for x, z in hits))
        else: check(f'{a}, {b} gives nothing: neither relation follows', all(any(not f(x, z) for x, z in hits) for f in (means['implies'], means['contradicts'])))
        check(f'{a}, {b}: "refutes" is never composed', t != 'refutes')
    for a in M.SILENT:
        for b in M.TYPES: check(f'{a} composes with nothing', M.rule(a, b) is None and M.rule(b, a) is None)
    check('uses says nothing about truth', M.rule('uses', 'implies') is None and M.rule('implies', 'uses') is None and M.rule('uses', 'uses') == 'uses')
    # 2. assumptions add up, and are tested together
    K = lambda k: M.clash(k, [fs('xyz')]); p = mk('p', 'implies', 'A', 'B', 'xy'); q = mk('q', 'implies', 'B', 'C', 'yz'); s = mk('s', 'implies', 'B', 'C', 'y'); f = mk('f', 'implies', 'B', 'C')
    r = M.compose(p, s, K); check('conditional names every assumption', r[0] == 'conditional' and r[1].assumptions == fs('xy') and r[1].sources == fs('A') and r[1].target == 'C')
    check('fine in pairs, impossible together', M.compose(p, q, K)[0] == 'vacuous' and 'order 3' in M.compose(p, q, K)[2] and M.compose(p, q)[0] == 'conditional')
    check('without assumptions it is valid', M.compose(mk('g', 'implies', 'A', 'B'), f)[0] == 'valid')
    check('a candidate settles nothing', M.compose(p, mk('c', 'implies', 'B', 'C', '', 'candidate'))[0] == 'undetermined' and M.compose(p, mk('c', 'implies', 'B', 'C', '', 'candidate'))[1].status == 'candidate')
    check('an invalid link gives no link', M.compose(p, mk('i', 'implies', 'B', 'C', '', 'invalid'))[:2] == ('invalid', None))
    check('ends have to meet', M.compose(p, mk('o', 'implies', 'D', 'C'))[0] == 'inapplicable')
    check('a part of a statement does not compose', M.compose(p, mk('h', 'implies', 'B', 'C', '', 'certified', False))[0] == 'inapplicable')
    check('no way back to the start', M.compose(p, mk('b', 'implies', 'B', 'A'))[0] == 'inapplicable')
    j = M.compose(p, mk('j', 'implies', 'BD', 'C')); check('joint premises stay together', j[1].sources == fs('AD'))
    check('joint sources against a claim are not a pair', M.compose(mk('m', 'implies', 'AD', 'B'), mk('n', 'contradicts', 'B', 'C'))[0] == 'inapplicable')
    check('relations with equal ends are read from both', M.either(mk('e', 'equivalent', 'B', 'A'), f)[0] == 'valid' and M.either(mk('g', 'implies', 'A', 'B'), mk('n', 'contradicts', 'C', 'B'))[1].type == 'contradicts')
    c = mk('c', 'contradicts', 'A', 'B'); i = mk('i', 'implies', 'C', 'B'); v = mk('v', 'refutes', 'A', 'B')
    check('order of the two links does not matter', all(M.either(*x)[1] and {*M.either(*x)[1].sources, M.either(*x)[1].target} == {'A', 'C'} and M.either(*x)[1].type == 'contradicts' for x in ((c, i), (i, c), (v, i), (i, v))))
    # 3. links that may not be entered
    for name, d in (('several cards for one statement are not equivalent one by one', dict(id='1', type='equivalent') | {'from': ['A', 'B'], 'to': 'C'}), ('unknown type', dict(id='1', type='follows') | {'from': ['A'], 'to': 'C'}), ('unknown status', dict(id='1', type='implies', status='sure') | {'from': ['A'], 'to': 'C'}), ('certified without evidence', dict(id='1', type='implies', status='certified') | {'from': ['A'], 'to': 'C'}), ('a link to itself', dict(id='1', type='implies') | {'from': ['A'], 'to': 'A'}), ('no source', dict(id='1', type='implies') | {'from': [], 'to': 'A'}), ('a misspelled field', dict(id='1', type='implies', asumptions=['x']) | {'from': ['A'], 'to': 'C'}), ('a word in place of a list', dict(id='1', type='implies', assumptions='xy') | {'from': ['A'], 'to': 'C'}), ('several claims use', dict(id='1', type='uses') | {'from': ['A', 'B'], 'to': 'C'}), ('a number as a name', dict(id='1', type='implies', assumptions=[1]) | {'from': ['A'], 'to': 'C'}), ('a blank at the end', dict(id='1', type='implies', assumptions=['x ']) | {'from': ['A'], 'to': 'C'}), ('an empty name', dict(id='1', type='implies', assumptions=['']) | {'from': ['A'], 'to': 'C'}), ('a list as target', dict(id='1', type='implies') | {'from': ['A'], 'to': ['C']}), ('evidence that is no text', dict(id='1', type='implies', status='certified', evidence=1) | {'from': ['A'], 'to': 'C'}), ('no object', 'implies'), ('whole as text', dict(id='1', type='implies', whole='no') | {'from': ['A'], 'to': 'C'})): refuses(name, lambda: M.make(d))
    # 4. labels against all truth assignments: what holds in every case that satisfies the records and the assumptions
    def compare(steps, names, points):
        cases = [dict(zip(points, v)) for v in itertools.product((False, True), repeat=len(points))]
        every = [fs(x) for n in range(len(names) + 1) for x in itertools.combinations(names, n)]
        left = {S: [v for v in cases if all(v.get(q, False) or not (set(k) <= S and all(v[x] for x in p)) for q, p, k in steps)] for S in every}
        try: L, K = M.labels(steps)
        except M.Refused: return not left[fs()]
        return bool(left[fs()]) and all(bool(left[S]) == (not any(k <= S for k in K)) for S in every) \
            and all(any(x <= S for x in L[y]) == all(v[t] == w for v in left[S]) for S in every if left[S] for t in points for y, w in ((t, True), (M.no(t), False))) \
            and all(not a < b for l in (*L.values(), K) for a in l for b in l) and all(not k <= a for l in L.values() for a in l for k in K)
    steps = [('P', (), 'ab'), ('P', (), 'c'), ('Q', (), 'bd'), ('Q', ('P',), 'd'), ('R', ('P', 'Q'), ''), ('Z', ('P',), 'bd'), ('X', ('P', 'U'), ''), ('U', ('V',), ''), ('V', ('U',), ''), (None, (), 'bcd'), (None, (), 'ae')]
    check('labels of a fixed system', compare(steps, 'abcde', 'PQRUVXZ')); L, _ = M.labels(steps); check('a circle does not support itself', L['U'] == [] and L['V'] == [])
    z = 7; good = 0; total = 400
    def die(n):
        nonlocal z; z = (z * 48271) % 2147483647; return z % n
    for _ in range(total):   # generated systems: joint premises, circles, refutations, conflicts of order 2 to 4
        G = [(None if die(4) == 0 else 'PQRT'[die(4)], tuple({'PQRT'[die(4)] for _ in range(die(3))}), ''.join({'abcd'[die(4)] for _ in range(die(3))})) for _ in range(4 + die(6))]
        G = [(q, tuple(x for x in p if x != q), k) for q, p, k in G]; G = [g for g in G if g[0] or g[1]]
        good += compare(G + [(None, (), ''.join({'abcd'[die(4)] for _ in range(2 + die(3))})) for _ in range(die(3))], 'abcd', 'PQRT')
    check(f'labels of {total} generated systems, {total - good} differ', good == total)
    # composites of made-up libraries, through the same steps as the labels: conditions, axioms, assumptions that name claims
    seen = collections.Counter(); wrong = 0; sys.path.insert(0, str(TOOLS)); schema = (TOOLS / 'schema.sql').read_text(encoding='utf-8')
    for _ in range(systems):
        c = sqlite3.connect(':memory:'); c.executescript(schema); c.execute("INSERT INTO paper VALUES('t','T','draft','draft','f','f','0',NULL)")
        for x in 'ABCD': c.execute("INSERT INTO claim(id,paper,edition,statement,state,condition,method) VALUES(?,'t','0','s',?,?,'none')", (x, 'axiom' if die(5) == 0 else 'not formalized', 'only here' if die(3) == 0 else None))
        for i in range(die(3)):
            x = 'ABCD'[die(4)]; c.execute("INSERT INTO derivation(id,conclusion,kind,complete) VALUES(?,?,'assembly',1)", (str(i), x)); c.executemany('INSERT INTO premise VALUES(?,?)', [(str(i), y) for y in {'ABCD'[die(4)] for _ in range(die(3))} - {x}])
        G = []
        for i in range(3 + die(3)):
            x, y = 'ABCD'[die(4)], 'ABCD'[die(4)]; w = ('implies', 'equivalent', 'generalizes', 'contradicts', 'refutes', 'uses')[die(6)]; more = {'ABCD'[die(4)]} - {y} if w == 'implies' and die(3) == 0 else set()
            if x != y: G.append(M.Link(f'l{i}', w, frozenset({x} | more), y, frozenset('stABCD'[die(6)] for _ in range(die(3))), 'certified', True, 'proof'))
        try: claims, steps, cond = M.project(c, G, [fs('st')] if die(3) == 0 and {'s', 't'} <= {x for l in G for x in l.assumptions} else [])
        except M.Refused: continue
        c.close(); base = sorted({x for _, _, k in steps for x in k} | {'s', 't'} | {'condition:' + x for x in cond})
        cases = [(dict(zip('ABCD', v)), dict(zip(base, v[4:]))) for v in itertools.product((False, True), repeat=4 + len(base))]
        cases = [(v, b) for v, b in cases if all((q is not None and v[q]) or not (all(b[x] for x in k) and all(v[x] for x in p)) for q, p, k in steps)]
        if not cases: continue
        clashes = M.together(steps)
        for x, y in itertools.permutations(G, 2):
            r, l, _ = M.compose(x, y, clashes, cond)
            if r not in ('valid', 'conditional', 'vacuous'): continue
            K = M.compose(x, y, cond=cond)[1].assumptions; seen[r] += 1
            left = [v for v, b in cases if all(v[z] if z in claims else b[z] for z in K)]
            wrong += bool(left) != (l is not None) or (l is not None and l.type != 'uses' and any(all(v[z] for z in l.sources) and v[l.target] != (l.type in M.GIVES) for v in left)) or (l is not None and l.type == 'equivalent' and any(v[l.target] and not all(v[z] for z in l.sources) for v in left))
    check(f'composites agree with all truth assignments, {wrong} differ, {dict(seen)}', wrong == 0 and min(seen['valid'], seen['conditional'], seen['vacuous']) > 0)
    r = M.compose(mk('a', 'contradicts', 'A', 'B'), mk('e', 'equivalent', 'B', 'C'), cond={'B': 'x', 'C': 'y'}); check('back from C to B: the condition of B', r[0] == 'conditional' and r[1].assumptions == fs(['condition:B']))
    i, k = mk('i', 'equivalent', 'P', 'Q'), mk('k', 'equivalent', 'Q', 'R'); check('an equivalence keeps the conditions of both ends, in either order', all(M.either(*p, cond={'P': 'x'})[1].assumptions == fs(['condition:P']) for p in ((i, k), (k, i))))
    c = sqlite3.connect(':memory:'); c.executescript(schema); c.execute("INSERT INTO paper VALUES('t','T','draft','draft','f','f','0',NULL)")
    for x, w in (('A', 'not formalized'), ('X', 'axiom')): c.execute("INSERT INTO claim(id,paper,edition,statement,state,method) VALUES(?,'t','0','s',?,'none')", (x, w))
    for i, p in (('1', []), ('2', ['A'])): c.execute("INSERT INTO derivation(id,conclusion,kind,complete) VALUES(?,'X','assembly',1)", (i,)); c.executemany('INSERT INTO premise VALUES(?,?)', [(i, x) for x in p])
    check('an axiom that is also derived', sorted(M.project(c, [])[1]) == [('X', (), ('X',)), ('X', ('A',), ())]); c.close()
    # 5. states and conflicts that follow from the records
    L, K = M.labels([('A', (), 'a'), ('E', (), 'e'), ('F', ('E',), ''), (None, ('F', 'A'), ''), ('W', (), 'w'), ('S', (), 's')]); st = lambda x: M.state(L[x], L[M.no(x)])
    check('a refutation goes back along an implication', [st(x) for x in 'AEFWO'] == ['contested', 'contested', 'contested', 'shown', 'open'] and L[M.no('E')] == [fs('a')])
    check('the conflict behind a contested claim is found', K == [fs('ae')])
    L, K = M.labels([('A', (), 'a'), (None, ('A', 'H'), 'k')]); check('refuted together, one of them shown', M.state(L['H'], L[M.no('H')]) == 'refuted' and L[M.no('H')] == [fs('ak')])
    L, K = M.labels([('E', (), 'a'), (None, ('E',), 'a')]); check('one assumption that shows and refutes', K == [fs('a')] and L['E'] == [])
    L, K = M.labels([('A', (), 'a'), ('P', ('A',), ''), ('Q', ('A',), ''), (None, ('P', 'Q'), 'c')]); check('a refutation that has to assume the claim twice', M.state(L['A'], L[M.no('A')]) == 'contested' and L[M.no('A')] == [fs('c')])
    refuses('contradiction without assumptions', lambda: M.labels([('E', (), ''), (None, ('E',), '')]))
    # 6. the example of the proofs folder: routes {a,b} and {c}, conflict {b,c,d}
    E = M.labels([('P', (), 'ab'), ('P', (), 'c'), (None, (), 'bcd')])[0]['P']; sets = [fs(x) for n in range(5) for x in itertools.combinations('abcd', n)]; con = [x for x in sets if not fs('bcd') <= x]; up = [x for x in con if any(r <= x for r in E)]
    check('8 admissible, 6 without a route, 2 in conflict', (len(up), len(con) - len(up), len(sets) - len(con)) == (8, 6, 2))
    n, w = M.resilience(E); check('resilience 2', n == 2 and all(r & w for r in E)); check('no route: 0', M.resilience([])[0] == 0); check('a route that cannot be withdrawn', M.resilience([fs('ab'), fs('z')], fs('ab'))[0] is None)
    check('background is not withdrawn', M.resilience([fs('az'), fs('bz')], fs('ab'))[0] == 2 and M.resilience([fs('az'), fs('bz')])[0] == 1)
    # 7. floors
    F = M.floors({'l1': ['A', 'B'], 'l2': ['A'], 'cmp': ['l1', 'l2'], 'mix': ['A', 'l1'], 'A': []}); check('floors 0, 1, 2', (F['A'], F['l1'], F['cmp'], F['mix']) == (0, 1, 2, 2))
    F = M.all_floors(['A', 'B', 'C'], [mk('l1', 'implies', 'A', 'B'), mk('l2', 'uses', 'B', 'C')], {'cmp': ['l1', 'l2']}); check('links are on floor 1 without being listed', (F['A'], F['l1'], F['l2'], F['cmp']) == (0, 1, 1, 2))
    check('very deep', M.floors({str(i): [str(i + 1)] for i in range(5000)})['0'] == 5000)
    refuses('a statement about itself', lambda: M.floors({'x': ['y'], 'y': ['x']})); refuses('an empty conflict', lambda: M.labels([(None, (), '')]))
    M.CAP = 50; big = [('P', (), (f'a{i}',)) for i in range(8)] + [('Q', (), (f'b{i}',)) for i in range(8)] + [('R', ('P', 'Q'), ())]; refuses('too many sets stop the program, they are not cut', lambda: M.labels(big))
    return bad
# each fault: (what, text, replacement). The suite has to notice every one.
FAULTS = [('compose drops conditions', "| {'condition:' + x for x in ends if x in cond}", ''), ('only the last claim keeps its condition', 'for l in (a, b) if l.type in GIVES}', 'for l in (b,) if l.type in GIVES}'), ('a claim read backwards loses its condition', 'b.sources if a.type in AGAINST else {', '{'), ('an equivalence loses the condition of its source', "src | {a.target, b.target} if t == 'equivalent' else ", ''), ('assumptions that name claims are not opened', 'F | {x: [frozenset()] for x in k}', 'F'), ('a derived axiom is skipped', "and not p): continue", '): continue'),('contradictions compose', "    if a in AGAINST and b == 'equivalent'", "    if a in AGAINST and b in AGAINST + ('equivalent',)"), ('a refutation read backwards is lost', "'refutes': 'contradicts'}", "}"), ('order of links matters', 'for p, q in ((a, b), (b, a))', 'for p, q in ((a, b),)'), ('nothing is refuted', 'while todo: new = up[todo.pop()]', 'while False: new = up[todo.pop()]'), ('only the direct premises can be refuted', 'reach |= new; todo += new', 'reach |= new'), ('a refutation is not freed from conflicts', 'L[no(x)] = fine(forward(steps, use, A, use[x])[None])', 'L[no(x)] = forward(steps, use, A, use[x])[None]'), ('the claim is not assumed', 'A[x] = [frozenset()]', 'pass'), ('links on floor 0', 'A[l.id] = set(l.sources) | {l.target} | set(about.get(l.id, ()))', 'A[l.id] = set(about.get(l.id, ()))'), ('blanks pass', 'or x != x.strip()', ''), ('a word is split into letters', 'if not isinstance(x, list): raise', 'if False: raise'), ('implies, contradicts gives nothing', "return 'contradicts'   # the state", "return None   # the state"), ('contradicts becomes refutes', "return 'contradicts'   # the state", "return b   # the state"),
 ('uses carries truth', "return 'uses' if a == b == 'uses' else None", "return 'uses' if a == b == 'uses' else 'implies' if a == 'uses' and b in GIVES else None"), ('pointers compose', "GIVES = ('implies', 'equivalent', 'generalizes')", "GIVES = ('implies', 'equivalent', 'generalizes', 'bears on')"),
 ('assumptions are lost', 'k = a.assumptions | b.assumptions', 'k = a.assumptions'), ('conflict not tested', '    if n is not None: return', '    if False: return'), ('conflicts tested in pairs only', 'def clash(s, conflicts): return next((k for k in conflicts if k <= s), None)', 'def clash(s, conflicts): return next((k for k in conflicts if len(k) == 2 and k <= s), None)'),
 ('candidates count as certified', "sure = a.status == b.status == 'certified'", 'sure = True'), ('invalid links compose', "bad = 'invalid' in (a.status, b.status)", 'bad = False'), ('parts compose', "if t != 'uses' and not (a.whole and b.whole)", 'if False'), ('joint sources lost', 'src = a.sources | (b.sources - {a.target})', 'src = a.sources'),
 ('ends not compared', 'if a.target not in b.sources:', 'if False:'), ('no evidence needed', "if l.status == 'certified' and not l.evidence.strip()", 'if False'), ('many cards equivalent', "if len(l.sources) > 1 and l.type != 'implies'", 'if False'), ('unknown fields pass', 'if set(d) - known:', 'if False:'),
 ('labels keep larger sets', '[s for s in same if not any(t <= s for t in out)]', 'list(same)'), ('a premise without support is skipped', '[L[x] for x in p]))   #', '[L[x] for x in p if L[x]]))   #'), ('labels ignore conflicts', 'if clash(s, K) is None]', 'if True]'), ('a second route replaces the first', 'got = smallest(L[q] + join(', 'got = smallest([] + join('),
 ('contested reads as shown', "'contested' if shows and against else ", ''), ('largest hitting set', 'for n in range(1, len(pool) + 1):', 'for n in range(len(pool), 0, -1):'), ('one route is enough to hit', 'if all(r & set(w) for r in R)', 'if any(r & set(w) for r in R)'), ('background withdrawn', 'R = [s if withdrawable is None else s & withdrawable for s in label]', 'R = list(label)'),
 ('floor by the lowest', '1 + max(F[y] for y in about[x])', '1 + min(F[y] for y in about[x])'), ('floor not raised', '1 + max(F[y] for y in about[x])', 'max(F[y] for y in about[x])'), ('sets are cut in silence', "        if len(out) > CAP: raise Refused(f'more than {CAP} sets of assumptions; restrict the question')", '        out = out[:CAP]')]
def project():
    """The command line on a made-up library, and what it has to refuse."""
    bad = []; tmp = tempfile.TemporaryDirectory(); T = pathlib.Path(tmp.name); c = sqlite3.connect(T / 'library.db'); c.executescript((TOOLS / 'schema.sql').read_text(encoding='utf-8'))
    c.execute("INSERT INTO paper VALUES('t','T','draft','draft','f','f','0',NULL)")
    for i, st, m, k in (('ax', 'axiom', 'none', None), ('A', 'verified', 'numeric', None), ('B', 'verified', 'numeric', None), ('C', 'not formalized', 'none', None), ('D', 'refuted', 'numeric', None), ('E', 'not formalized', 'none', None), ('F', 'not formalized', 'none', None), ('G', 'verified with condition', 'numeric', 'only for n = 2'), ('H', 'not formalized', 'none', None), ('I', 'refuted', 'numeric', 'only for n = 3'), ('J', 'not formalized', 'none', 'only for n = 4')): c.execute("INSERT INTO claim(id,paper,edition,statement,state,condition,method) VALUES(?,'t','0','s',?,?,?)", (i, st, k, m))
    for i, q, k, pr in (('1', 'A', 'own check', []), ('2', 'B', 'assembly', ['A', 'ax']), ('3', None, 'refutation', ['D']), ('4', 'G', 'own check', []), ('5', None, 'refutation', ['A', 'H']), ('6', None, 'refutation', ['I'])):
        c.execute('INSERT INTO derivation(id,conclusion,kind,complete) VALUES(?,?,?,1)', (i, q, k)); c.executemany('INSERT INTO premise VALUES(?,?)', [(i, x) for x in pr])
    c.commit(); c.close(); one = lambda i, t, a, b, **k: dict(id=i, type=t, to=b, status='certified', evidence='proof') | {'from': [a]} | k
    L = [one('l1', 'implies', 'B', 'C', assumptions=['small']), one('l2', 'bears on', 'A', 'C'), one('l3', 'implies', 'E', 'F'), one('l4', 'contradicts', 'F', 'A'), one('l5', 'implies', 'A', 'J')]
    def run(d, *a): (T / 'links.json').write_text(d if isinstance(d, str) else json.dumps(d)); r = subprocess.run([sys.executable, '-B', str(TOOLS / 'links.py'), *a], capture_output=True, text=True, env=os.environ | {'REGISTRY_ROOT': str(T)}); return r.returncode, r.stdout + r.stderr
    def check(name, ok, info=''): ok or bad.append(f'{name}: {info}'[:400])
    d = dict(links=L, about={'cmp': ['l1', 'l2']}, background=['ax'])
    k, o = run(d, 'label', 'C'); check('label', k == 0 and o.startswith('shown\n') and 'shown by ax, check:1, small' in o and 'resilience: 1' in o, o)
    for i, w in (('D', 'refuted'), ('E', 'refuted'), ('F', 'refuted'), ('H', 'refuted'), ('G', 'shown')): k, o = run(d, 'label', i); check(f'state of {i}', k == 0 and o.startswith(w), o)
    check('the condition of a claim is an assumption', 'condition:G (only for n = 2)' in o, o)
    for i, w in (('I', 'refuted by check:6, condition:I (only for n = 3)'), ('J', 'shown by check:1, condition:J (only for n = 4)')): k, o = run(d, 'label', i); check(f'condition of {i}', w in o, o)
    k, o = run(d | {'links': L + [one('l6', 'implies', 'A', 'E', assumptions=['D'])]}, 'label', 'E'); check('an assumption that is a refuted claim shows nothing', k == 0 and o.startswith('refuted'), o)
    k, o = run(d | {'links': L + [one('l6', 'implies', 'A', 'C', assumptions=['Small'])]}, 'audit'); check('names that differ in capitals are reported', k == 0 and 'NOTE' in o, o)
    k, o = run(d | {'background': ['ax', 'check:1']}, 'label', 'B'); check('support that cannot be ended', 'the support cannot be ended' in o, o)
    k, o = run(d | {'conflicts': [['small', 'ax']]}, 'label', 'C'); check('a conflict takes the route away', k == 0 and o.startswith('open'), o)
    k, o = run(d, 'audit'); check('audit', k == 0 and 'floors: {0: 11, 1: 5, 2: 1}' in o, o); k, o = run(d, 'compose', 'l1', 'l2'); check('compose', k == 0 and 'inapplicable' in o, o); k, o = run(d, 'compose', 'l4', 'l3'); check('compose in the other order', k == 0 and 'E contradicts A' in o, o)
    raw = json.dumps(d); twice = raw.replace('"assumptions": ["small"]', '"assumptions": ["small"], "assumptions": []')
    for name, x in (('unknown claim', d | {'links': [L[0] | {'to': 'Z'}]}), ('conflict of one', d | {'conflicts': [['ax']]}), ('flat conflicts', d | {'conflicts': ['small', 'ax']}), ('two names in one text', d | {'conflicts': ['small,ax']}), ('misspelled assumption', d | {'conflicts': [['smal', 'ax']]}), ('blank in a name', d | {'conflicts': [['small ', 'ax']]}),
                    ('misspelled field', d | {'conflict': [['small', 'ax']]}), ('a field twice', twice), ('conflicts twice', raw[:-1] + ', "conflicts": [["small", "ax"]], "conflicts": []}'), ('about as text', d | {'about': {'cmp': 'l1'}}), ('about something unknown', d | {'about': {'cmp': ['l9']}}), ('background as text', d | {'background': 'ax'}), ('unknown background', d | {'background': ['ay']}), ('a claim as background', d | {'background': ['A'], 'links': L + [one('l6', 'implies', 'B', 'E', assumptions=['A'])]}),
                    ('a name the program gives', d | {'links': L + [one('l6', 'implies', 'A', 'C', assumptions=['condition:A is finite'])]}), ('a list at the top', []), ('no JSON', '{'), ('links null', d | {'links': None}), ('a link that is a word', d | {'links': ['l1']}), ('one id twice', d | {'links': [L[0], L[0]]}), ('a link named like a claim', d | {'links': [L[0] | {'id': 'A'}]})):
        k, o = run(x, 'label', 'C'); check(f'refuse {name}', k == 4 and o.startswith('REFUSED'), o)
    k, o = run(d | {'links': L + [one('l6', 'implies', 'B', 'G'), one('l7', 'implies', 'G', 'E')]}, 'compose', 'l6', 'l7'); check('compose names the condition', k == 0 and o.startswith('conditional') and 'condition:G' in o, o)
    k, o = run(d | {'links': L + [one('l6', 'implies', 'B', 'E', assumptions=['A']), one('l7', 'implies', 'E', 'C', assumptions=['H']), one('l8', 'contradicts', 'A', 'H')]}, 'compose', 'l6', 'l7'); check('compose sees that two claims exclude each other', k == 0 and o.startswith('vacuous') and 'order 2' in o, o)
    k, o = run(d | {'links': L + [one('l6', 'implies', 'B', 'J', assumptions=['A'])], 'conflicts': [['A', 'small']]}, 'audit'); check('a conflict is counted once', k == 0 and '{2: 1} | recorded: 1' in o, o)
    (T / 'links.json').unlink(); r = subprocess.run([sys.executable, '-B', str(TOOLS / 'links.py'), 'audit'], capture_output=True, text=True, env=os.environ | {'REGISTRY_ROOT': str(T)}); check('refuse a missing file', r.returncode == 4, r.stderr)
    # the example printed in the README has to run
    text = (TOOLS.parent / 'README.md').read_text(encoding='utf-8'); a = text.index('    {"links"'); ex = text[a:text.index('\n\n', a)]; x = json.loads(ex); c = sqlite3.connect(T / 'library.db')
    for i in {y for l in x['links'] for y in (*l['from'], l['to'])} | set(x['background']): c.execute("INSERT INTO claim(id,paper,edition,statement,state,method) VALUES(?,'t','0','s',?,'none')", (i, 'axiom' if i in x['background'] else 'not formalized'))
    c.commit(); c.close(); k, o = run(ex, 'audit'); check('the example of the README', k == 0 and '2: 1' in o, o)
    (T / 'library.db').unlink(); k, o = run(d, 'audit'); check('refuse a missing library', k == 4 and not (T / 'library.db').exists(), o)
    sqlite3.connect(T / 'library.db').close(); (T / 'library.db').touch(); k, o = run(d, 'audit'); check('refuse an empty library', k == 4 and 'REFUSED' in o, o); tmp.cleanup(); return bad
if __name__ == '__main__':
    bad = suite(load(SRC)) + project(); print('links:', 'all rules hold' if not bad else bad)
    for what, a, b in FAULTS:
        if SRC.count(a) != 1: bad.append(f'fault "{what}" cannot be planted'); continue
        M = load(SRC.replace(a, b))   # has to load: a fault that breaks the program outright proves nothing
        try: noticed = suite(M)
        except Exception as e: noticed = [repr(e)]
        if not noticed: bad.append(f'fault "{what}" was not noticed')
    print(f'planted faults: {len(FAULTS)}'); print('FAILED: ' + '; '.join(bad) if bad else 'all passed'); sys.exit(bool(bad))
