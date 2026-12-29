"""CAN FAIL: conflicts tested in pairs only, assumptions lost along a path, candidates counted as certified (planted in FAULTS below).
Typed links: the rules hold, checked against truth tables where that is possible, and each planted fault is noticed.
Run: python tests/test_links.py (Python 3.11 or later; nothing to install)"""
import itertools, json, os, pathlib, sqlite3, subprocess, sys, tempfile, types
TOOLS = pathlib.Path(__file__).resolve().parent.parent / 'tools'; SRC = (TOOLS / 'links.py').read_text(encoding='utf-8'); sys.dont_write_bytecode = True
def load(text):
    m = types.ModuleType('links_under_test'); m.__file__ = str(TOOLS / 'links.py'); sys.modules[m.__name__] = m; exec(compile(text, 'links.py', 'exec'), m.__dict__); return m
fs = frozenset
def suite(M):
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
    K = [fs('xyz')]; p = mk('p', 'implies', 'A', 'B', 'xy'); q = mk('q', 'implies', 'B', 'C', 'yz'); s = mk('s', 'implies', 'B', 'C', 'y'); f = mk('f', 'implies', 'B', 'C')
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
    # 3. links that may not be entered
    for name, d in (('several cards for one statement are not equivalent one by one', dict(id='1', type='equivalent') | {'from': ['A', 'B'], 'to': 'C'}), ('unknown type', dict(id='1', type='follows') | {'from': ['A'], 'to': 'C'}), ('unknown status', dict(id='1', type='implies', status='sure') | {'from': ['A'], 'to': 'C'}), ('certified without evidence', dict(id='1', type='implies', status='certified') | {'from': ['A'], 'to': 'C'}), ('a link to itself', dict(id='1', type='implies') | {'from': ['A'], 'to': 'A'}), ('no source', dict(id='1', type='implies') | {'from': [], 'to': 'A'}), ('a misspelled field', dict(id='1', type='implies', asumptions=['x']) | {'from': ['A'], 'to': 'C'}), ('a word in place of a list', dict(id='1', type='implies', assumptions='xy') | {'from': ['A'], 'to': 'C'})): refuses(name, lambda: M.make(d))
    # 4. labels against direct counting, for all sets of assumptions
    steps = [('P', (), 'ab'), ('P', (), 'c'), ('Q', (), 'bd'), ('Q', ('P',), 'd'), ('R', ('P', 'Q'), ''), ('Z', ('P',), 'bd'), ('X', ('P', 'U'), ''), ('U', ('V',), ''), ('V', ('U',), '')]; conf = [fs('bcd'), fs('ae')]
    def holds(S):
        got = set(); more = True
        while more: more = {t for t, pr, k in steps if t not in got and set(pr) <= got and set(k) <= S}; got |= more
        return got
    L = M.labels(steps, conf); sets = [fs(x) for n in range(6) for x in itertools.combinations('abcde', n)]; fine = [S for S in sets if not any(k <= S for k in conf)]
    for t in 'PQRUVXZ': check(f'label of {t}', all(any(x <= S for x in L[t]) == (t in holds(S)) for S in fine) and all(not any(k <= x for k in conf) for x in L[t]))
    check('a label keeps only smallest sets', all(not x < y for t in L for x in L[t] for y in L[t]))
    check('a circle does not support itself', L['U'] == [] and L['V'] == [])
    # 5. states: read from both labels
    S, N = M.judge(steps, [('P', (), 'e'), ('W', ('Q',), ''), ('Y', ('U',), '')], conf)
    check('four states', [M.state(S[x], N[x]) for x in 'PQWY'] == ['contested', 'shown', 'refuted', 'open'])
    check('support and refutation of one claim never hold together', all(M.clash(x | y, conf) for x in [fs('ab')] for y in N['P']))
    # 6. the example of the proofs folder: routes {a,b} and {c}, conflict {b,c,d}
    E = M.labels([('P', (), 'ab'), ('P', (), 'c')], [fs('bcd')])['P']; sets = [fs(x) for n in range(5) for x in itertools.combinations('abcd', n)]; con = [x for x in sets if not fs('bcd') <= x]; up = [x for x in con if any(r <= x for r in E)]
    check('8 admissible, 6 without a route, 2 in conflict', (len(up), len(con) - len(up), len(sets) - len(con)) == (8, 6, 2))
    n, w = M.resilience(E); check('resilience 2', n == 2 and all(r & w for r in E)); check('no route: 0', M.resilience([])[0] == 0); check('a route that cannot be withdrawn', M.resilience([fs('ab'), fs('z')], fs('ab'))[0] is None)
    check('background is not withdrawn', M.resilience([fs('az'), fs('bz')], fs('ab'))[0] == 2 and M.resilience([fs('az'), fs('bz')])[0] == 1)
    # 7. floors
    F = M.floors({'l1': ['A', 'B'], 'l2': ['A'], 'cmp': ['l1', 'l2'], 'mix': ['A', 'l1'], 'A': []}); check('floors 0, 1, 2', (F['A'], F['l1'], F['cmp'], F['mix']) == (0, 1, 2, 2))
    refuses('a statement about itself', lambda: M.floors({'x': ['y'], 'y': ['x']})); refuses('an empty conflict', lambda: M.labels([], [fs()]))
    M.CAP = 50; big = [('P', (), (f'a{i}',)) for i in range(8)] + [('Q', (), (f'b{i}',)) for i in range(8)] + [('R', ('P', 'Q'), ())]; refuses('too many sets stop the program, they are not cut', lambda: M.labels(big))
    return bad
# each fault: (what, text, replacement). The suite has to notice every one.
FAULTS = [('contradictions compose', "    if a in AGAINST and b == 'equivalent'", "    if a in AGAINST and b in AGAINST + ('equivalent',)"), ('implies, contradicts gives nothing', "return 'contradicts'   # the state", "return None   # the state"), ('contradicts becomes refutes', "return 'contradicts'   # the state", "return b   # the state"),
 ('uses carries truth', "return 'uses' if a == b == 'uses' else None", "return 'uses' if a == b == 'uses' else 'implies' if a == 'uses' and b in GIVES else None"), ('pointers compose', "GIVES = ('implies', 'equivalent', 'generalizes')", "GIVES = ('implies', 'equivalent', 'generalizes', 'bears on')"),
 ('assumptions are lost', 'k = a.assumptions | b.assumptions', 'k = a.assumptions'), ('conflict not tested', '    if n is not None: return', '    if False: return'), ('conflicts tested in pairs only', 'def clash(s, conflicts): return next((k for k in conflicts if k <= s), None)', 'def clash(s, conflicts): return next((k for k in conflicts if len(k) == 2 and k <= s), None)'),
 ('candidates count as certified', "sure = a.status == b.status == 'certified'", 'sure = True'), ('invalid links compose', "bad = 'invalid' in (a.status, b.status)", 'bad = False'), ('parts compose', "if t != 'uses' and not (a.whole and b.whole)", 'if False'), ('joint sources lost', 'src = a.sources | (b.sources - {a.target})', 'src = a.sources'),
 ('ends not compared', 'if a.target not in b.sources:', 'if False:'), ('no evidence needed', "if l.status == 'certified' and not l.evidence.strip()", 'if False'), ('many cards equivalent', "if len(l.sources) > 1 and l.type not in ('implies', 'uses')", 'if False'), ('unknown fields pass', 'if set(d) - known:', 'if False:'),
 ('labels keep larger sets', 'if not any(t <= s for t in out): out.append(s)', 'out.append(s)'), ('a premise without support is skipped', '[L[x] for x in p], conflicts)   #', '[L[x] for x in p if L[x]], conflicts)   #'), ('labels ignore conflicts', 'if clash(s, conflicts) is None]', 'if True]'), ('a second route replaces the first', 'got = smallest(L[q] + new)', 'got = new or L[q]'),
 ('contested reads as shown', "'contested' if shows and against else ", ''), ('largest hitting set', 'for n in range(1, len(pool) + 1):', 'for n in range(len(pool), 0, -1):'), ('one route is enough to hit', 'if all(r & set(w) for r in R)', 'if any(r & set(w) for r in R)'), ('background withdrawn', 'R = [s if withdrawable is None else s & withdrawable for s in label]', 'R = list(label)'),
 ('floor by the lowest', '1 + max(map(f, about[x]))', '1 + min(map(f, about[x]))'), ('floor not raised', '1 + max(map(f, about[x]))', 'max(map(f, about[x]))'), ('self reference passes', "if x in busy: raise Refused(f'{x} is, through others, a statement about itself')", 'if x in busy: return 0'), ('sets are cut in silence', "        if len(out) > CAP: raise Refused(f'more than {CAP} sets of assumptions; restrict the question')", '        out = out[:CAP]')]
def project():
    """The command line on a made-up library."""
    bad = []; tmp = tempfile.TemporaryDirectory(); T = pathlib.Path(tmp.name); c = sqlite3.connect(T / 'library.db'); c.executescript((TOOLS / 'schema.sql').read_text(encoding='utf-8'))
    c.execute("INSERT INTO paper VALUES('t','T','draft','draft','f','f','0',NULL)")
    for i, st, m in (('ax', 'axiom', 'none'), ('A', 'verified', 'numeric'), ('B', 'verified', 'numeric'), ('C', 'not formalized', 'none'), ('D', 'refuted', 'numeric')): c.execute("INSERT INTO claim(id,paper,edition,statement,state,method) VALUES(?,'t','0','s',?,?)", (i, st, m))
    for i, q, k, pr in (('1', 'A', 'own check', []), ('2', 'B', 'assembly', ['A', 'ax']), ('3', None, 'refutation', ['D'])):
        c.execute('INSERT INTO derivation(id,conclusion,kind,complete) VALUES(?,?,?,1)', (i, q, k)); c.executemany('INSERT INTO premise VALUES(?,?)', [(i, x) for x in pr])
    c.commit(); c.close(); L = [dict(id='l1', type='implies', to='C', assumptions=['small'], status='certified', evidence='proof') | {'from': ['B']}, dict(id='l2', type='bears on', to='C') | {'from': ['A']}]
    def run(d, *a): (T / 'links.json').write_text(json.dumps(d)); r = subprocess.run([sys.executable, '-B', str(TOOLS / 'links.py'), *a], capture_output=True, text=True, env=os.environ | {'REGISTRY_ROOT': str(T)}); return r.returncode, r.stdout + r.stderr
    def check(name, ok, info=''): ok or bad.append(f'{name}: {info}'[:300])
    d = dict(links=L, about={'cmp': ['l1', 'l2'], 'l1': ['B', 'C'], 'l2': ['A', 'C']}, background=['ax'])
    k, o = run(d, 'label', 'C'); check('label', k == 0 and 'shown\n' in o and 'ax, check:1, small' in o and 'resilience: 1' in o, o)
    k, o = run(d, 'label', 'D'); check('a refuted claim', k == 0 and o.startswith('refuted'), o); k, o = run(d | {'conflicts': [['small', 'ax']]}, 'label', 'C'); check('a conflict takes the route away', k == 0 and o.startswith('open'), o)
    k, o = run(d, 'audit'); check('audit', k == 0 and '{0: 5, 1: 2, 2: 1}' in o, o); k, o = run(d | {'links': [L[0] | {'to': 'Z'}]}, 'audit'); check('an unknown claim is refused', k == 4, o); k, o = run(d | {'conflicts': [['ax']]}, 'audit'); check('a conflict of one is refused', k == 4, o)
    k, o = run(d, 'compose', 'l1', 'l2'); check('compose', k == 0 and 'inapplicable' in o, o); tmp.cleanup(); return bad
if __name__ == '__main__':
    bad = suite(load(SRC)) + project(); print('links:', 'all rules hold' if not bad else bad)
    for what, a, b in FAULTS:
        if SRC.count(a) != 1: bad.append(f'fault "{what}" cannot be planted'); continue
        M = load(SRC.replace(a, b))   # has to load: a fault that breaks the program outright proves nothing
        try: noticed = suite(M)
        except Exception as e: noticed = [repr(e)]
        if not noticed: bad.append(f'fault "{what}" was not noticed')
    print(f'planted faults: {len(FAULTS)}'); print('FAILED: ' + '; '.join(bad) if bad else 'all passed'); sys.exit(bool(bad))
