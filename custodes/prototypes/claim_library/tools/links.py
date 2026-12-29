"""Typed links between claims: which may be composed, under which assumptions, and how firmly a claim stands.
    python tools/links.py audit | label <claim> | compose <link> <link>
The links stand in links.json beside papers.toml. README.md gives its form; ARCHITECTURE.md gives the reasons."""
import collections, graphlib, itertools, json, os, pathlib, sqlite3, sys
from dataclasses import dataclass
ROOT = pathlib.Path(os.environ.get('REGISTRY_ROOT') or pathlib.Path(__file__).resolve().parent.parent)
GIVES = ('implies', 'equivalent', 'generalizes')          # A gives B under the assumptions of the link
AGAINST = ('contradicts', 'refutes')
SILENT = ('bears on', 'limits', 'shares definition', 'mentions')  # pointers: they never compose
TYPES = GIVES + AGAINST + ('uses',) + SILENT
STATUS = ('certified', 'candidate', 'invalid')
CAP = 4096  # sets of assumptions kept for one claim; beyond it the program stops, it never cuts in silence
class Refused(Exception): pass
@dataclass(frozen=True)
class Link:
    """Read `sources` `type` `target`. Several sources are needed together and are never split into pairs. "uses": the source is the claim that rests on the target; what a claim rests on jointly is one "implies" with several sources."""
    id: str; type: str; sources: frozenset; target: str; assumptions: frozenset = frozenset(); status: str = 'candidate'; whole: bool = True; evidence: str = ''
def word(x, where):
    if not isinstance(x, str) or not x or x != x.strip(): raise Refused(f'{where}: a name has to be text without blanks at its ends, not {x!r}')
    return x
def words(x, where, least=0):
    if not isinstance(x, list): raise Refused(f'{where}: a list is needed, not {x!r}')
    out = frozenset(word(y, where) for y in x)
    if len(out) < least: raise Refused(f'{where}: at least {least} different names are needed')
    return out
def make(d):
    if not isinstance(d, dict): raise Refused(f'a link has to be an object, not {d!r}')
    i = word(d.get('id'), 'id of a link'); known = {'id', 'type', 'from', 'to', 'assumptions', 'status', 'whole', 'evidence'}
    if set(d) - known: raise Refused(f'{i}: unknown field {sorted(set(d) - known)}')
    l = Link(i, d.get('type'), words(d.get('from'), i + ', from', 1), word(d.get('to'), i + ', to'), words(d.get('assumptions', []), i + ', assumptions'), d.get('status', 'candidate'), d.get('whole', True), d.get('evidence', ''))
    if l.type not in TYPES: raise Refused(f'{i}: unknown type {l.type!r}')
    if l.status not in STATUS: raise Refused(f'{i}: unknown status {l.status!r}')
    if not isinstance(l.whole, bool): raise Refused(f'{i}: whole has to be true or false')
    if not isinstance(l.evidence, str): raise Refused(f'{i}: evidence has to be text')
    if len(l.sources) > 1 and l.type != 'implies': raise Refused(f'{i}: only "implies" may have several sources')
    if l.target in l.sources: raise Refused(f'{i}: a link from a claim to itself')
    if l.status == 'certified' and not l.evidence.strip(): raise Refused(f'{i}: certified without evidence')
    return l
def smallest(sets):
    """Only the sets that contain no other. Two different sets of one size never contain each other."""
    out = []
    for _, same in itertools.groupby(sorted(set(map(frozenset, sets)), key=lambda s: (len(s), sorted(s))), key=len):
        out += [s for s in same if not any(t <= s for t in out)]
    return out
def clash(s, conflicts): return next((k for k in conflicts if k <= s), None)
def turned(l):
    """The same link read from the other end, where that gives a relation: A refutes B says also that B contradicts A."""
    t = {'equivalent': 'equivalent', 'contradicts': 'contradicts', 'refutes': 'contradicts'}.get(l.type)
    return Link(l.id, t, frozenset([l.target]), next(iter(l.sources)), l.assumptions, l.status, l.whole, l.evidence) if t else None
def rule(a, b):
    """Type of the composite of `a` then `b`, or None."""
    if a in GIVES and b in GIVES:
        if a == 'equivalent': return b
        return a if b == 'equivalent' else 'generalizes' if a == b == 'generalizes' else 'implies'
    if a in GIVES and b in AGAINST: return 'contradicts'   # the state of the new source is not known, so never "refutes"
    if a in AGAINST and b == 'equivalent': return 'contradicts'
    return 'uses' if a == b == 'uses' else None
def compose(a, b, clashes=lambda k: None, cond=()):
    """(status, link or None, reason). Status: valid, conditional, vacuous, undetermined, invalid, inapplicable.
    clashes: a set of assumptions -> a part of it that cannot hold together, or None. cond: the claims that carry a condition."""
    if a.target not in b.sources: return 'inapplicable', None, 'the first link does not end where the second begins'
    t = rule(a.type, b.type)
    if not t: return 'inapplicable', None, f'"{a.type}" then "{b.type}" gives nothing'
    if t != 'uses' and not (a.whole and b.whole): return 'inapplicable', None, 'a link that holds for a part of a statement does not compose'
    src = a.sources | (b.sources - {a.target})
    if b.target in src: return 'inapplicable', None, 'the path returns to its start'
    if len(src) > 1 and t != 'implies': t = 'implies' if t in GIVES else None
    if not t: return 'inapplicable', None, 'several claims jointly against one: that is no link between two claims, but the command label takes it into account'
    ends = src | {a.target, b.target} if t == 'equivalent' else b.sources if a.type in AGAINST else {l.target for l in (a, b) if l.type in GIVES}   # the claims that the two links show: each only under its own condition
    k = a.assumptions | b.assumptions | {'condition:' + x for x in ends if x in cond}; bad = 'invalid' in (a.status, b.status); sure = a.status == b.status == 'certified'
    l = Link(f'{a.id}*{b.id}', t, src, b.target, k, 'invalid' if bad else 'certified' if sure else 'candidate', a.whole and b.whole, f'composed from {a.id} and {b.id}')
    if bad: return 'invalid', None, 'one of the two links is invalid'
    n = clashes(k)
    if n is not None: return 'vacuous', None, f'the assumptions cannot hold together, conflict of order {len(n)}: ' + ', '.join(sorted(n))
    if not sure: return 'undetermined', l, 'one of the two links is only a candidate'
    return ('conditional' if k else 'valid'), l, 'holds under ' + (', '.join(sorted(k)) or 'no assumption')
def either(a, b, clashes=lambda k: None, cond=()):
    """What two links give together, in either order and read from whichever end fits."""
    R = [compose(x, y, clashes, cond) for p, q in ((a, b), (b, a)) for x in (p, turned(p)) if x for y in (q, turned(q)) if y]
    return next((r for r in R if r[0] != 'inapplicable'), R[0])
# --- labels: the smallest sets of assumptions that show a claim. Joint premises: unions. Other routes: more sets.
def no(x): return x[1] if isinstance(x, tuple) else ('not', x)   # "x is false", as something that can itself be shown
def join(labels):
    out = [frozenset()]
    for L in labels:
        if len(out) * len(L) > 500 * CAP: raise Refused('too many combinations of assumptions; restrict the question')
        out = smallest(x | y for x in out for y in L)
        if len(out) > CAP: raise Refused(f'more than {CAP} sets of assumptions; restrict the question')
    return out
def forward(steps, use, L, todo):
    """Least fixed point from L, so circles do not support themselves."""
    todo = collections.deque(todo); wait = set(todo)
    while todo:
        i = todo.popleft(); wait.discard(i); q, p, k = steps[i]
        got = smallest(L[q] + join([[frozenset(k)]] + [L[x] for x in p]))   # a premise without a label leaves nothing
        if len(got) > CAP: raise Refused(f'more than {CAP} sets of assumptions for {q or "a contradiction"}; restrict the question')
        if got != L[q]: L[q] = got; todo.extend(use[q] - wait); wait |= use[q]
    return L
def labels(steps):
    """steps: (conclusion, premises, assumptions); conclusion None: the premises and assumptions cannot all hold. Returns the labels and all smallest conflicts.
    Every step says "these together give that". For such rules nothing is missed: a conflict is what leads to a contradiction, and a claim is
    refuted by what leads to a contradiction once the claim is assumed."""
    use = collections.defaultdict(set); up = collections.defaultdict(set)
    for i, (q, p, _) in enumerate(steps):
        for x in p: use[x].add(i); up[q].add(x)
    F = forward(steps, use, collections.defaultdict(list), range(len(steps))); K = F[None]
    if frozenset() in K: raise Refused('the records contradict each other without any assumption')
    fine = lambda sets: [s for s in sets if clash(s, K) is None]
    L = collections.defaultdict(list, {x: fine(v) for x, v in F.items() if x is not None}); reach = set(); todo = [None]
    while todo: new = up[todo.pop()] - reach; reach |= new; todo += new   # only what leads to a contradiction can be refuted
    for x in reach:
        A = collections.defaultdict(list, F); A[x] = [frozenset()]; L[no(x)] = fine(forward(steps, use, A, use[x])[None])
    return L, K
def together(steps):
    """The test for compose: assume every name of a set, claims included, and see whether a contradiction follows from nothing else."""
    use = collections.defaultdict(set); [use[x].add(i) for i, (_, p, _) in enumerate(steps) for x in p]
    F = forward(steps, use, collections.defaultdict(list), range(len(steps))); known = {}
    def fails(k): return any(s <= k for s in forward(steps, use, collections.defaultdict(list, F | {x: [frozenset()] for x in k}), set().union(*(use[x] for x in k)))[None])
    def clashes(k):
        if k not in known:
            known[k] = k if k and fails(k) else None
            for x in sorted(k) if known[k] else (): known[k] = known[k] - {x} if fails(known[k] - {x}) else known[k]
        return known[k]
    return clashes
def state(shows, against): return 'contested' if shows and against else 'shown' if shows else 'refuted' if against else 'open'
def resilience(label, withdrawable=None):
    """Fewest assumptions whose withdrawal ends every recorded route, with one such set. No route: 0. A route that cannot be withdrawn: None."""
    if not label: return 0, frozenset()
    R = [s if withdrawable is None else s & withdrawable for s in label]
    if any(not r for r in R): return None, frozenset()
    pool = sorted(set().union(*R))
    if len(pool) > 24: raise Refused('more than 24 assumptions; restrict the question')
    for n in range(1, len(pool) + 1):
        for w in itertools.combinations(pool, n):
            if all(r & set(w) for r in R): return n, frozenset(w)
def floors(about):
    """about: entry -> what it is a statement about. Floor 0: objects. An entry about entries stands one above the highest of them. Using an entry raises nothing."""
    F = {}
    try:
        for x in graphlib.TopologicalSorter(about).static_order(): F[x] = 1 + max(F[y] for y in about[x]) if about.get(x) else 0
    except graphlib.CycleError as e: raise Refused(f'{e.args[1][0]} is, through others, a statement about itself')
    return F
def all_floors(claims, links, about):
    """A link is a statement about its two ends, whether or not anybody wrote that down."""
    A = {x: set(about.get(x, ())) for x in (*claims, *about)}
    for l in links: A[l.id] = set(l.sources) | {l.target} | set(about.get(l.id, ()))
    return floors(A)
# --- a project
def once(pairs):
    d = dict(pairs)
    if len(d) < len(pairs): raise Refused('links.json: a field stands twice: ' + ', '.join(sorted(k for k, n in collections.Counter(k for k, _ in pairs).items() if n > 1)))
    return d
def read(root=ROOT):
    f = root / 'links.json'
    if not f.exists(): raise Refused(f'there is no {f.name} in the project folder')
    try: d = json.loads(f.read_text(encoding='utf-8'), object_pairs_hook=once)
    except (ValueError, RecursionError) as e: raise Refused(f'links.json cannot be read: {e}')
    if not isinstance(d, dict) or set(d) - {'links', 'conflicts', 'about', 'background'}: raise Refused('links.json: only the fields links, conflicts, about and background are known')
    for k, t in (('links', list), ('conflicts', list), ('about', dict), ('background', list)):
        if not isinstance(d.get(k, t()), t): raise Refused(f'links.json: {k} has the wrong form')
    L = [make(x) for x in d.get('links', [])]
    if len({l.id for l in L}) < len(L): raise Refused('two links with one id')
    return L, [words(k, 'a conflict', 2) for k in d.get('conflicts', [])], {word(k, 'about'): words(v, f'about, {k}', 1) for k, v in d.get('about', {}).items()}, words(d.get('background', []), 'background')
def project(c, L, K=(), about=None, back=()):
    """Steps from the library's complete derivations, from certified links and from recorded conflicts. An axiom is an assumption. So is the condition
    of a claim, and a check without recorded premises, because it can itself be withdrawn. An assumption named like a claim is that claim."""
    import graph
    about = about or {}; rows = c.execute('SELECT id,state,condition FROM claim').fetchall(); claims = {i: s for i, s, _ in rows}; cond = {i: ('condition:' + i,) for i, _, k in rows if k}
    ids = {l.id for l in L}; steps = []
    def add(q, p, k): steps.append((q, tuple(dict.fromkeys((*p, *sorted(x for x in k if x in claims)))), tuple(sorted(x for x in k if x not in claims))))
    if ids & set(claims): raise Refused(f'a link and a claim with one name: {sorted(ids & set(claims))}')
    for l in L:
        for x in (*l.sources, l.target):
            if x not in claims: raise Refused(f'{l.id}: no such claim: {x}')
        for x in l.assumptions:
            if x.startswith(('condition:', 'check:')): raise Refused(f'{l.id}: names that begin with condition: or check: are given by the program: {x}')
    for x in {y for v in about.values() for y in v}:
        if x not in claims and x not in ids and x not in about: raise Refused(f'about: no such entry: {x}')
    steps += [(i, (), (i, *cond.get(i, ()))) for i, s in claims.items() if s == 'axiom']
    for i, q, k, comp, p in graph.load(c):
        if not comp or (claims.get(q) == 'axiom' and not p): continue   # the entry of the axiom itself
        if q is None and not p: raise Refused(f'derivation {i}: a contradiction without premises')
        add(q, p, (() if p and q else ('check:' + i,)) + (cond.get(q, ()) if q else tuple(y for x in p if claims[x] == 'refuted' for y in cond.get(x, ()))))
    for l in L:
        if l.status != 'certified' or not l.whole: continue
        S, k = tuple(l.sources), tuple(l.assumptions)
        if l.type in GIVES: add(l.target, S, k + cond.get(l.target, ()))
        if l.type == 'equivalent': add(S[0], (l.target,), k + cond.get(S[0], ()))
        if l.type in AGAINST: add(None, S + (l.target,), k)
    for k in K: add(None, (), k)
    names = {x for _, _, k in steps[:len(steps) - len(K)] for x in k} | {x for l in L for x in l.assumptions} | {i for i, s in claims.items() if s == 'axiom'}
    for x in {y for k in K for y in k} | set(back):
        if x not in names: raise Refused(f'no axiom, condition, check or link has the assumption {x!r}: a conflict or a background that names it would do nothing')
    for x in back:
        if claims.get(x, 'axiom') != 'axiom': raise Refused(f'background: {x} is a claim and no axiom; name the assumptions it rests on')
    low = collections.defaultdict(set); [low[x.casefold()].add(x) for x in names]
    for v in low.values():
        if len(v) > 1: print(f'NOTE: taken as different assumptions: {sorted(v)}', file=sys.stderr)
    return claims, steps, {i: k for i, _, k in rows if k}
def show(s, cond): return ', '.join(x + (f' ({cond[x[10:]]})' if x[:10] == 'condition:' and x[10:] in cond else '') for x in sorted(s)) or 'no assumption'
def main(a):
    L, K, about, back = read()
    if not (ROOT / 'library.db').exists(): raise Refused('there is no library.db in the project folder; run registry.py first')
    c = sqlite3.connect(ROOT / 'library.db'); claims, steps, cond = project(c, L, K, about, back); by = {l.id: l for l in L}
    S, every = labels(steps); clashes = together(steps)
    if a[:1] == ['compose'] and len(a) == 3:
        if a[1] not in by or a[2] not in by: print('no such link'); return 1
        s, l, why = either(by[a[1]], by[a[2]], clashes, cond); print(s + ': ' + why); l and print(' + '.join(sorted(l.sources)), l.type, l.target); return 0
    if a[:1] == ['label'] and len(a) == 2:
        if a[1] not in claims: print('no such claim:', a[1]); return 1
        P, N = S[a[1]], S[no(a[1])]; n, w = resilience(P, frozenset().union(*P) - back); print(state(P, N))
        for t, X in (('shown by', P), ('refuted by', N)): [print(' ', t, show(s, cond)) for s in X]
        print('resilience:', 'the support cannot be ended: a recorded route needs only background assumptions' if n is None else n, show(w, cond) if w else ''); print('Recorded routes only. A route that was not found is not a route that does not exist.'); return 0
    if a != ['audit']: print(__doc__); return 2
    n = collections.Counter((l.status, l.type) for l in L); print('links:', len(L)); [print('  ', s, t, k) for (s, t), k in sorted(n.items())]
    m = collections.Counter(either(x, y, clashes, cond)[0] for x, y in itertools.combinations(L, 2) if ({x.target} | x.sources) & ({y.target} | y.sources)); print('pairs of links that touch:', dict(sorted(m.items())))
    print('conflicts by order:', dict(sorted(collections.Counter(map(len, every)).items())), '| recorded:', len(K)); print('contested claims:', sorted(x for x in claims if S[x] and S[no(x)]))
    print('refutes, but the source is not shown (read as contradicts):', sorted(l.id for l in L if l.type == 'refutes' and not S[next(iter(l.sources))]))
    print('floors:', dict(sorted(collections.Counter(all_floors(claims, L, about).values()).items()))); return 0
if __name__ == '__main__':
    try: sys.exit(main(sys.argv[1:]))
    except (Refused, sqlite3.Error) as e: print('REFUSED:', e); sys.exit(4)
