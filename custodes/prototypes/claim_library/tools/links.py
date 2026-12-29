"""Typed links between claims: which may be composed, under which assumptions, and how firmly a claim stands.
    python tools/links.py audit | label <claim> | compose <link> <link>
The links stand in links.json beside papers.toml. README.md gives its form; ARCHITECTURE.md gives the reasons."""
import collections, itertools, json, os, pathlib, sqlite3, sys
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
    """`sources` jointly stand in relation `type` to `target`. Several sources are needed together and are never split into pairs."""
    id: str; type: str; sources: frozenset; target: str; assumptions: frozenset = frozenset(); status: str = 'candidate'; whole: bool = True; evidence: str = ''
def make(d):
    known = {'id', 'type', 'from', 'to', 'assumptions', 'status', 'whole', 'evidence'}
    if set(d) - known: raise Refused(f"{d.get('id')}: unknown field {sorted(set(d) - known)}")
    for k in ('id', 'type', 'from', 'to'):
        if not d.get(k): raise Refused(f"{d.get('id')}: {k} is missing")
    for k in ('from', 'assumptions'):
        if not isinstance(d.get(k, []), list): raise Refused(f"{d['id']}: {k} has to be a list")
    l = Link(d['id'], d['type'], frozenset(d['from']), d['to'], frozenset(d.get('assumptions', [])), d.get('status', 'candidate'), d.get('whole', True), d.get('evidence', ''))
    if l.type not in TYPES: raise Refused(f'{l.id}: unknown type {l.type}')
    if l.status not in STATUS: raise Refused(f'{l.id}: unknown status {l.status}')
    if not isinstance(l.whole, bool): raise Refused(f'{l.id}: whole has to be true or false')
    if len(l.sources) > 1 and l.type not in ('implies', 'uses'): raise Refused(f'{l.id}: only "implies" and "uses" may have several sources')
    if l.target in l.sources: raise Refused(f'{l.id}: a link from a claim to itself')
    if l.status == 'certified' and not l.evidence.strip(): raise Refused(f'{l.id}: certified without evidence')
    return l
def smallest(sets):
    """Only the sets that contain no other."""
    out = []
    for s in sorted(set(map(frozenset, sets)), key=lambda s: (len(s), sorted(s))):
        if not any(t <= s for t in out): out.append(s)
    return out
def clash(s, conflicts): return next((k for k in conflicts if k <= s), None)
def turned(l):
    """The same link read from the other end, where the relation has two equal ends."""
    return Link(l.id, l.type, frozenset([l.target]), next(iter(l.sources)), l.assumptions, l.status, l.whole, l.evidence) if l.type in ('equivalent', 'contradicts') else None
def rule(a, b):
    """Type of the composite of `a` then `b`, or None."""
    if a in GIVES and b in GIVES:
        if a == 'equivalent': return b
        return a if b == 'equivalent' else 'generalizes' if a == b == 'generalizes' else 'implies'
    if a in GIVES and b in AGAINST: return 'contradicts'   # the state of the new source is not known, so never "refutes"
    if a in AGAINST and b == 'equivalent': return 'contradicts'
    return 'uses' if a == b == 'uses' else None
def compose(a, b, conflicts=()):
    """(status, link or None, reason). Status: valid, conditional, vacuous, undetermined, invalid, inapplicable."""
    if a.target not in b.sources: return 'inapplicable', None, 'the first link does not end where the second begins'
    t = rule(a.type, b.type)
    if not t: return 'inapplicable', None, f'"{a.type}" then "{b.type}" gives nothing'
    if t != 'uses' and not (a.whole and b.whole): return 'inapplicable', None, 'a link that holds for a part of a statement does not compose'
    src = a.sources | (b.sources - {a.target})
    if b.target in src: return 'inapplicable', None, 'the path returns to its start'
    if len(src) > 1 and t not in ('implies', 'uses'): t = 'implies' if t in GIVES else None
    if not t: return 'inapplicable', None, 'several sources jointly against one claim: enter it as a conflict'
    k = a.assumptions | b.assumptions; bad = 'invalid' in (a.status, b.status); sure = a.status == b.status == 'certified'
    l = Link(f'{a.id}*{b.id}', t, src, b.target, k, 'invalid' if bad else 'certified' if sure else 'candidate', a.whole and b.whole, f'composed from {a.id} and {b.id}')
    if bad: return 'invalid', None, 'one of the two links is invalid'
    n = clash(k, conflicts)
    if n is not None: return 'vacuous', None, f'the assumptions cannot hold together, conflict of order {len(n)}: ' + ', '.join(sorted(n))
    if not sure: return 'undetermined', l, 'one of the two links is only a candidate'
    return ('conditional' if k else 'valid'), l, 'holds under ' + (', '.join(sorted(k)) or 'no assumption')
def either(a, b, conflicts=()):
    """compose, reading relations with two equal ends from whichever end fits."""
    R = [compose(x, y, conflicts) for x in (a, turned(a)) if x for y in (b, turned(b)) if y]
    return next((r for r in R if r[0] != 'inapplicable'), R[0])
# --- labels: the smallest sets of assumptions that show a claim. Joint premises: unions. Other routes: more sets.
def join(labels, conflicts):
    out = [frozenset()]
    for L in labels:
        out = [s for s in smallest(x | y for x in out for y in L) if clash(s, conflicts) is None]
        if len(out) > CAP: raise Refused(f'more than {CAP} sets of assumptions; restrict the question')
    return out
def labels(steps, conflicts=()):
    """steps: (target, premises, assumptions). Least fixed point, so circles do not support themselves."""
    conflicts = smallest(conflicts); L = collections.defaultdict(list); use = collections.defaultdict(set)
    if frozenset() in conflicts: raise Refused('an empty conflict')
    for i, (_, p, _) in enumerate(steps):
        for x in p: use[x].add(i)
    todo = collections.deque(range(len(steps)))
    while todo:
        q, p, k = steps[todo.popleft()]
        new = join([[frozenset(k)]] + [L[x] for x in p], conflicts)   # a premise without a label leaves nothing
        got = smallest(L[q] + new)
        if len(got) > CAP: raise Refused(f'{q}: more than {CAP} sets of assumptions; restrict the question')
        if got != L[q]: L[q] = got; todo.extend(use[q])
    return L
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
    F = {}; busy = set()
    def f(x):
        if x in F: return F[x]
        if x in busy: raise Refused(f'{x} is, through others, a statement about itself')
        busy.add(x); F[x] = 1 + max(map(f, about[x])) if about.get(x) else 0; busy.discard(x); return F[x]
    for x in about: f(x)
    return F
# --- a project
def read(root=ROOT):
    d = json.loads((root / 'links.json').read_text(encoding='utf-8')); L = [make(x) for x in d.get('links', [])]
    if len({l.id for l in L}) < len(L): raise Refused('two links with one id')
    K = [frozenset(k) for k in d.get('conflicts', [])]
    if any(len(k) < 2 for k in K): raise Refused('a conflict needs two or more assumptions')
    return L, smallest(K), {k: list(v) for k, v in d.get('about', {}).items()}, frozenset(d.get('background', []))
def project(c, L):
    """Steps from the library's complete derivations and from certified links. An axiom is an assumption; a check without recorded premises can itself be withdrawn."""
    import graph
    claims = {i: s for i, s in c.execute('SELECT id,state FROM claim')}; D = graph.load(c); steps = [(i, (), (i,)) for i, s in claims.items() if s == 'axiom']
    for l in L:
        for x in (*l.sources, l.target):
            if x not in claims: raise Refused(f'{l.id}: no such claim: {x}')
    steps += [(q, tuple(p), () if p else ('check:' + i,)) for i, q, k, comp, p in D if q and comp and claims[q] != 'axiom']
    both = [m for l in L if l.status == 'certified' and l.whole for m in (l, turned(l)) if m]
    steps += [(l.target, tuple(l.sources), tuple(l.assumptions)) for l in both if l.type in GIVES]
    against = [(l.target, tuple(l.sources), tuple(l.assumptions)) for l in both if l.type in AGAINST]
    against += [(next(iter(p)), (), ('check:' + i,)) for i, q, k, comp, p in D if k == 'refutation' and len(p) == 1]
    return claims, steps, against
def judge(steps, against, conflicts):
    S = labels(steps, conflicts); N = collections.defaultdict(list)
    for q, p, k in against: N[q] = smallest(N[q] + join([[frozenset(k)]] + [S[x] for x in p], conflicts))
    return S, N
def main(a):
    L, K, about, back = read(); c = sqlite3.connect(ROOT / 'library.db'); claims, steps, against = project(c, L); by = {l.id: l for l in L}
    if a[:1] == ['compose'] and len(a) == 3:
        if a[1] not in by or a[2] not in by: print('no such link'); return 1
        s, l, why = either(by[a[1]], by[a[2]], K); print(s + ': ' + why); l and print(' + '.join(sorted(l.sources)), l.type, l.target); return 0
    S, N = judge(steps, against, K)
    if a[:1] == ['label'] and len(a) == 2:
        if a[1] not in claims: print('no such claim:', a[1]); return 1
        n, w = resilience(S[a[1]], frozenset().union(*S[a[1]]) - back); print(state(S[a[1]], N[a[1]]))
        for t, X in (('shown by', S), ('refuted by', N)): [print(' ', t, ', '.join(sorted(s)) or 'no assumption') for s in X[a[1]]]
        print('resilience:', 'no recorded route can be withdrawn completely' if n is None else n, ', '.join(sorted(w))); print('Recorded routes only. A route that was not found is not a route that does not exist.'); return 0
    if a != ['audit']: print(__doc__); return 2
    n = collections.Counter((l.status, l.type) for l in L); print('links:', len(L)); [print('  ', s, t, k) for (s, t), k in sorted(n.items())]
    m = collections.Counter(either(x, y, K)[0] for x, y in itertools.permutations(L, 2) if {x.target, *(x.sources if turned(x) else ())} & {*y.sources, *((y.target,) if turned(y) else ())}); print('two-step paths:', dict(sorted(m.items())))
    print('conflicts by order:', dict(sorted(collections.Counter(map(len, K)).items()))); print('contested claims:', sorted(x for x in claims if S[x] and N[x]))
    F = floors(about); print('floors:', dict(sorted(collections.Counter([F.get(x, 0) for x in set(claims) | set(by) | set(about)]).items()))); return 0
if __name__ == '__main__':
    try: sys.exit(main(sys.argv[1:]))
    except Refused as e: print('REFUSED:', e); sys.exit(4)
