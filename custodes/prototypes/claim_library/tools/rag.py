"""Ask the registry. Only verified claims are answers; dead ideas are reported beside them.
    python tools/rag.py "question"      python tools/rag.py --json "question"
Updating: before every question the sources are compared with the last import; what changed is imported and re-embedded, nothing else.
Adaptive: a name, id or DOI goes to exact lookup; other questions to word search and meaning search together; a weak best match is not answered."""
import hashlib, json, os, pathlib, re, sqlite3, sys, tomllib
ROOT = pathlib.Path(os.environ.get('REGISTRY_ROOT') or pathlib.Path(__file__).resolve().parent.parent)
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import graph
MODEL = 'BAAI/bge-small-en-v1.5'; ASK = 'Represent this sentence for searching relevant passages: '
FLOOR, WEAK, DEAD_FLOOR = .66, .60, .70  # measured: real and unrelated questions overlap from .61 to .65, so that band is shown apart and is no answer
_m = None
def embed(texts, query=False):
    global _m
    if _m is None:
        from fastembed import TextEmbedding
        _m = TextEmbedding(model_name=MODEL, cache_dir=os.path.expanduser(tomllib.loads((ROOT / 'papers.toml').read_text(encoding='utf-8')).get('model_cache', '~/.cache/claim-library/model')), threads=8)
    v = np.array(list(_m.embed([(ASK if query else '') + t for t in texts])), dtype=np.float32); return v / np.linalg.norm(v, axis=1, keepdims=True)
def readable(s):
    s = re.sub(r'\\(?:d?frac)\{([^{}]*)\}\{([^{}]*)\}', r'\1/\2', s); s = re.sub(r'\\(left|right|big|Big|mathcal|mathbf|mathrm|operatorname|quad|qquad|text|,|;|!)', ' ', s); return re.sub(r'\s+', ' ', re.sub(r'[{}$\\]', ' ', s)).strip()
def index():
    """Bring index.db in line with library.db. Only new or changed texts are embedded."""
    lib = sqlite3.connect(ROOT / 'library.db'); ix = sqlite3.connect(ROOT / 'index.db')
    ix.executescript('CREATE TABLE IF NOT EXISTS item(id TEXT PRIMARY KEY, kind TEXT, hash TEXT, body TEXT, vec BLOB); CREATE VIRTUAL TABLE IF NOT EXISTS word USING fts5(id UNINDEXED, body, tokenize="porter unicode61");')
    want = {}
    for i, t, s, st, cond, place, paper in lib.execute("SELECT c.id,c.title,c.statement,c.state,c.condition,c.place,p.title FROM claim c JOIN paper p ON p.id=c.paper WHERE c.state NOT IN('refuted','axiom')"):
        want[i] = ('claim' if st.startswith('verified') else 'unverified', readable(f"{t or ''} {place or ''}. {re.sub('_', ' ', t or '')} {s} {cond or ''}"))
    for i, a, b in lib.execute('SELECT id,idea,cause FROM corpse'): want[i] = ('corpse', readable(f'{a}. {b}'))
    have = dict(ix.execute('SELECT id,hash FROM item')); H = {i: hashlib.sha256((k + b).encode()).hexdigest() for i, (k, b) in want.items()}
    new = [i for i in want if have.get(i) != H[i]]; gone = [i for i in have if i not in want]
    vec = embed([want[i][1][:1800] for i in new]) if new else []
    for i in new + gone: ix.execute('DELETE FROM item WHERE id=?', (i,)); ix.execute('DELETE FROM word WHERE id=?', (i,))
    for i, v in zip(new, vec): ix.execute('INSERT INTO item VALUES(?,?,?,?,?)', (i, want[i][0], H[i], want[i][1], v.tobytes())); ix.execute('INSERT INTO word VALUES(?,?)', (i, want[i][1]))
    ix.commit(); return len(new), len(gone)
def stamp():
    import registry
    conf = tomllib.loads((ROOT / 'papers.toml').read_text(encoding='utf-8')); fs = [ROOT / 'papers.toml', *sorted((ROOT / 'data').glob('*'))] + [registry.path(s) for p in conf['paper'] for s in [p.get('source'), p.get('claims'), (p['source_dir'] + '/SHA256SUMS') if 'source_dir' in p else None, *p.get('extra', {}).values()] if s] + [registry.path(s) for s in getattr(registry.project(), 'WATCH', [])] + sorted((ROOT / 'project').glob('*.py')) + sorted(pathlib.Path(__file__).resolve().parent.glob('*'))
    return hashlib.sha256(json.dumps([(str(f), f.stat().st_mtime_ns, f.stat().st_size) for f in fs if f.is_file()]).encode()).hexdigest()
def refresh():
    import registry
    s = ROOT / '.stamp'
    if not (ROOT / 'library.db').exists() or not s.exists() or s.read_text() != stamp():
        import contextlib
        with contextlib.redirect_stdout(sys.stderr): rc = registry.main()
        if rc: return 'the update was refused, the last accepted state is used'
        s.write_text(stamp())
    index()
def ask(q, k=5):
    warn = refresh(); lib = sqlite3.connect(ROOT / 'library.db'); lib.row_factory = sqlite3.Row; ix = sqlite3.connect(ROOT / 'index.db')
    ok = graph.stands(graph.load(sqlite3.connect(ROOT / 'library.db'))); out = dict(route='', answers=[], dead=[], unverified=[], note=warn)
    def card(i, score):
        r = lib.execute('SELECT c.*,p.title AS paper_title,p.level,(SELECT current FROM edition e WHERE e.sha256=c.edition AND e.paper=c.paper) AS cur FROM claim c JOIN paper p ON p.id=c.paper WHERE c.id=?', (i,)).fetchone()
        return dict(id=i, paper=r['paper_title'], paper_level=r['level'], place=r['place'], title=r['title'], statement=r['statement'], state=r['state'], condition=r['condition'], method=r['method'], evidence=r['evidence'], only_in_text=r['only_in_text'], checked_in_current_edition=bool(r['cur']), score=score)
    for t in re.findall(r"[\w./'-]{4,}", q):
        t = t.strip(".'")
        if re.search(r'[._/\d]|[a-z][A-Z]', t):
            out['answers'] += [card(r['id'], 1.0) for r in lib.execute("SELECT id FROM claim WHERE state LIKE 'verified%' AND (id=? OR instr(', '||lean||',', ', '||?||',') OR instr(', '||lean||',', '.'||?||','))", (t, t, t)) if r['id'] in ok]
            out['dead'] += [dict(r) for r in lib.execute('SELECT * FROM corpse WHERE id=?', (t,))]
            out['sources'] = out.get('sources', []) + [dict(r) for r in lib.execute('SELECT * FROM source WHERE doi=lower(?) OR id=?', (t, t))]
    if out['answers'] or out['dead'] or out.get('sources'): out['route'] = 'exact'; out['answers'] = out['answers'][:max(k, 10)]; return out
    rows = ix.execute('SELECT id,kind,vec FROM item').fetchall(); V = np.stack([np.frombuffer(r[2], np.float32) for r in rows]); sim = V @ embed([q], True)[0]
    S = {r[0]: float(s) for r, s in zip(rows, sim)}; kind = {r[0]: r[1] for r in rows}
    terms = [w for w in re.findall(r'\w+', q) if len(w) > 2]; bm = [r[0] for r in ix.execute('SELECT id FROM word WHERE word MATCH ? ORDER BY bm25(word) LIMIT 60', (' OR '.join(f'"{w}"' for w in terms),))] if terms else []
    def rank(kd):
        a = [i for i in sorted(S, key=S.get, reverse=True) if kind[i] == kd and (kd != 'claim' or i in ok)][:60]; b = [i for i in bm if kind[i] == kd and (kd != 'claim' or i in ok)]
        f = {}
        for L in (a, b):
            for n, i in enumerate(L): f[i] = f.get(i, 0) + 1 / (30 + n)
        return sorted(f, key=f.get, reverse=True)
    out['route'] = 'word and meaning'; best = max((s for i, s in S.items() if kind[i] == 'claim'), default=0)
    if best >= FLOOR: out['answers'] = [card(i, round(S[i], 3)) for i in rank('claim')[:k]]
    else:
        out['note'] = f'no verified answer (best match {best:.2f}, needed {FLOOR})'
        out['weak'] = [card(i, round(S[i], 3)) for i in rank('claim')[:3] if S[i] >= WEAK - .04] if best >= WEAK else []
    out['dead'] = [dict(lib.execute('SELECT * FROM corpse WHERE id=?', (i,)).fetchone(), score=round(S[i], 3)) for i in rank('corpse')[:3] if S[i] >= DEAD_FLOOR]
    out['unverified'] = [card(i, round(S[i], 3)) for i in rank('unverified')[:2] if S[i] >= DEAD_FLOOR]
    return out
def show(r):
    cut = lambda s, n=420: s if len(s) <= n else s[:n] + ' ...'
    if r['note']: print(r['note'])
    for a in r['answers']:
        print(f"\n[{a['state']}, {a['method']}] {a['paper']}, {a['place']}{' - ' + a['title'] if a['title'] else ''}  ({a['id']}, {a['score']})\n  {cut(a['statement'])}")
        for k, t in (('condition', 'only under'), ('only_in_text', 'not covered by Lean')):
            if a[k]: print(f'  {t}: {cut(a[k])}')
        if not a['checked_in_current_edition']: print('  checked in an earlier edition; the current draft may have changed')
    for a in r.get('weak', []): print(f"\nWEAK MATCH, may be unrelated ({a['score']}) {a['id']}: {cut(a['statement'], 200)}")
    for d in r['dead']: print(f"\nDEAD {d['id']}: {cut(d['idea'])}\n  cause: {cut(d['cause'])}\n  {d['source']}")
    for a in r['unverified']: print(f"\nNOT VERIFIED ({a['state']}) {a['id']}: {cut(a['statement'], 200)}")
    for s in r.get('sources', []): print(f"\nSOURCE [{s['status']}] {s['reference']}\n  establishes: {s['establishes']}\n  we infer: {s['we_infer'] or 'not separated yet'}")
if __name__ == '__main__':
    a = [x for x in sys.argv[1:] if x != '--json']; r = ask(' '.join(a)); print(json.dumps(r, indent=1, ensure_ascii=False)) if '--json' in sys.argv else show(r)
