"""Update library.db from its sources. Rows are added or changed in place and every change is written to the history.
Nothing is deleted. The column source.we_infer is written by people and never touched here."""
import datetime, hashlib, json, lzma, os, pathlib, re, shutil, sqlite3, subprocess, sys, tomllib, types, unicodedata, zipfile
ROOT = pathlib.Path(os.environ.get('REGISTRY_ROOT') or pathlib.Path(__file__).resolve().parent.parent)
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
HOME = os.path.expanduser('~')
def setting(name, default):
    f = ROOT / 'papers.toml'; return tomllib.loads(f.read_text(encoding='utf-8')).get(name, default) if f.exists() else default
def path(s): return pathlib.Path(s.replace('$P', os.environ.get('CLAIMS_WORK') or setting('work', str(ROOT))).replace('$U', os.environ.get('CLAIMS_UPLOADS', '')).replace('~', HOME))
def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()
class Refused(Exception): pass
def project():
    """What only this project knows: how its papers are numbered, where its dead ideas are written, its topics. All parts are optional."""
    f = ROOT / 'project/readers.py'
    if not f.exists(): return types.SimpleNamespace()
    m = types.ModuleType('project_readers'); m.registry = sys.modules[__name__]; exec(compile(f.read_text(encoding='utf-8'), str(f), 'exec'), m.__dict__); return m
def read_json(name, default): return json.loads((ROOT / 'data' / name).read_text(encoding='utf-8')) if (ROOT / 'data' / name).exists() else default

# ---------- certified gate ----------
def signature(folder, rec, keys):
    data = lzma.open(folder / f'certificates/{rec}.jsonl.xz').read()
    r = subprocess.run(['ssh-keygen', '-Y', 'verify', '-f', str(keys), '-I', 'battery@custodes', '-n', 'custodes.declcert/1', '-s', str(folder / f'certificates/{rec}.jsonl.sig')], input=data, capture_output=True)
    if r.returncode: raise Refused(f'{folder.name}: signature of {rec} does not verify')
    names, head = {}, None
    for l in data.splitlines():
        d = json.loads(l)
        if 'decl_count' in d: head = d
        elif 'name' in d: names['.'.join(map(str, d['name']))] = (d['key'], d.get('deps', []), d['kind'])
    if not head or head['leanchecker'] != 'PASS' or head['nanoda'] != 'PASS': raise Refused(f'{folder.name}: {rec} was not accepted by both kernels')
    return head, names, hashlib.sha256(data).hexdigest()
def certify(folder, keys):
    """The end-to-end gate. Returns the signed records, or raises Refused."""
    if not (folder / 'certificates').is_dir() or not (folder / 'SHA256SUMS').exists(): raise Refused(f'{folder.name}: no signed certificates')
    listed = {}
    for l in (folder / 'SHA256SUMS').read_text().split('\n'):
        if l.strip(): h, n = l.split(maxsplit=1); listed[n.strip().lstrip('*').removeprefix('./')] = h
    for n, h in listed.items():
        if not (folder / n).exists() or sha(folder / n) != h: raise Refused(f'{folder.name}: {n} differs from SHA256SUMS')
    if not any(n.endswith('.pdf') for n in listed): raise Refused(f'{folder.name}: the paper itself is not in SHA256SUMS')
    z = zipfile.ZipFile(next(folder.glob('*_lean.zip'))); out = {}
    found = sorted(f.name.removesuffix('.jsonl.xz') for f in (folder / 'certificates').glob('*.jsonl.xz'))
    if not found: raise Refused(f'{folder.name}: no signed record')
    for rec, reg in ((n, n + '/registry.toml') for n in found):
        head, names, h = signature(folder, rec, keys)
        reg = tomllib.loads(z.read(reg).decode())['entry']
        miss = [e['decl'] for e in reg if e['decl'] not in names]
        if miss: raise Refused(f'{folder.name}: not in the signed record {rec}: {miss[:3]}')
        for g in ('g1', 'g2', 'g3', 'g4', 'g7'):
            if not re.search(r'^GATE G\d PASS findings=0', (folder / f'certificates/{rec}_{g}.txt').read_text(), re.M): raise Refused(f'{folder.name}: check {g} of {rec} is not a pass')
        out[rec] = dict(head=head, reg=reg, sha=h, names=names)
    return out

# ---------- reading the sources ----------
def fold(s):
    s = re.sub(r"\\[\"'`^~=.uvHckr]\s*\{?\\?([A-Za-z])\}?", r'\1', s).replace('\\o', 'o').replace('\\ss', 'ss')
    s = re.sub(r'<[^>]+>', ' ', s); return ''.join(c for c in unicodedata.normalize('NFKD', s) if not unicodedata.combining(c)).lower().replace('ø', 'o').replace('ß', 'ss').replace('ł', 'l')
def words(s): return [w for w in re.findall(r'[a-z0-9\ufffd]+', re.sub(r'\$[^$]*\$', ' ', fold(s))) if len(w) > 3 and '\ufffd' not in w]
def identity(ref, r):
    """Do title, author and year of the registry agree with the reference as printed? Returns the list of disagreements."""
    bad = []; w = set(words(ref)); f = fold(ref)
    t = words(r.get('title', ''))
    head = words(re.split(r'[:.]|, ', r.get('title', ''))[0]) or t; good = lambda q: not q or sum(x in w for x in q) / len(q) >= .6
    if t and not good(t) and not good(t[:4]) and not good(head): bad.append('title')
    au = [fold(a) for a in r.get('authors', []) if a]
    if au and not any(a in f or a.split()[-1] in f for a in au[:4]): bad.append('author')
    ys = [int(y) for y in re.findall(r'\b(1[6-9]\d\d|20[0-3]\d)\b', ref)]
    if ys and r.get('years') and not any(abs(a - b) <= 1 for a in ys for b in r['years'] if b): bad.append('year')
    if r.get('retracted'): bad.append('RETRACTED')
    return bad
def topic(s, T=[]):
    s = fold(s)
    if not T: T.append(getattr(project(), 'TOPICS', []))
    return next((t for t, p in T[0] if re.search(p, s)), 'Other')

# ---------- writing ----------
class Registry:
    def __init__(self, db):
        self.c = sqlite3.connect(db); self.c.execute('PRAGMA foreign_keys=ON')
        if not self.c.execute("SELECT 1 FROM sqlite_master WHERE name='paper'").fetchone(): self.c.executescript((pathlib.Path(__file__).resolve().parent / 'schema.sql').read_text())
        self.now = datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'); self.count = {}
    def log(self, reg, item, what): self.c.execute('INSERT INTO event(at,registry,item,what) VALUES(?,?,?,?)', (self.now, reg, item, what)); self.count[reg] = self.count.get(reg, 0) + 1
    def put(self, t, key, **v):
        cur = self.c.execute(f"SELECT {','.join(v)} FROM {t} WHERE {key}=?", (v[key],)).fetchone()
        if cur is None:
            self.c.execute(f"INSERT INTO {t}({','.join(v)}) VALUES({','.join('?' * len(v))})", list(v.values())); self.log(t, v[key], 'added' + (f": {v['state']}" if 'state' in v else ''))
        else:
            ch = [k for k, a in zip(v, cur) if a != v[k]]
            if ch:
                self.c.execute(f"UPDATE {t} SET {','.join(k + '=?' for k in ch)} WHERE {key}=?", [v[k] for k in ch] + [v[key]])
                self.log(t, v[key], 'changed: ' + '; '.join(f'{k} from {str(cur[list(v).index(k)])[:60]}' if k in ('state', 'level', 'sha256', 'status') else k for k in ch))
def update(db, conf):
    R = Registry(db); keys = ROOT / 'keys/allowed_signers'; zen = read_json('zenodo.json', {}); own = project(); numbered = getattr(own, 'numbered', lambda f: [])
    signed = {}
    for p in conf['paper']:
        f = ROOT / ('certified' if p['level'] == 'certified' else 'drafts') / p['id']; f.mkdir(parents=True, exist_ok=True)
        if 'source_dir' in p and (s := path(p['source_dir'])).is_dir(): shutil.copytree(s, f, dirs_exist_ok=True)
        for src, dst in [(p.get('source'), p['file'])] + [(b, a) for a, b in p.get('extra', {}).items()]:
            if src and path(src).is_file() and not ((f / dst).exists() and sha(f / dst) == sha(path(src))): shutil.copyfile(path(src), f / dst)
        eds = [(sha(f / p['file']), 'current', p['file'], 1)]
        for name, src in p.get('older', []):
            q = path(src); dst = 'older_' + re.sub(r'\W+', '_', name).strip('_') + '.pdf'
            if q.is_file() and not (f / dst).exists(): shutil.copyfile(q, f / dst)
            eds.append((sha(f / dst), name, dst, 0))
        if p['level'] == 'certified': signed[p['id']] = certify(f, keys)
        R.put('paper', 'id', id=p['id'], title=p['title'], level=p['level'], state=p['state'], folder=str(f.relative_to(ROOT)), file=p['file'], sha256=eds[0][0], note=p.get('note'))
        R.c.execute('UPDATE edition SET current=0 WHERE paper=? AND sha256<>?', (p['id'], eds[0][0]))
        for h, name, file, cur in eds: R.c.execute('INSERT INTO edition VALUES(?,?,?,?,?) ON CONFLICT(sha256,paper) DO UPDATE SET name=excluded.name,file=excluded.file,current=excluded.current', (h, p['id'], name, file, cur))
    for d in conf.get('doi', []):
        z = zen.get(d['doi'].split('.')[-1], {}); R.put('paper_doi', 'doi', doi=d['doi'], paper=d.get('paper'), concept_doi=z.get('concept'), state=d['state'], date=z.get('date'), version=z.get('version'), file=z.get('file'), md5=z.get('md5'), note=d.get('note'))
    link = lambda c, k: R.c.execute('INSERT OR IGNORE INTO claim_certificate VALUES(?,?)', (c, k))
    unresolved = []
    for pid, recs in signed.items():
        f = ROOT / 'certified' / pid; tag = {}; ed = sha(f / next(p['file'] for p in conf['paper'] if p['id'] == pid))
        for rec, r in recs.items():
            k = f'{pid}/{rec}'; h = r['head']
            R.put('certificate', 'id', id=k, kind='signed', subject=pid, declarations=h['decl_count'], names=len(r['reg']), checks='G1 source text, G2 axioms, G3 replay (Lean kernel and nanoda), G4 names, G7 versions: pass', signature='battery@custodes, verified', sha256=r['sha'], date=h['date'], scope='Covers the Lean statements. That a statement says what the text says was compared by readers.')
            for e in r['reg']:
                i = f"{pid}/lean/{e['tag']}"; tag[e['tag']] = i
                R.put('claim', 'id', id=i, paper=pid, edition=ed, place=e['module'], title=e['tag'], statement=e['statement'], state='verified', method='signed Lean', evidence=f'signed record {rec}', lean=e['decl'], only_in_text=None, condition=None); link(i, k)
        for n in numbered(f):
            hit = []
            for x in n['names']:
                m = [t for t in tag if t == x or t.endswith('.' + x)]
                (hit.extend(m) if m else unresolved.append((n['n'], x)))
            i = f"{pid}/{n['kind']}-{n['n']}"
            if not hit: unresolved.append((n['n'], 'NO NAME')); continue
            R.put('claim', 'id', id=i, paper=pid, edition=ed, place=f"{n['kind'].capitalize()} {n['n']}", title=n['title'], statement=n['text'], state='verified', method='signed Lean', evidence=f"fingerprint {n['fp']}" + (f"; Lean covers: {n['cover'][0]}" if n['cover'] else ''), lean=', '.join(sorted(set(hit))), only_in_text=n['cover'][1] if n['cover'] and n['cover'][1] != 'nothing' else None, condition=None)
            for t in hit: link(i, pid + '/' + next(k for k, r in recs.items() if any(e['tag'] == t for e in r['reg'])))
    odd = []
    for p in conf['paper']:
        (ROOT / 'data').mkdir(exist_ok=True); snap = ROOT / f"data/claims_{p['id']}.json"
        if 'claims' not in p: continue
        if path(p['claims']).is_file(): shutil.copyfile(path(p['claims']), snap)
        d = json.loads(snap.read_text(encoding='utf-8')); cl = d['claims'] if isinstance(d, dict) else d
        ed = R.c.execute("SELECT sha256 FROM edition WHERE paper=? AND (name LIKE '%published%' OR (current=1 AND NOT EXISTS(SELECT 1 FROM edition e WHERE e.paper=edition.paper AND e.name LIKE '%published%')))", (p['id'],)).fetchone()[0]
        if isinstance(d, dict) and d.get('sha256') and d['sha256'] != ed: raise Refused(f"{p['id']}: the claims were checked in another edition than the one filed")
        k = p['id'] + '/review'
        R.put('certificate', 'id', id=k, kind='review', subject=p['id'], declarations=None, names=len(cl), checks='claim by claim: Lean proof, exact or numeric check, or certificate', signature='none', sha256=sha(snap), date=p.get('review_date'), scope='Machine review, Lean axioms within the three standard ones, not signed. Physical readings are outside it.')
        for c in cl:
            v = c['verdict']; ev = c.get('evidence') or c.get('check') or ''; note = c.get('note') or ''
            st = 'verified with condition' if v.startswith('verified with') else v
            cond = None
            if st == 'verified with condition': cond = (v.split(':', 1)[1].strip() if ':' in v else v[v.find('('):].strip('()') if '(' in v else '') or note or ev
            me = {'lean': 'review Lean', 'numeric': 'numeric', 'cert': 'certificate'}.get(c['kind'], 'none')
            if st.startswith('verified') and me == 'none': me = 'review Lean' if re.search(r'\blean\b', ev, re.I) else 'numeric' if re.search('numeric|sympy|exact|exhaust|sage|z3', ev, re.I) else 'proof read'; odd.append((p['id'], c['id'], me, ev[:90]))
            if not st.startswith('verified') and st != 'refuted': me = 'none'
            i = f"{p['id']}/{c['id']}"; names = c.get('lean_tags') or c.get('tags') or []
            R.put('claim', 'id', id=i, paper=p['id'], edition=ed, place=f"p. {c.get('page')}, {c.get('section') or c.get('ref') or c.get('where') or ''}", title=None, statement=c['statement'], state=st, condition=cond, method=me, evidence=(ev + ('; note: ' + note if note else '')).strip('; '), lean=', '.join(names) if isinstance(names, list) else names, only_in_text=None)
            if me != 'none': link(i, k)
            if st == 'refuted': R.put('corpse', 'id', id='R-' + i, idea=c['statement'], cause=note or ev, scope='as printed in the edition checked; the corrected statement may hold', standing='refuted in the machine review; ' + ev[:200], source=f"{p['id']}, p. {c.get('page')}", claim=i)
    import graph
    if hasattr(own, 'claims'): own.claims(R, conf)
    graph.derivations(R, signed, {pid: list(numbered(ROOT / 'certified' / pid)) for pid in signed})
    if hasattr(own, 'corpses'): own.corpses(R, conf)
    sources(R)
    R.c.commit(); return R, unresolved, odd
def sources(R):
    d = read_json('references.json', dict(ledger=[], bib=[])); reg = read_json('registry.json', {}); G = {}
    for r in d['ledger']: G.setdefault((r['status'] == 'rejected', r['doi'] or r['key']), dict(l=[], b=[]))['l'].append(r)
    for e in d['bib']:
        k = (False, e['doi'] or e['key'])
        if k not in G and not e['doi']:
            same = [q for q, g in G.items() if not q[0] and any(r['key'].lower() == e['key'].lower() for r in g['l'])]; k = same[0] if same else k
        G.setdefault(k, dict(l=[], b=[]))['b'].append(e)
    ids = {}
    for (rej, k), g in G.items():
        L, B = g['l'], g['b']; doi = (L + B)[0]['doi']; ref = max([r['ref'] for r in L] or [e['ref'] for e in B], key=len); r = reg.get(doi, {}) if doi else {}
        bad = identity(ref + ' ' + ' '.join(e['ref'] for e in B), r) if r.get('title') else ['not in registry']
        ok = [x for x in L if x['status'] == 'validated' and 'C' in x['checked'].split()]
        st = 'rejected' if rej else 'no DOI' if not doi else 'needs review' if bad else 'certified' if ok else 'identity only'
        est, lim = [], []
        for x in L: a = re.split(r'\s*LIMITS?:\s*', x['claim'], maxsplit=1); est += [a[0].strip()] * (a[0].strip() not in est and a[0].strip() != ''); lim += a[1:]
        base = (L + B)[0]['key']; ids[base] = ids.get(base, 0) + 1; i = base + ('' if ids[base] == 1 else f'-{ids[base]}')
        R.put('source', 'id', id=i, doi=doi, reference=ref, topic=topic((r.get('title') or ref) + ' ' + ' '.join(est) + ' ' + (r.get('where') or '')), establishes=' // '.join(est) or None, limits=' // '.join(lim) or None, status=st, support_checked=', '.join(sorted({x['checked'] for x in L if x['checked']})) or None, read=', '.join(sorted({x['read'] for x in L if x['read']})) or None, registry=(r.get('registry', '') + (' disagrees on: ' + ', '.join(bad) if bad and doi else '')) or None, registry_title=r.get('title'), registry_year='/'.join(map(str, r.get('years', []))) or None, used_in=', '.join(sorted({e['paper'] for e in B} | {x['section'] for x in L})))
def export(db):
    import csv
    c = sqlite3.connect(db); (ROOT / 'export').mkdir(exist_ok=True)
    for t in ('paper', 'edition', 'paper_doi', 'certificate', 'claim', 'claim_certificate', 'derivation', 'premise', 'corpse', 'corpse_cause', 'exhumation', 'source', 'event'):
        q = c.execute(f'SELECT * FROM {t}' + (' ORDER BY topic,id' if t == 'source' else '' if t == 'event' else ' ORDER BY 1'))
        with open(ROOT / f'export/{t}.csv', 'w', newline='', encoding='utf-8-sig') as f: w = csv.writer(f); w.writerow([x[0] for x in q.description]); w.writerows([["'" + v if isinstance(v, str) and v[:1] in '=+-@' else v for v in r] for r in q])
def main():
    conf = tomllib.loads((ROOT / 'papers.toml').read_text(encoding='utf-8'))
    try: R, un, odd = update(ROOT / 'library.db', conf)
    except Refused as e: print('REFUSED:', e); return 4
    export(ROOT / 'library.db'); print('changes', R.count or 'none'); print('names not resolved', un); print('verified without a direct kind', odd)
    return 0
if __name__ == '__main__': sys.exit(main())
