"""The core on a made-up project, with throwaway keys. Each rule must hold, and must be seen to fail on a damaged copy.
Run: python tests/test_core.py (Python 3.11 or later and ssh-keygen; nothing to install)"""
import hashlib, io, json, lzma, os, pathlib, shutil, sqlite3, subprocess, sys, tempfile, zipfile
TOOLS = pathlib.Path(__file__).resolve().parent.parent / 'tools'; tmp = pathlib.Path(tempfile.mkdtemp()); toy = tmp / 'toy'; toy.mkdir()
os.environ['REGISTRY_ROOT'] = str(toy); sys.path.insert(0, str(TOOLS)); sys.dont_write_bytecode = True
import graph, registry
bad = []
def check(name, ok, info=''): print('PASS' if ok else 'FAIL', name, info); ok or bad.append(name)
def refuses(name, f, err):
    try: f(); check(name, False, 'was accepted')
    except err as e: check(name, True, str(e)[:90])
run = lambda *a: subprocess.run([sys.executable, '-B', str(TOOLS / a[0]), *a[1:]], capture_output=True, text=True)
# a certified paper: two signed statements, the second uses the first through an unregistered step
key = tmp / 'key'; subprocess.run(['ssh-keygen', '-q', '-t', 'ed25519', '-N', '', '-C', 'throwaway', '-f', str(key)], check=True)
(toy / 'keys').mkdir(); (toy / 'keys/allowed_signers').write_text('battery@custodes ' + ' '.join((tmp / 'key.pub').read_text().split()[:2]) + '\n'); keys = toy / 'keys/allowed_signers'
def sums(d): (d / 'SHA256SUMS').write_text(''.join(f'{registry.sha(f)}  {f.relative_to(d).as_posix()}\n' for f in sorted(d.rglob('*')) if f.is_file() and f.name != 'SHA256SUMS'))
def record(d, kernel='PASS'):
    rows = [dict(decl_count=4, leanchecker=kernel, nanoda='PASS', date='2026-01-01')] + [dict(name=n.split('.'), key=n, deps=p, kind='theorem') for n, p in (('propext', []), ('T.base', ['propext']), ('T.step', ['T.base']), ('T.top', ['T.step']))]
    data = ''.join(json.dumps(r) + '\n' for r in rows).encode(); f = d / 'certificates/rec.jsonl'; f.write_bytes(data); (d / 'certificates/rec.jsonl.sig').unlink(missing_ok=True)
    subprocess.run(['ssh-keygen', '-q', '-Y', 'sign', '-f', str(key), '-n', 'custodes.declcert/1', str(f)], check=True, capture_output=True); f.unlink(); (d / 'certificates/rec.jsonl.xz').write_bytes(lzma.compress(data)); sums(d)
src = tmp / 'src'; (src / 'certificates').mkdir(parents=True); (src / 'T.pdf').write_bytes(b'%PDF certified')
with zipfile.ZipFile(src / 'T_lean.zip', 'w') as z: z.writestr('rec/registry.toml', ''.join(f'[[entry]]\ndecl = "T.{n}"\ntag = "T.{n}"\nmodule = "T"\nstatement = "{s}"\n' for n, s in (('base', 'one is odd'), ('top', 'three is odd'))))
for g in ('g1', 'g2', 'g3', 'g4', 'g7'): (src / f'certificates/rec_{g}.txt').write_text(f'GATE {g.upper()} PASS findings=0\n')
record(src)
# a draft: two checked claims, one refuted
(toy / 'p.pdf').write_bytes(b'%PDF draft')
(toy / 'c.json').write_text(json.dumps([dict(id='1', page=1, statement='Every tree with n nodes has n - 1 edges.', verdict='verified', kind='numeric', evidence='exhaustive to n = 9'), dict(id='2', page=2, statement='Every graph is a tree.', verdict='refuted', kind='numeric', evidence='a triangle'), dict(id='3', page=2, statement='A tree has no circle.', verdict='verified', kind='lean', evidence='Lean', tags=['T.top'])]))
def toml(level='draft'): (toy / 'papers.toml').write_text(f'[[paper]]\nid = "odd"\ntitle = "Odd numbers"\nlevel = "certified"\nstate = "final"\nfile = "T.pdf"\nsource_dir = "{src.as_posix()}"\n[[paper]]\nid = "trees"\ntitle = "Trees"\nlevel = "{level}"\nstate = "draft"\nfile = "D.pdf"\nsource = "$P/p.pdf"\nclaims = "$P/c.json"\n')
toml(); r = run('registry.py'); check('a project is set up from two papers and a list of claims', r.returncode == 0, r.stderr[-300:]); c = sqlite3.connect(toy / 'library.db'); n = lambda q: c.execute(q).fetchone()[0]
check('signed claims are in with their premises', n("SELECT count(*) FROM claim WHERE method='signed Lean'") == 2 and c.execute("SELECT claim FROM premise WHERE derivation='K/odd/lean/T.top'").fetchall() == [('odd/lean/T.base',)], 'the unregistered step is walked through')
check('a refuted claim has a corpse', n('SELECT count(*) FROM corpse') == 1); k = n('SELECT count(*) FROM event'); run('registry.py'); check('a second import changes nothing', n('SELECT count(*) FROM event') == k)
# the gate
def damaged(name, f, sign=False):
    d = tmp / name; shutil.copytree(src, d); f(d); sums(d) if sign else None; return lambda: registry.certify(d, keys)
check('the certified paper passes its gate', set(registry.certify(src, keys)) == {'rec'})
refuses('a changed paper is refused', damaged('a', lambda d: (d / 'T.pdf').write_bytes(b'x')), registry.Refused)
refuses('a changed record is refused although its checksum fits', damaged('b', lambda d: (d / 'certificates/rec.jsonl.xz').write_bytes(lzma.compress(lzma.open(d / 'certificates/rec.jsonl.xz').read() + b'\n')), True), registry.Refused)
refuses('a kernel that did not accept is refused although signed', damaged('c', lambda d: record(d, 'FAIL')), registry.Refused)
refuses('a failed check is refused', damaged('d', lambda d: (d / 'certificates/rec_g3.txt').write_text('GATE G3 FAIL findings=1\n'), True), registry.Refused)
refuses('no certificates, no certified paper', lambda: registry.certify(toy, keys), registry.Refused)
toml('certified'); r = run('registry.py'); check('a draft cannot call itself certified', r.returncode == 4, r.stdout[:80].strip()); toml(); shutil.rmtree(toy / 'certified/trees', ignore_errors=True)
# the database's own rules
w = sqlite3.connect(':memory:'); c.backup(w); no = lambda name, q: refuses(name, lambda: w.execute(q), sqlite3.IntegrityError)
no('history cannot be rewritten', "UPDATE event SET what='x'"); no('history cannot be deleted', 'DELETE FROM event'); no('verified without a method is refused', "UPDATE claim SET method='none' WHERE id='trees/1'"); no('a death without cause is refused', "INSERT INTO corpse(id,idea,cause,scope,standing,source) VALUES('Z','z','','s','s','s')")
wake = "UPDATE claim SET state='verified',method='numeric' WHERE id='trees/2'"; no('a refuted claim cannot simply return', wake); w.execute("INSERT INTO exhumation VALUES('R-trees/2','2026-01-01','the counterexample was withdrawn',NULL)"); no('reopening the case is not enough', wake)
w.execute("UPDATE exhumation SET verified_by='independent check'"); w.execute(wake); check('with a reopened case and an independent check it returns', w.execute("SELECT state FROM claim WHERE id='trees/2'").fetchone()[0] == 'verified')
# the graph
T = [('1', 'a', 'own check', 1, set()), ('2', 'b', 'own check', 1, set()), ('3', 'c', 'assembly', 1, {'a', 'b'}), ('4', 'd', 'assembly', 1, {'c'}), ('5', 'd', 'assembly', 1, {'b'}), ('6', 'e', 'assembly', 1, {'f'}), ('7', 'f', 'assembly', 1, {'e'}), ('8', 'g', 'printed proof', 0, {'a'})]; s = graph.stands
check('AND: one lost premise is enough', 'c' not in s(T, {'a'})); check('OR: the second derivation carries it', 'd' in s(T, {'a'}) and 'd' not in s(T, {'b'})); check('a circle does not hold itself up', not {'e', 'f'} & s(T)); check('an incomplete derivation proves nothing', 'g' not in s(T))
r = graph.falls(c, ['odd/lean/T.base']); check('what rests on a fallen claim falls', r['lost'] == ['odd/lean/T.top'], r['lost']); check('a claim with its own check stands', 'trees/3' in r['still_stands_check'])
w.executemany('INSERT INTO corpse(id,idea,cause,scope,standing,source) VALUES(?,?,?,?,?,?)', [(x, x, 'cause', 'scope', 'dead', 'source') for x in ('joint', 'twice')]); w.executemany('INSERT INTO corpse_cause VALUES(?,?,?)', [('joint', 1, 'odd/lean/T.top'), ('joint', 1, 'trees/1'), ('twice', 1, 'odd/lean/T.top'), ('twice', 2, 'trees/1')])
check('a refutation that needs two results falls with one; a second refutation keeps an idea dead', graph.falls(w, ['odd/lean/T.top'])['reopen'] == ['joint'] and graph.falls(w, ['odd/lean/T.top', 'trees/1'])['reopen'] == ['joint', 'twice'])
r = run('pages.py'); check('the pages and the viewer are written', r.returncode == 0 and '/*DATA*/' not in (toy / 'view.html').read_text(encoding='utf-8'), r.stderr[-300:]); r = run('graph.py', 'falls', 'odd/lean/T.base'); check('the command line answers', r.returncode == 0 and 'T.top' in r.stdout, r.stderr[-200:])
c.close(); shutil.rmtree(tmp); print('FAILED: ' + ', '.join(bad) if bad else 'all passed'); sys.exit(bool(bad))
