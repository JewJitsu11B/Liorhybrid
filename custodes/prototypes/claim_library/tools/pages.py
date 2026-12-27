"""Write what people read, from library.db: ZENODO_LEDGER.md, CORPSES.md, DOIS.md, STATUS.md and view.html. Never edit those by hand."""
import collections, html, json, os, pathlib, sqlite3
import graph, registry
ROOT = graph.ROOT
def md(s): return ' '.join(str(s or '').replace('|', '\\|').split())
def table(head, rows): return '| ' + ' | '.join(head) + ' |\n|' + '---|' * len(head) + '\n' + ''.join('| ' + ' | '.join(md(x) for x in r) + ' |\n' for r in rows)
def main():
    c = sqlite3.connect(ROOT / 'library.db'); q = lambda s, *a: c.execute(s, a).fetchall(); gen = '\n_Written by tools/pages.py from library.db._\n\n'
    w = lambda n, t: (ROOT / n).write_text(t, encoding='utf-8')
    w('ZENODO_LEDGER.md', '# Zenodo DOIs\n' + gen + 'Published: public on Zenodo. Reserved: the DOI exists in a draft and does not resolve yet.\n\n' + table(('DOI', 'Paper', 'State', 'Date', 'Version', 'All versions', 'File', 'MD5', 'Note'), q('SELECT d.doi,p.title,d.state,d.date,d.version,d.concept_doi,d.file,d.md5,d.note FROM paper_doi d LEFT JOIN paper p ON p.id=d.paper ORDER BY d.state,d.paper,d.doi')))
    w('CORPSES.md', '# Dead ideas\n' + gen + 'An idea is dead only within its scope. ' + getattr(registry.project(), 'CORPSE_NOTE', 'R: a printed claim refuted in review.') + '\n\n' + table(('Id', 'Idea', 'Cause of death', 'Scope', 'Standing', 'Source'), q('SELECT id,idea,cause,scope,standing,source FROM corpse ORDER BY id')))
    n = dict(q('SELECT status,count(*) FROM source GROUP BY 1')); out = ['# Annotated DOI registry\n' + gen + 'A DOI shows where a statement comes from, not that it is true. Certified: the identity was checked and the source was checked to support what it is cited for. Identity only: the reference is the right one, its support is not checked. The column for what is inferred here is filled by people; it is empty so far.\n\n' + ', '.join(f'{k} {v}' for k, v in n.items()) + '\n']
    for (t,) in q("SELECT DISTINCT topic FROM source WHERE status<>'rejected' ORDER BY topic='Other',topic"):
        out.append(f'\n## {t}\n\n' + table(('Source', 'Status', 'Establishes', 'Limits', 'Inferred here'), q("SELECT reference,status||coalesce(' ('||registry||')',''),establishes,limits,we_infer FROM source WHERE topic=? AND status<>'rejected' ORDER BY id", t)))
    out.append('\n## Rejected, do not cite\n\n' + table(('Source', 'Reason'), q("SELECT reference,coalesce(establishes,'')||' '||coalesce(limits,'') FROM source WHERE status='rejected'"))); w('DOIS.md', ''.join(out))
    w('STATUS.md', '# Status\n' + gen + table(('Paper', 'Folder', 'State', 'Verified claims', 'With condition', 'Refuted', 'Note'), q("SELECT p.title,p.folder,p.state,(SELECT count(*) FROM claim WHERE paper=p.id AND state='verified'),(SELECT count(*) FROM claim WHERE paper=p.id AND state='verified with condition'),(SELECT count(*) FROM claim WHERE paper=p.id AND state='refuted'),p.note FROM paper p ORDER BY p.level,p.id")) + '\n' + table(('How the claims were checked', 'Claims'), q("SELECT method,count(*) FROM claim WHERE state LIKE 'verified%' GROUP BY 1 ORDER BY 2 DESC")))
    D = graph.load(c); prem = [(q_, comp, kind, sorted(p)) for _, q_, kind, comp, p in D]
    linked = {x for a, _, _, p in prem if a and p for x in (a, *p)}; dead = [next(iter(p)) for a, _, k, p in prem if k == 'refutation']
    depth = {x: 0 for x in linked}
    for _ in range(60):
        ch = False
        for a, comp, kind, p in prem:
            if a in depth and p and (comp or kind == 'author tag'):
                d = 1 + max(depth[x] for x in p)
                if d > depth[a] and d < 60: depth[a] = d; ch = True
        if not ch: break
    kill = collections.defaultdict(list); refs = collections.defaultdict(lambda: collections.defaultdict(list))
    for k, r, x in q('SELECT corpse,refutation,claim FROM corpse_cause ORDER BY 1,2,3'):
        refs['corpse ' + k][r].append(x); depth.setdefault(x, 0)
        if x not in kill['corpse ' + k]: kill['corpse ' + k].append(x)
    papers = q('SELECT id,title,level FROM paper'); nodes = {}
    for i, paper, title, place, st, state, me, cond, only, ev in q('SELECT id,paper,title,place,statement,state,method,condition,only_in_text,evidence FROM claim'): nodes[i] = dict(p='axiom' if state == 'axiom' else paper, t=title, w=place, s=st, state=state, m=me, c=cond, o=only, e=ev, d=depth.get(i))
    for i, a, b, sc, stn, src, cl in q('SELECT id,idea,cause,scope,standing,source,claim FROM corpse'): nodes['corpse ' + i] = dict(p='corpse', t=None, w=src, s=a, state='dead', m='', c=None, o=None, e=f'Cause: {b} Scope: {sc} {stn}', d=1 + max(depth[x] for x in kill['corpse ' + i]) if 'corpse ' + i in kill else None)
    data = json.dumps(dict(nodes=nodes, der=prem, kill=kill, refs={k: list(v.values()) for k, v in refs.items()}, papers=papers, dead=dead), ensure_ascii=False).replace('</', '<\\/')
    w('view.html', (pathlib.Path(__file__).resolve().parent / 'view_template.html').read_text(encoding='utf-8').replace('/*DATA*/', data))
if __name__ == '__main__': main()
