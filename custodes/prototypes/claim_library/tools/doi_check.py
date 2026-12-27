"""Ask the official registries (Crossref, DataCite) about each DOI. Writes data/registry.json. Sends DOIs only."""
import json, sys, time, urllib.request, urllib.parse, concurrent.futures as cf, pathlib
ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / 'data/registry.json'
def get(url):
    for k in range(3):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': 'doi-check/1.0'}), timeout=25) as r: return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code == 404: return None
            time.sleep(2 * (k + 1))
        except Exception: time.sleep(2 * (k + 1))
    return 'unreachable'
def one(doi):
    q = urllib.parse.quote(doi, safe='/()')
    d = get('https://api.crossref.org/works/' + q)
    if isinstance(d, dict):
        m = d['message']; yr = sorted({p['date-parts'][0][0] for k in ('issued', 'published-print', 'published-online', 'published') if (p := m.get(k)) and p.get('date-parts') and p['date-parts'][0] and p['date-parts'][0][0]})
        return doi, {'registry': 'Crossref', 'title': ' '.join(m.get('title') or []), 'years': yr, 'authors': [a.get('family') or a.get('name', '') for a in m.get('author', []) + m.get('editor', [])], 'where': ' '.join(m.get('container-title') or []), 'retracted': any(u.get('type') == 'retraction' for u in m.get('updated-by', []))}
    c = get('https://api.datacite.org/dois/' + q)
    if isinstance(c, dict):
        a = c['data']['attributes']; return doi, {'registry': 'DataCite', 'title': (a.get('titles') or [{}])[0].get('title', ''), 'years': [a.get('publicationYear')], 'authors': [x.get('familyName') or x.get('name', '') for x in a.get('creators', [])], 'where': str(a.get('publisher', '')), 'retracted': False}
    return doi, {'registry': 'unreachable' if 'unreachable' in (d, c) else 'not found'}
if __name__ == '__main__':
    have = json.loads(OUT.read_text(encoding='utf-8')) if OUT.exists() else {}
    want = [d for d in json.loads((ROOT / 'data/doi_list.json').read_text()) if have.get(d, {}).get('registry') not in ('Crossref', 'DataCite')]
    with cf.ThreadPoolExecutor(5) as ex:
        for d, r in ex.map(one, want): have[d] = r
    OUT.write_text(json.dumps(dict(sorted(have.items())), indent=1, ensure_ascii=False), encoding='utf-8')
    n = {}
    for r in have.values(): n[r['registry']] = n.get(r['registry'], 0) + 1
    print(n)
