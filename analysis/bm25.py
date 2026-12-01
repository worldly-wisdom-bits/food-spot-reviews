"""Join supplied retrieval judgments to exported reviews without guessing ambiguous matches."""
import csv,json,collections
from pathlib import Path
root=Path(__file__).resolve().parents[1]
spots=json.loads((root/'data/spots.json').read_text())
idx=collections.defaultdict(set)
def norm(t): return ' '.join(t.casefold().split())
for a in spots:
 for i,r in enumerate(a['reviews']):
  for t in [r['text'],a['name']+': '+r['text']]: idx[norm(t)].add((a['id'],i))
groups={}
for r in csv.DictReader((root/'data/bm25_judgments.csv').open()):
 g=groups.setdefault(r['query id'],dict(id=r['query id'],query=r['query'],need=r['need'],rows=[]))
 matches=sorted(idx[norm(r['document text'])]); g['rows'].append(dict(doc=r['document id'],text=r['document text'],rel=int(float(r['relevance'])) if r['relevance'].strip() else None,matches=matches))
(root/'docs/data/bm25.js').write_text('window.BM25_JUDGMENTS='+json.dumps(list(groups.values()),ensure_ascii=False)+';\n')
