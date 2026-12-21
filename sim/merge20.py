"""Merge the parallel 2-D MC chunks into results/mc2d20.json."""
import glob
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
recs = []
for f in sorted(glob.glob(os.path.join(ROOT, 'results', 'mc2d20_?.json')) + glob.glob(os.path.join(ROOT, 'results', 'mc2d20_?cv.json'))):
    try:
        recs += json.load(open(f))
    except Exception as e:
        print('skip', f, e)
seen, out = set(), []
for r in recs:
    k = (r['seed'], r['method'], r['loc'])
    if k in seen:
        continue
    seen.add(k)
    out.append(r)
out.sort(key=lambda r: (r['loc'], r['method'], r['seed']))
p = os.path.join(ROOT, 'results', 'mc2d20.json')
json.dump(out, open(p, 'w'), indent=1)
seeds = sorted(set(r['seed'] for r in out))
print('records', len(out), 'seeds', len(seeds), seeds)
for loc in ['room', 'corridor']:
    for m in ['FR', 'SR', 'IR', 'BP']:
        n = sum(1 for r in out if r['loc'] == loc and r['method'] == m)
        print(loc, m, n)
