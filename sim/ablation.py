"""Belief/source and dose-barrier ablations for the BPDC manuscript.

All runs reuse the exact simulator and seed set of results/mc2d20.json; only the
ablation hooks added to sim2d.py (src_mode, src_scale, diag_barrier) differ.
Writes results/ablation_source.json and results/ablation_barrier.json.
"""
import json
import os
import sys
import time
from multiprocessing import Pool

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RD = os.path.join(ROOT, 'results')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
SEEDS = list(range(101, 111))


def _job(args):
    tag, seed, loc, method, pe = args
    import sim2d
    t0 = time.time()
    r = sim2d.run(seed, method, T=560.0, loc=loc, P_extra=pe)
    for k in [k for k in list(r) if k.startswith('_')]:
        r.pop(k)
    r['variant'] = tag
    r['wall_s'] = round(time.time() - t0, 2)
    return r


def main():
    os.makedirs(RD, exist_ok=True)
    # (tag, P_extra) -- src_scale is the multiplier on the posterior covariance
    source_variants = [
        ('BP', dict(diag_barrier=True)),                                  # baseline posterior
        ('ORACLE', dict(src_mode='oracle', diag_barrier=True)),           # true-seat point source
        ('PRIOR', dict(src_mode='prior', diag_barrier=True)),             # uniform prior over known free space
        ('W400', dict(src_mode='scaled', src_scale=4.0, diag_barrier=True)),  # 4x posterior covariance
    ]
    jobs = [(tag, s, lc, 'BP', pe)
            for tag, pe in source_variants
            for lc in ('room', 'corridor')
            for s in SEEDS]
    barrier_variants = [
        ('WD05', dict(w_dose=5.0, diag_barrier=True)),
        ('WD15', dict(w_dose=15.0, diag_barrier=True)),
        ('WD60', dict(w_dose=60.0, diag_barrier=True)),
        ('N160', dict(N=160, diag_barrier=True)),
    ]
    jobs += [(tag, s, 'room', 'BP', pe)
             for tag, pe in barrier_variants for s in SEEDS]
    print('total jobs', len(jobs), flush=True)
    out = []
    with Pool(4) as pool:
        for i, r in enumerate(pool.imap_unordered(_job, jobs, chunksize=1), 1):
            out.append(r)
            if i % 20 == 0:
                print('done', i, '/', len(jobs), 'elapsed %.0fs' % (time.time() - T0), flush=True)
    out.sort(key=lambda x: (x['variant'], x['loc'], x['seed']))
    src = [r for r in out if r['variant'] in [v[0] for v in source_variants]]
    bar = [r for r in out if r['variant'] in [v[0] for v in barrier_variants]]
    for fn, data in [('ablation_source.json', src), ('ablation_barrier.json', bar)]:
        with open(os.path.join(RD, fn), 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=1)
        print('wrote', fn, len(data), flush=True)


if __name__ == '__main__':
    T0 = time.time()
    main()
