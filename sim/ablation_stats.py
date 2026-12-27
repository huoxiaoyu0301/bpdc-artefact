"""Summarise ablation_source.json and ablation_barrier.json and emit LaTeX tables."""
import json
import os
from scipy.stats import wilcoxon

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RD = os.path.join(ROOT, 'results')
TD = os.path.join(ROOT, 'paper', 'tables')


def med(xs):
    xs = sorted(xs)
    n = len(xs)
    return xs[n // 2] if n % 2 else 0.5 * (xs[n // 2 - 1] + xs[n // 2])


def holm(pvals):
    order = sorted(range(len(pvals)), key=lambda i: pvals[i])
    out = [0.0] * len(pvals)
    m = len(pvals)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * pvals[i]))
        out[i] = run
    return out


def paired(a, b):
    """Paired Wilcoxon signed-rank on a - b; returns (p, pct_change_of_mean)."""
    d = [x - y for x, y in zip(a, b)]
    if all(abs(v) < 1e-12 for v in d):
        p = 1.0
    else:
        try:
            p = float(wilcoxon(d, zero_method='wilcox').pvalue)
        except ValueError:
            p = 1.0
    mb = sum(b) / len(b)
    pct = 100.0 * (sum(a) / len(a) - mb) / mb if mb else 0.0
    return p, pct


def pstr(p):
    return '1.000' if p > 0.9995 else ('<0.001' if p < 0.0005 else '%.3f' % p)


def main():
    src = json.load(open(os.path.join(RD, 'ablation_source.json'), encoding='utf-8'))
    bar = json.load(open(os.path.join(RD, 'ablation_barrier.json'), encoding='utf-8'))
    variants = ['BP', 'ORACLE', 'PRIOR', 'W400']
    labels = {'BP': 'BP (posterior)', 'ORACLE': 'Oracle seat', 'PRIOR': 'Prior only',
              'W400': '4$\\times\\Sigma$'}
    summary = {'source': {}, 'barrier': {}}

    for loc in ('room', 'corridor'):
        by = {v: sorted([r for r in src if r['variant'] == v and r['loc'] == loc],
                        key=lambda r: r['seed']) for v in variants}
        base = by['BP']
        for metric in ('dose', 'dose_peak', 'viol'):
            ps = [paired([r[metric] for r in by[v]], [r[metric] for r in base])[0]
                  for v in variants[1:]]
            adj = holm(ps)
            for v, p, pa in zip(variants[1:], ps, adj):
                summary['source'].setdefault(v, {}).setdefault(loc, {})[metric + '_p'] = pa
                summary['source'][v][loc][metric + '_p_raw'] = p
        for v in variants:
            rows = by[v]
            d = {k: med([r[k] for r in rows]) for k in ('dose', 'dose_peak', 'viol', 'plan_ms', 'rmse_final')}
            d['dose_mean'] = sum(r['dose'] for r in rows) / len(rows)
            d['pct_dose'] = (100.0 * (d['dose'] - summary['source']['BP'][loc]['dose'])
                             / summary['source']['BP'][loc]['dose']) if v != 'BP' else 0.0
            d['pct_peak'] = (100.0 * (d['dose_peak'] - summary['source']['BP'][loc]['dose_peak'])
                             / summary['source']['BP'][loc]['dose_peak']) if v != 'BP' else 0.0
            summary['source'].setdefault(v, {}).setdefault(loc, {}).update(d)

    bvars = ['WD05', 'WD15', 'WD60', 'N160']
    blabels = {'BP': 'BP ($w_D=30$, $N=320$)', 'WD05': '$w_D=5$', 'WD15': '$w_D=15$',
               'WD60': '$w_D=60$', 'N160': '$N=160$'}
    allbar = [r for r in src if r['variant'] == 'BP' and r['loc'] == 'room'] + bar
    by = {v: sorted([r for r in allbar if r['variant'] == v], key=lambda r: r['seed'])
          for v in ['BP'] + bvars}
    base = by['BP']
    for metric in ('dose', 'dose_peak'):
        ps = [paired([r[metric] for r in by[v]], [r[metric] for r in base])[0] for v in bvars]
        adj = holm(ps)
        for v, p, pa in zip(bvars, ps, adj):
            summary['barrier'].setdefault(v, {})[metric + '_p'] = pa
            summary['barrier'][v][metric + '_p_raw'] = p
    for v in ['BP'] + bvars:
        rows = by[v]
        d = {k: med([r[k] for r in rows]) for k in ('dose', 'dose_peak', 'plan_ms', 'bar_exceed_max')}
        d['ticks'] = sum(r['bar_ticks'] for r in rows)
        d['cmd_changed'] = sum(r['bar_cmd_changed'] for r in rows)
        d['argmin_changed'] = sum(r['bar_argmin_changed'] for r in rows)
        d['exceed_rollouts'] = sum(r['bar_exceed_rollouts'] for r in rows)
        d['total_rollouts'] = d['ticks'] * 320
        d['pct_cmd'] = 100.0 * d['cmd_changed'] / max(d['ticks'], 1)
        d['pct_argmin'] = 100.0 * d['argmin_changed'] / max(d['ticks'], 1)
        d['pct_exceed'] = 100.0 * d['exceed_rollouts'] / max(d['total_rollouts'], 1)
        d['dv_mean'] = sum(r['bar_dv_mean'] * r['bar_ticks'] for r in rows) / max(d['ticks'], 1)
        summary['barrier'].setdefault(v, {}).update(d)

    json.dump(summary, open(os.path.join(RD, 'ablation_summary.json'), 'w', encoding='utf-8'),
              indent=1, ensure_ascii=False)

    # LaTeX: source ablation (room and corridor)
    for loc in ('room', 'corridor'):
        lines = [r'\begin{tabular}{llcccccc}', r'\hline',
                 r'Source & $D_{\rm mis}$ & $\Delta D$ & $p_{D}$ & $R_{\max}$ & $\Delta R_{\max}$ & $p_{R}$\\',
                 r'\hline']
        for v in variants:
            d = summary['source'][v][loc]
            p = pstr(d['dose_p']) if v != 'BP' else '---'
            pr = pstr(d['dose_peak_p']) if v != 'BP' else '---'
            lines.append('%s & %.1f & %+.1f\\%% & %s & %.2f & %+.1f\\%% & %s\\\\' %
                         (labels[v], d['dose'], d['pct_dose'], p,
                          d['dose_peak'], d['pct_peak'], pr))
        lines += [r'\hline', r'\end{tabular}']
        open(os.path.join(TD, 'ablation_source_%s.tex' % loc), 'w', encoding='utf-8').write('\n'.join(lines) + '\n')

    lines = [r'\begin{tabular}{lcccccc}', r'\hline',
             r'Setting & $D_{\rm mis}$ & $R_{\max}$ & barrier acts & argmin flips & $D_{\rm win}>D_{\max}$ & $p_D$\\',
             r'\hline']
    for v in ['BP'] + bvars:
        d = summary['barrier'][v]
        p = pstr(d['dose_p']) if v != 'BP' else '---'
        lines.append('%s & %.1f & %.2f & %.1f\\%% & %.1f\\%% & %.1f\\%% & %s\\\\' %
                     (blabels[v], d['dose'], d['dose_peak'], d['pct_cmd'],
                      d['pct_argmin'], d['pct_exceed'], p))
    lines += [r'\hline', r'\end{tabular}']
    open(os.path.join(TD, 'ablation_barrier.tex'), 'w', encoding='utf-8').write('\n'.join(lines) + '\n')

    print('=== SOURCE ===')
    for loc in ('room', 'corridor'):
        print(loc)
        for v in variants:
            d = summary['source'][v][loc]
            print('  %-7s dose %5.2f (%+5.1f%%) peak %.3f (%+5.1f%%) pD %s pR %s' %
                  (v, d['dose'], d['pct_dose'], d['dose_peak'], d['pct_peak'],
                   pstr(d.get('dose_p', 1)), pstr(d.get('dose_peak_p', 1))))
    print('=== BARRIER ===')
    for v in ['BP'] + bvars:
        d = summary['barrier'][v]
        print('  %-5s dose %5.2f peak %.3f cmd %.1f%% argmin %.1f%% exceed %.2f%% pD %s' %
              (v, d['dose'], d['dose_peak'], d['pct_cmd'], d['pct_argmin'],
               d['pct_exceed'], pstr(d.get('dose_p', 1))))


if __name__ == '__main__':
    main()
