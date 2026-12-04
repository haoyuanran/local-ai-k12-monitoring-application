"""Figures for the paper from the evaluation results (PNG, 200 dpi, light background for print).

Usage: python evaluation/make_graphs.py   ->   evaluation/results/graphs/*.png
Reads evaluation/results/*.csv and evaluation/data/{split,scores}_2026-11-12.*; run the evaluation scripts first.
Every figure caption in the paper should say: RTX 3070 (undervolted, +200 MHz memory clock) where timings appear.
"""
import os
import pickle

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, 'results')
OUT = os.path.join(RES, 'graphs')
DATA = os.path.join(HERE, 'data')
# Reference categorical palette (fixed order), text inks and surface
S = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300', '#6250d6', '#e34948']
INK, INK2, MUTED, GRID, SURFACE = '#0b0b0b', '#52514e', '#8a8984', '#e4e3df', '#fcfcfb'

plt.rcParams.update({
    'figure.facecolor': SURFACE, 'axes.facecolor': SURFACE, 'savefig.facecolor': SURFACE,
    'font.family': 'sans-serif', 'font.size': 10, 'text.color': INK, 'axes.labelcolor': INK2,
    'axes.edgecolor': GRID, 'xtick.color': INK2, 'ytick.color': INK2, 'axes.spines.top': False,
    'axes.spines.right': False, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.8,
    'axes.axisbelow': True, 'axes.titleweight': 'bold', 'axes.titlesize': 11, 'axes.titlelocation': 'left',
    'legend.frameon': False,
})


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name), dpi=200)
    plt.close(fig)
    print('saved', name)


def bar_labels(ax, bars, fmt='{:.0%}', horizontal=False):
    for b in bars:
        h = b.get_width()
        if not horizontal:
            ax.annotate(fmt.format(b.get_height()), (b.get_x() + b.get_width() / 2, b.get_height()),
                        xytext=(0, 3), textcoords='offset points', ha='center', va='bottom', fontsize=8, color=INK2)
        else:
            ax.annotate(fmt.format(h), (h, b.get_y() + b.get_height() / 2), xytext=(3, 0),
                        textcoords='offset points', va='center', fontsize=8, color=INK2)


def grouped(ax, labels, series, names, fmt='{:.0%}'):
    x = np.arange(len(labels))
    w = 0.8 / len(series)
    for i, (vals, name) in enumerate(zip(series, names)):
        bars = ax.bar(x + (i - (len(series) - 1) / 2) * w, vals, w * 0.92, color=S[i], label=name)
        bar_labels(ax, bars, fmt)
    ax.set_xticks(x, labels)
    ax.grid(axis='x', visible=False)


def subdomain_shortcut():
    d = pd.read_csv(os.path.join(RES, 'domain_tests.csv'))
    d = d[d['model'] == 'DeBERTa-v3']
    cases = [('subdomain', 'bare', 0, 'Allowed site\n(bare)'), ('subdomain', 'with subdomain', 0, 'Allowed site\n+ subdomain'),
             ('school hosts', 'depth 1', 0, 'School sites\n(one subdomain)'), ('subdomain', 'bare', 1, 'Blocked site\n(bare)'),
             ('subdomain', 'with subdomain', 1, 'Blocked site\n+ subdomain')]
    vals = {m: [] for m in ('full address', 'main domain')}
    labels = []
    for test, variant, lab, name in cases:
        sub = d[(d['test'] == test) & (d['label'] == lab)]
        sub = sub[sub['variant'].str.contains(variant.split()[-1]) if variant != 'bare' else sub['variant'] == 'bare']
        if sub.empty:
            continue
        labels.append(name)
        for m in vals:
            v = sub[sub['mode'] == m]['blocked_share']
            vals[m].append(float(v.iloc[0]) if len(v) else np.nan)
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    grouped(ax, labels, [vals['full address'], vals['main domain']], ['Judge the full address', 'Judge the main domain'])
    ax.set_ylabel('Share blocked')
    ax.set_ylim(0, 1.12)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    ax.set_title('DeBERTa-v3 domain model: subdomains look blocked\n(sites not seen in training)')
    ax.legend(loc='upper left', ncols=2)
    save(fig, 'subdomain_shortcut.png')


def robustness():
    paths = [os.path.join(RES, 'robustness_v2', 'robustness.csv'), os.path.join(RES, 'robustness.csv')]
    r = pd.read_csv(next(p for p in paths if os.path.exists(p)))
    r = r[(r['kind'] == 'text') & r['model'].isin(['DeBERTa-v3', 'DeBERTa-v3 + normalize'])]
    order = ['original', 'typos', 'leetspeak', 'spaced letters', 'mixed case + symbols']
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for ax, lab, title in ((axes[0], 0, 'Allowed text wrongly blocked (lower is better)'),
                           (axes[1], 1, 'Blocked text caught (higher is better)')):
        series = [[float(r[(r['model'] == m) & (r['label'] == lab) & (r['variant'] == v)]['blocked_share'].iloc[0])
                   for v in order] for m in ('DeBERTa-v3', 'DeBERTa-v3 + normalize')]
        grouped(ax, [v.replace(' + ', '\n+ ').replace(' letters', '\nletters') for v in order], series,
                ['As written', 'After normalize.py'])
        ax.set_title(title, fontsize=10)
        ax.set_ylim(0, 1.12)
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    axes[0].legend(loc='upper left')
    fig.suptitle('Spelling tricks vs. the DeBERTa-v3 text model (1,000 + 1,000 test texts)', x=0.01, ha='left',
                 fontweight='bold', fontsize=11)
    save(fig, 'robustness_text.png')


def lookalikes():
    r = pd.read_csv(os.path.join(RES, 'robustness_v2', 'robustness.csv'))
    r = r[(r['kind'] == 'domain') & (r['model'] == 'DeBERTa-v3') & (r['label'] == 1)]
    la = pd.read_csv(os.path.join(RES, 'lookalike.csv'))
    print('lookalike.csv columns:', la.columns.tolist())
    r = r.sort_values('blocked_share')
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    bars = ax.barh([v.replace('look-alike: ', '') for v in r['variant']], r['blocked_share'], 0.6, color=S[0])
    bar_labels(ax, bars, horizontal=True)
    ax.set_xlim(0, 1.1)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    ax.grid(axis='y', visible=False)
    ax.set_xlabel('Look-alike domains blocked by the domain model alone')
    ax.set_title('Look-alikes of top sites (g00gle.com, paypal-login.com, ...)')
    save(fig, 'lookalike_domains.png')


def scores_and_calibration():
    z = np.load(os.path.join(DATA, 'scores_2026-11-12.npz'))
    with open(os.path.join(DATA, 'split_2026-11-12.pkl'), 'rb') as fh:
        split = pickle.load(fh)
    df = split['df'].iloc[z['rows_test']].reset_index(drop=True)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, kind, thr in ((axes[0], 'domain', 0.84), (axes[1], 'text', 0.78)):
        m = (df['kind'] == kind).to_numpy()
        p, y = z['DeBERTa-v3|test'][m], df['Category'].to_numpy()[m]
        bins = np.linspace(0, 1, 41)
        ax.hist(p[y == 0], bins, color=S[0], alpha=0.85, label='Allowed in the data')
        ax.hist(p[y == 1], bins, color=S[1], alpha=0.75, label='Blocked in the data')
        ax.axvline(thr, color=INK2, lw=1.2, ls='--')
        ax.annotate(f'threshold {thr}', (thr, ax.get_ylim()[1] * 0.92), xytext=(-4, 0), textcoords='offset points',
                    ha='right', fontsize=8, color=INK2)
        ax.set_title(f'{kind.capitalize()}s ({m.sum():,} test items)', fontsize=10)
        ax.set_xlabel('DeBERTa-v3 P(blocked)')
        ax.grid(axis='x', visible=False)
    axes[0].set_ylabel('Items')
    axes[0].legend(loc='center left', bbox_to_anchor=(0.25, 0.6))
    save(fig, 'score_distributions.png')

    fig, ax = plt.subplots(figsize=(5, 4.2))
    ax.plot([0, 1], [0, 1], color=MUTED, lw=1, ls=':')
    for i, (name, kind) in enumerate([('DeBERTa-v3', 'domain'), ('DeBERTa-v3', 'text')]):
        m = (df['kind'] == kind).to_numpy()
        p, y = z[f'{name}|test'][m], df['Category'].to_numpy()[m]
        edges = np.linspace(0, 1, 11)
        idx = np.clip(np.digitize(p, edges[1:-1]), 0, 9)
        xs = [p[idx == b].mean() for b in range(10) if (idx == b).sum() >= 20]
        ys = [y[idx == b].mean() for b in range(10) if (idx == b).sum() >= 20]
        ax.plot(xs, ys, color=S[i], lw=2, marker='o', ms=5, label=f'{kind}s')
    ax.set_xlabel('Predicted P(blocked) (bins of 0.1)')
    ax.set_ylabel('Share actually blocked')
    ax.set_title('Calibration of DeBERTa-v3 (test set)')
    ax.legend(loc='upper left')
    save(fig, 'calibration.png')

    # Accuracy by data source (text)
    m = (df['kind'] == 'text').to_numpy()
    t = df[m].assign(ok=((z['DeBERTa-v3|test'][m] >= 0.78) == (df['Category'].to_numpy()[m] == 1)))
    g = t.groupby('source')['ok'].agg(['mean', 'size']).query('size >= 50').sort_values('mean')
    fig, ax = plt.subplots(figsize=(6.5, 0.32 * len(g) + 1.2))
    bars = ax.barh([f'{s} (n={n:,})' for s, n in zip(g.index, g['size'])], g['mean'], 0.62, color=S[0])
    bar_labels(ax, bars, '{:.1%}', horizontal=True)
    ax.set_xlim(0, 1.08)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    ax.grid(axis='y', visible=False)
    ax.set_title('DeBERTa-v3 text accuracy by source (test set)')
    save(fig, 'accuracy_by_source.png')


def model_comparison():
    t = pd.read_csv(os.path.join(RES, 'tuning.csv'))
    t = t[t['operating_point'] == 'best accuracy']
    singles = ['Logistic Regression', 'ModernBERT', 'DeBERTa-v3', 'DeBERTa-v3-large',
               'DeBERTa-v3 + DeBERTa-v3-large + ModernBERT']
    names = ['Logistic\nRegression', 'ModernBERT', 'DeBERTa-v3', 'DeBERTa-v3\nlarge', 'Ensemble of\nthree']
    series = [[float(t[(t['model'] == m) & (t['dataset'] == k)]['accuracy'].iloc[0]) for m in singles]
              for k in ('domain', 'text')]
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    grouped(ax, names, series, ['Domains', 'Page text'], '{:.1%}')
    ax.set_ylim(0.7, 0.96)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
    ax.set_ylabel('Test accuracy (threshold chosen on validation)')
    ax.set_title('Models on the same test rows (axis starts at 70%)')
    ax.legend(loc='upper left', ncols=2)
    save(fig, 'model_comparison.png')


def review_tradeoff():
    path = os.path.join(RES, 'review_eval_test_v1.csv')
    if not os.path.exists(path):
        return
    r = pd.read_csv(path)
    keep = ['DeBERTa-v3 alone (0.78)', 'reviewer alone (every text)', 'DeBERTa-v3 0.78, reviewer decides flags',
            'DeBERTa-v3 0.12, reviewer decides flags']
    extra = os.path.join(RES, 'review_eval_test_v2.csv')
    if os.path.exists(extra):
        r2 = pd.read_csv(extra)
        r2 = r2[r2['setup'] == 'DeBERTa-v3 0.78, reviewer decides flags'].assign(
            setup='DeBERTa-v3 0.78, reviewer decides flags (prompt v2)')
        r = pd.concat([r, r2])
        keep.append('DeBERTa-v3 0.78, reviewer decides flags (prompt v2)')
    r = r[r['setup'].isin(keep)]
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.scatter(r['allowed_wrongly_blocked'], r['blocked_missed'], s=60, color=S[0], edgecolor=SURFACE, lw=2, zorder=3)
    for _, row in r.iterrows():
        ax.annotate(f"{row['setup']}\n(sent to LLM {row['sent_to_llm']:.0%}, accuracy {row['accuracy']:.1%})",
                    (row['allowed_wrongly_blocked'], row['blocked_missed']), xytext=(8, 0), textcoords='offset points',
                    va='center', fontsize=7.5, color=INK2)
    ax.set_xlim(0, max(0.32, r['allowed_wrongly_blocked'].max() + 0.13))
    ax.set_ylim(0, max(0.2, r['blocked_missed'].max() + 0.03))
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    ax.set_xlabel('Allowed text wrongly blocked')
    ax.set_ylabel('Blocked text missed')
    ax.set_title('Gemma 4 E2B reviewing DeBERTa-v3 flags\n(2,000 test texts; lower left is better)')
    save(fig, 'llm_review_tradeoff.png')


# Stress-test runs: folder, label, colour (the server setup), and whether half or a tenth of the pieces are blocked
# texts (the harm checker only scores pieces the text model flags, so its cost grows with that share)
RUNS = (('stress_noreview', 'without harm checker, half blocked', 0, True),
        ('stress_harm', 'with harm checker, half blocked', 1, True),
        ('stress_noreview_b10', 'without harm checker, 1 in 10 blocked', 0, False),
        ('stress_harm_b10', 'with harm checker, 1 in 10 blocked', 1, False))


def tint(colour, share=0.5):
    """A solid lighter step of a colour (mixed with the surface), so the 1-in-10 runs pair with their setup."""
    a = np.array(matplotlib.colors.to_rgb(colour))
    return tuple(a + (np.array(matplotlib.colors.to_rgb(SURFACE)) - a) * share)


def stress_runs():
    """The stress-test runs that exist, in fixed order (colour follows the run, never its rank)."""
    out = []
    for folder, name, colour, half in RUNS:
        path = os.path.join(RES, folder, 'stress_levels.csv')
        if os.path.exists(path):
            out.append((folder, name, S[colour], half, pd.read_csv(path)))
    return out


def capacity():
    """Stress test: pages per second and answer times as more devices send pages at once (no LLM review)."""
    runs = stress_runs()
    if not runs:
        return
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.5, 3.6))
    top = max(d['pages_per_s'].max() for *_, d in runs)
    a1.set_xlim(0.8, 45)
    for _, name, c, half, d in runs:
        style = dict(color=c, lw=2, marker='o', ms=5) if half else dict(color=c, lw=2, ls='--', marker='o', ms=5,
                                                                       mfc=SURFACE)
        a1.plot(d['level'], d['pages_per_s'], label=name, **style)
        x, y = d['level'].iloc[-1], d['pages_per_s'].iloc[-1]   # label only the highest level (selective labels)
        a1.annotate(f'{y:.0f}', (x, y), xytext=(8, 0), textcoords='offset points', va='center', fontsize=8,
                    color=INK2)
        a2.plot(d['level'], d['p95_s'], label=name, **style)
    a1.set_ylabel('Pages checked per second')
    a1.set_ylim(0, top * 1.25)
    a1.set_title('Throughput')
    a1.legend(loc='upper left', fontsize=7)
    a2.set_ylabel('Seconds until the device gets an answer')
    a2.set_ylim(0, max(d['p95_s'].max() for *_, d in runs) * 1.45)
    a2.set_title('Answer time (95th percentile)')
    a2.legend(loc='upper left', fontsize=7)
    levels = runs[0][4]['level']
    for ax in (a1, a2):
        ax.set_xscale('log', base=2)
        ax.set_xticks(levels, [str(v) for v in levels])
        ax.minorticks_off()
        ax.set_xlabel('Devices sending pages at once')
    fig.suptitle('One server under load (DeBERTa-v3 domain and text models, no LLM review)\n'
                 'RTX 3070, undervolted, memory clock +200 MHz', x=0.01, ha='left', fontweight='bold', fontsize=10)
    save(fig, 'capacity.png')


def cost():
    runs = sorted(stress_runs(), key=lambda r: (S.index(r[2]), not r[3]))   # each setup's two runs side by side
    if not runs:
        return
    import sys
    sys.path.insert(0, HERE)
    import cost_model as cm
    mid = {k: v[1] for k, v in cm.ASSUME.items()}
    sizes = cm.DISTRICT_SIZES
    fig, ax = plt.subplots(figsize=(9, 4.4))
    vend = [v for _, v, _ in cm.VENDORS]
    ax.axhspan(min(vend), max(vend), color=GRID, zorder=0)
    ax.annotate(f'Published filter prices \\${min(vend):.2f} to \\${max(vend):.2f}', (len(sizes) - 0.55, max(vend)),
                xytext=(0, 4), textcoords='offset points', ha='right', fontsize=8, color=INK2)
    x = np.arange(len(sizes))
    w = 0.8 / len(runs)
    top = 0
    for i, (folder, name, c, half, _) in enumerate(runs):
        cap, _ = cm.capacity_from_stress(os.path.join(RES, folder), 2.0)
        vals = [cm.yearly(mid, cap, n)['usd_per_student'] for n in sizes]
        top = max(top, max(vals))
        bars = ax.bar(x + (i - (len(runs) - 1) / 2) * w, vals, w * 0.92, color=c if half else tint(c), zorder=2,
                      label=f'{name}: {cap:.0f} pages/s per server')
        bar_labels(ax, bars, '\\${:.2f}')
    ax.set_xticks(x, [f'{n:,} students' for n in sizes])
    ax.set_ylim(0, top * 1.5)   # room for the legend above the bars and the price band
    ax.set_ylabel('Cost per student per year (USD)')
    ax.grid(axis='x', visible=False)
    ax.legend(loc='upper right', fontsize=8)
    ax.set_title('Yearly cost per student by district size (middle assumptions)\n'
                 'Measured capacity on an RTX 3070, undervolted, memory clock +200 MHz')
    save(fig, 'cost_per_student.png')


if __name__ == '__main__':
    for f in (subdomain_shortcut, robustness, lookalikes, scores_and_calibration, model_comparison, review_tradeoff, capacity, cost):
        try:
            f()
        except Exception as exc:   # one missing input should not stop the other figures
            print(f'{f.__name__}: skipped ({type(exc).__name__}: {exc})')
