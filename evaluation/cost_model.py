"""Cost per student per year of a school-run filter server, compared with commercial filters.

Usage: python evaluation/cost_model.py OUT_DIR [--stress OUT_DIR_OF_STRESS_TEST] [--review-share 0.5]

  capacity (pages per second one server checks)
    -> students per server = capacity x school-day seconds x target utilisation / (pages per student per day x peak factor)
    -> servers needed for a district -> yearly cost (hardware spread over its lifetime + electricity + staff time)
    -> cost per student per year, next to published vendor prices.

Capacity comes from evaluation/stress_test.py (stress_levels.csv, best pages/s with p95 under the latency limit)
when it has been run; otherwise it is ESTIMATED from the batched scoring times in scores_*.npz and the reviewer's
measured seconds per piece, and every table says so. All other inputs are assumptions, listed in the output with a
sensitivity analysis (each assumption from low to high, the others at their middle value). They are meant to be
replaced with a real school's numbers; they are not measurements.
"""
import argparse
import itertools
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import md_table  # noqa: E402

# Published prices, per student per year (see the sources in the output)
VENDORS = [
    ('Securly Filter Premium (REMC SAVE cooperative bid, 1-4,999 students)', 3.70,
     'https://remcsave.org/catalog/view/item/48179'),
    ('Securly Filter Premium (REMC SAVE, 40,000+ students)', 2.18, 'https://remcsave.org/catalog/view/item/48179'),
    ('Securly (Oswego 308, IL, board document, 15,400 students)', 3.30,
     'https://go.boarddocs.com/il/oswego308/Board.nsf/files/CZLJ894AF237/$file/Securly%20Classroom%20Update.pdf'),
    ('GoGuardian Admin (reseller price list 2024, 1-1,499 seats)', 7.50,
     'https://www.clearwinds.net/wp-content/uploads/2024/02/Price-List-GoGuardian.pdf'),
    ('GoGuardian Admin (reseller price list 2024, 40,000+ seats)', 3.25,
     'https://www.clearwinds.net/wp-content/uploads/2024/02/Price-List-GoGuardian.pdf'),
]

# Assumptions: (low, middle, high)
ASSUME = {
    'pages_per_student_day': (100, 250, 600),      # page loads checked per student per school day
    'school_day_hours': (6.0, 7.0, 8.0),
    'peak_factor': (2.0, 3.0, 5.0),                 # busiest minutes vs. the day's average load
    'target_utilisation': (0.5, 0.7, 0.85),         # share of capacity used at peak (headroom)
    'server_cost_usd': (900, 1300, 1800),          # PC with an RTX 3070-class GPU (used GPU + new parts)
    'lifetime_years': (3, 4, 5),
    'server_watts': (150, 220, 300),               # average draw while school is in session
    'usd_per_kwh': (0.12, 0.17, 0.25),
    'school_days': (175, 180, 185),
    'staff_hours_per_year': (20, 80, 200),          # district: updates, list changes, unblock requests
    'staff_hours_per_extra_server': (2, 8, 20),     # each server after the first: patching, hardware faults
    'staff_usd_per_hour': (35, 50, 75),
}
DISTRICT_SIZES = (500, 2000, 10000, 40000)


def capacity_from_stress(path, p95_limit):
    levels = pd.read_csv(os.path.join(path, 'stress_levels.csv'))
    ok = levels[(levels['p95_s'] <= p95_limit) & (levels['errors'] == 0)]
    row = (ok if len(ok) else levels).sort_values('pages_per_s').iloc[-1]
    return float(row['pages_per_s']), f'measured (stress test, {int(row["level"])} devices at once, p95 {row["p95_s"]:.2f}s)'


def capacity_estimate(scores, pieces_per_page, review_share, review_s):
    z = np.load(scores)
    text_s = float(z['DeBERTa-v3|test|seconds'])   # 13,000 domains + 13,000 texts, batched
    per_item = text_s / len(z['rows_test'])
    page_s = per_item * (pieces_per_page + 1) + review_share * pieces_per_page * review_s
    return 1 / page_s, (f'ESTIMATED from batched scoring ({per_item * 1000:.1f} ms per item) and the reviewer '
                        f'({review_s:.2f}s per piece, {review_share:.0%} of pieces reviewed); replace with the stress test')


def yearly(a, capacity, students):
    day_s = a['school_day_hours'] * 3600
    per_server = capacity * day_s * a['target_utilisation'] / (a['pages_per_student_day'] * a['peak_factor'])
    servers = max(1, int(np.ceil(students / per_server)))
    hardware = servers * a['server_cost_usd'] / a['lifetime_years']
    power = servers * a['server_watts'] / 1000 * a['school_day_hours'] * a['school_days'] * a['usd_per_kwh']
    staff = (a['staff_hours_per_year'] + (servers - 1) * a['staff_hours_per_extra_server']) * a['staff_usd_per_hour']
    total = hardware + power + staff
    return dict(students=students, students_per_server=per_server, servers=servers, hardware_usd=hardware,
                power_usd=power, staff_usd=staff, total_usd=total, usd_per_student=total / students)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('out_dir')
    ap.add_argument('--stress', help='folder with stress_levels.csv from evaluation/stress_test.py')
    ap.add_argument('--scores', default=os.path.join(os.path.dirname(__file__), 'data', 'scores_2026-11-12.npz'))
    ap.add_argument('--p95-limit', type=float, default=2.0, help='slowest acceptable 95th-percentile answer (s)')
    ap.add_argument('--pieces', type=int, default=5, help='pieces of text per page (estimate only)')
    ap.add_argument('--review-share', type=float, default=0.0,
                    help='share of pieces the LLM reviews (estimate only; 0 = no reviewer, the default server; about 10%% of ordinary text is flagged)')
    ap.add_argument('--review-s', type=float, default=0.115, help='reviewer seconds per piece (estimate only)')
    args = ap.parse_args()

    if args.stress:
        capacity, source = capacity_from_stress(args.stress, args.p95_limit)
    else:
        capacity, source = capacity_estimate(args.scores, args.pieces, args.review_share, args.review_s)
    mid = {k: v[1] for k, v in ASSUME.items()}

    base = pd.DataFrame([yearly(mid, capacity, n) for n in DISTRICT_SIZES])
    sens = []
    for key, (lo, m, hi) in ASSUME.items():
        for label, value in (('low', lo), ('high', hi)):
            a = dict(mid, **{key: value})
            r = yearly(a, capacity, 2000)
            sens.append(dict(assumption=key, case=label, value=value, usd_per_student=r['usd_per_student'],
                             servers=r['servers']))
    sens = pd.DataFrame(sens)
    cap = []
    for factor in (0.25, 0.5, 1, 2, 4):
        r = yearly(mid, capacity * factor, 2000)
        cap.append(dict(capacity_pages_per_s=capacity * factor, capacity_factor=factor,
                        students_per_server=r['students_per_server'], usd_per_student=r['usd_per_student']))
    cap = pd.DataFrame(cap)
    worst = {k: (v[2] if k not in ('target_utilisation', 'school_day_hours', 'lifetime_years') else v[0])
             for k, v in ASSUME.items()}
    best = {k: (v[0] if k not in ('target_utilisation', 'school_day_hours', 'lifetime_years') else v[2])
            for k, v in ASSUME.items()}
    corners = pd.DataFrame([dict(case=c, **yearly(a, capacity, n)) for (c, a), n in
                            itertools.product((('all assumptions favourable', best), ('middle', mid),
                                               ('all assumptions unfavourable', worst)), DISTRICT_SIZES)])

    scen = []
    if not args.stress:
        for label, share in (('text model only (no LLM review)', 0.0),
                             ('LLM reviews 10% of pieces (ordinary browsing)', 0.1),
                             ('LLM reviews 25% of pieces', 0.25), ('LLM reviews 50% of pieces (balanced test set)', 0.5)):
            c, _ = capacity_estimate(args.scores, args.pieces, share, args.review_s)
            r = yearly(mid, c, 2000)
            scen.append(dict(setup=label, pages_per_s=c, students_per_server=r['students_per_server'],
                             servers=r['servers'], usd_per_student=r['usd_per_student']))
    scen = pd.DataFrame(scen)
    os.makedirs(args.out_dir, exist_ok=True)
    base.to_csv(os.path.join(args.out_dir, 'cost_model.csv'), index=False)
    sens.to_csv(os.path.join(args.out_dir, 'cost_sensitivity.csv'), index=False)
    corners.to_csv(os.path.join(args.out_dir, 'cost_corners.csv'), index=False)
    vend = pd.DataFrame(VENDORS, columns=['product', 'usd_per_student_year', 'source'])
    with open(os.path.join(args.out_dir, 'cost_model.md'), 'w', encoding='utf-8') as fh:
        fh.write('# Cost per student per year: school-run filter server vs. commercial filters\n\n')
        fh.write(f'Server capacity: **{capacity:.1f} pages per second** - {source}.\n\n')
        fh.write('GPU: RTX 3070, undervolted, +200 MHz memory clock (see gpu_settings.txt of the stress test).\n\n')
        if len(scen):
            fh.write('## How much the LLM review costs (2,000 students, middle assumptions)\n\n'
                     + md_table(scen, floatfmt='.2f') + '\n\n')
        fh.write('## Middle assumptions\n\n' + md_table(base, floatfmt='.2f') + '\n\n')
        fh.write('## Assumptions (low / middle / high)\n\n' + md_table(pd.DataFrame(
            [dict(assumption=k, low=v[0], middle=v[1], high=v[2]) for k, v in ASSUME.items()]), floatfmt='.2f') + '\n\n')
        fh.write('## Sensitivity (2,000 students; one assumption at a time)\n\n' + md_table(sens, floatfmt='.2f') + '\n\n')
        fh.write('## If the server were slower or faster (2,000 students)\n\n' + md_table(cap, floatfmt='.2f') + '\n\n')
        fh.write('## All assumptions favourable / unfavourable at once\n\n' + md_table(corners, floatfmt='.2f') + '\n\n')
        fh.write('## Published vendor prices (filter only, per student per year)\n\n' + md_table(vend, floatfmt='.2f') + '\n\n')
        fh.write('Not included on either side: the school network itself, counselling time for danger reports, '
                 'devices, and vendor features outside filtering (classroom screen view, parent apps). Vendor prices '
                 'are list or cooperative-contract prices; districts negotiate their own.\n')
    print(f'capacity {capacity:.1f} pages/s ({source})')
    print(base.round(2).to_string(index=False))
    if len(scen):
        print(scen.round(2).to_string(index=False))


if __name__ == '__main__':
    main()
