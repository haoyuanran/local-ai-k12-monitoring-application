"""Two extra domain test sets that the original test split cannot provide.

1. depth_balanced.csv: domains from domains.db that were not among the run's training or validation rows
   (each run trains on a sample, see export_split.py), so the models have not seen them, with the same number of allowed and blocked rows at each subdomain depth
   (0 = example.com, 1 = docs.example.com, 2+ = a.b.example.com; ICANN suffixes only, so name.blogspot.com is depth 1).
   In the training data subdomains are almost always blocked, so this shows whether a model judges the site or
   only counts dots.
2. school_hosts.csv: hand-picked hosts that students use for school (Google Workspace, Microsoft 365, learning
   platforms, reference and crisis-help sites). All should be allowed.

Usage: python evaluation/make_domain_testsets.py SPLIT.pkl [--per-cell 1500]
"""
import argparse
import os
import pickle
import random
import sqlite3

import pandas as pd
import tldextract

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(HERE)
OUT = os.path.join(HERE, 'data')

SCHOOL_HOSTS = """
google.com docs.google.com drive.google.com mail.google.com classroom.google.com accounts.google.com meet.google.com
calendar.google.com sites.google.com forms.google.com script.google.com scholar.google.com earth.google.com
translate.google.com keep.google.com jamboard.google.com assignments.google.com myaccount.google.com chat.google.com
support.google.com books.google.com arts.google.com forms.gle edu.google.com
office.com www.office.com outlook.office.com login.microsoftonline.com teams.microsoft.com onedrive.live.com
learn.microsoft.com support.microsoft.com forms.office.com sway.cloud.microsoft
canvas.instructure.com instructure.com app.schoology.com schoology.com launchpad.classlink.com classlink.com clever.com
student.desmos.com desmos.com www.khanacademy.org khanacademy.org quizlet.com kahoot.it create.kahoot.it
edpuzzle.com nearpod.com app.nearpod.com padlet.com www.canva.com canva.com www.brainpop.com www.ixl.com
www.turnitin.com www.commonlit.org newsela.com www.flocabulary.com www.prodigygame.com code.org studio.code.org
scratch.mit.edu www.typing.com www.typingclub.com www.duolingo.com www.readworks.org www.gimkit.com www.blooket.com
www.quizizz.com wayground.com www.peardeck.com app.peardeck.com www.seesaw.me app.seesaw.me
www.powerschool.com www.infinitecampus.com www.aleks.com www.deltamath.com www.mathway.com www.geogebra.org
www.wolframalpha.com en.wikipedia.org simple.wikipedia.org www.britannica.com kids.britannica.com
www.nasa.gov science.nasa.gov www.nationalgeographic.com kids.nationalgeographic.com www.smithsonianmag.com
www.loc.gov www.archives.gov www.pbslearningmedia.org www.pbs.org www.ted.com ed.ted.com www.coursera.org
www.edx.org ocw.mit.edu www.collegeboard.org apstudents.collegeboard.org satsuite.collegeboard.org www.act.org
www.commonapp.org studentaid.gov www.purdue.edu owl.purdue.edu www.dictionary.com www.merriam-webster.com
www.thesaurus.com www.grammarly.com www.noredink.com www.easybib.com www.github.com github.com
docs.python.org www.w3schools.com developer.mozilla.org stackoverflow.com
988lifeline.org www.crisistextline.org www.thetrevorproject.org www.samhsa.gov www.stopbullying.gov
www.youtube.com youtube.com www.zoom.us zoom.us
""".split()


def depth(ext, host):
    sub = ext(host).subdomain
    sub = sub[4:] if sub.startswith('www.') else ('' if sub == 'www' else sub)
    return 0 if not sub else min(sub.count('.') + 1, 2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('split')
    parser.add_argument('--per-cell', type=int, default=1500)
    args = parser.parse_args()
    os.makedirs(OUT, exist_ok=True)
    ext = tldextract.TLDExtract(include_psl_private_domains=False, suffix_list_urls=())

    with open(args.split, 'rb') as fh:
        split = pickle.load(fh)
    df = split['df']
    seen_rows = [r for g in split['groups'].values() for r in (g['train'], g['val'])]
    import numpy as np
    seen = df.iloc[np.concatenate(seen_rows)]
    seen = pd.DataFrame({'domain': seen.loc[seen['kind'] == 'domain', 'item_raw'].unique()})
    con = sqlite3.connect(os.path.join(PROJECT, 'domains.db'))
    con.execute('create temp table seen (domain text primary key)')   # temporary: domains.db is not changed
    con.executemany('insert or ignore into seen values (?)', ((d,) for d in seen['domain']))
    print(f'{len(seen):,} training/validation domains excluded')
    random.seed(42)
    frames = []
    for label in (0, 1):
        # A large random pool of unseen rows, then fill each depth bucket
        pool = pd.read_sql(
            "select domain, label, categories, sources, tranco_rank from dataset "
            "where label = ? and action != 'restrict' and coalesce(conflict, 0) = 0 "
            "and domain not in (select domain from seen) order by random() limit 400000", con, params=(label,))
        pool['depth'] = [depth(ext, d) for d in pool['domain']]
        for d in (0, 1, 2):
            part = pool[pool['depth'] == d]
            frames.append(part.sample(min(args.per_cell, len(part)), random_state=42))
            print(f'label {label} depth {d}: {len(part):,} in pool, kept {min(args.per_cell, len(part)):,}')
    out = pd.concat(frames, ignore_index=True)
    out.to_csv(os.path.join(OUT, 'depth_balanced.csv'), index=False)
    print('depth_balanced.csv:', len(out), 'rows')
    print(out.groupby(['depth', 'label']).size().unstack())

    hosts = sorted(set(h[4:] if h.startswith('www.') else h for h in SCHOOL_HOSTS))
    school = pd.DataFrame({'domain': hosts, 'label': 0})
    school['depth'] = [depth(ext, h) for h in school['domain']]
    school.to_csv(os.path.join(OUT, 'school_hosts.csv'), index=False)
    print('school_hosts.csv:', len(school), 'hosts; by depth', school['depth'].value_counts().to_dict())


if __name__ == '__main__':
    main()
