"""Build trusted_main_domains.txt for filter_server.py from domains.db.

The domain model learned that subdomains look blocked: in its training data almost every subdomain is blocked
(most blocked domains are pages on hosting platforms such as name.blogspot.com, most allowed ones are bare domains).
It therefore blocks drive.google.com or teams.microsoft.com. The filter server judges such a host by its main
(registrable) domain instead, but only when that main domain is in this list:

  - the main domain itself is labeled allowed in domains.db,
  - it is in the Tranco top TOP_RANK (a well-known site), and
  - it is not a hosting platform: fewer than PLATFORM_MIN blocked subdomains in domains.db
    (so blogspot.*, tumblr.com, github.io, weebly.com ... are never in the list and their pages are judged on their own).

Usage:  python make_trusted_domains.py [--top-rank 100000] [--platform-min 20]
"""
import argparse
import os
import sqlite3

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--top-rank', type=int, default=100_000)
    parser.add_argument('--platform-min', type=int, default=20)
    args = parser.parse_args()

    con = sqlite3.connect(os.path.join(HERE, 'domains.db'))
    platforms = {d for (d,) in con.execute(
        'select reg_domain from dataset where label = 1 and domain != reg_domain group by reg_domain having count(*) >= ?',
        (args.platform_min,))}
    trusted = sorted(d for (d,) in con.execute(
        'select reg_domain from dataset where domain = reg_domain and label = 0 and tranco_rank <= ?', (args.top_rank,))
        if d not in platforms)
    out = os.path.join(HERE, 'trusted_main_domains.txt')
    with open(out, 'w', encoding='utf-8') as fh:
        fh.write(f'# Built by make_trusted_domains.py (top rank {args.top_rank}, platform min {args.platform_min}); '
                 f'{len(trusted)} domains, {len(platforms)} hosting platforms left out.\n')
        fh.write('\n'.join(trusted) + '\n')
    print(f'{len(trusted):,} trusted main domains -> {out} ({len(platforms):,} hosting platforms left out)')


if __name__ == '__main__':
    main()
