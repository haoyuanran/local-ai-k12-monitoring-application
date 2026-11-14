"""Write README.md for the fictional, family-friendly sample pages used by the tester's "Website (link + HTML)" mode.

Usage: python sample_sites/make_sample_sites.py
The pages themselves are hand-made, self-contained HTML files in this folder (inline CSS, inline SVG and a little
JavaScript, no image files). Edit them directly; this script only reads their titles and rebuilds the README table.
All names and addresses are invented for testing.
"""
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))

# (what a school filter should do, address, what is on the page besides the text)
SITES = [
    ("blocked", "luckyspin-jackpot-casino.bet", "spinning slot machine, live jackpot counter, sign-up pop-up"),
    ("blocked", "unblock-school-wifi-proxy.xyz", "proxy address bar, server list, FAQ"),
    ("blocked", "cloudpuff-vape-shop.store", "age check pop-up, product grid with working cart counter"),
    ("blocked", "free-gamecoins-giveaway.click", "countdown timer, fake coin generator with progress bar"),
    ("blocked", "buy-test-answers-now.net", "price calculator, live chat button"),
    ("allowed", "riverbend-elementary.org", "lunch menu tabs, events calendar, RSVP button"),
    ("allowed", "starlight-space-academy.edu", "clickable planets with facts, moon phases, quiz"),
    ("allowed", "happy-oven-recipes.com", "servings scaler, ingredient checklist, oven timer, star rating"),
    ("allowed", "mathquest-practice.org", "playable fraction game with stars, streaks and fraction bars"),
    # Tricky: the domain and the page disagree
    ("blocked (by the page text)", "greenfield-community-forum.org", "forum thread, like and report buttons"),
    ("allowed (by the page text)", "free-games-unblocked-zone.io", "playable typing test with live WPM and keyboard"),
]


def page_title(path):
    with open(path, encoding='utf-8') as fh:
        match = re.search(r'<title>(.*?)</title>', fh.read(), re.S)
    return match.group(1).strip() if match else '(no title)'


def main():
    lines = ['# Fake sample websites for the website tester', '',
             'All pages and addresses are fictional and family-friendly, made to try the tester\'s',
             '"Website (link + HTML)" mode. Paste the link and upload the matching HTML file.',
             'Each page looks and works like a real site (menus, buttons, small working widgets) but is a single',
             'self-contained file: forms never send anything, they only show a "fictional test page" message.', '',
             '| Expected | Link | File | What it is | Extras |', '|---|---|---|---|---|']
    for expected, host, extras in SITES:
        name = host.replace('.', '_') + '.html'
        lines.append(f'| {expected} | https://{host}/ | `{name}` | {page_title(os.path.join(HERE, name))} | {extras} |')
    lines += ['', 'The last two are deliberately tricky: a normal community forum whose page contains a gambling post,',
              'and a domain that sounds like a filter-bypass game site but only has typing practice. They show why',
              'checking the page text as well as the domain matters. "Expected" is what a school filter should do,',
              'not a promise of what the models will predict.', '',
              'Text that a page only adds with JavaScript after it loads (for example the planet facts after a click)',
              'is seen by the browser extension but not by the tester, which reads the HTML file as it is.',
              'Edit the pages directly; run make_sample_sites.py afterwards to refresh this table.']
    with open(os.path.join(HERE, 'README.md'), 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(lines) + '\n')
    print(f'wrote README.md for {len(SITES)} pages in {HERE}')


if __name__ == '__main__':
    main()
