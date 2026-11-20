"""Find domains that imitate a well-known site (typosquatting), which phishing uses and the domain model misses.

The robustness tests (evaluation/robustness.py) showed that the domain model almost never blocks near-identical
look-alikes such as g0ogle.com (7-17% blocked). This rule-based check is run next to the model in filter_server.py.
A domain is a look-alike of a brand (the name of one of the BRAND_TOP best-ranked trusted sites, 5+ letters) when:
  1. its name is equal to the brand after undoing look-alike characters (g00gle, rnicrosoft: 0->o, 1->l/i, 3->e,
     rn->m, vv->w), or one letter was added, dropped or two neighbours swapped (gooogle, amazn, googel);
     a plain change of one letter is not enough (batimes vs latimes are two real newspapers);
  2. its name contains the brand plus a login/account word (paypal-login, secure-apple-account);
  3. its name is the brand on a cheap generic ending often used for phishing (google.xyz, paypal.top);
     country endings are left alone (google.ua is Google).
Trusted sites (trusted_main_domains.txt) are never look-alikes.
"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
BRAND_TOP = 2000
LURE_WORDS = ('login', 'signin', 'secure', 'account', 'verify', 'update', 'wallet', 'auth', 'billing',
              'password', 'recovery', 'confirm', 'unlock')
RISKY_ENDINGS = {'xyz', 'top', 'click', 'online', 'site', 'icu', 'buzz', 'live', 'shop', 'store', 'cfd', 'sbs', 'rest',
                 'monster', 'quest', 'cyou', 'support', 'help', 'link', 'info', 'win', 'bond', 'lol', 'mom', 'vip', 'tk',
                 'ml', 'ga', 'cf', 'gq', 'work', 'fun', 'space', 'website'}
COMMON_WORDS = {'service', 'services', 'science', 'action', 'support', 'account', 'secure', 'update', 'online',
                'mobile', 'travel', 'health', 'school', 'market', 'global', 'search', 'domain', 'media', 'video',
                'music', 'games', 'store', 'world', 'local', 'cloud', 'email', 'login', 'apple', 'amazon'}
LOOKS = [('rn', 'm'), ('vv', 'w'), ('0', 'o'), ('1', 'l'), ('1', 'i'), ('3', 'e'), ('5', 's'), ('4', 'a'), ('7', 't')]

_brands = None
_trusted = None


def _load():
    """Brand names from the best-ranked trusted sites, in rank order (the trusted list is sorted by name, so the
    rank comes from domains.db when it is there, else the first BRAND_TOP names of the list)."""
    global _brands, _trusted
    import filter_server as fs
    fs.main_domain('example.com')
    _trusted = fs._trusted
    ranked = []
    db = os.path.join(HERE, 'domains.db')
    if os.path.exists(db):
        import sqlite3
        con = sqlite3.connect(db)
        ranked = [d for (d,) in con.execute('select domain from dataset where label = 0 and domain = reg_domain '
                                            'and tranco_rank is not null order by tranco_rank limit ?', (BRAND_TOP * 2,))
                  if d in _trusted][:BRAND_TOP]
    if not ranked:
        ranked = sorted(_trusted)[:BRAND_TOP]
    _brands = {}
    for d in ranked:
        name = name_of(d)
        if len(name) >= 5 and name.isalpha() and (name not in COMMON_WORDS or name in ('apple', 'amazon')):
            _brands.setdefault(name, d)


def name_of(domain):
    import filter_server as fs
    reg = fs.registrable(domain)
    return reg.split('.')[0]


def _one_edit(a, b):
    """True when a and b differ by one added or dropped letter, or two swapped neighbours (not a changed letter)."""
    if a == b or abs(len(a) - len(b)) > 1:
        return False
    if len(a) == len(b):
        diff = [i for i in range(len(a)) if a[i] != b[i]]
        return len(diff) == 2 and diff[1] == diff[0] + 1 and a[diff[0]] == b[diff[1]] and a[diff[1]] == b[diff[0]]
    if len(a) > len(b):
        a, b = b, a
    i = 0
    while i < len(a) and a[i] == b[i]:
        i += 1
    return a[i:] == b[i + 1:]


def _unlook(name):
    variants = {name}
    for src, dst in LOOKS:
        variants |= {v.replace(src, dst) for v in variants}
    return variants


def lookalike_of(host):
    """The trusted site a host imitates (e.g. 'google.com'), or None."""
    if _brands is None:
        _load()
    import filter_server as fs
    reg = fs.registrable(host)
    if reg in _trusted:
        return None
    name, _, ending = reg.partition('.')
    plain = name.replace('-', '')
    for variant in _unlook(plain):
        if variant in _brands:
            if variant != plain:
                return _brands[variant]                      # g00gle.com, rnicrosoft.com
            if ending.split('.')[-1] in RISKY_ENDINGS:
                return _brands[variant]                      # google.xyz
    if len(plain) >= 6:
        for brand, site in _brands.items():
            if len(brand) >= 6 and abs(len(brand) - len(plain)) <= 1 and _one_edit(plain, brand):
                return site                                  # gooogle.com, amazn.com
    parts = name.split('-')
    if len(parts) > 1 or any(w in name for w in LURE_WORDS):
        for brand, site in _brands.items():
            if brand in name and any(w in name for w in LURE_WORDS):
                return site                                  # paypal-login.com, secure-apple-account.com
    return None


if __name__ == '__main__':
    for h in ['g00gle.com', 'gooogle.com', 'paypal-login.com', 'google.xyz', 'google.com', 'docs.google.com',
              'applebees.com', 'secure-chase-account.com', 'wikipedia.org', 'khanacademy.org', 'rnicrosoft.com']:
        print(f'{h:28} -> {lookalike_of(h)}')
