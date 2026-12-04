"""School-wide allowlist and blocklist for the filter server (stored in policy/).

  policy/allowlist_preloaded.txt   shipped list of educational, school-tool and crisis-help sites
  policy/allowlist.txt             sites the school's admins added (e.g. approved unblock requests)
  policy/blocklist.txt             sites the school's admins always block

An entry matches the site and all its subdomains. Allowlisted sites skip the domain check (their text is still
checked); blocklisted sites are blocked without running any model. The blocklist wins over the allowlist.
"""
import os
import threading

HERE = os.path.dirname(os.path.abspath(__file__))
POLICY_DIR = os.path.join(HERE, 'policy')
FILES = {'preloaded': 'allowlist_preloaded.txt', 'allow': 'allowlist.txt', 'block': 'blocklist.txt'}
_lock = threading.Lock()
_lists = None


def _read(name):
    path = os.path.join(POLICY_DIR, FILES[name])
    if not os.path.exists(path):
        return []
    with open(path, encoding='utf-8') as fh:
        return [line.strip().lower() for line in fh if line.strip() and not line.lstrip().startswith('#')]


def load():
    global _lists
    with _lock:
        _lists = {name: set(_read(name)) for name in FILES}
    return _lists


def lists():
    return _lists if _lists is not None else load()


def _matches(host, entries):
    host = host.lower().strip('.')
    if host.startswith('www.'):
        host = host[4:]
    parts = host.split('.')
    return next((e for e in ('.'.join(parts[i:]) for i in range(len(parts) - 1)) if e in entries), None)


def decide(host):
    """('block', entry), ('allow', entry) or (None, None) for a host."""
    ls = lists()
    hit = _matches(host, ls['block'])
    if hit:
        return 'block', hit
    hit = _matches(host, ls['allow']) or _matches(host, ls['preloaded'])
    return ('allow', hit) if hit else (None, None)


def staff_allowed(host):
    """True if the school's staff allowed this site themselves (their allowlist, e.g. an approved unblock request),
    not only the shipped preloaded list. Such sites are not blocked for their page text either."""
    ls = lists()
    return not _matches(host, ls['block']) and _matches(host, ls['allow']) is not None


def add(name, host):
    """Add a site to the admins' allowlist ('allow') or blocklist ('block'); returns the stored entry."""
    assert name in ('allow', 'block')
    entry = host.lower().strip().strip('.')
    entry = entry[4:] if entry.startswith('www.') else entry
    if not entry or ' ' in entry or '/' in entry:
        raise ValueError(f'Not a site name: {host!r}')
    os.makedirs(POLICY_DIR, exist_ok=True)
    with _lock:
        current = set(_read(name))
        if entry not in current:
            with open(os.path.join(POLICY_DIR, FILES[name]), 'a', encoding='utf-8') as fh:
                fh.write(entry + '\n')
    load()
    return entry


def remove(name, host):
    assert name in ('allow', 'block')
    path = os.path.join(POLICY_DIR, FILES[name])
    with _lock:
        keep = [e for e in _read(name) if e != host.lower()]
        with open(path, 'w', encoding='utf-8') as fh:
            fh.write(''.join(e + '\n' for e in keep))
    load()


def summary():
    ls = lists()
    return {'preloaded': sorted(ls['preloaded']), 'allow': sorted(ls['allow']), 'block': sorted(ls['block'])}
