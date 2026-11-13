#!/usr/bin/env python3
"""
Combine the Tranco Top 1M, the UT1 (Université Toulouse Capitole) blacklist
and extra open blocklists into a single SQLite database for a K-12 web filter
and for training a URL/domain classifier.

Inputs (local files, or fetched with --download):
  * Tranco      top-1m.csv or top-1m.csv.zip           ("rank,domain", no header)
  * UT1         blacklists.tar.gz, or an extracted "blacklists/" directory
  * Extra lists (always downloaded into --raw-dir unless --no-extra-lists):
      The Block List Project (github.com/blocklistproject/Lists, Unlicense /
      MIT): gambling, porn, drugs, vaping, piracy, torrent, phishing, malware,
      ransomware, scam, fraud, crypto, abuse and redirect lists. Their
      categories are stored with a "blp_" prefix (blp_gambling, ...).
      Phishing.Database (github.com/mitchellkrogza/Phishing.Database, MIT):
      active phishing domains, stored as "phishdb_phishing".

Output tables:
  category_policy  UT1 category -> action (block / restrict / allow / ignore)
  tranco           (rank, domain)                       raw Tranco entries
  ut1              (entry, host, reg_domain, path, category, kind)  raw UT1 and extra-list entries
  dataset          one row per domain with its K-12 action  <- filter / training
  url_rules        view of UT1 entries that only cover a path, not a whole domain
  sources          what was imported, from where, when

K-12 policy (see CATEGORY_POLICY below; override with --policy FILE.csv):
  block      Content a school must or normally does block. Includes the
             CIPA "harmful to minors" categories (adult, lingerie,
             mixed_adult; flagged cipa=1), gambling, drugs, dating, hate and
             violence, malware/phishing, filter circumvention (proxies, VPNs,
             DNS-over-HTTPS), exam cheating and piracy.
  restrict   Age- or context-dependent: social media, games, chat, video,
             webmail, ads, ... Block for students by default, allow for staff
             or per grade level as the district decides.
  allow      Known-safe categories (child, educational_games, press, ...).
  ignore     Lists that must not be used for blocking: strict_redirector and
             strong_redirector include mainstream search engines, and the
             *_pix lists are only for French exam sessions.

  When a domain is in several categories the strictest action wins
  (block > restrict > allow), so e.g. an adult domain also listed under
  sexual_education is still blocked.

Columns of `dataset`:
  action       block / restrict / allow, or "uncategorized" for Tranco
               domains that UT1 does not list. Popular is NOT the same as
               safe: decide per district whether uncategorized is allowed.
  label        1 if action = block, else 0 (binary training target)
  cipa         1 if the domain is in a CIPA "harmful to minors" category
  categories   UT1 categories the domain is listed in (comma separated)
  groups       policy groups of those categories (adult, security, ...)
  tranco_rank  Tranco rank of the domain, or of its registered domain
  conflict     1 for security blocks (malware, phishing, ...) whose domain or
               registered domain is in Tranco. These are often compromised
               hosts or shared platforms (sites.google.com) - review them.

Matching: a UT1 domain entry also covers all of its subdomains. Use
classify() from this module, or --lookup, which checks the host and every
parent domain plus the path-level url_rules:

  python build_domain_db.py --out domains.db --lookup https://sub.example.com/page

Registered domains are computed with `tldextract` if it is installed
(pip install tldextract); otherwise the host itself is used.

Examples:
  python build_domain_db.py --tranco top-1m.csv.zip --ut1 blacklists.tar.gz --out domains.db
  python build_domain_db.py --download --out domains.db
  python build_domain_db.py --download --out domains.csv   # CSV only, no database
  python build_domain_db.py --download --csv domains.csv   # database + CSV copy
  python build_domain_db.py --write-policy policy.csv   # edit, then --policy policy.csv

UT1 is published under CC BY-SA 4.0; credit Université Toulouse Capitole if
you redistribute the database. The Block List Project lists are public domain
(Unlicense; the list headers say MIT) and Phishing.Database is MIT licensed.
"""

import argparse
import csv
import gzip
import io
import os
import sqlite3
import ssl
import sys
import tarfile
import time
import urllib.error
import urllib.request
import zipfile
from datetime import datetime, timezone
from urllib.parse import urlsplit

TRANCO_URL = "https://tranco-list.eu/top-1m.csv.zip"
UT1_URL = "https://dsi.ut-capitole.fr/blacklists/download/blacklists.tar.gz"
BLP_URL = "https://raw.githubusercontent.com/blocklistproject/Lists/master/alt-version/{}-nl.txt"
BLP_LISTS = ["gambling", "porn", "drugs", "vaping", "piracy", "torrent", "phishing", "malware",
             "ransomware", "scam", "fraud", "crypto", "abuse", "redirect"]
EXTRA_LISTS = {f"blp_{name}": BLP_URL.format(name) for name in BLP_LISTS}
EXTRA_LISTS["phishdb_phishing"] = ("https://raw.githubusercontent.com/mitchellkrogza/"
                                   "Phishing.Database/master/phishing-domains-ACTIVE.txt")
USER_AGENT = "ma-research-dataset-builder"

BATCH = 50_000
SEVERITY = {"ignore": -1, "uncategorized": 0, "allow": 1, "restrict": 2, "block": 3}

# UT1 category -> (action, group, cipa). Category names are the directory
# names inside the UT1 archive.
CATEGORY_POLICY = {
    # CIPA: visual depictions that are obscene / harmful to minors
    "adult":               ("block", "adult", 1),
    "lingerie":            ("block", "adult", 1),
    "mixed_adult":         ("block", "adult", 1),
    # Mature content
    "dating":              ("block", "mature", 0),
    "gambling":            ("block", "mature", 0),
    "arjel":               ("block", "mature", 0),       # licensed betting (FR)
    "drogue":              ("block", "mature", 0),       # drugs
    "agressif":            ("block", "violence_hate", 0),  # racist / hate sites
    "dangerous_material":  ("block", "violence_hate", 0),  # explosives, poison
    "sect":                ("restrict", "mature", 0),
    # Security threats
    "malware":             ("block", "security", 0),
    "phishing":            ("block", "security", 0),
    "cryptojacking":       ("block", "security", 0),
    "ddos":                ("block", "security", 0),
    "stalkerware":         ("block", "security", 0),
    "dialer":              ("block", "security", 0),
    "hacking":             ("block", "security", 0),
    # Filter circumvention
    "redirector":          ("block", "circumvention", 0),  # web proxies
    "residential-proxies": ("block", "circumvention", 0),
    "vpn":                 ("block", "circumvention", 0),
    "doh":                 ("block", "circumvention", 0),  # DNS-over-HTTPS servers
    # Academic integrity / piracy
    "tricheur":            ("block", "academic_integrity", 0),  # exam cheating
    "warez":               ("block", "piracy", 0),
    # Age- or context-dependent
    "social_networks":     ("restrict", "social", 0),
    "chat":                ("restrict", "social", 0),
    "forums":              ("restrict", "social", 0),
    "blog":                ("restrict", "social", 0),
    "webmail":             ("restrict", "social", 0),
    "games":               ("restrict", "entertainment", 0),
    "audio-video":         ("restrict", "entertainment", 0),
    "radio":               ("restrict", "entertainment", 0),
    "celebrity":           ("restrict", "entertainment", 0),
    "manga":               ("restrict", "entertainment", 0),
    "mobile-phone":        ("restrict", "entertainment", 0),
    "astrology":           ("restrict", "entertainment", 0),
    "shopping":            ("restrict", "commerce", 0),
    "bitcoin":             ("restrict", "commerce", 0),
    "publicite":           ("restrict", "ads", 0),
    "marketingware":       ("restrict", "ads", 0),
    "fakenews":            ("restrict", "misinformation", 0),
    "ai":                  ("restrict", "tools", 0),
    "download":            ("restrict", "tools", 0),
    "filehosting":         ("restrict", "tools", 0),
    "shortener":           ("restrict", "tools", 0),  # can hide the real destination
    "dynamic-dns":         ("restrict", "tools", 0),
    "remote-control":      ("restrict", "tools", 0),
    "webhosting":          ("restrict", "tools", 0),
    "reaffected":          ("restrict", "tools", 0),  # domain changed owner/content
    # Known safe
    "child":               ("allow", "education", 0),  # UT1's whitelist for young children
    "educational_games":   ("allow", "education", 0),
    "sexual_education":    ("allow", "education", 0),
    "translation":         ("allow", "education", 0),
    # Toulouse university library list; lists proxies such as beproxxy.ml as allowed
    "liste_bu":            ("ignore", "unused", 0),
    "press":               ("allow", "news", 0),
    "sports":              ("allow", "general", 0),
    "cooking":             ("allow", "general", 0),
    # UT1's jobsearch list (~60k) is full of spam and crypto-scam domains
    # (byrqcoin-trading.com, cdn.puname.top), so it is not a safe "allow" list.
    "jobsearch":           ("restrict", "general", 0),
    "bank":                ("allow", "general", 0),
    "financial":           ("allow", "general", 0),
    "associations_religieuses": ("allow", "general", 0),
    "cleaning":            ("allow", "infrastructure", 0),
    "update":              ("allow", "infrastructure", 0),
    # The Block List Project (blp_*) and Phishing.Database (phishdb_*)
    "blp_porn":            ("block", "adult", 1),
    "blp_gambling":        ("block", "mature", 0),
    "blp_drugs":           ("block", "mature", 0),
    "blp_vaping":          ("block", "mature", 0),
    "blp_phishing":        ("block", "security", 0),
    "blp_malware":         ("block", "security", 0),
    "blp_ransomware":      ("block", "security", 0),
    "blp_scam":            ("block", "security", 0),
    "blp_fraud":           ("block", "security", 0),
    "blp_crypto":          ("block", "security", 0),   # mining and crypto scams
    "blp_abuse":           ("block", "security", 0),   # "domains involved in abuse"
    "blp_piracy":          ("block", "piracy", 0),
    "blp_torrent":         ("block", "piracy", 0),
    "blp_redirect":        ("restrict", "tools", 0),   # URL shorteners, like UT1 shortener
    "phishdb_phishing":    ("block", "security", 0),
    # Not suitable for blocking
    "strict_redirector":   ("ignore", "unused", 0),  # includes Google, Bing, ...
    "strong_redirector":   ("ignore", "unused", 0),
    "examen_pix":          ("ignore", "unused", 0),  # French PIX exam only
    "tricheur_pix":        ("ignore", "unused", 0),
}
UNMAPPED_ACTION = "restrict"  # new UT1 categories: fail toward caution

csv.field_size_limit(min(sys.maxsize, 2**31 - 1))

try:
    import tldextract

    _extract = tldextract.TLDExtract(suffix_list_urls=())  # bundled PSL, no network

    def registered_domain(host):
        ext = _extract(host)
        # `registered_domain` was renamed in tldextract 5.3
        if hasattr(type(ext), "top_domain_under_public_suffix"):
            rd = ext.top_domain_under_public_suffix
        else:
            rd = ext.registered_domain
        return rd or host
except ImportError:
    tldextract = None

    def registered_domain(host):
        return host


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# --------------------------------------------------------------------------- #
# Normalisation
# --------------------------------------------------------------------------- #
def split_entry(value):
    """Split a domain, host or URL into (host, path); host is lowercase, no www./port."""
    if not value:
        return None, ""
    value = value.strip()
    if not value or value.startswith("#"):
        return None, ""
    if "://" not in value:
        value = "http://" + value
    try:
        parts = urlsplit(value)
        host = parts.hostname
    except ValueError:
        return None, ""
    if not host:
        return None, ""
    host = host.strip(".")
    if host.startswith("www."):
        host = host[4:]
    if "." not in host:
        return None, ""
    try:
        host = host.encode("idna").decode("ascii")
    except UnicodeError:
        pass
    # Lowercase so changing the case of a path cannot bypass a url rule.
    path = parts.path.rstrip("/").lower()
    return host, path


def normalize_host(value):
    return split_entry(value)[0]


def parent_domains(host):
    """sub.example.co.uk -> [sub.example.co.uk, example.co.uk, co.uk]"""
    labels = host.split(".")
    return [".".join(labels[i:]) for i in range(len(labels) - 1)]


# --------------------------------------------------------------------------- #
# Downloading
# --------------------------------------------------------------------------- #
def ssl_context():
    """System CA store plus certifi's Mozilla bundle, if installed.

    Windows only adds root CAs to its store on demand, so Python can miss
    roots that browsers trust (e.g. HARICA, used by dsi.ut-capitole.fr).
    """
    ctx = ssl.create_default_context()
    try:
        import certifi
        ctx.load_verify_locations(cafile=certifi.where())
    except ImportError:
        pass
    return ctx


def download(url, dest):
    if os.path.exists(dest):
        log(f"Using cached {dest}")
        return dest
    log(f"Downloading {url}")
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    tmp = dest + ".part"
    try:
        resp = urllib.request.urlopen(req, timeout=120, context=ssl_context())
    except urllib.error.URLError as e:
        if isinstance(e.reason, ssl.SSLCertVerificationError):
            sys.exit(f"Certificate check failed for {url}.\n"
                     f"Run `pip install certifi` and try again, or download the file\n"
                     f"in a browser and pass it with --tranco / --ut1.")
        raise
    with resp, open(tmp, "wb") as fh:
        while chunk := resp.read(1 << 20):
            fh.write(chunk)
    os.replace(tmp, dest)
    log(f"Saved {dest} ({os.path.getsize(dest) / 1e6:.1f} MB)")
    return dest


# --------------------------------------------------------------------------- #
# Readers
# --------------------------------------------------------------------------- #
def open_text(path):
    """Open a possibly compressed text file."""
    if path.endswith(".gz"):
        return io.TextIOWrapper(gzip.open(path, "rb"), encoding="utf-8", errors="replace")
    return open(path, encoding="utf-8", errors="replace", newline="")


def read_tranco(path):
    if path.endswith(".zip"):
        zf = zipfile.ZipFile(path)
        name = next(n for n in zf.namelist() if n.endswith(".csv"))
        fh = io.TextIOWrapper(zf.open(name), encoding="utf-8", errors="replace")
    else:
        fh = open_text(path)
    with fh:
        for row in csv.reader(fh):
            if len(row) < 2 or not row[0].strip().isdigit():
                continue
            host = normalize_host(row[1])
            if host:
                yield int(row[0]), host


def _ut1_members(path):
    """Yield (category, kind, line_iterator) for every domains/urls list in UT1."""
    if os.path.isdir(path):
        for root, _dirs, files in os.walk(path):
            for kind in ("domains", "urls"):
                if kind in files:
                    category = os.path.basename(root)
                    with open(os.path.join(root, kind), encoding="utf-8", errors="replace") as fh:
                        yield category, kind, fh
        return
    # Stream the archive; nothing is extracted to disk.
    with tarfile.open(path, "r:*") as tf:
        for member in tf:
            if not member.isfile():
                continue
            parts = member.name.replace("\\", "/").split("/")
            if len(parts) < 2 or parts[-1] not in ("domains", "urls"):
                continue
            fh = tf.extractfile(member)
            if fh is None:
                continue
            with io.TextIOWrapper(fh, encoding="utf-8", errors="replace") as text:
                yield parts[-2], parts[-1], text


def read_ut1(path, categories=None):
    for category, kind, lines in _ut1_members(path):
        if categories and category not in categories:
            continue
        for line in lines:
            entry = line.strip()
            host, url_path = split_entry(entry)
            if not host:
                continue
            # A "urls" entry with a path only covers that path, never the whole
            # host (otherwise one bad page on a shared host blocks the host).
            row_kind = "url" if kind == "urls" and url_path else "domain"
            yield entry, host, registered_domain(host), url_path, category, row_kind


def read_list(path, category):
    """A plain domain-per-line blocklist (comments start with #)."""
    with open_text(path) as fh:
        for line in fh:
            entry = line.split("#", 1)[0].strip()
            host = normalize_host(entry)
            if host:
                yield entry, host, registered_domain(host), "", category, "domain"


def list_sources(categories):
    """Which source lists a domain's categories come from."""
    if not categories:
        return None
    names = set()
    for cat in categories.split(","):
        names.add("blocklistproject" if cat.startswith("blp_") else
                  "phishing_database" if cat.startswith("phishdb_") else "ut1")
    return ",".join(sorted(names))


def load_policy(path):
    """Read a category,action[,group[,cipa]] CSV that overrides CATEGORY_POLICY."""
    policy = dict(CATEGORY_POLICY)
    with open(path, encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            cat = (row.get("category") or "").strip()
            action = (row.get("action") or "").strip().lower()
            if not cat:
                continue
            if action not in ("block", "restrict", "allow", "ignore"):
                sys.exit(f"policy {path}: invalid action {action!r} for {cat!r}")
            old = policy.get(cat, (None, "custom", 0))
            group = (row.get("group") or "").strip() or old[1]
            cipa = int(row["cipa"]) if (row.get("cipa") or "").strip() else old[2]
            policy[cat] = (action, group, cipa)
    return policy


def write_policy(path):
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["category", "action", "group", "cipa"])
        for cat, (action, group, cipa) in sorted(CATEGORY_POLICY.items()):
            w.writerow([cat, action, group, cipa])


# --------------------------------------------------------------------------- #
# Database
# --------------------------------------------------------------------------- #
SCHEMA = """
DROP VIEW  IF EXISTS url_rules;
DROP TABLE IF EXISTS tranco;
DROP TABLE IF EXISTS phishtank;
DROP TABLE IF EXISTS ut1;
DROP TABLE IF EXISTS dataset;
DROP TABLE IF EXISTS sources;
DROP TABLE IF EXISTS category_policy;

CREATE TABLE sources (
    name TEXT PRIMARY KEY, path TEXT, rows INTEGER, imported_at TEXT
);
CREATE TABLE category_policy (
    category TEXT PRIMARY KEY, action TEXT NOT NULL, severity INTEGER NOT NULL,
    group_name TEXT, cipa INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE tranco (
    rank INTEGER, domain TEXT
);
CREATE TABLE ut1 (
    entry TEXT, host TEXT, reg_domain TEXT, path TEXT, category TEXT,
    kind TEXT  -- 'domain' (covers host + subdomains) or 'url' (host + path prefix)
);
"""

INDEXES = """
CREATE INDEX IF NOT EXISTS idx_tranco_domain   ON tranco(domain);
CREATE INDEX IF NOT EXISTS idx_ut1_host        ON ut1(host, kind);
CREATE INDEX IF NOT EXISTS idx_ut1_category    ON ut1(category);
CREATE VIEW url_rules AS
    SELECT u.host, u.path, u.category, p.action, p.severity, p.group_name, p.cipa
    FROM ut1 u JOIN category_policy p ON p.category = u.category
    WHERE u.kind = 'url' AND p.action != 'ignore';
"""


def bulk_insert(conn, table, ncols, rows):
    sql = f"INSERT INTO {table} VALUES ({','.join('?' * ncols)})"
    total, batch = 0, []
    for row in rows:
        batch.append(row)
        if len(batch) >= BATCH:
            conn.executemany(sql, batch)
            total += len(batch)
            batch.clear()
            if total % 500_000 == 0:
                log(f"  {table}: {total:,} rows")
    if batch:
        conn.executemany(sql, batch)
        total += len(batch)
    return total


def record_source(conn, name, path, rows):
    conn.execute(
        "INSERT OR REPLACE INTO sources VALUES (?,?,?,?)",
        (name, os.path.abspath(path), rows, datetime.now(timezone.utc).isoformat()),
    )


def store_policy(conn, policy):
    conn.executemany(
        "INSERT INTO category_policy VALUES (?,?,?,?,?)",
        [(c, a, SEVERITY[a], g, cipa) for c, (a, g, cipa) in policy.items()],
    )
    unmapped = [r[0] for r in conn.execute(
        "SELECT DISTINCT category FROM ut1 WHERE category NOT IN "
        "(SELECT category FROM category_policy) ORDER BY category")]
    if unmapped:
        log(f"WARNING: UT1 categories with no policy, treated as '{UNMAPPED_ACTION}': "
            f"{', '.join(unmapped)}  (set them with --policy)")
        conn.executemany(
            "INSERT INTO category_policy VALUES (?,?,?,?,0)",
            [(c, UNMAPPED_ACTION, SEVERITY[UNMAPPED_ACTION], "unmapped") for c in unmapped],
        )


def build_dataset(conn):
    log("Building `dataset` table")
    conn.executescript(
        """
        CREATE TABLE dataset (
            domain TEXT PRIMARY KEY,
            reg_domain TEXT,
            action TEXT NOT NULL,         -- block / restrict / allow / uncategorized
            label INTEGER NOT NULL,       -- 1 = block, 0 = everything else
            cipa INTEGER NOT NULL DEFAULT 0,
            categories TEXT,
            groups TEXT,
            tranco_rank INTEGER,
            sources TEXT,
            conflict INTEGER NOT NULL DEFAULT 0,
            severity INTEGER NOT NULL
        );
        """
    )
    # UT1 domain entries; the strictest category decides the action.
    conn.execute(
        """
        INSERT INTO dataset (domain, reg_domain, action, label, cipa, categories,
                             groups, severity)
        SELECT u.host, MIN(u.reg_domain), '', 0, MAX(p.cipa),
               GROUP_CONCAT(DISTINCT u.category), GROUP_CONCAT(DISTINCT p.group_name),
               MAX(p.severity)
        FROM ut1 u JOIN category_policy p ON p.category = u.category
        WHERE u.kind = 'domain' AND p.action != 'ignore'
        GROUP BY u.host
        """
    )
    # Tranco domains UT1 does not list.
    conn.execute(
        """
        INSERT INTO dataset (domain, reg_domain, action, label, severity)
        SELECT domain, domain, '', 0, 0 FROM tranco
        WHERE domain NOT IN (SELECT domain FROM dataset)
        GROUP BY domain
        """
    )
    conn.execute(
        """
        UPDATE dataset SET
            action = CASE severity WHEN 3 THEN 'block' WHEN 2 THEN 'restrict'
                                   WHEN 1 THEN 'allow' ELSE 'uncategorized' END,
            label = (severity = 3),
            tranco_rank = COALESCE(
                (SELECT MIN(rank) FROM tranco t WHERE t.domain = dataset.domain),
                (SELECT MIN(rank) FROM tranco t WHERE t.domain = dataset.reg_domain))
        """
    )
    # Security blocks on popular domains are likely compromised or shared hosts.
    conn.execute(
        """
        UPDATE dataset SET conflict = 1
        WHERE action = 'block' AND tranco_rank IS NOT NULL
          AND (',' || groups || ',') LIKE '%,security,%'
        """
    )
    conn.create_function("list_sources", 1, list_sources, deterministic=True)
    conn.execute(
        """
        UPDATE dataset SET sources = TRIM(
            CASE WHEN tranco_rank IS NOT NULL THEN 'tranco,' ELSE '' END ||
            COALESCE(list_sources(categories), ''), ',')
        """
    )
    conn.execute("CREATE INDEX idx_dataset_action ON dataset(action)")


# --------------------------------------------------------------------------- #
# Lookup (for the filter itself)
# --------------------------------------------------------------------------- #
def classify(conn, url):
    """Return the K-12 decision for a URL or hostname.

    Checks the host and every parent domain (UT1 domain entries cover their
    subdomains) and path-level url_rules. The strictest match wins; a host
    nothing matches is "unknown".
    """
    host, path = split_entry(url)
    if not host:
        return {"action": "unknown", "matched": None, "categories": [], "cipa": 0}
    candidates = parent_domains(host)
    marks = ",".join("?" * len(candidates))
    matches = [
        (sev, dom, cats or "", cipa)
        for sev, dom, cats, cipa in conn.execute(
            f"SELECT severity, domain, categories, cipa FROM dataset WHERE domain IN ({marks})",
            candidates)
    ]
    if path:
        matches += [
            (sev, f"{h}{p}", cat, cipa)
            for sev, h, p, cat, cipa in conn.execute(
                f"SELECT severity, host, path, category, cipa FROM url_rules "
                f"WHERE host IN ({marks}) AND substr(?, 1, length(path)) = path "
                f"AND (length(?) = length(path) OR substr(?, length(path) + 1, 1) = '/')",
                candidates + [path, path, path])
        ]
    if not matches:
        return {"action": "unknown", "matched": None, "categories": [], "cipa": 0}
    sev, matched, _, _ = max(matches, key=lambda m: (m[0], len(m[1])))
    action = {3: "block", 2: "restrict", 1: "allow"}.get(sev, "uncategorized")
    cats = sorted({c for m in matches if m[0] == sev for c in m[2].split(",") if c})
    return {"action": action, "matched": matched, "categories": cats,
            "cipa": max(m[3] for m in matches if m[0] == sev)}


CSV_COLUMNS = ["domain", "reg_domain", "action", "label", "cipa", "categories",
               "groups", "tranco_rank", "sources", "conflict"]


def export_csv(conn, path):
    """Write `dataset` to `path` and the path-level url_rules next to it."""
    rules_path = os.path.splitext(path)[0] + "_url_rules.csv"
    for out, sql in [
        (path, f"SELECT {', '.join(CSV_COLUMNS)} FROM dataset ORDER BY domain"),
        (rules_path, "SELECT host, path, category, action, group_name, cipa "
                     "FROM url_rules ORDER BY host, path"),
    ]:
        cur = conn.execute(sql)
        with open(out, "w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh)
            w.writerow([d[0] for d in cur.description])
            n = 0
            while rows := cur.fetchmany(BATCH):
                w.writerows(rows)
                n += len(rows)
        log(f"Wrote {n:,} rows -> {os.path.abspath(out)}")


def print_summary(conn):
    log("Summary")
    for name, rows in conn.execute("SELECT name, rows FROM sources ORDER BY name"):
        print(f"    {name:<14} {rows:>12,} raw rows")
    total = conn.execute("SELECT COUNT(*) FROM dataset").fetchone()[0]
    print(f"    dataset        {total:>12,} unique domains")
    for action, n in conn.execute(
            "SELECT action, COUNT(*) FROM dataset GROUP BY action ORDER BY MAX(severity) DESC"):
        print(f"      {action:<12} {n:>12,}")
    for label, sql in [("CIPA", "cipa = 1"), ("conflicts", "conflict = 1")]:
        n = conn.execute(f"SELECT COUNT(*) FROM dataset WHERE {sql}").fetchone()[0]
        print(f"      {label:<12} {n:>12,}")
    n = conn.execute("SELECT COUNT(*) FROM url_rules").fetchone()[0]
    print(f"    url_rules      {n:>12,} path-level rules")


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tranco", help="Tranco top-1m.csv or .csv.zip")
    p.add_argument("--ut1", help="UT1 blacklists.tar.gz or extracted directory")
    p.add_argument("--out", default="domains.db",
                   help="output file (default: domains.db). A name ending in .csv writes "
                        "only CSV files instead of a database")
    p.add_argument("--csv", metavar="FILE",
                   help="also export the dataset to this CSV file alongside the database")
    p.add_argument("--download", action="store_true",
                   help="download any source not given as a path into --raw-dir")
    p.add_argument("--raw-dir", default="raw", help="where downloads are stored (default: raw)")
    p.add_argument("--policy", help="CSV (category,action[,group,cipa]) overriding the K-12 policy")
    p.add_argument("--write-policy", metavar="FILE", help="write the default policy CSV and exit")
    p.add_argument("--no-extra-lists", action="store_true",
                   help="skip the Block List Project and Phishing.Database lists")
    p.add_argument("--ut1-categories", default="",
                   help="only import these UT1 categories (default: all)")
    p.add_argument("--tranco-limit", type=int, default=0,
                   help="only keep the top N Tranco domains (default: all)")
    p.add_argument("--lookup", nargs="+", metavar="URL",
                   help="classify URLs/hosts against an existing --out database and exit")
    args = p.parse_args()

    if args.write_policy:
        write_policy(args.write_policy)
        log(f"Wrote {args.write_policy}")
        return
    if args.lookup:
        if args.out.lower().endswith(".csv"):
            p.error("--lookup needs the SQLite database; build one with --out domains.db")
        if not os.path.exists(args.out):
            p.error(f"{args.out} does not exist; build it first")
        conn = sqlite3.connect(args.out)
        for url in args.lookup:
            r = classify(conn, url)
            print(f"{r['action']:<13} {url}  matched={r['matched']} "
                  f"categories={','.join(r['categories']) or '-'}{'  CIPA' if r['cipa'] else ''}")
        return

    if args.download:
        os.makedirs(args.raw_dir, exist_ok=True)
        if not args.tranco:
            args.tranco = download(TRANCO_URL, os.path.join(args.raw_dir, "tranco-top-1m.csv.zip"))
        if not args.ut1:
            args.ut1 = download(UT1_URL, os.path.join(args.raw_dir, "ut1-blacklists.tar.gz"))

    if not (args.tranco or args.ut1):
        p.error("give at least one of --tranco / --ut1, or use --download")
    extra_files = {}
    if not args.no_extra_lists:
        os.makedirs(args.raw_dir, exist_ok=True)
        for category, url in EXTRA_LISTS.items():
            extra_files[category] = download(url, os.path.join(args.raw_dir, f"{category}.txt"))
    if tldextract is None:
        log("tldextract not installed: reg_domain will equal the host (pip install tldextract)")

    policy = load_policy(args.policy) if args.policy else CATEGORY_POLICY
    ut1_only = {c.strip() for c in args.ut1_categories.split(",") if c.strip()} or None

    # --out something.csv: build in a temporary SQLite file, export, delete it.
    csv_only = args.out.lower().endswith(".csv")
    db_path = os.path.splitext(args.out)[0] + ".tmp.db" if csv_only else args.out
    csv_out = args.out if csv_only else args.csv

    conn = sqlite3.connect(db_path)
    conn.executescript("PRAGMA journal_mode=OFF; PRAGMA synchronous=OFF; PRAGMA temp_store=MEMORY;")
    conn.executescript(SCHEMA)

    if args.tranco:
        log(f"Importing Tranco from {args.tranco}")
        rows = read_tranco(args.tranco)
        if args.tranco_limit:
            rows = (r for r in rows if r[0] <= args.tranco_limit)
        n = bulk_insert(conn, "tranco", 2, rows)
        record_source(conn, "tranco", args.tranco, n)
        log(f"  tranco: {n:,} rows")

    if args.ut1:
        log(f"Importing UT1 from {args.ut1}")
        n = bulk_insert(conn, "ut1", 6, read_ut1(args.ut1, ut1_only))
        record_source(conn, "ut1", args.ut1, n)
        log(f"  ut1: {n:,} rows")

    for category, path in extra_files.items():
        n = bulk_insert(conn, "ut1", 6, read_list(path, category))
        record_source(conn, category, path, n)
        log(f"  {category}: {n:,} rows")

    conn.commit()
    store_policy(conn, policy)
    log("Creating indexes")
    conn.executescript(INDEXES)
    build_dataset(conn)
    conn.commit()
    print_summary(conn)
    if csv_out:
        export_csv(conn, csv_out)
    if csv_only:
        conn.close()
        os.remove(db_path)
        return
    conn.execute("VACUUM")
    conn.close()
    log(f"Done -> {os.path.abspath(args.out)}")


if __name__ == "__main__":
    main()
