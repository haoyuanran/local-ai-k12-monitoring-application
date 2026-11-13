#!/usr/bin/env python3
"""
Build balanced copies of the K-12 databases, with clearly marked generated rows:

  domainsWithClaude.db   from domains.db  (+ domainsWithClaude.csv with --csv)
  textsWithClaude.db     from texts.db    (+ textsWithClaude.csv with --csv)

Each has about 50% blocked and 50% allowed rows:
  * Real rows: only the rows the notebook trains on by default are copied
    (no `restrict` rows, and for domains no `conflict` rows). The larger class
    is randomly sampled down to the size of the smaller one; the smaller class
    is copied in full.
  * Generated rows: written by Claude (see synthetic_data.py) for categories
    the real data barely covers (gambling, exam cheating, school-filter
    bypassing, scams, vape sales), with the same number of allowed look-alikes
    on the same topics. They are added on top, half blocked and half allowed,
    so the ratio stays 50/50.

Every row has a `generated` column (1 = written by Claude, 0 = real) and
generated rows have source = 'claude_generated' and categories starting with
'claude_'. The notebook keeps generated rows out of the test set by default
(GENERATED_IN_TEST = False), so test scores only measure real data.

The original domains.db and texts.db are not changed.

Usage:
  python build_balanced_dbs.py                 # both databases
  python build_balanced_dbs.py --csv           # also write CSV copies
  python build_balanced_dbs.py --only text --generated-texts 20000
"""

import argparse
import hashlib
import os
import sqlite3
import sys
import time
from datetime import datetime, timezone

import numpy as np

from synthetic_data import DOMAIN_CATEGORIES, TEXT_CATEGORIES, generate_domains, generate_texts

SEVERITY = {"allow": 1, "restrict": 2, "block": 3}


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def copy_schema(src, dst, table):
    sql = src.execute("SELECT sql FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone()[0]
    dst.execute(sql)


def sample_rowids(conn, where, n, rng):
    """Rowids matching `where`, randomly sampled down to n; also returns how many matched."""
    ids = np.fromiter((r[0] for r in conn.execute(f"SELECT rowid FROM dataset WHERE {where}")), dtype=np.int64)
    available = len(ids)
    if n is not None and n < available:
        ids = rng.choice(ids, size=n, replace=False)
    return np.sort(ids), available


def copy_rows(src_path, dst, ids, columns):
    """Copy the given rowids of src.dataset into dst.dataset, marked generated = 0."""
    dst.execute("ATTACH DATABASE ? AS src", (src_path,))   # only read from
    dst.execute("CREATE TEMP TABLE pick (id INTEGER PRIMARY KEY)")
    dst.executemany("INSERT INTO pick VALUES (?)", ((int(i),) for i in ids))
    cols = ", ".join(columns)
    dst.execute(f"INSERT INTO dataset ({cols}, generated) "
                f"SELECT {cols}, 0 FROM src.dataset WHERE rowid IN (SELECT id FROM pick)")
    dst.commit()
    dst.execute("DROP TABLE pick")
    dst.execute("DETACH DATABASE src")


def write_meta(dst, src_path, kind, counts, categories, n_generated):
    """category_policy (+ the claude_ categories), sources and generation_info tables."""
    src = sqlite3.connect(f"file:{src_path}?mode=ro", uri=True)
    copy_schema(src, dst, "category_policy")
    cols = [r[1] for r in src.execute("PRAGMA table_info(category_policy)")]
    rows = src.execute("SELECT * FROM category_policy").fetchall()
    dst.executemany(f"INSERT INTO category_policy VALUES ({','.join('?' * len(cols))})", rows)
    for cat, (action, group) in categories.items():
        row = {"source": "claude_generated", "category": cat, "action": action, "severity": SEVERITY[action],
               "group_name": group, "cipa": 0}
        dst.execute(f"INSERT INTO category_policy ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})",
                    [row[c] for c in cols])
    src.close()

    now = datetime.now(timezone.utc).isoformat()
    dst.execute("CREATE TABLE sources (name TEXT PRIMARY KEY, path TEXT, rows INTEGER, imported_at TEXT)")
    dst.executemany("INSERT INTO sources VALUES (?,?,?,?)", [
        (f"real_{label}", os.path.abspath(src_path), n, now) for label, n in counts.items()] + [
        ("claude_generated", os.path.abspath("synthetic_data.py"), n_generated, now)])
    dst.execute("CREATE TABLE generation_info (key TEXT PRIMARY KEY, value TEXT)")
    dst.executemany("INSERT INTO generation_info VALUES (?,?)", [
        ("generated_by", "Claude (Anthropic), via synthetic_data.py in this project"),
        ("built_at", now), ("source_database", os.path.abspath(src_path)), ("kind", kind),
        ("note", "Rows with generated = 1 are synthetic: assembled from hand-written templates and word "
                 "lists, not real websites or messages. Keep them out of test sets and report them as "
                 "synthetic in any write-up."),
    ])
    dst.commit()


def summary(dst, label):
    total = dst.execute("SELECT COUNT(*) FROM dataset").fetchone()[0]
    log(f"{label}: {total:,} rows")
    for gen, lab, n in dst.execute("SELECT generated, label, COUNT(*) FROM dataset GROUP BY 1, 2 ORDER BY 1, 2"):
        print(f"    {'generated' if gen else 'real':<10} {'blocked' if lab else 'allowed':<8} {n:>10,}")
    blocked = dst.execute("SELECT AVG(label) FROM dataset").fetchone()[0]
    print(f"    blocked share: {blocked:.2%}")


def export_csv(dst, path, columns):
    import csv
    cur = dst.execute(f"SELECT {', '.join(columns)}, generated FROM dataset ORDER BY rowid")
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(columns + ["generated"])
        while rows := cur.fetchmany(50_000):
            w.writerows(rows)
    log(f"Wrote {os.path.abspath(path)}")


# --------------------------------------------------------------------------- #
def build_domains(args, rng):
    from build_domain_db import registered_domain
    src_path, out = args.domains, args.domains_out
    src = sqlite3.connect(f"file:{src_path}?mode=ro", uri=True)
    columns = [r[1] for r in src.execute("PRAGMA table_info(dataset)")]
    usable = "conflict = 0 AND action != 'restrict'"
    allowed_ids, n_allowed = sample_rowids(src, f"{usable} AND label = 0", None, rng)
    blocked_ids, n_blocked = sample_rowids(src, f"{usable} AND label = 1", len(allowed_ids), rng)
    log(f"domains: {n_blocked:,} blocked / {n_allowed:,} allowed usable rows in {src_path}; "
        f"keeping all allowed and {len(blocked_ids):,} random blocked")

    # Generated domains that happen to exist in the real data are dropped (the real label wins)
    generated = generate_domains(args.generated_domains, seed=args.seed)
    src.execute("CREATE TEMP TABLE gen (domain TEXT PRIMARY KEY)")
    src.executemany("INSERT OR IGNORE INTO gen VALUES (?)", ((d,) for d, _ in generated))
    clash = {r[0] for r in src.execute("SELECT g.domain FROM gen g JOIN dataset d ON d.domain = g.domain")}
    src.close()
    generated = [(d, c) for d, c in generated if d not in clash]
    by_label = {a: [(d, c) for d, c in generated if DOMAIN_CATEGORIES[c][0] == a] for a in ("block", "allow")}
    n_gen = min(len(by_label["block"]), len(by_label["allow"]))   # keep the generated part 50/50 too
    generated = by_label["block"][:n_gen] + by_label["allow"][:n_gen]
    log(f"domains: {len(clash):,} generated names already exist in the real data and were dropped; "
        f"adding {n_gen:,} blocked + {n_gen:,} allowed generated domains")

    if os.path.exists(out):
        os.remove(out)
    dst = sqlite3.connect(out)
    dst.executescript("PRAGMA journal_mode=OFF; PRAGMA synchronous=OFF;")
    src = sqlite3.connect(f"file:{src_path}?mode=ro", uri=True)
    copy_schema(src, dst, "dataset")
    src.close()
    dst.execute("ALTER TABLE dataset ADD COLUMN generated INTEGER NOT NULL DEFAULT 0")
    copy_rows(src_path, dst, np.concatenate([allowed_ids, blocked_ids]), columns)

    rows = []
    for d, cat in generated:
        action, group = DOMAIN_CATEGORIES[cat]
        rows.append({"domain": d, "reg_domain": registered_domain(d), "action": action,
                     "label": int(action == "block"), "cipa": 0, "categories": cat, "groups": group,
                     "tranco_rank": None, "sources": "claude_generated", "conflict": 0,
                     "severity": SEVERITY[action], "generated": 1})
    cols = columns + ["generated"]
    dst.executemany(f"INSERT INTO dataset ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})",
                    [[r[c] for c in cols] for r in rows])
    dst.execute("CREATE INDEX idx_dataset_label ON dataset(label)")
    dst.execute("CREATE INDEX idx_dataset_generated ON dataset(generated)")
    dst.commit()
    write_meta(dst, src_path, "domain", {"blocked": len(blocked_ids), "allowed": len(allowed_ids)},
               DOMAIN_CATEGORIES, len(rows))
    summary(dst, out)
    if args.csv:
        export_csv(dst, os.path.splitext(out)[0] + ".csv", columns)
    dst.execute("VACUUM")
    dst.close()


def build_texts(args, rng):
    src_path, out = args.texts, args.texts_out
    src = sqlite3.connect(f"file:{src_path}?mode=ro", uri=True)
    columns = [r[1] for r in src.execute("PRAGMA table_info(dataset)")]
    usable = "action != 'restrict'"
    blocked_ids, n_blocked = sample_rowids(src, f"{usable} AND label = 1", None, rng)

    # Generated texts that repeat a real text are dropped
    generated = generate_texts(args.generated_texts, seed=args.seed)
    real_keys = {hashlib.sha1(t.lower().encode("utf-8")).hexdigest() for (t,) in src.execute("SELECT text FROM dataset")}
    generated = [(t, c) for t, c in generated if hashlib.sha1(t.lower().encode("utf-8")).hexdigest() not in real_keys]
    by_label = {a: [(t, c) for t, c in generated if TEXT_CATEGORIES[c][0] == a] for a in ("block", "allow")}
    n_gen = min(len(by_label["block"]), len(by_label["allow"]))
    generated = by_label["block"][:n_gen] + by_label["allow"][:n_gen]

    # Real allowed rows are sampled to match the real blocked rows
    allowed_ids, n_allowed = sample_rowids(src, f"{usable} AND label = 0", len(blocked_ids), rng)
    src.close()
    log(f"texts: {n_blocked:,} blocked / {n_allowed:,} allowed usable rows in {src_path}; "
        f"keeping all blocked and {len(allowed_ids):,} random allowed, "
        f"adding {n_gen:,} blocked + {n_gen:,} allowed generated texts")

    if os.path.exists(out):
        os.remove(out)
    dst = sqlite3.connect(out)
    dst.executescript("PRAGMA journal_mode=OFF; PRAGMA synchronous=OFF;")
    src = sqlite3.connect(f"file:{src_path}?mode=ro", uri=True)
    copy_schema(src, dst, "dataset")
    src.close()
    dst.execute("ALTER TABLE dataset ADD COLUMN generated INTEGER NOT NULL DEFAULT 0")
    copy_rows(src_path, dst, np.concatenate([allowed_ids, blocked_ids]), columns)

    rows = []
    for i, (t, cat) in enumerate(generated):
        action, group = TEXT_CATEGORIES[cat]
        rows.append({"text": t, "source": "claude_generated", "group_id": f"claude_generated:{i}",
                     "action": action, "label": int(action == "block"), "cipa": 0, "categories": cat,
                     "groups": group, "severity": SEVERITY[action], "generated": 1})
    cols = columns + ["generated"]
    dst.executemany(f"INSERT INTO dataset ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})",
                    [[r[c] for c in cols] for r in rows])
    dst.execute("CREATE INDEX idx_dataset_label ON dataset(label)")
    dst.execute("CREATE INDEX idx_dataset_generated ON dataset(generated)")
    dst.commit()
    write_meta(dst, src_path, "text", {"blocked": len(blocked_ids), "allowed": len(allowed_ids)},
               TEXT_CATEGORIES, len(rows))
    summary(dst, out)
    if args.csv:
        export_csv(dst, os.path.splitext(out)[0] + ".csv", columns)
    dst.execute("VACUUM")
    dst.close()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--domains", default="domains.db")
    p.add_argument("--texts", default="texts.db")
    p.add_argument("--domains-out", default="domainsWithClaude.db")
    p.add_argument("--texts-out", default="textsWithClaude.db")
    p.add_argument("--generated-domains", type=int, default=50_000,
                   help="generated domains per class (blocked and allowed each; default 50000)")
    p.add_argument("--generated-texts", type=int, default=10_000,
                   help="generated texts per class (blocked and allowed each; default 10000)")
    p.add_argument("--only", choices=["domain", "text"], help="build only one of the two databases")
    p.add_argument("--csv", action="store_true", help="also write CSV copies")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    rng = np.random.default_rng(args.seed)
    if args.only in (None, "domain"):
        build_domains(args, rng)
    if args.only in (None, "text"):
        build_texts(args, rng)


if __name__ == "__main__":
    sys.exit(main())
