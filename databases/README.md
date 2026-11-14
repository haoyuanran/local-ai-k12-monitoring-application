# databases/

> **Content warning:** `texts.db` and `textsWithClaude.db` contain offensive and harmful text (hate speech, sexual content, self-harm, criminal instructions). The domain lists include adult, malware and phishing sites. Keep this repository **private**; see [Licensing](#licensing).

This folder holds compressed backups of the project's SQLite databases and the raw lists they were built from. The scripts and the notebook use the uncompressed copies in the project folder (`E:\MA research`). This folder exists so the data can be restored on another PC or after a disk failure.

Each file is compressed with `xz` and stored with Git LFS, because GitHub refuses normal files over 100 MB. Together they take 587 MB (3.7 GB unpacked).

## Files

| Backup | Size | Restores to | Size unpacked | What it is |
|---|---|---|---|---|
| `domains.db.xz` | 399 MB | `domains.db` | 2.97 GB | All labeled domains (9.69M rows: 8.62M blocked, 1.07M allowed), plus the imported source tables |
| `texts.db.xz` | 58 MB | `texts.db` | 262 MB | All labeled texts (534k rows, 9 sources) |
| `domainsWithClaude.db.xz` | 45 MB | `domainsWithClaude.db` | 258 MB | **Training set used since 2026-11-12:** a balanced 50/50 sample of `domains.db` (1.92M real rows) plus 99k Claude-generated rows (`generated = 1`) |
| `textsWithClaude.db.xz` | 23 MB | `textsWithClaude.db` | 108 MB | **Training set used since 2026-11-12:** a balanced 50/50 sample of `texts.db` (202k real rows) plus 20k Claude-generated rows (`generated = 1`) |
| `domains_url_rules.csv.xz` | 0.7 MB | `domains_url_rules.csv` | 7 MB | UT1 rules that block only a path on a site, not the whole domain (an export of the `url_rules` view in `domains.db`) |
| `raw_source_lists.tar.xz` | 61 MB | `raw/` | 137 MB | The downloaded source lists: Tranco top 1M, UT1 blacklists, The Block List Project, Phishing.Database |

The `*.csv` copies of the databases are not backed up; they are exports of the same tables. Recreate them with the build scripts' `--csv` option.

## Restore

From the project folder:

```bash
git lfs pull
```

```bash
python databases/restore.py
```

`restore.py` only uses the Python standard library. It unpacks each missing file next to the scripts and skips files that already exist; add `--force` to overwrite them. You can also unpack a single file with `xz -dk databases/texts.db.xz` and move it up one folder.

## Updating the backup

After rebuilding a database, compress it again and commit:

```bash
xz -T0 -6 -k -c domainsWithClaude.db > databases/domainsWithClaude.db.xz
```

Each new version adds its full size to the repository's Git LFS storage. GitHub Free includes 10 GiB of LFS storage and 10 GiB of download bandwidth per month; without a payment method, pushes stop at the limit instead of being charged. So only re-upload databases that really changed.

## What is inside each database

**`domains.db`** (built by `build_domain_db.py`)
- `dataset`: one row per domain. Columns:
  - `label`: 1 = block, 0 = allow
  - `action`, `categories`, `groups`, `cipa`, `severity`
  - `tranco_rank`
  - `sources`: which lists the domain came from
  - `conflict`
- `tranco` and `ut1`: the imported raw lists
- `category_policy`: how each source category maps to the K-12 policy
- `sources`: row counts and import dates

**`texts.db`** (built by `build_text_db.py`)
- `dataset`: one row per text. Columns: `text`, `source`, `group_id`, `label`, `action`, `categories`, `groups`, `cipa`, `severity`
- Sources and row counts:

  | Source | Rows |
  |---|---|
  | Civil Comments | 261k |
  | BeaverTails | 110k |
  | FineWeb-Edu | 50k |
  | Aegis 2.0 | 36k |
  | Measuring Hate Speech | 28k |
  | HateXplain | 19k |
  | Phishing emails | 17k |
  | ToxicChat | 9.6k |
  | OpenAI Moderation | 1.7k |

**`domainsWithClaude.db` and `textsWithClaude.db`** (built by `build_balanced_dbs.py` and `synthetic_data.py`)
- Same columns as the originals, plus `generated`.
- They are exactly 50/50 blocked/allowed.
- The Claude-generated rows cover these categories, each with allowed look-alikes:
  - gambling
  - cheating
  - filter bypass
  - scams
  - vaping
- No sexual, hateful, violent or self-harm content was generated.
- The `generation_info` table records how the rows were made.
- The notebook keeps generated rows out of the test set (`GENERATED_IN_TEST = False`).

## Licensing

The data comes from sources with different licenses; the full table is in the notebook's "Licensing and Commercial Use" section. For this backup, these points matter:

- **BeaverTails** and **ToxicChat** (in the text databases) are **CC BY-NC 4.0, non-commercial only**.
- **UT1** (in the domain databases) is **CC BY-SA 4.0**. Anything published from it must be share-alike.
- The **Phishing Email Dataset** is LGPL-3.0, and **Tranco** has its own terms of use.

A private backup for your own research is fine. Don't make this repository public, or share the databases, without checking each license first.
