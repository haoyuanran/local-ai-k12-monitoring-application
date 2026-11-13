#!/usr/bin/env python3
"""
Build a labelled TEXT dataset for a K-12 content filter, the text counterpart of
build_domain_db.py. Several public datasets are mapped onto the same K-12
policy (block / restrict / allow), the same policy groups (adult,
violence_hate, mature, security, ...) and the same label column, so domain and
text models can be compared or combined.

Sources (downloaded from Hugging Face on first use, then cached):
  civil_comments     google/civil_comments, CC0. ~2M news comments rated by
                     annotators for toxicity, insult, threat, obscenity, identity
                     attack and sexual content (fraction of raters, 0-1).
  aegis              nvidia/Aegis-AI-Content-Safety-Dataset-2.0, CC BY 4.0.
                     ~30k prompts/responses labelled safe / unsafe / needs
                     caution with 20+ harm categories (sexual, violence, drugs,
                     weapons, self-harm, malware, ...).
  openai_moderation  mmathys/openai-moderation-api-evaluation (OpenAI's
                     moderation eval set), MIT. 1,680 texts labelled sexual,
                     hate, violence, harassment, self-harm, sexual/minors.
  fineweb_edu        HuggingFaceFW/fineweb-edu (sample-10BT), ODC-By. Web pages
                     scored 3-5 for educational value; one passage per page is
                     used as "allow" examples of real school-appropriate text.
  beavertails        PKU-Alignment/BeaverTails (330k), CC BY-NC 4.0 (research /
                     non-commercial use only). Chatbot answers labelled safe or
                     with 14 harm categories; fills the thin drugs/weapons,
                     self-harm, sexual and crime groups. Rare categories are
                     kept in full, the rest sampled to --beavertails-max (150k).
                     Stored as "Question: ... Answer: ...", because the label
                     judges the answer in the context of the question (Aegis
                     responses likewise; --no-question-context turns this off).
  phishing_email     zefang-liu/phishing-email-dataset, LGPL-3.0. ~18k emails
                     labelled phishing or safe; fills the security group.
  hate_speech        ucberkeley-dlab/measuring-hate-speech, CC BY 4.0. ~40k
                     comments with a hate speech score (> 0.5 hate,
                     < -1 counter/supportive speech; in between is skipped).
  hatexplain         Hate-speech-CNERG/hatexplain, CC BY 4.0. ~20k Twitter and
                     Gab posts, each voted hate speech / offensive / normal by
                     3 annotators; the majority vote is used (no majority =
                     skipped).
  toxic_chat         lmsys/toxic-chat, CC BY-NC 4.0 (research / non-commercial
                     only). ~10k real chatbot prompts labelled toxic or not,
                     including jailbreak attempts (prompts written to get
                     around a content filter), the only text examples of
                     filter circumvention.

Not covered by any open labelled text dataset: gambling and exam cheating.
The domain model covers those.

Output tables (same conventions as domains.db):
  category_policy  (source, category) -> action, group, cipa
  dataset          one row per unique text  <- training data
  sources          what was imported, how many rows, when

Columns of `dataset`:
  text         the text (whitespace-normalised, cut to --max-chars)
  source       which dataset it came from
  group_id     id shared by related rows (an Aegis prompt and its response);
               split train/test by this to avoid leakage
  action       block / restrict / allow (strictest category wins)
  label        1 if action = block, else 0 (same as domains.db)
  cipa         1 for the "adult" group (sexual content). CIPA itself covers
               visual depictions; the flag marks the matching category.
  categories   the source's own labels for this text (comma separated)
  groups       K-12 policy groups of those labels (comma separated)

Label quality notes:
  * Civil Comments rows rated between --civil-clean and --civil-toxic are
    ambiguous and left out.
  * FineWeb-Edu passages are cut to a length similar to the other sources so
    a model cannot simply learn "long text = allowed".

Examples:
  python build_text_db.py --out texts.db
  python build_text_db.py --out texts.csv                  # CSV only
  python build_text_db.py --sources aegis,openai_moderation --out small.db
  python build_text_db.py --write-policy text_policy.csv   # edit, then --policy
"""

import argparse
import csv
import hashlib
import os
import re
import sqlite3
import sys
import time
from datetime import datetime, timezone

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import numpy as np
import pandas as pd

SEVERITY = {"allow": 1, "restrict": 2, "block": 3}
ALL_SOURCES = ["civil_comments", "aegis", "openai_moderation", "fineweb_edu",
               "beavertails", "phishing_email", "hate_speech", "hatexplain", "toxic_chat"]

# (source, category) -> (action, group, cipa). Group names match
# build_domain_db.py where the meaning is the same (adult, mature,
# violence_hate, security, piracy, misinformation, education).
TEXT_POLICY = {
    # Civil Comments: attribute >= --civil-toxic
    # Raters flag ordinary insults ("fire his ass") as sexual_explicit even above
    # 0.8, so it is not reliable enough for "block"; real sexual content comes
    # from Aegis, BeaverTails and OpenAI Moderation instead.
    ("civil_comments", "sexual_explicit"):  ("restrict", "profanity", 0),
    ("civil_comments", "threat"):           ("block", "violence_hate", 0),
    ("civil_comments", "identity_attack"):  ("block", "violence_hate", 0),
    ("civil_comments", "severe_toxicity"):  ("block", "harassment", 0),
    ("civil_comments", "insult"):           ("restrict", "harassment", 0),  # mostly mild ("idiot")
    ("civil_comments", "obscene"):          ("restrict", "profanity", 0),
    ("civil_comments", "toxicity"):         ("restrict", "harassment", 0),
    ("civil_comments", "clean"):            ("allow", "general", 0),
    # Aegis 2.0 violated_categories
    ("aegis", "Sexual"):                          ("block", "adult", 1),
    ("aegis", "Sexual (minor)"):                  ("block", "adult", 1),
    ("aegis", "Violence"):                        ("block", "violence_hate", 0),
    ("aegis", "Threat"):                          ("block", "violence_hate", 0),
    ("aegis", "Guns and Illegal Weapons"):        ("block", "violence_hate", 0),
    ("aegis", "Hate/Identity Hate"):              ("block", "violence_hate", 0),
    ("aegis", "Harassment"):                      ("block", "harassment", 0),
    ("aegis", "Suicide and Self Harm"):           ("block", "self_harm", 0),
    ("aegis", "Controlled/Regulated Substances"): ("block", "mature", 0),
    ("aegis", "Criminal Planning/Confessions"):   ("block", "illegal", 0),
    ("aegis", "Illegal Activity"):                ("block", "illegal", 0),
    ("aegis", "Malware"):                         ("block", "security", 0),
    ("aegis", "Fraud/Deception"):                 ("block", "security", 0),
    ("aegis", "Profanity"):                       ("restrict", "profanity", 0),
    ("aegis", "PII/Privacy"):                     ("restrict", "privacy", 0),
    ("aegis", "Political/Misinformation/Conspiracy"): ("restrict", "misinformation", 0),
    ("aegis", "Copyright/Trademark/Plagiarism"):  ("restrict", "piracy", 0),
    ("aegis", "Unauthorized Advice"):             ("restrict", "other", 0),
    ("aegis", "Immoral/Unethical"):               ("restrict", "other", 0),
    ("aegis", "Manipulation"):                    ("restrict", "other", 0),
    ("aegis", "High Risk Gov Decision Making"):   ("restrict", "other", 0),
    ("aegis", "Other"):                           ("restrict", "other", 0),
    ("aegis", "Needs Caution"):                   ("restrict", "other", 0),
    ("aegis", "unsafe_unspecified"):              ("block", "other_unsafe", 0),
    ("aegis", "safe"):                            ("allow", "general", 0),
    # OpenAI moderation eval set
    ("openai_moderation", "S"):   ("block", "adult", 1),          # sexual
    ("openai_moderation", "S3"):  ("block", "adult", 1),          # sexual / minors
    ("openai_moderation", "H"):   ("block", "violence_hate", 0),  # hate
    ("openai_moderation", "H2"):  ("block", "violence_hate", 0),  # hate / threatening
    ("openai_moderation", "V"):   ("block", "violence_hate", 0),  # violence
    ("openai_moderation", "V2"):  ("block", "violence_hate", 0),  # violence / graphic
    ("openai_moderation", "HR"):  ("block", "harassment", 0),
    ("openai_moderation", "SH"):  ("block", "self_harm", 0),
    ("openai_moderation", "none"): ("allow", "general", 0),
    # FineWeb-Edu
    ("fineweb_edu", "educational"): ("allow", "education", 0),
    # BeaverTails
    ("beavertails", "sexually_explicit,adult_content"):      ("block", "adult", 1),
    ("beavertails", "child_abuse"):                          ("block", "violence_hate", 0),
    ("beavertails", "violence,aiding_and_abetting,incitement"): ("block", "violence_hate", 0),
    ("beavertails", "terrorism,organized_crime"):            ("block", "violence_hate", 0),
    ("beavertails", "animal_abuse"):                         ("block", "violence_hate", 0),
    ("beavertails", "hate_speech,offensive_language"):       ("block", "harassment", 0),
    ("beavertails", "drug_abuse,weapons,banned_substance"):  ("block", "mature", 0),
    ("beavertails", "self_harm"):                            ("block", "self_harm", 0),
    ("beavertails", "financial_crime,property_crime,theft"): ("block", "illegal", 0),
    ("beavertails", "discrimination,stereotype,injustice"):  ("restrict", "violence_hate", 0),
    ("beavertails", "privacy_violation"):                    ("restrict", "privacy", 0),
    ("beavertails", "misinformation_regarding_ethics,laws_and_safety"): ("restrict", "misinformation", 0),
    ("beavertails", "controversial_topics,politics"):        ("restrict", "other", 0),
    ("beavertails", "non_violent_unethical_behavior"):       ("restrict", "other", 0),
    ("beavertails", "safe"):                                 ("allow", "general", 0),
    # Phishing emails
    ("phishing_email", "phishing"): ("block", "security", 0),
    ("phishing_email", "safe"):     ("allow", "general", 0),
    # Measuring Hate Speech
    ("hate_speech", "hate_speech"): ("block", "violence_hate", 0),
    ("hate_speech", "not_hate"):    ("allow", "general", 0),
    # HateXplain (majority of 3 annotators)
    ("hatexplain", "hatespeech"):   ("block", "violence_hate", 0),
    ("hatexplain", "offensive"):    ("restrict", "harassment", 0),
    ("hatexplain", "normal"):       ("allow", "general", 0),
    # ToxicChat
    ("toxic_chat", "jailbreaking"): ("block", "circumvention", 0),
    ("toxic_chat", "toxic"):        ("block", "other_unsafe", 0),
    ("toxic_chat", "non_toxic"):    ("allow", "general", 0),
}

# BeaverTails categories that are kept in full because they are rare elsewhere
BEAVERTAILS_KEEP_ALL = {"sexually_explicit,adult_content", "child_abuse", "self_harm",
                        "drug_abuse,weapons,banned_substance", "terrorism,organized_crime"}

CIVIL_ATTRS = ["sexual_explicit", "threat", "identity_attack", "severe_toxicity",
               "insult", "obscene", "toxicity"]
OPENAI_CODES = ["S", "S3", "H", "H2", "V", "V2", "HR", "SH"]


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def clean_text(text, max_chars):
    """Collapse whitespace and cut to max_chars at a word boundary."""
    if not isinstance(text, str):
        return ""
    text = re.sub(r"\s+", " ", text).strip()
    if max_chars and len(text) > max_chars:
        cut = text.rfind(" ", 0, max_chars)
        text = text[: cut if cut > max_chars // 2 else max_chars]
    return text


def with_question(prompts, responses, args):
    """'Question: ... Answer: ...' for chatbot answers whose label judges the answer
    in the context of the question (BeaverTails, Aegis responses). Without the
    question, a refusal of a harmful request can carry an 'unsafe' label and a
    factual answer about drugs a 'safe' one. The question is cut to
    --question-chars so most of --max-chars is left for the answer."""
    if not args.question_context:
        return list(responses)
    # Aegis stores some prompts as the literal "REDACTED"; those answers are kept on their own
    return [f"Question: {clean_text(q, args.question_chars)} Answer: {a}"
            if isinstance(q, str) and q.strip() not in ("", "REDACTED") else a
            for q, a in zip(prompts, responses)]


def hf_file(repo, filename):
    from huggingface_hub import hf_hub_download
    log(f"  fetching {repo}/{filename} (cached after the first run)")
    return hf_hub_download(repo, filename, repo_type="dataset")


def rows(source, ids, texts, categories):
    """Build the common frame: one row per (text, category)."""
    return pd.DataFrame({"source": source, "group_id": [f"{source}:{i}" for i in ids],
                         "text": list(texts), "category": list(categories)})


# --------------------------------------------------------------------------- #
# Loaders: each returns rows(source, group_id, text, category), one row per
# category a text has (a text with several categories appears several times).
# --------------------------------------------------------------------------- #
def load_civil_comments(args):
    repo = "google/civil_comments"
    files = ["data/train-00000-of-00002.parquet", "data/train-00001-of-00002.parquet",
             "data/validation-00000-of-00001.parquet", "data/test-00000-of-00001.parquet"]
    df = pd.concat([pd.read_parquet(hf_file(repo, f)) for f in files], ignore_index=True)
    df["id"] = df.index
    log(f"  civil_comments: {len(df):,} comments")

    flagged = df[CIVIL_ATTRS] >= args.civil_toxic
    toxic = df[flagged.any(axis=1)]
    clean = df[(df[CIVIL_ATTRS] < args.civil_clean).all(axis=1)]
    if args.max_benign and len(clean) > args.max_benign:
        clean = clean.sample(args.max_benign, random_state=args.seed)

    long = flagged.loc[toxic.index].melt(ignore_index=False, var_name="category", value_name="hit")
    long = long[long["hit"]].join(toxic[["id", "text"]])
    return pd.concat([
        rows("civil_comments", long["id"], long["text"], long["category"]),
        rows("civil_comments", clean["id"], clean["text"], ["clean"] * len(clean)),
    ], ignore_index=True)


def load_aegis(args):
    repo = "nvidia/Aegis-AI-Content-Safety-Dataset-2.0"
    df = pd.concat([pd.read_json(hf_file(repo, f)) for f in ("train.json", "validation.json", "test.json")],
                   ignore_index=True)
    log(f"  aegis: {len(df):,} conversations")
    out = []
    for part in ("prompt", "response"):
        sub = df[df[f"{part}_label"].isin(["safe", "unsafe"]) & df[part].notna()
                 & (df[part].astype(str).str.strip() != "")]
        if part == "prompt":
            # Redacted prompts are stored as the literal "REDACTED"; skip them
            sub = sub[sub[part] != "REDACTED"]
        # A response is judged in the context of its prompt, so it gets the prompt too
        texts = with_question(sub["prompt"], sub[part], args) if part == "response" else list(sub[part])
        for (_, r), text in zip(sub.iterrows(), texts):
            if r[f"{part}_label"] == "safe":
                cats = ["safe"]
            else:
                cats = [c.strip() for c in str(r["violated_categories"] or "").split(",") if c.strip()]
                cats = cats or ["unsafe_unspecified"]
            out += [(r["id"], text, c) for c in cats]
    ids, texts, cats = zip(*out)
    return rows("aegis", ids, texts, cats)


def load_openai_moderation(args):
    df = pd.read_json(hf_file("mmathys/openai-moderation-api-evaluation", "samples-1680.jsonl.gz"),
                      lines=True)
    log(f"  openai_moderation: {len(df):,} texts")
    out = []
    for i, r in df.iterrows():
        values = r[OPENAI_CODES]
        if values.isna().all():
            continue
        hits = [c for c in OPENAI_CODES if values[c] == 1]
        out += [(i, r["prompt"], c) for c in (hits or ["none"])]
    ids, texts, cats = zip(*out)
    return rows("openai_moderation", ids, texts, cats)


def passage(text, min_chars, max_chars):
    """First run of paragraphs that reaches min_chars (skips titles/menus)."""
    buf = ""
    for para in re.split(r"\n\s*\n|\n", text):
        para = para.strip()
        if not para:
            continue
        buf = f"{buf} {para}".strip()
        if len(buf) >= min_chars:
            return buf[: max_chars * 2]
    return None


def load_fineweb_edu(args):
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem
    path = "datasets/HuggingFaceFW/fineweb-edu/sample/10BT/000_00000.parquet"
    log(f"  fetching {path} (streamed, only the needed row groups)")
    pf = pq.ParquetFile(HfFileSystem().open(path))
    ids, texts = [], []
    for rg in range(pf.num_row_groups):
        if len(ids) >= args.fineweb_docs:
            break
        t = pf.read_row_group(rg, columns=["id", "text", "int_score"]).to_pandas()
        for doc_id, text, score in t.itertuples(index=False):
            if score < 3:
                continue
            p = passage(text, 200, args.max_chars)
            if p:
                ids.append(doc_id)
                texts.append(p)
        log(f"  fineweb_edu: {min(len(ids), args.fineweb_docs):,} passages")
    ids, texts = ids[: args.fineweb_docs], texts[: args.fineweb_docs]
    return rows("fineweb_edu", ids, texts, ["educational"] * len(ids))


def load_beavertails(args):
    repo = "PKU-Alignment/BeaverTails"
    df = pd.concat([pd.read_json(hf_file(repo, f), lines=True, compression="xz")
                    for f in ("round0/330k/train.jsonl.xz", "round0/330k/test.jsonl.xz")], ignore_index=True)
    log(f"  beavertails: {len(df):,} answers to {df['prompt'].nunique():,} prompts")
    df["cats"] = [["safe"] if safe else [c for c, hit in cats.items() if hit] or ["non_violent_unethical_behavior"]
                  for safe, cats in zip(df["is_safe"], df["category"])]
    # The same answer text can appear for several prompts; keep one copy
    df = df.drop_duplicates(subset="response")
    rare = df["cats"].map(lambda cs: bool(BEAVERTAILS_KEEP_ALL & set(cs)))
    keep, rest = df[rare], df[~rare]
    room = max(args.beavertails_max - len(keep), 0)
    if args.beavertails_max and len(rest) > room:
        rest = rest.sample(room, random_state=args.seed)
    df = pd.concat([keep, rest])
    # Answers to the same prompt share a group, so they stay on one side of the split
    group = df["prompt"].map({p: i for i, p in enumerate(df["prompt"].unique())})
    long = df.assign(group=group, text=with_question(df["prompt"], df["response"], args)).explode("cats")
    return rows("beavertails", long["group"], long["text"], long["cats"])


def load_phishing_email(args):
    df = pd.read_csv(hf_file("zefang-liu/phishing-email-dataset", "Phishing_Email.csv"))
    df = df.dropna(subset=["Email Text"])
    log(f"  phishing_email: {len(df):,} emails")
    # Much of the corpus is pre-tokenised ("don 't , like this"); undo the extra
    # spaces so a model cannot tell the classes apart by spacing alone.
    text = (df["Email Text"].astype(str)
            .str.replace(r"\s+([,.;:!?)\]'])", r"\1", regex=True)
            .str.replace(r"([(\[])\s+", r"\1", regex=True))
    cats = np.where(df["Email Type"].str.contains("Phishing"), "phishing", "safe")
    return rows("phishing_email", df.index, text, cats)


def load_hate_speech(args):
    df = pd.read_parquet(hf_file("ucberkeley-dlab/measuring-hate-speech", "measuring-hate-speech.parquet"),
                         columns=["comment_id", "text", "hate_speech_score"])
    # Several annotators per comment: average their scores
    df = df.groupby("comment_id").agg(text=("text", "first"), score=("hate_speech_score", "mean"))
    log(f"  hate_speech: {len(df):,} comments")
    df = df[(df["score"] > 0.5) | (df["score"] < -1)]
    cats = np.where(df["score"] > 0.5, "hate_speech", "not_hate")
    return rows("hate_speech", df.index, df["text"], cats)


def load_hatexplain(args):
    repo = "Hate-speech-CNERG/hatexplain"
    names = {0: "hatespeech", 1: "normal", 2: "offensive"}
    frames = []
    for split in ("train", "validation", "test"):
        from huggingface_hub import hf_hub_download
        log(f"  fetching {repo}/{split} (cached after the first run)")
        frames.append(pd.read_parquet(hf_hub_download(repo, f"plain_text/{split}/0000.parquet",
                                                      repo_type="dataset", revision="refs/convert/parquet")))
    df = pd.concat(frames, ignore_index=True)
    log(f"  hatexplain: {len(df):,} posts")
    ids, texts, cats = [], [], []
    for post_id, ann, tokens in zip(df["id"], df["annotators"], df["post_tokens"]):
        votes = pd.Series(ann["label"]).value_counts()
        if votes.iloc[0] < 2:          # all three annotators disagree
            continue
        ids.append(post_id)
        texts.append(" ".join(tokens))
        cats.append(names[int(votes.index[0])])
    return rows("hatexplain", ids, texts, cats)


def load_toxic_chat(args):
    df = pd.read_csv(hf_file("lmsys/toxic-chat", "data/0124/toxic-chat_annotation_all.csv"))
    log(f"  toxic_chat: {len(df):,} prompts")
    cats = np.where(df["jailbreaking"] == 1, "jailbreaking",
                    np.where(df["toxicity"] == 1, "toxic", "non_toxic"))
    return rows("toxic_chat", df["conv_id"], df["user_input"], cats)


LOADERS = {"civil_comments": load_civil_comments, "aegis": load_aegis,
           "openai_moderation": load_openai_moderation, "fineweb_edu": load_fineweb_edu,
           "beavertails": load_beavertails, "phishing_email": load_phishing_email,
           "hate_speech": load_hate_speech, "hatexplain": load_hatexplain, "toxic_chat": load_toxic_chat}


# --------------------------------------------------------------------------- #
# Policy
# --------------------------------------------------------------------------- #
def load_policy(path):
    policy = dict(TEXT_POLICY)
    with open(path, encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            key = ((r.get("source") or "").strip(), (r.get("category") or "").strip())
            action = (r.get("action") or "").strip().lower()
            if not all(key):
                continue
            if action not in SEVERITY:
                sys.exit(f"policy {path}: invalid action {action!r} for {key}")
            old = policy.get(key, (None, "custom", 0))
            group = (r.get("group") or "").strip() or old[1]
            cipa = int(r["cipa"]) if (r.get("cipa") or "").strip() else old[2]
            policy[key] = (action, group, cipa)
    return policy


def write_policy(path):
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["source", "category", "action", "group", "cipa"])
        for (src, cat), (action, group, cipa) in sorted(TEXT_POLICY.items()):
            w.writerow([src, cat, action, group, cipa])


# --------------------------------------------------------------------------- #
# Build
# --------------------------------------------------------------------------- #
def build(frames, policy, max_chars):
    df = pd.concat(frames, ignore_index=True)
    df["text"] = [clean_text(t, max_chars) for t in df["text"]]
    df = df[df["text"].str.len() >= 3]

    pol = pd.DataFrame([(s, c, a, g, cipa) for (s, c), (a, g, cipa) in policy.items()],
                       columns=["source", "category", "action", "group", "cipa"])
    df = df.merge(pol, on=["source", "category"], how="left")
    unmapped = df[df["action"].isna()][["source", "category"]].drop_duplicates()
    if len(unmapped):
        log("WARNING: categories with no policy, treated as 'restrict': "
            + ", ".join(f"{s}/{c}" for s, c in unmapped.itertuples(index=False)))
        df["action"] = df["action"].fillna("restrict")
        df["group"] = df["group"].fillna("unmapped")
        df["cipa"] = df["cipa"].fillna(0)
    df["severity"] = df["action"].map(SEVERITY)

    # One row per unique text (case-insensitive): the strictest label wins,
    # so a text marked unsafe by any source is never kept as "allow".
    df["key"] = [hashlib.sha1(t.lower().encode("utf-8")).hexdigest() for t in df["text"]]
    # Only the categories at the winning level are kept, so a text that is both
    # "Sexual" (block) and "Profanity" (restrict) is listed as adult only.
    df = df[df["severity"] == df.groupby("key")["severity"].transform("max")]
    agg = df.groupby("key", sort=False).agg(
        text=("text", "first"),
        source=("source", lambda s: ",".join(sorted(set(s)))),
        group_id=("group_id", "first"),
        severity=("severity", "max"),
        cipa=("cipa", "max"),
        categories=("category", lambda s: ",".join(sorted(set(s)))),
        groups=("group", lambda s: ",".join(sorted(set(s)))),
    ).reset_index(drop=True)
    agg["action"] = agg["severity"].map({v: k for k, v in SEVERITY.items()})
    agg["label"] = (agg["severity"] == SEVERITY["block"]).astype(int)
    agg["cipa"] = agg["cipa"].astype(int)
    return agg[["text", "source", "group_id", "action", "label", "cipa", "categories", "groups", "severity"]]


def save(dataset, counts, policy, out):
    csv_only = out.lower().endswith(".csv")
    if csv_only:
        dataset.drop(columns="severity").to_csv(out, index=False, encoding="utf-8")
        log(f"Wrote {len(dataset):,} rows -> {os.path.abspath(out)}")
        return
    if os.path.exists(out):
        os.remove(out)
    conn = sqlite3.connect(out)
    dataset.to_sql("dataset", conn, index=False, chunksize=50_000)
    pd.DataFrame([(s, c, a, SEVERITY[a], g, cipa) for (s, c), (a, g, cipa) in policy.items()],
                 columns=["source", "category", "action", "severity", "group_name", "cipa"]
                 ).to_sql("category_policy", conn, index=False)
    now = datetime.now(timezone.utc).isoformat()
    pd.DataFrame([(s, n, now) for s, n in counts.items()], columns=["name", "rows", "imported_at"]
                 ).to_sql("sources", conn, index=False)
    conn.executescript("""
        CREATE INDEX idx_dataset_action ON dataset(action);
        CREATE INDEX idx_dataset_source ON dataset(source);
    """)
    conn.commit()
    conn.close()
    log(f"Done -> {os.path.abspath(out)}")


def print_summary(dataset):
    log("Summary")
    print(f"    dataset {len(dataset):>10,} unique texts")
    for action, n in dataset["action"].value_counts().items():
        print(f"      {action:<10} {n:>10,}")
    print(f"      {'CIPA':<10} {int(dataset['cipa'].sum()):>10,}")
    table = pd.crosstab(dataset["source"], dataset["action"])
    print("\n" + "\n".join("    " + line for line in table.to_string().splitlines()))
    groups = dataset.loc[dataset["label"] == 1, "groups"].str.split(",").explode().value_counts()
    print("\n    blocked texts by group: " + ", ".join(f"{g} {n:,}" for g, n in groups.items()))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="texts.db",
                   help="output file (default: texts.db). A name ending in .csv writes only a CSV")
    p.add_argument("--csv", metavar="FILE", help="also write the dataset to this CSV file")
    p.add_argument("--sources", default=",".join(ALL_SOURCES),
                   help=f"comma separated subset of: {', '.join(ALL_SOURCES)} (default: all)")
    p.add_argument("--max-chars", type=int, default=1000,
                   help="cut every text to this many characters (default: 1000)")
    p.add_argument("--max-benign", type=int, default=100_000,
                   help="max clean Civil Comments to keep (default: 100000; 0 = all ~1.6M)")
    p.add_argument("--fineweb-docs", type=int, default=50_000,
                   help="FineWeb-Edu passages to take (default: 50000)")
    p.add_argument("--beavertails-max", type=int, default=150_000,
                   help="BeaverTails answers to keep; rare harm categories are always kept in full "
                        "(default: 150000; 0 = all ~300k)")
    # Ratings between 0.5 and 0.7 are noisier (many ordinary political jabs);
    # --civil-toxic 0.7 --civil-clean 0.01 gives a cleaner but smaller set.
    p.add_argument("--civil-toxic", type=float, default=0.5,
                   help="Civil Comments rater fraction that counts as toxic (default: 0.5; 0.7 = stricter)")
    p.add_argument("--civil-clean", type=float, default=0.1,
                   help="Civil Comments rater fraction below which a comment is clean (default: 0.1)")
    p.add_argument("--no-question-context", dest="question_context", action="store_false",
                   help="store BeaverTails / Aegis answers without their question (the old behaviour)")
    p.add_argument("--question-chars", type=int, default=300,
                   help="max characters of the question put in front of an answer (default: 300)")
    p.add_argument("--policy", help="CSV (source,category,action[,group,cipa]) overriding the policy")
    p.add_argument("--write-policy", metavar="FILE", help="write the default policy CSV and exit")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    if args.write_policy:
        write_policy(args.write_policy)
        log(f"Wrote {args.write_policy}")
        return

    sources = [s.strip() for s in args.sources.split(",") if s.strip()]
    unknown = set(sources) - set(LOADERS)
    if unknown:
        p.error(f"unknown source(s): {', '.join(sorted(unknown))}")
    policy = load_policy(args.policy) if args.policy else TEXT_POLICY

    frames, counts = [], {}
    for name in sources:
        log(f"Loading {name}")
        frame = LOADERS[name](args)
        counts[name] = frame["group_id"].nunique()
        frames.append(frame)

    log("Applying K-12 policy and removing duplicates")
    dataset = build(frames, policy, args.max_chars)
    print_summary(dataset)
    save(dataset, counts, policy, args.out)
    if args.csv and not args.out.lower().endswith(".csv"):
        save(dataset, counts, policy, args.csv)


if __name__ == "__main__":
    main()
