"""
Step 2 - Build ONE clean email dataset from the raw CSV files.

Run from the project root:
    python src\\email_security\\dataset_builder.py

Input : data/email_raw/*.csv   (CEAS_08, Enron, SpamAssasin, Nazario)
Output: data/email_processed/emails_clean.csv
        data/email_processed/build_report.txt

Label rules (decided from the audit, NOT from any model prediction):
    CEAS_08 / Enron / SpamAssassin : label 0 -> LEGITIMATE, label 1 -> SPAM
    Nazario                        : label 1 -> PHISHING
The 'source' column is kept so Step 3 can split data by source.
"""

import re
import hashlib
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "email_raw"
OUT_DIR = PROJECT_ROOT / "data" / "email_processed"
OUT_CSV = OUT_DIR / "emails_clean.csv"
OUT_REPORT = OUT_DIR / "build_report.txt"

MAX_BODY_CHARS = 20000     # long bodies are cut (not deleted)
MIN_BODY_CHARS = 10        # shorter bodies carry no information
FINGERPRINT_CHARS = 2000   # characters used to detect duplicates

# file name keyword -> (source name, how label 0 / label 1 are mapped)
SOURCES = {
    "ceas": ("CEAS_08", {0: "LEGITIMATE", 1: "SPAM"}),
    "enron": ("Enron", {0: "LEGITIMATE", 1: "SPAM"}),
    "spamassasin": ("SpamAssassin", {0: "LEGITIMATE", 1: "SPAM"}),
    "spamassassin": ("SpamAssassin", {0: "LEGITIMATE", 1: "SPAM"}),
    "nazario": ("Nazario", {1: "PHISHING"}),
}

REPORT = []


def say(text=""):
    print(text)
    REPORT.append(text)


def detect_source(path):
    name = path.stem.lower().replace("_", "").replace("-", "").replace(" ", "")
    for keyword, value in SOURCES.items():
        if keyword.replace("_", "") in name:
            return value
    return None


def load_source(path, source, label_map):
    df = pd.read_csv(path, low_memory=False, encoding="utf-8")
    for col in ("sender", "subject", "body", "date"):
        if col not in df.columns:
            df[col] = ""
    out = pd.DataFrame({
        "source": source,
        "sender": df["sender"].fillna("").astype(str).str.strip(),
        "subject": df["subject"].fillna("").astype(str).str.strip(),
        "body": df["body"].fillna("").astype(str).str[:MAX_BODY_CHARS],
        "date": df["date"].fillna("").astype(str).str.strip(),
        "orig_label": pd.to_numeric(df["label"], errors="coerce"),
    })
    out["label"] = out["orig_label"].map(label_map)
    return out


def parse_year(series):
    """Best-effort year from the date text (used only for reporting / time split)."""
    try:
        parsed = pd.to_datetime(series, errors="coerce", utc=True, format="mixed")
    except (TypeError, ValueError):
        parsed = pd.to_datetime(series, errors="coerce", utc=True)
    return parsed.dt.year


def fingerprint(subject, body):
    text = (subject + " " + body)[:FINGERPRINT_CHARS * 2].lower()
    text = re.sub(r"\s+", " ", text).strip()[:FINGERPRINT_CHARS]
    return hashlib.md5(text.encode("utf-8", errors="ignore")).hexdigest()


def clean(df):
    start = len(df)
    say("Rows loaded from all files          : {:,}".format(start))

    # 1. rows whose label could not be mapped (should be 0)
    bad = df["label"].isna()
    if bad.any():
        say("Dropped: unmapped / unknown labels  : {:,}".format(int(bad.sum())))
        df = df[~bad].copy()

    # 2. fake messages created by mail programs (found in Nazario)
    fake = (
        df["subject"].str.contains("FOLDER INTERNAL DATA", case=False, na=False)
        | df["sender"].str.contains("MAILER-DAEMON", case=False, na=False)
    )
    say("Dropped: mail-system fake messages  : {:,}".format(int(fake.sum())))
    df = df[~fake].copy()

    # 3. empty / near-empty bodies
    short = df["body"].str.strip().str.len() < MIN_BODY_CHARS
    say("Dropped: empty or tiny bodies       : {:,}".format(int(short.sum())))
    df = df[~short].copy()

    # 4. duplicates across ALL sources
    df["fp"] = [fingerprint(s, b) for s, b in zip(df["subject"], df["body"])]
    label_count = df.groupby("fp")["label"].nunique()
    conflict_fps = set(label_count[label_count > 1].index)
    conflict = df["fp"].isin(conflict_fps)
    say("Dropped: same text, different label : {:,}".format(int(conflict.sum())))
    df = df[~conflict].copy()

    dup = df.duplicated(subset="fp", keep="first")
    cross = df[dup | df.duplicated(subset="fp", keep=False)].groupby("fp")["source"].nunique()
    say("Dropped: duplicate emails           : {:,}  (found in more than one source: {:,} groups)".format(
        int(dup.sum()), int((cross > 1).sum())))
    df = df[~dup].copy()

    say("Rows kept                           : {:,}  ({:.1f}% of loaded)".format(
        len(df), 100.0 * len(df) / max(start, 1)))
    return df.drop(columns=["fp"])


def source_class_table(df):
    """Small table that shows possible shortcuts the model could learn."""
    say("")
    say("Per source and class (look for shortcuts a model could cheat with):")
    say("{:<14}{:<12}{:>8}{:>11}{:>12}{:>12}{:>12}".format(
        "source", "class", "rows", "has_sender", "has_url", "median_len", "year_range"))
    for (source, label), g in df.groupby(["source", "label"]):
        has_sender = 100.0 * (g["sender"].str.len() > 0).mean()
        has_url = 100.0 * g["body"].str.contains(r"https?://|www\.", case=False, regex=True).mean()
        years = g["year"].dropna()
        year_text = "{}-{}".format(int(years.min()), int(years.max())) if len(years) else "n/a"
        say("{:<14}{:<12}{:>8,}{:>10.0f}%{:>11.0f}%{:>12,.0f}{:>12}".format(
            source, label, len(g), has_sender, has_url, g["body"].str.len().median(), year_text))


def main():
    say("=" * 78)
    say("STEP 2 - EMAIL DATASET BUILDER")
    say("Raw folder: {}".format(RAW_DIR))
    say("=" * 78)

    files = sorted(RAW_DIR.glob("*.csv"))
    if not files:
        say("No CSV files found in {}".format(RAW_DIR))
        return

    frames = []
    for path in files:
        info = detect_source(path)
        if info is None:
            say("SKIPPED (unknown source, tell me about it): {}".format(path.name))
            continue
        source, label_map = info
        frame = load_source(path, source, label_map)
        say("Loaded {:<14} {:>8,} rows  from {}".format(source, len(frame), path.name))
        frames.append(frame)

    if not frames:
        say("Nothing to build.")
        return

    df = pd.concat(frames, ignore_index=True)
    say("")
    df = clean(df)
    df["year"] = parse_year(df["date"])
    df.insert(0, "id", range(1, len(df) + 1))

    say("")
    say("Final class counts:")
    for label, count in df["label"].value_counts().items():
        say("  {:<12}{:>9,}  ({:.1f}%)".format(label, count, 100.0 * count / len(df)))

    say("")
    say("Final counts per source:")
    for source, count in df["source"].value_counts().items():
        say("  {:<14}{:>9,}".format(source, count))

    source_class_table(df)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_CSV, index=False, encoding="utf-8")
    say("")
    say("Saved dataset: {}".format(OUT_CSV))
    with open(OUT_REPORT, "w", encoding="utf-8") as handle:
        handle.write("\n".join(REPORT) + "\n")
    say("Saved report : {}".format(OUT_REPORT))
    say("Copy everything above and send it back to continue with Step 3.")


if __name__ == "__main__":
    main()
