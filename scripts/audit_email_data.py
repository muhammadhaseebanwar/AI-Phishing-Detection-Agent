"""
Read-only audit of email datasets.

Usage (from the project root):
    python scripts/audit_email_data.py                 # scans data/email_raw
    python scripts/audit_email_data.py path1 path2     # scans specific paths

It never modifies any file. It reports, for every dataset it finds:
  * CSV files   : rows, columns, nulls, label-like columns, duplicates, empty bodies
  * mbox files  : message count and a parsed sample (From / Subject)
  * folders of raw emails (SpamAssassin / Enron style): file count and parse check
"""

import sys
import mailbox
import email
from email import policy
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DIR = PROJECT_ROOT / "data" / "email_raw"

LABEL_HINTS = ("label", "class", "category", "type", "target", "spam", "phish")
TEXT_HINTS = ("body", "text", "message", "content", "email")
SUBJECT_HINTS = ("subject",)
SENDER_HINTS = ("sender", "from")
URL_HINTS = ("url",)

SKIP_NAMES = {"cmds", ".ds_store", "readme", "readme.txt"}
NON_EMAIL_SUFFIXES = {
    ".py", ".json", ".pkl", ".joblib", ".png", ".jpg", ".jpeg", ".gif", ".pdf",
    ".md", ".yml", ".yaml", ".ini", ".cfg", ".log", ".xlsx", ".parquet", ".npy",
}


def line(char="-", n=78):
    print(char * n)


def read_csv_safely(path):
    for encoding in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            return pd.read_csv(path, low_memory=False, encoding=encoding), encoding
        except UnicodeDecodeError:
            continue
        except Exception as error:  # malformed CSV
            return None, str(error)
    return None, "could not decode file"


def find_columns(columns, hints):
    found = []
    for col in columns:
        low = str(col).lower()
        if any(h in low for h in hints):
            found.append(col)
    return found


def audit_csv(path):
    line("=")
    print("CSV:", path)
    df, info = read_csv_safely(path)
    if df is None:
        print("  !! Could not read file:", info)
        return

    print("  encoding :", info)
    print("  rows     : {:,}".format(len(df)))
    print("  columns  :", list(df.columns))

    nulls = df.isna().sum()
    nulls = nulls[nulls > 0]
    if len(nulls):
        print("  null values per column:")
        for col, count in nulls.items():
            print("    {:<20} {:,}".format(str(col), count))
    else:
        print("  null values: none")

    label_cols = find_columns(df.columns, LABEL_HINTS)
    for col in label_cols:
        unique = df[col].nunique(dropna=False)
        if unique <= 15:
            print("  label column '{}' distribution:".format(col))
            for value, count in df[col].value_counts(dropna=False).items():
                print("    {!r:<22} {:,}  ({:.1f}%)".format(value, count, 100.0 * count / len(df)))
        else:
            print("  column '{}' has {:,} distinct values (not a class label)".format(col, unique))

    body_cols = [c for c in find_columns(df.columns, TEXT_HINTS) if c not in label_cols]
    subject_cols = find_columns(df.columns, SUBJECT_HINTS)
    sender_cols = find_columns(df.columns, SENDER_HINTS)
    url_cols = find_columns(df.columns, URL_HINTS)

    print("  likely sender column(s) :", sender_cols or "NOT FOUND")
    print("  likely subject column(s):", subject_cols or "NOT FOUND")
    print("  likely body column(s)   :", body_cols or "NOT FOUND")
    print("  likely url column(s)    :", url_cols or "not present (can be extracted from body)")

    if body_cols:
        body = df[body_cols[0]].fillna("").astype(str)
        empty = int((body.str.strip().str.len() == 0).sum())
        print("  empty bodies in '{}': {:,}".format(body_cols[0], empty))
        dup_cols = [c for c in (subject_cols[:1] + body_cols[:1])]
        dups = int(df.duplicated(subset=dup_cols).sum())
        print("  duplicate rows on {}: {:,}  ({:.1f}%)".format(dup_cols, dups, 100.0 * dups / max(len(df), 1)))
        lengths = body.str.len()
        print("  body length chars: median {:,.0f} | 95th pct {:,.0f} | max {:,.0f}".format(
            lengths.median(), lengths.quantile(0.95), lengths.max()))

    print("  sample row:")
    sample = df.iloc[0]
    for col in df.columns:
        text = str(sample[col]).replace("\n", " ")
        print("    {:<14} {}".format(str(col)[:14], text[:110] + ("..." if len(text) > 110 else "")))


def audit_mbox(path):
    line("=")
    print("MBOX:", path)
    try:
        box = mailbox.mbox(str(path))
        total = 0
        samples = []
        for message in box:
            total += 1
            if len(samples) < 3:
                samples.append((message.get("From"), message.get("Subject")))
            if total >= 200000:
                break
    except Exception as error:
        print("  !! Could not read mbox:", error)
        return
    print("  messages: {:,}".format(total))
    for sender, subject in samples:
        print("  sample  From={!r}  Subject={!r}".format(str(sender)[:50], str(subject)[:60]))


def looks_like_email_file(path):
    try:
        with open(path, "rb") as handle:
            head = handle.read(4096)
    except OSError:
        return False
    low = head.lower()
    return b"\nsubject:" in low or low.startswith(b"subject:") or b"\nfrom:" in low or low.startswith(b"from ")


def audit_email_folder(folder, files):
    line("=")
    print("EMAIL FOLDER:", folder)
    print("  files: {:,}".format(len(files)))
    parsed = 0
    with_subject = 0
    with_from = 0
    sample_files = files[:25]
    for path in sample_files:
        try:
            with open(path, "rb") as handle:
                message = email.message_from_binary_file(handle, policy=policy.default)
            parsed += 1
            with_subject += bool(message.get("Subject"))
            with_from += bool(message.get("From"))
        except Exception:
            continue
    print("  parse check on first {} files: parsed={} with_From={} with_Subject={}".format(
        len(sample_files), parsed, with_from, with_subject))
    if sample_files:
        with open(sample_files[0], "rb") as handle:
            message = email.message_from_binary_file(handle, policy=policy.default)
        print("  sample From   :", str(message.get("From"))[:70])
        print("  sample Subject:", str(message.get("Subject"))[:70])


def scan(paths):
    csvs, mboxes, folders = [], [], {}
    for root in paths:
        root = Path(root)
        if not root.exists():
            print("!! Path not found:", root)
            continue
        candidates = [root] if root.is_file() else sorted(root.rglob("*"))
        for path in candidates:
            if not path.is_file() or path.name.lower() in SKIP_NAMES:
                continue
            suffix = path.suffix.lower()
            if suffix == ".csv":
                csvs.append(path)
            elif suffix == ".mbox":
                mboxes.append(path)
            elif suffix in (".zip", ".gz", ".bz2", ".tar", ".7z", ".rar"):
                print("NOTE: archive not scanned (extract it first):", path)
            elif suffix not in NON_EMAIL_SUFFIXES and looks_like_email_file(path):
                folders.setdefault(path.parent, []).append(path)
    return csvs, mboxes, folders


def main():
    paths = sys.argv[1:] or [DEFAULT_DIR]
    line("=")
    print("EMAIL DATASET AUDIT (read-only)")
    print("Scanning:", ", ".join(str(p) for p in paths))

    csvs, mboxes, folders = scan(paths)

    if not (csvs or mboxes or folders):
        line("=")
        print("No datasets found. Put CSV files, .mbox files, or extracted")
        print("SpamAssassin-style folders into:", DEFAULT_DIR)
        return

    for path in csvs:
        audit_csv(path)
    for path in mboxes:
        audit_mbox(path)
    for folder, files in folders.items():
        audit_email_folder(folder, files)

    line("=")
    print("SUMMARY: {} CSV file(s), {} mbox file(s), {} raw-email folder(s)".format(
        len(csvs), len(mboxes), len(folders)))
    print("Copy everything above and send it back to continue with Step 2.")


if __name__ == "__main__":
    main()