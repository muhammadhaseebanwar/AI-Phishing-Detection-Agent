"""
Step 5 - Calibrated text model with a safe NEEDS REVIEW zone.

Run from the project root:
    python src\\email_security\\train_v3.py            (about 4-6 minutes)
    python src\\email_security\\train_v3.py --quick    (skips the unseen-source test)

Uses the same train/test split as Steps 3 and 4 (data/email_processed/split_ids.csv).

Output: models/email_text_v3.joblib
        data/email_processed/v3_report.txt
"""

import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

import joblib                                                   # noqa: E402
import numpy as np                                              # noqa: E402
import pandas as pd                                             # noqa: E402

from src.email_security import text_model as tm                 # noqa: E402
from src.email_security.text_cleaning import (                  # noqa: E402
    clean_email_text, CLEANING_VERSION, BLOCKED_TOKENS,
)

DATA_CSV = PROJECT_ROOT / "data" / "email_processed" / "emails_clean.csv"
SPLIT_CSV = PROJECT_ROOT / "data" / "email_processed" / "split_ids.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "email_text_v3.joblib"
REPORT_TXT = PROJECT_ROOT / "data" / "email_processed" / "v3_report.txt"

CLASSES = tm.CLASSES
REPORT = []


def say(text=""):
    print(text, flush=True)
    REPORT.append(text)


# ------------------------------------------------------------------
# data
# ------------------------------------------------------------------

def load():
    if not DATA_CSV.exists() or not SPLIT_CSV.exists():
        sys.exit("Missing emails_clean.csv or split_ids.csv. Run Steps 2 and 3 first.")
    df = pd.read_csv(DATA_CSV, low_memory=False)
    for col in ("sender", "subject", "body"):
        df[col] = df[col].fillna("").astype(str)
    df = df[df["label"].isin(CLASSES)]
    split = pd.read_csv(SPLIT_CSV)[["id", "split", "group"]]
    df = df.merge(split, on="id", how="inner").reset_index(drop=True)
    if len(df) == 0:
        sys.exit("split_ids.csv does not match emails_clean.csv. Re-run Step 3.")
    started = time.time()
    df["text"] = [clean_email_text(s, b) for s, b in zip(df["subject"], df["body"])]
    say("Cleaned {:,} emails in {:.0f}s (cleaning {}).".format(len(df), time.time() - started, CLEANING_VERSION))
    return df


# ------------------------------------------------------------------
# reports
# ------------------------------------------------------------------

def show_thresholds(artifact):
    th = artifact["thresholds"]
    say("Fit rows: {:,}   Calibration rows: {:,}".format(artifact["fit_rows"], artifact["calibration_rows"]))
    say("Thresholds chosen on the CALIBRATION slice (never on the test set):")
    say("  PHISHING     if p_phishing >= {:.3f}   (target precision {:.0%})".format(
        th["PHISHING"], tm.TARGET_PRECISION["PHISHING"]))
    say("  NEEDS REVIEW if p_phishing >= {:.2f}    (possible phishing)".format(th["PHISH_REVIEW_FLOOR"]))
    say("  LEGITIMATE   if p_legit    >= {:.3f}   (target precision {:.0%})".format(
        th["LEGITIMATE"], tm.TARGET_PRECISION["LEGITIMATE"]))
    say("  SPAM         if p_spam     >= {:.3f}   (target precision {:.0%})".format(
        th["SPAM"], tm.TARGET_PRECISION["SPAM"]))
    say("  (a value of 1.010 means the target was unreachable: that class is never decided automatically)")


def calibration_table(proba, y_true):
    say("")
    say("Is the confidence honest? (confidence = highest probability the model gives)")
    say("{:<14}{:>9}{:>16}{:>14}".format("confidence", "emails", "says (avg)", "really right"))
    conf = proba.max(axis=1)
    pred = np.array(CLASSES)[proba.argmax(axis=1)]
    correct = pred == np.asarray(y_true)
    edges = [0.0, 0.5, 0.7, 0.9, 0.95, 0.99, 1.0001]
    gap = 0.0
    for low, high in zip(edges[:-1], edges[1:]):
        mask = (conf >= low) & (conf < high)
        if mask.sum() == 0:
            continue
        say("{:<14}{:>9,}{:>15.1%}{:>14.1%}".format(
            "{:.2f}-{:.2f}".format(low, min(high, 1.0)), int(mask.sum()), conf[mask].mean(), correct[mask].mean()))
        gap += mask.sum() * abs(conf[mask].mean() - correct[mask].mean())
    say("Average gap between 'says' and 'really right': {:.2%} (smaller is better)".format(gap / len(conf)))


def decision_report(title, y_true, labels):
    y_true = np.asarray(y_true)
    say("")
    say(title)
    say("-" * len(title))
    columns = tm.DECISIONS
    say("{:<14}".format("real class") + "".join("{:>14}".format(c) for c in columns) + "{:>10}".format("total"))
    for cls in CLASSES:
        mask = y_true == cls
        if mask.sum() == 0:
            continue
        counts = [int((labels[mask] == c).sum()) for c in columns]
        say("{:<14}".format(cls) + "".join("{:>14,}".format(v) for v in counts) + "{:>10,}".format(int(mask.sum())))

    decided = labels != tm.NEEDS_REVIEW
    say("")
    say("Decided automatically (coverage)        : {:.1f}%   |   sent to NEEDS REVIEW: {:.1f}%".format(
        100.0 * decided.mean(), 100.0 * (~decided).mean()))
    if decided.sum():
        say("Correct among automatic decisions       : {:.2f}%".format(
            100.0 * (labels[decided] == y_true[decided]).mean()))

    called_legit = labels == "LEGITIMATE"
    if called_legit.sum():
        say("Of emails called LEGITIMATE, truly legit: {:.2f}%   ({:,} wrong out of {:,})".format(
            100.0 * (y_true[called_legit] == "LEGITIMATE").mean(),
            int((y_true[called_legit] != "LEGITIMATE").sum()), int(called_legit.sum())))

    say("SAFETY NUMBERS (lower is better):")
    for cls in ("PHISHING", "SPAM"):
        mask = y_true == cls
        if mask.sum():
            wrong = int((labels[mask] == "LEGITIMATE").sum())
            say("  real {:<9} called LEGITIMATE (would suggest YES): {:,} of {:,}  ({:.2f}%)".format(
                cls, wrong, int(mask.sum()), 100.0 * wrong / mask.sum()))
    legit = y_true == "LEGITIMATE"
    if legit.sum():
        false_phish = int((labels[legit] == "PHISHING").sum())
        to_review = int((labels[legit] == tm.NEEDS_REVIEW).sum())
        to_spam = int((labels[legit] == "SPAM").sum())
        say("  real LEGITIMATE called PHISHING     : {:,} of {:,}  ({:.2f}%)".format(
            false_phish, int(legit.sum()), 100.0 * false_phish / legit.sum()))
        say("  real LEGITIMATE called SPAM         : {:,}  ({:.2f}%)".format(to_spam, 100.0 * to_spam / legit.sum()))
        say("  real LEGITIMATE sent to NEEDS REVIEW: {:,}  ({:.2f}%)  <- extra work for a human".format(
            to_review, 100.0 * to_review / legit.sum()))


def top_words(artifact):
    say("")
    say("Words that push hardest toward each class (shortcut check):")
    base = artifact["base"]
    names = np.array(base.named_steps["tfidf"].get_feature_names_out())
    lr = base.named_steps["lr"]
    for index, cls in enumerate(lr.classes_):
        top = np.argsort(lr.coef_[index])[::-1][:20]
        say("  {:<11}: {}".format(cls, ", ".join(names[top])))


def unseen_source_test(df):
    say("")
    say("=" * 78)
    say("D. UNSEEN-SOURCE TEST - rebuild everything WITHOUT one source, test on it")
    say("=" * 78)
    say("(Thresholds are re-chosen without that source. There is no real phishing in these")
    say(" sources, so 'unwanted mail called LEGITIMATE' = SPAM called LEGITIMATE.)")
    for held in ("CEAS_08", "Enron", "SpamAssassin"):
        started = time.time()
        artifact = tm.train_detector(df[df["source"] != held])
        test = df[df["source"] == held]
        _, labels, _ = tm.decide(artifact, test["text"])
        decision_report("Held-out source: {} ({:,} emails, {:.0f}s)".format(held, len(test), time.time() - started),
                        test["label"], labels)


# ------------------------------------------------------------------

def main():
    quick = "--quick" in sys.argv
    say("=" * 78)
    say("STEP 5 - CALIBRATED MODEL + SAFE 'NEEDS REVIEW' DECISIONS")
    say("=" * 78)

    df = load()
    train = df[df["split"] == "train"]
    test = df[df["split"] == "test"]

    say("")
    say("=" * 78)
    say("A. TRAIN + CALIBRATE")
    say("=" * 78)
    started = time.time()
    artifact = tm.train_detector(train)
    say("Done in {:.0f} seconds.".format(time.time() - started))
    show_thresholds(artifact)

    say("")
    say("=" * 78)
    say("B. HELD-OUT TEST SET ({:,} emails)".format(len(test)))
    say("=" * 78)
    proba, labels, _ = tm.decide(artifact, test["text"])
    calibration_table(proba, test["label"])
    decision_report("Final decisions on the TEST set", test["label"], labels)

    say("")
    say("=" * 78)
    say("C. SHORTCUT-WORD CHECK")
    say("=" * 78)
    top_words(artifact)

    artifact["cleaning_version"] = CLEANING_VERSION
    artifact["blocked_tokens"] = BLOCKED_TOKENS
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, MODEL_PATH)
    say("")
    say("Saved model: {}".format(MODEL_PATH.name))

    if quick:
        say("")
        say("(--quick used: unseen-source test skipped)")
    else:
        unseen_source_test(df)

    say("")
    say("=" * 78)
    REPORT_TXT.parent.mkdir(parents=True, exist_ok=True)
    with open(REPORT_TXT, "w", encoding="utf-8") as handle:
        handle.write("\n".join(REPORT) + "\n")
    say("Saved report: {}".format(REPORT_TXT))
    say("Copy everything above and send it back to continue with Step 6.")


if __name__ == "__main__":
    main()