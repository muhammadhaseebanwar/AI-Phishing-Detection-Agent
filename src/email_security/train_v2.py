"""
Step 4 - Retrain the text model on CLEANED text and evaluate again.

Run from the project root:
    python src\\email_security\\train_v2.py            (about 3-6 minutes)
    python src\\email_security\\train_v2.py --quick    (skips the cross-source test)

Uses the SAME train/test split as Step 3 (data/email_processed/split_ids.csv),
so the new scores can be compared fairly with the old ones.

Output: models/email_text_v2.joblib
        data/email_processed/v2_report.txt
"""

import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

import joblib                                                   # noqa: E402
import numpy as np                                              # noqa: E402
import pandas as pd                                             # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier     # noqa: E402

from src.email_security import train_baseline as tb             # noqa: E402
from src.email_security.text_cleaning import (                  # noqa: E402
    clean_email_text, CLEANING_VERSION, BLOCKED_TOKENS,
)

CLASSES = tb.CLASSES
MODEL_PATH = PROJECT_ROOT / "models" / "email_text_v2.joblib"
REPORT_TXT = PROJECT_ROOT / "data" / "email_processed" / "v2_report.txt"
say = tb.say


def load():
    if not tb.DATA_CSV.exists() or not tb.SPLIT_CSV.exists():
        sys.exit("Missing emails_clean.csv or split_ids.csv. Run Step 2 and Step 3 first.")
    df = pd.read_csv(tb.DATA_CSV, low_memory=False)
    for col in ("sender", "subject", "body"):
        df[col] = df[col].fillna("").astype(str)
    df = df[df["label"].isin(CLASSES)]

    split = pd.read_csv(tb.SPLIT_CSV)[["id", "split"]]
    df = df.merge(split, on="id", how="inner").reset_index(drop=True)
    if df["split"].isna().any() or len(df) == 0:
        sys.exit("split_ids.csv does not match emails_clean.csv. Re-run Step 3.")

    started = time.time()
    df["text"] = [clean_email_text(s, b) for s, b in zip(df["subject"], df["body"])]
    say("Cleaned {:,} emails in {:.0f}s (cleaning {}).".format(len(df), time.time() - started, CLEANING_VERSION))

    df["f_len"] = np.log1p(df["body"].str.len())
    df["f_url"] = df["body"].str.contains(r"https?://|www\.", case=False, regex=True).astype(int)
    df["f_sender"] = (df["sender"].str.len() > 0).astype(int)
    return df


def show_example(df):
    row = df[df["label"] == "PHISHING"].iloc[0]
    say("")
    say("Cleaning example (first PHISHING email):")
    say("  BEFORE: " + " ".join(str(row["body"]).split())[:160])
    say("  AFTER : " + row["text"][:160])


def part_a(train, test):
    say("")
    say("=" * 78)
    say("A. MAIN TEST (same split as Step 3, cleaned text)")
    say("=" * 78)
    say("Train emails: {:,}   Test emails: {:,}".format(len(train), len(test)))
    started = time.time()
    vectorizer, classifier = tb.fit_text_model(train["text"], train["label"])
    say("Trained in {:.0f} seconds.".format(time.time() - started))
    proba = tb.predict_proba(vectorizer, classifier, test["text"])
    macro = tb.show_metrics("Results on the held-out TEST set", test["label"], proba)
    pr_auc = tb.phishing_pr_auc(test["label"], proba)
    say("Phishing PR-AUC: {:.3f}".format(pr_auc))

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        "vectorizer": vectorizer, "classifier": classifier, "classes": CLASSES,
        "cleaning_version": CLEANING_VERSION, "blocked_tokens": BLOCKED_TOKENS,
        "note": "text-only model v2 (cleaned). Used as one signal in the final detector.",
    }, MODEL_PATH)
    say("Saved model: {}".format(MODEL_PATH.name))
    return vectorizer, classifier, macro


def part_b(train, test, text_macro):
    say("")
    say("=" * 78)
    say("B. CHEATING TEST - no words, NO year: only length, has-link, has-sender")
    say("=" * 78)
    cols = ["f_len", "f_url", "f_sender"]
    model = HistGradientBoostingClassifier(max_iter=150, class_weight="balanced", random_state=tb.SEED)
    model.fit(train[cols], train["label"])
    proba = model.predict_proba(test[cols])
    order = [list(model.classes_).index(c) for c in CLASSES]
    macro = tb.show_metrics("Results of the no-words model", test["label"], proba[:, order])
    say("")
    say("Text model macro-F1: {:.3f}   |   No-words model macro-F1: {:.3f}".format(text_macro, macro))
    if macro >= 0.6:
        say(">> WARNING: metadata alone still predicts the class well (shortcut remains).")
    else:
        say(">> Metadata alone is weak: the text model is not relying on these shortcuts.")


def main():
    quick = "--quick" in sys.argv
    tb.REPORT.clear()
    say("=" * 78)
    say("STEP 4 - CLEANED TEXT MODEL (v2) AND HONEST RE-EVALUATION")
    say("=" * 78)

    df = load()
    show_example(df)
    train = df[df["split"] == "train"]
    test = df[df["split"] == "test"]

    vectorizer, classifier, macro = part_a(train, test)
    part_b(train, test, macro)
    tb.part_c_top_words(vectorizer, classifier)

    if quick:
        say("")
        say("(--quick used: cross-source test skipped)")
    else:
        tb.part_d_cross_source(df)

    say("")
    say("=" * 78)
    REPORT_TXT.parent.mkdir(parents=True, exist_ok=True)
    with open(REPORT_TXT, "w", encoding="utf-8") as handle:
        handle.write("\n".join(tb.REPORT) + "\n")
    say("Saved report: {}".format(REPORT_TXT))
    say("Copy everything above and send it back to continue with Step 5.")


if __name__ == "__main__":
    main()