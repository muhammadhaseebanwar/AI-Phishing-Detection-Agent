"""
Step 3 - Fair split + baseline email model + honest evaluation.

Run from the project root:
    python src\\email_security\\train_baseline.py            (full, about 5-10 minutes)
    python src\\email_security\\train_baseline.py --quick    (skips the cross-source test)

Input : data/email_processed/emails_clean.csv   (made by dataset_builder.py)
Output: data/email_processed/split_ids.csv      (train/test split, reused by later steps)
        data/email_processed/baseline_report.txt
        models/email_baseline_v1.joblib         (baseline only - NOT the final detector)

What it reports:
  A. Main test  : group-aware split (same sender domain / same subject thread never
                  appears in both train and test).
  B. Cheating test: a model that sees NO words, only length / link / date info.
  C. Biggest words per class (to spot shortcut words such as 'enron').
  D. Cross-source test: train without one source, test on that source.
"""

import re
import sys
import time
import hashlib
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import StratifiedGroupKFold

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_CSV = PROJECT_ROOT / "data" / "email_processed" / "emails_clean.csv"
SPLIT_CSV = PROJECT_ROOT / "data" / "email_processed" / "split_ids.csv"
REPORT_TXT = PROJECT_ROOT / "data" / "email_processed" / "baseline_report.txt"
MODEL_PATH = PROJECT_ROOT / "models" / "email_baseline_v1.joblib"

CLASSES = ["LEGITIMATE", "SPAM", "PHISHING"]
MAX_TEXT_CHARS = 5000
SEED = 42

URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
DOMAIN_RE = re.compile(r"@([A-Za-z0-9.\-]+)")

REPORT = []


def say(text=""):
    print(text, flush=True)
    REPORT.append(text)


# ------------------------------------------------------------------
# data preparation
# ------------------------------------------------------------------

def make_text(subject, body):
    body = URL_RE.sub(" urltoken ", str(body)[:MAX_TEXT_CHARS])
    subject = URL_RE.sub(" urltoken ", str(subject))
    return "subject: " + subject + " . " + body


def sender_domain(sender):
    match = DOMAIN_RE.search(str(sender))
    return match.group(1).lower().strip(".") if match else ""


def normalize_subject(subject):
    text = str(subject).lower().strip()
    while True:
        new = re.sub(r"^(re|fw|fwd)\s*:\s*", "", text)
        if new == text:
            break
        text = new
    text = re.sub(r"\d+", "0", text)
    return hashlib.md5(text.encode("utf-8", errors="ignore")).hexdigest()[:12]


def load_data():
    if not DATA_CSV.exists():
        sys.exit("Missing {}\nRun dataset_builder.py first.".format(DATA_CSV))
    df = pd.read_csv(DATA_CSV, low_memory=False)
    for col in ("sender", "subject", "body", "date"):
        df[col] = df[col].fillna("").astype(str)
    df = df[df["label"].isin(CLASSES)].reset_index(drop=True)

    df["text"] = [make_text(s, b) for s, b in zip(df["subject"], df["body"])]
    domain = df["sender"].map(sender_domain)
    subject_key = df["subject"].map(normalize_subject)
    df["group"] = np.where(domain != "", df["source"] + "|d|" + domain, df["source"] + "|s|" + subject_key)

    # metadata features used ONLY by the cheating test (B)
    df["f_len"] = np.log1p(df["body"].str.len())
    df["f_url"] = df["body"].str.contains(r"https?://|www\.", case=False, regex=True).astype(int)
    df["f_sender"] = (df["sender"].str.len() > 0).astype(int)
    df["f_year"] = pd.to_numeric(df["year"], errors="coerce") if "year" in df.columns else np.nan
    return df


def group_split(df):
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    train_idx, test_idx = next(splitter.split(df, df["label"], groups=df["group"]))
    split = np.array(["train"] * len(df), dtype=object)
    split[test_idx] = "test"
    return split


# ------------------------------------------------------------------
# model
# ------------------------------------------------------------------

def fit_text_model(texts, labels):
    vectorizer = TfidfVectorizer(
        lowercase=True, strip_accents="unicode", ngram_range=(1, 2),
        min_df=3, max_df=0.9, max_features=200000, sublinear_tf=True, dtype=np.float32,
    )
    matrix = vectorizer.fit_transform(texts)
    classifier = LogisticRegression(C=4.0, max_iter=300, class_weight="balanced")
    classifier.fit(matrix, labels)
    return vectorizer, classifier


def predict_proba(vectorizer, classifier, texts):
    proba = classifier.predict_proba(vectorizer.transform(texts))
    order = [list(classifier.classes_).index(c) for c in CLASSES]
    return proba[:, order]          # columns always in CLASSES order


def show_metrics(title, y_true, proba):
    pred = np.array(CLASSES)[proba.argmax(axis=1)]
    say("")
    say(title)
    say("-" * len(title))
    say(classification_report(y_true, pred, labels=CLASSES, digits=3, zero_division=0))
    say("Confusion matrix (rows = real class, columns = predicted)")
    matrix = confusion_matrix(y_true, pred, labels=CLASSES)
    say("{:<14}".format("") + "".join("{:>12}".format(c) for c in CLASSES))
    for name, row in zip(CLASSES, matrix):
        say("{:<14}".format(name) + "".join("{:>12,}".format(v) for v in row))
    macro = f1_score(y_true, pred, labels=CLASSES, average="macro", zero_division=0)
    say("Macro-F1 (all 3 classes count equally): {:.3f}".format(macro))
    return macro


def phishing_pr_auc(y_true, proba):
    truth = (np.array(y_true) == "PHISHING").astype(int)
    if truth.sum() == 0:
        return float("nan")
    return average_precision_score(truth, proba[:, CLASSES.index("PHISHING")])


# ------------------------------------------------------------------
# the four parts
# ------------------------------------------------------------------

def part_a_main(df, train, test):
    say("=" * 78)
    say("A. MAIN TEST - group-aware split")
    say("=" * 78)
    say("Train emails: {:,}   Test emails: {:,}".format(len(train), len(test)))
    for name, part in (("train", train), ("test", test)):
        counts = part["label"].value_counts()
        say("  {:<6}".format(name) + "  ".join("{}={:,}".format(c, counts.get(c, 0)) for c in CLASSES))

    started = time.time()
    say("Training text model (TF-IDF + Logistic Regression)...")
    vectorizer, classifier = fit_text_model(train["text"], train["label"])
    say("Done in {:.0f} seconds.".format(time.time() - started))

    proba = predict_proba(vectorizer, classifier, test["text"])
    macro = show_metrics("Results on the held-out TEST set", test["label"], proba)
    pr_auc = phishing_pr_auc(test["label"], proba)
    say("Phishing PR-AUC (1.0 perfect, random = share of phishing = {:.3f}): {:.3f}".format(
        (test["label"] == "PHISHING").mean(), pr_auc))

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"vectorizer": vectorizer, "classifier": classifier, "classes": CLASSES,
                 "note": "baseline v1 - not the final detector"}, MODEL_PATH)
    return vectorizer, classifier, macro


def part_b_shortcuts(train, test, text_macro):
    say("")
    say("=" * 78)
    say("B. CHEATING TEST - model that sees NO words")
    say("=" * 78)
    say("Features: body length, has-link, has-sender, year. (Year is only here to expose leakage.)")
    cols = ["f_len", "f_url", "f_sender", "f_year"]
    classifier = HistGradientBoostingClassifier(max_iter=150, class_weight="balanced", random_state=SEED)
    classifier.fit(train[cols], train["label"])
    proba = classifier.predict_proba(test[cols])
    order = [list(classifier.classes_).index(c) for c in CLASSES]
    macro = show_metrics("Results of the no-words model", test["label"], proba[:, order])
    say("")
    say("Text model macro-F1: {:.3f}   |   No-words model macro-F1: {:.3f}".format(text_macro, macro))
    if macro >= 0.6:
        say(">> WARNING: metadata alone predicts the class well. The dataset has shortcuts,")
        say("   so high scores must NOT be read as real-world skill.")
    else:
        say(">> Metadata alone is weak, so shortcuts are limited.")


def part_c_top_words(vectorizer, classifier):
    say("")
    say("=" * 78)
    say("C. WORDS THAT PUSH HARDEST TOWARD EACH CLASS (look for shortcut words)")
    say("=" * 78)
    names = np.array(vectorizer.get_feature_names_out())
    for index, cls in enumerate(classifier.classes_):
        top = np.argsort(classifier.coef_[index])[::-1][:20]
        say("{:<11}: {}".format(cls, ", ".join(names[top])))


def part_d_cross_source(df):
    say("")
    say("=" * 78)
    say("D. CROSS-SOURCE TEST - train WITHOUT a source, test ON that source")
    say("=" * 78)
    say("(PHISHING cannot be tested this way: Nazario is the only phishing source.)")
    for held in ("CEAS_08", "Enron", "SpamAssassin"):
        train = df[df["source"] != held]
        test = df[df["source"] == held]
        started = time.time()
        vectorizer, classifier = fit_text_model(train["text"], train["label"])
        proba = predict_proba(vectorizer, classifier, test["text"])
        pred = np.array(CLASSES)[proba.argmax(axis=1)]
        truth = test["label"].to_numpy()
        legit = truth == "LEGITIMATE"
        spam = truth == "SPAM"
        say("")
        say("Held-out source: {}  ({:,} emails, {:.0f}s)".format(held, len(test), time.time() - started))
        say("  overall correct                : {:.1f}%".format(100.0 * (pred == truth).mean()))
        say("  LEGITIMATE found correctly     : {:.1f}%".format(100.0 * (pred[legit] == "LEGITIMATE").mean()))
        say("  SPAM found correctly           : {:.1f}%".format(100.0 * (pred[spam] == "SPAM").mean()))
        say("  FALSE PHISHING alarms          : {:.1f}%  (legit or spam wrongly called phishing)".format(
            100.0 * (pred == "PHISHING").mean()))


def main():
    quick = "--quick" in sys.argv
    say("=" * 78)
    say("STEP 3 - FAIR SPLIT + BASELINE MODEL + HONEST EVALUATION")
    say("=" * 78)

    df = load_data()
    say("Loaded {:,} emails from {}".format(len(df), DATA_CSV.name))

    df["split"] = group_split(df)
    df[["id", "source", "label", "group", "split"]].to_csv(SPLIT_CSV, index=False)
    say("Saved split to {}".format(SPLIT_CSV.name))

    train = df[df["split"] == "train"]
    test = df[df["split"] == "test"]

    vectorizer, classifier, macro = part_a_main(df, train, test)
    part_b_shortcuts(train, test, macro)
    part_c_top_words(vectorizer, classifier)

    if quick:
        say("")
        say("(--quick used: cross-source test skipped)")
    else:
        part_d_cross_source(df)

    say("")
    say("=" * 78)
    REPORT_TXT.parent.mkdir(parents=True, exist_ok=True)
    with open(REPORT_TXT, "w", encoding="utf-8") as handle:
        handle.write("\n".join(REPORT) + "\n")
    say("Saved report: {}".format(REPORT_TXT))
    say("Copy everything above and send it back to continue with Step 4.")


if __name__ == "__main__":
    main()