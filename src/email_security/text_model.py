"""
Calibrated text model + safe decision rules.

This file is reused later by the final email detector, so it contains NO
printing and NO file paths - only the model logic.

How a decision is made (rules are checked in this order):
  1. PHISHING     if  p_phishing >= T_phishing          (T chosen for 90% precision)
  2. NEEDS REVIEW if  p_phishing >= 0.20                (possible phishing: a human looks)
  3. LEGITIMATE   if  p_legit    >= T_legit_strict      (T chosen on UNSEEN sources)
  4. NEEDS REVIEW if  p_legit    >= T_legit_soft        reason = probably_legitimate
  5. SPAM         if  p_spam     >= T_spam              (T chosen for 97% precision)
  6. NEEDS REVIEW otherwise                             (the model is not sure)

T_legit_strict is the only threshold that can lead to a "reply YES" suggestion,
so it is chosen on emails from sources the model never saw (leave-one-source-out).
"probably_legitimate" tells the later steps: the text looks fine, but other
evidence (sender checks, links, known contact) is needed before saying YES.

Other thresholds are picked on a CALIBRATION slice of the training data,
never on the test set.
"""

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.frozen import FrozenEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline

CLASSES = ["LEGITIMATE", "SPAM", "PHISHING"]
NEEDS_REVIEW = "NEEDS REVIEW"
DECISIONS = CLASSES + [NEEDS_REVIEW]

TARGET_PRECISION = {"LEGITIMATE": 0.99, "SPAM": 0.97, "PHISHING": 0.90}
PHISH_REVIEW_FLOOR = 0.20
MIN_SUPPORT = 40            # a threshold must select at least this many emails
THRESHOLD_GRID = np.round(np.arange(0.50, 0.9951, 0.005), 3)
SEED = 42


def build_pipeline():
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            lowercase=True, strip_accents="unicode", ngram_range=(1, 2),
            min_df=3, max_df=0.9, max_features=200000, sublinear_tf=True, dtype=np.float32)),
        ("lr", LogisticRegression(C=4.0, max_iter=300, class_weight="balanced")),
    ])


def split_for_calibration(df):
    """Hold out ~20% of the training groups for calibration + threshold choice."""
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    fit_idx, cal_idx = next(splitter.split(df, df["label"], groups=df["group"]))
    return df.iloc[fit_idx], df.iloc[cal_idx]


def reorder(model, proba):
    """Make probability columns follow CLASSES order."""
    order = [list(model.classes_).index(c) for c in CLASSES]
    return proba[:, order]


def pick_threshold(prob, is_true, target_precision):
    """Smallest threshold whose selected emails reach the target precision."""
    for t in THRESHOLD_GRID:
        selected = prob >= t
        if selected.sum() >= MIN_SUPPORT and is_true[selected].mean() >= target_precision:
            return float(t)
    return 1.01             # unreachable -> this class is never decided automatically


STRICT_GRID = np.round(np.arange(0.50, 0.9996, 0.0025), 4)


def pick_strict_threshold(oos, cls, target_precision, sources=None, min_per_source=30):
    """
    oos: {source: (proba (n,3) in CLASSES order, y_true array)} - predictions made by
         models that never saw that source.
    Returns the smallest threshold where precision >= target on EVERY source
    (worst-source rule). A source with fewer than min_per_source selected emails
    makes the threshold untestable, so it is skipped. 1.01 = unreachable.
    """
    index = CLASSES.index(cls)
    sources = list(sources or oos.keys())
    for t in STRICT_GRID:
        passed = True
        for source in sources:
            proba, y_true = oos[source]
            selected = proba[:, index] >= t
            if selected.sum() < min_per_source:
                passed = False
                break
            if (np.asarray(y_true)[selected] == cls).mean() < target_precision:
                passed = False
                break
        if passed:
            return float(t)
    return 1.01


def choose_thresholds(proba, y_true):
    y_true = np.asarray(y_true)
    thresholds = {}
    for index, cls in enumerate(CLASSES):
        thresholds[cls] = pick_threshold(proba[:, index], y_true == cls, TARGET_PRECISION[cls])
    thresholds["PHISH_REVIEW_FLOOR"] = PHISH_REVIEW_FLOOR
    return thresholds


def decide_batch(proba, thresholds):
    """proba: (n, 3) in CLASSES order. Returns (labels, reasons) as numpy arrays."""
    p_legit, p_spam, p_phish = proba[:, 0], proba[:, 1], proba[:, 2]
    labels = np.full(len(proba), NEEDS_REVIEW, dtype=object)
    reasons = np.full(len(proba), "low_confidence", dtype=object)

    decided = np.zeros(len(proba), dtype=bool)

    rule = p_phish >= thresholds["PHISHING"]
    labels[rule], reasons[rule] = "PHISHING", "phishing_confident"
    decided |= rule

    rule = ~decided & (p_phish >= thresholds["PHISH_REVIEW_FLOOR"])
    labels[rule], reasons[rule] = NEEDS_REVIEW, "possible_phishing"
    decided |= rule

    strict = thresholds["LEGITIMATE"]
    soft = thresholds.get("LEGITIMATE_SOFT", strict)

    rule = ~decided & (p_legit >= strict)
    labels[rule], reasons[rule] = "LEGITIMATE", "legitimate_confident"
    decided |= rule

    rule = ~decided & (p_legit >= soft)
    labels[rule], reasons[rule] = NEEDS_REVIEW, "probably_legitimate"
    decided |= rule

    rule = ~decided & (p_spam >= thresholds["SPAM"])
    labels[rule], reasons[rule] = "SPAM", "spam_confident"
    return labels, reasons


def train_detector(df):
    """
    df needs columns: text, label, group.
    Returns an artifact dict that can be saved with joblib.
    """
    fit_df, cal_df = split_for_calibration(df)

    base = build_pipeline()
    base.fit(fit_df["text"], fit_df["label"])

    calibrated = CalibratedClassifierCV(FrozenEstimator(base), method="sigmoid")
    calibrated.fit(cal_df["text"], cal_df["label"])

    cal_proba = reorder(calibrated, calibrated.predict_proba(cal_df["text"]))
    thresholds = choose_thresholds(cal_proba, cal_df["label"])

    return {
        "model": calibrated,
        "base": base,
        "thresholds": thresholds,
        "classes": CLASSES,
        "fit_rows": int(len(fit_df)),
        "calibration_rows": int(len(cal_df)),
    }


def predict_proba(artifact, texts):
    model = artifact["model"]
    return reorder(model, model.predict_proba(texts))


def decide(artifact, texts):
    proba = predict_proba(artifact, texts)
    labels, reasons = decide_batch(proba, artifact["thresholds"])
    return proba, labels, reasons