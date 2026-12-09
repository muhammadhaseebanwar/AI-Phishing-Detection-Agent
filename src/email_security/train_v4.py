"""
Step 6 - Strict LEGITIMATE threshold chosen on sources the model NEVER saw.

Run from the project root:
    python src\\email_security\\train_v4.py          (about 6-9 minutes)

What it does:
  A. Builds "unseen-source" predictions: for CEAS_08, Enron and SpamAssassin, train a
     model WITHOUT that source and predict it (training partition only; the TEST
     partition stays untouched).
  B. Shows how precise "LEGITIMATE" really is on unseen sources at each threshold.
  C. Picks the strict LEGITIMATE threshold with the worst-source rule.
  D. Checks the METHOD: for each source, pick the threshold from the other two sources,
     then test it on the third.
  E. Trains the final model and evaluates it once on the TEST partition.

Output: models/email_text_v4.joblib
        data/email_processed/v4_report.txt
"""

import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

import joblib                                                   # noqa: E402

from src.email_security import text_model as tm                 # noqa: E402
from src.email_security import train_v3 as t3                   # noqa: E402
from src.email_security.text_cleaning import CLEANING_VERSION, BLOCKED_TOKENS   # noqa: E402

SOURCES3 = ("CEAS_08", "Enron", "SpamAssassin")
CURVE = (0.755, 0.85, 0.90, 0.95, 0.98, 0.99, 0.995)
MODEL_PATH = PROJECT_ROOT / "models" / "email_text_v4.joblib"
REPORT_TXT = PROJECT_ROOT / "data" / "email_processed" / "v4_report.txt"
say = t3.say
LEGIT = tm.CLASSES.index("LEGITIMATE")


def collect_unseen_predictions(train):
    say("=" * 78)
    say("A. UNSEEN-SOURCE PREDICTIONS (training partition only)")
    say("=" * 78)
    oos = {}
    for held in SOURCES3:
        started = time.time()
        artifact = tm.train_detector(train[train["source"] != held])
        part = train[train["source"] == held]
        proba = tm.predict_proba(artifact, part["text"])
        oos[held] = (proba, part["label"].to_numpy())
        say("  model without {:<13} predicted {:>6,} unseen emails ({:.0f}s)".format(
            held, len(part), time.time() - started))
    return oos


def curve_table(oos):
    say("")
    say("=" * 78)
    say("B. HOW PRECISE IS 'LEGITIMATE' ON A SOURCE THE MODEL NEVER SAW?")
    say("=" * 78)
    say("Each cell: emails called LEGITIMATE at that threshold / % of them truly legitimate")
    say("{:<10}".format("p_legit >=") + "".join("{:>24}".format(s) for s in SOURCES3) + "{:>12}".format("worst"))
    for t in CURVE:
        cells, worst = [], 1.0
        for source in SOURCES3:
            proba, y = oos[source]
            selected = proba[:, LEGIT] >= t
            n = int(selected.sum())
            if n:
                precision = float((y[selected] == "LEGITIMATE").mean())
                worst = min(worst, precision)
                cells.append("{:>10,} / {:>6.2%}".format(n, precision).rjust(24))
            else:
                cells.append("{:>24}".format("none"))
        say("{:<10.3f}".format(t) + "".join(cells) + "{:>12.2%}".format(worst))


def method_check(oos, target):
    passed = 0
    say("")
    say("=" * 78)
    say("D. DOES THE METHOD WORK? (threshold from 2 sources, tested on the 3rd)")
    say("=" * 78)
    for held in SOURCES3:
        others = [s for s in SOURCES3 if s != held]
        threshold = tm.pick_strict_threshold(oos, "LEGITIMATE", target, sources=others)
        proba, y = oos[held]
        selected = proba[:, LEGIT] >= threshold
        n = int(selected.sum())
        say("")
        say("Held-out source {:<13} (threshold from {} = {})".format(
            held, " + ".join(others), "{:.4f}".format(threshold) if threshold <= 1 else "UNREACHABLE"))
        if n == 0:
            say("  nothing was auto-approved as LEGITIMATE (safe, but no automation)")
            passed += 1
            continue
        precision = float((y[selected] == "LEGITIMATE").mean())
        legit_total = int((y == "LEGITIMATE").sum())
        spam_total = int((y == "SPAM").sum())
        spam_called_legit = int((y[selected] == "SPAM").sum())
        say("  called LEGITIMATE            : {:,}   truly legit: {:.2%}".format(
            n, (y[selected] == "LEGITIMATE").mean()))
        say("  real legit mail auto-approved: {:.1%} of {:,}".format(
            (y[selected] == "LEGITIMATE").sum() / max(legit_total, 1), legit_total))
        say("  SPAM wrongly called LEGIT    : {:,} of {:,}  ({:.2%})".format(
            spam_called_legit, spam_total, spam_called_legit / max(spam_total, 1)))
        if precision >= target:
            passed += 1
            say("  >> PASS: the threshold kept the {:.0%} promise on a source it never saw.".format(target))
        else:
            say("  >> FAIL: precision {:.2%} is below the {:.0%} promise. This source is harder than".format(
                precision, target))
            say("     the others, so the threshold learned from them is NOT safe enough here.")

    say("")
    say("METHOD VERDICT: promise kept on {} of {} unseen sources.".format(passed, len(SOURCES3)))
    if passed < len(SOURCES3):
        say("=> A text-only 'LEGITIMATE' is not trustworthy on new kinds of email.")
        say("   The final recommender must NOT say YES from the text model alone.")


def main():
    t3.REPORT.clear()
    say("=" * 78)
    say("STEP 6 - STRICT LEGITIMATE THRESHOLD FROM UNSEEN SOURCES")
    say("=" * 78)
    df = t3.load()
    train = df[df["split"] == "train"]
    test = df[df["split"] == "test"]
    target = tm.TARGET_PRECISION["LEGITIMATE"]

    say("")
    oos = collect_unseen_predictions(train)
    curve_table(oos)

    say("")
    say("=" * 78)
    say("C. CHOSEN STRICT THRESHOLD (worst-source rule, target precision {:.0%})".format(target))
    say("=" * 78)
    strict = tm.pick_strict_threshold(oos, "LEGITIMATE", target)
    if strict > 1:
        say("The {:.0%} target is UNREACHABLE on unseen sources.".format(target))
        say("=> The text model alone is NOT allowed to approve an email as LEGITIMATE.")
        say("   It will say NEEDS REVIEW (reason: probably_legitimate). Later steps must add")
        say("   other evidence (sender checks, links, known contact) before a YES.")
    else:
        say("Strict LEGITIMATE threshold: p_legit >= {:.4f}".format(strict))

    method_check(oos, target)

    say("")
    say("=" * 78)
    say("E. FINAL MODEL ON THE HELD-OUT TEST PARTITION ({:,} emails)".format(len(test)))
    say("=" * 78)
    started = time.time()
    artifact = tm.train_detector(train)
    say("Final model trained in {:.0f}s.".format(time.time() - started))
    thresholds = dict(artifact["thresholds"])
    thresholds["LEGITIMATE_SOFT"] = thresholds["LEGITIMATE"]     # in-source value
    thresholds["LEGITIMATE"] = strict                            # unseen-source value
    artifact["thresholds"] = thresholds

    say("")
    say("Final thresholds:")
    say("  PHISHING            p_phishing >= {:.3f}".format(thresholds["PHISHING"]))
    say("  possible phishing   p_phishing >= {:.2f}  -> NEEDS REVIEW".format(thresholds["PHISH_REVIEW_FLOOR"]))
    say("  LEGITIMATE (strict) p_legit    >= {}".format(
        "{:.4f}".format(strict) if strict <= 1 else "UNREACHABLE (never automatic)"))
    say("  probably legit      p_legit    >= {:.3f}  -> NEEDS REVIEW".format(thresholds["LEGITIMATE_SOFT"]))
    say("  SPAM                p_spam     >= {:.3f}".format(thresholds["SPAM"]))

    proba = tm.predict_proba(artifact, test["text"])
    labels, reasons = tm.decide_batch(proba, thresholds)
    t3.calibration_table(proba, test["label"])
    t3.decision_report("Final decisions on the TEST partition", test["label"], labels)

    say("")
    say("Reasons behind NEEDS REVIEW on the test partition:")
    review = labels == tm.NEEDS_REVIEW
    for reason in ("possible_phishing", "probably_legitimate", "low_confidence"):
        say("  {:<22}{:>8,}".format(reason, int((reasons[review] == reason).sum())))

    artifact["cleaning_version"] = CLEANING_VERSION
    artifact["blocked_tokens"] = BLOCKED_TOKENS
    artifact["strict_target_precision"] = target
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, MODEL_PATH)
    say("")
    say("Saved model: {}".format(MODEL_PATH.name))

    say("")
    say("=" * 78)
    REPORT_TXT.parent.mkdir(parents=True, exist_ok=True)
    with open(REPORT_TXT, "w", encoding="utf-8") as handle:
        handle.write("\n".join(t3.REPORT) + "\n")
    say("Saved report: {}".format(REPORT_TXT))
    say("Copy everything above and send it back to continue with Step 7.")


if __name__ == "__main__":
    main()