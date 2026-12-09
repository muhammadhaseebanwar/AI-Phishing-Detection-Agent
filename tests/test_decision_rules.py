"""Run from project root:  python tests\\test_decision_rules.py"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.email_security import text_model as tm

TH = {"LEGITIMATE": 0.95, "SPAM": 0.90, "PHISHING": 0.80, "PHISH_REVIEW_FLOOR": 0.20}


def decide(legit, spam, phish):
    labels, reasons = tm.decide_batch(np.array([[legit, spam, phish]]), TH)
    return labels[0], reasons[0]


def test_confident_legit():
    assert decide(0.97, 0.02, 0.01) == ("LEGITIMATE", "legitimate_confident")


def test_confident_spam():
    assert decide(0.05, 0.94, 0.01) == ("SPAM", "spam_confident")


def test_confident_phishing():
    assert decide(0.05, 0.05, 0.90) == ("PHISHING", "phishing_confident")


def test_unsure_goes_to_review():
    assert decide(0.60, 0.30, 0.10) == ("NEEDS REVIEW", "low_confidence")


def test_legit_with_some_phishing_signal_is_never_auto_legit():
    # p_legit is above its threshold, but phishing risk is 0.25 -> a human must look
    assert decide(0.96, 0.00, 0.25)[0] == "NEEDS REVIEW"
    assert decide(0.96, 0.00, 0.25)[1] == "possible_phishing"


def test_just_below_legit_threshold_is_review():
    assert decide(0.94, 0.05, 0.01)[0] == "NEEDS REVIEW"


def test_unreachable_threshold_means_never_automatic():
    th = dict(TH, LEGITIMATE=1.01)
    labels, _ = tm.decide_batch(np.array([[0.999, 0.0005, 0.0005]]), th)
    assert labels[0] == "NEEDS REVIEW"


def test_pick_threshold_reaches_target():
    rng = np.random.default_rng(0)
    truth = rng.random(2000) < 0.5
    prob = np.where(truth, rng.beta(5, 2, 2000), rng.beta(2, 5, 2000))
    t = tm.pick_threshold(prob, truth, 0.95)
    assert t <= 1.0 and truth[prob >= t].mean() >= 0.95


def test_pick_threshold_unreachable():
    prob = np.linspace(0, 1, 500)
    truth = np.zeros(500, dtype=bool)         # never true -> target can never be met
    assert tm.pick_threshold(prob, truth, 0.9) == 1.01


def test_soft_tier_gives_probably_legitimate_review():
    th = dict(TH, LEGITIMATE=0.97, LEGITIMATE_SOFT=0.70)
    labels, reasons = tm.decide_batch(np.array([[0.80, 0.19, 0.01], [0.98, 0.01, 0.01]]), th)
    assert (labels[0], reasons[0]) == ("NEEDS REVIEW", "probably_legitimate")
    assert (labels[1], reasons[1]) == ("LEGITIMATE", "legitimate_confident")


def test_strict_threshold_uses_worst_source():
    rng = np.random.default_rng(1)

    def make(noise):
        y = np.where(rng.random(3000) < 0.5, "LEGITIMATE", "SPAM")
        p_leg = np.where(y == "LEGITIMATE", rng.beta(8, 2 + noise, 3000), rng.beta(2 + noise, 8, 3000))
        return np.column_stack([p_leg, 1 - p_leg, np.zeros(3000)]), y

    oos = {"easy": make(0), "hard": make(6)}
    t_both = tm.pick_strict_threshold(oos, "LEGITIMATE", 0.95)
    t_easy = tm.pick_strict_threshold(oos, "LEGITIMATE", 0.95, sources=["easy"])
    assert t_both >= t_easy


def test_strict_threshold_unreachable_when_no_source_is_clean():
    proba = np.column_stack([np.full(500, 0.9), np.full(500, 0.1), np.zeros(500)])
    y = np.array(["SPAM"] * 500)
    assert tm.pick_strict_threshold({"s": (proba, y)}, "LEGITIMATE", 0.99) == 1.01


def test_batch_shapes():
    proba = np.array([[0.97, 0.02, 0.01], [0.05, 0.94, 0.01], [0.05, 0.05, 0.90], [0.6, 0.3, 0.1]])
    labels, reasons = tm.decide_batch(proba, TH)
    assert list(labels) == ["LEGITIMATE", "SPAM", "PHISHING", "NEEDS REVIEW"]
    assert len(reasons) == 4


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print("PASS", t.__name__)
    print("ALL {} TESTS PASSED".format(len(tests)))