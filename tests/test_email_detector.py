"""
Tests for src/email_security/email_detector.py

These tests use a FAKE text model that returns fixed probabilities, so they check the
decision RULES only. They say nothing about how accurate the real model is.

A last test (skipped if models/email_text_v4.joblib does not exist) loads your REAL model
and checks that it loads and returns valid probabilities. It does not check accuracy.

Run from the project root:
    python tests\\test_email_detector.py
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np                                              # noqa: E402

from src.email_security import email_detector as ed             # noqa: E402
from src.email_security import email_evidence as ev             # noqa: E402
from src.email_security import email_parser as ep               # noqa: E402
from src.email_security.email_recommender import recommend_email  # noqa: E402

SAMPLES = PROJECT_ROOT / "tests" / "sample_emails"
THRESHOLDS = {"PHISHING": 0.535, "PHISH_REVIEW_FLOOR": 0.20, "LEGITIMATE": 0.9975,
              "LEGITIMATE_SOFT": 0.745, "SPAM": 0.535}


class FakeModel:
    classes_ = np.array(["LEGITIMATE", "SPAM", "PHISHING"])

    def __init__(self, row):
        self.row = row

    def predict_proba(self, texts):
        return np.tile(np.array(self.row, dtype=float), (len(texts), 1))


def fake_artifact(legit, spam, phish):
    return {"model": FakeModel([legit, spam, phish]), "thresholds": dict(THRESHOLDS),
            "classes": ["LEGITIMATE", "SPAM", "PHISHING"]}


LEGIT = fake_artifact(0.999, 0.0005, 0.0005)
SPAM = fake_artifact(0.01, 0.98, 0.01)
PHISH = fake_artifact(0.01, 0.01, 0.98)
UNSURE = fake_artifact(0.50, 0.30, 0.10)
PROBABLY_LEGIT = fake_artifact(0.90, 0.07, 0.03)


def clean_email(**kw):
    base = {
        "from_name": "Sara Khan", "from_address": "sara@example-university.edu",
        "from_domain": "example-university.edu", "reply_to_address": "", "reply_to_domain": "",
        "subject": "Meeting notes", "body": "Here are the notes from Tuesday. Report due Friday.",
        "links": [], "attachments": [],
        "auth": {"spf": "pass", "dkim": "pass", "dmarc": "pass", "source": "Authentication-Results"},
    }
    base.update(kw)
    return base


def run(parsed, artifact, urls=None):
    return ed.detect_email(parsed, artifact=artifact, url_checker=urls)


def no_urls(url):
    return {"prediction": "LEGITIMATE", "risk_score": 1.0}


def phishing_url(url):
    return {"prediction": "PHISHING", "risk_score": 90.0}


def test_clean_and_confident_is_legitimate():
    r = run(clean_email(), LEGIT)
    assert r["label"] == "LEGITIMATE" and r["needs_human_review"] is False


def test_unsure_text_is_review():
    assert run(clean_email(), UNSURE)["label"] == "NEEDS REVIEW"


def test_probably_legit_text_is_never_upgraded_by_clean_headers():
    r = run(clean_email(), PROBABLY_LEGIT)
    assert r["label"] == "NEEDS REVIEW" and r["text_reason"] == "probably_legitimate"


def test_text_phishing_is_phishing():
    assert run(clean_email(), PHISH)["label"] == "PHISHING"


def test_text_spam_is_spam():
    assert run(clean_email(), SPAM)["label"] == "SPAM"


def test_deceptive_evidence_makes_phishing_when_text_is_unsure():
    p = clean_email(from_name="PayPal Support", from_address="x@gmail.com", from_domain="gmail.com")
    r = run(p, UNSURE)
    assert r["label"] == "PHISHING" and r["reason"] == "deceptive_evidence"


def test_deceptive_evidence_on_spam_is_phishing():
    p = clean_email(from_name="PayPal Support", from_address="x@gmail.com", from_domain="gmail.com")
    assert run(p, SPAM)["label"] == "PHISHING"


def test_conflict_text_legit_but_deceptive_goes_to_review_not_legit():
    p = clean_email(from_name="PayPal Support", from_address="x@gmail.com", from_domain="gmail.com")
    r = run(p, LEGIT)
    assert r["label"] == "NEEDS REVIEW" and r["reason"].startswith("conflict")


def test_executable_attachment_beats_confident_legit_text():
    p = clean_email(attachments=[{"filename": "setup.exe", "content_type": "x", "size": 1}])
    assert run(p, LEGIT)["label"] == "NEEDS REVIEW"
    assert run(p, UNSURE)["label"] == "PHISHING"


def test_auth_failure_on_legit_text_is_review():
    p = clean_email(auth={"spf": "fail", "dkim": "none", "dmarc": "fail", "source": "Authentication-Results"})
    r = run(p, LEGIT)
    assert r["label"] == "NEEDS REVIEW" and r["reason"] == "authentication_failed"


def test_auth_failure_on_spam_text_stays_spam():
    p = clean_email(auth={"spf": "fail", "dkim": "none", "dmarc": "fail", "source": "Authentication-Results"})
    assert run(p, SPAM)["label"] == "SPAM"


def test_medium_evidence_blocks_auto_legitimate():
    p = clean_email(reply_to_address="b@other.org", reply_to_domain="other.org")
    r = run(p, LEGIT)
    assert r["label"] == "NEEDS REVIEW" and r["reason"] == "evidence_caution"


def test_url_model_flag_blocks_auto_legitimate():
    p = clean_email(links=[{"url": "https://example-university.edu/a", "text": "", "source": "text"}])
    assert run(p, LEGIT, phishing_url)["label"] == "NEEDS REVIEW"
    assert run(p, LEGIT, no_urls)["label"] == "LEGITIMATE"


def test_url_model_alone_never_makes_phishing():
    p = clean_email(links=[{"url": "https://example-university.edu/a", "text": "", "source": "text"}])
    assert run(p, UNSURE, phishing_url)["label"] == "NEEDS REVIEW"


def test_url_checker_failure_is_handled():
    def broken(url):
        raise RuntimeError("boom")
    p = clean_email(links=[{"url": "https://example-university.edu/a", "text": "", "source": "text"}])
    r = run(p, LEGIT, broken)
    assert r["label"] == "LEGITIMATE" and r["url_analysis"][0]["status"].startswith("FAILED")


def test_missing_url_model_is_noted():
    p = clean_email(links=[{"url": "https://example-university.edu/a", "text": "", "source": "text"}])
    r = run(p, LEGIT, None)
    assert r["url_model_status"] == "unavailable"
    assert any("URL model was not available" in line for line in r["indicators"])


def test_only_max_urls_checked():
    links = [{"url": "https://example.com/{}".format(i), "text": "", "source": "text"} for i in range(30)]
    r = run(clean_email(links=links), LEGIT, no_urls)
    assert len(r["url_analysis"]) == ed.MAX_URLS


def test_empty_body_is_review():
    r = run(clean_email(body="  "), LEGIT)
    assert r["label"] == "NEEDS REVIEW" and r["text_reason"] == "empty_body"


def test_label_is_always_one_of_four():
    for art in (LEGIT, SPAM, PHISH, UNSURE, PROBABLY_LEGIT):
        assert run(clean_email(), art)["label"] in {"LEGITIMATE", "SPAM", "PHISHING", "NEEDS REVIEW"}


def test_sample_files_with_fake_model():
    phish = ed.detect_email(ep.parse_eml_file(SAMPLES / "sample_phishing_SYNTHETIC.eml"),
                            artifact=UNSURE, url_checker=None)
    legit = ed.detect_email(ep.parse_eml_file(SAMPLES / "sample_legitimate_SYNTHETIC.eml"),
                            artifact=LEGIT, url_checker=None)
    assert phish["label"] == "PHISHING"
    assert legit["label"] == "LEGITIMATE"


def test_validate_artifact_rejects_bad_files():
    for bad in ({}, {"model": 1, "thresholds": {}, "classes": ["A"]}):
        try:
            ed.validate_artifact(bad)
        except ValueError:
            continue
        raise AssertionError("bad artifact was accepted")
    old = fake_artifact(0.9, 0.05, 0.05)
    old["cleaning_version"] = "v1"
    try:
        ed.validate_artifact(old)
    except ValueError:
        return
    raise AssertionError("old cleaning version was accepted")


def test_ip_link_message_shows_the_ip():
    p = clean_email(links=[{"url": "http://198.51.100.7/x", "text": "https://www.paypal.com/signin", "source": "html"}])
    msgs = [f["message"] for f in ev.analyze_evidence(p)["findings"] if f["id"] == "link_text_mismatch"]
    assert msgs and "198.51.100.7" in msgs[0]


def test_recommender_yes_for_legitimate():
    r = recommend_email({"label": "LEGITIMATE", "reason": "text_legitimate_no_warnings"})
    assert r["decision"] == "YES"
    assert r["source_label"] == "LEGITIMATE"


def test_recommender_no_for_phishing():
    r = recommend_email({"label": "PHISHING", "reason": "text_phishing"})
    assert r["decision"] == "NO"
    assert r["reason"] == "detector_phishing"


def test_recommender_no_for_spam():
    r = recommend_email({"label": "SPAM", "reason": "text_spam"})
    assert r["decision"] == "NO"
    assert r["reason"] == "detector_spam"


def test_recommender_review_for_needs_review():
    r = recommend_email({"label": "NEEDS REVIEW", "reason": "authentication_failed"})
    assert r["decision"] == "REVIEW"
    assert r["reason"] == "authentication_failed"


def test_recommender_review_for_invalid_label():
    r = recommend_email({"label": "UNKNOWN"})
    assert r["decision"] == "REVIEW"
    assert r["reason"] == "invalid_or_missing_detector_label"


def test_detector_includes_reply_recommendation():
    r = run(clean_email(), LEGIT)
    assert r["reply_recommendation"]["decision"] == "YES"

    r = run(clean_email(), PHISH)
    assert r["reply_recommendation"]["decision"] == "NO"

    r = run(clean_email(), UNSURE)
    assert r["reply_recommendation"]["decision"] == "REVIEW"


def test_missing_email_text_model_is_review_and_preserves_evidence(monkeypatch, tmp_path):
    monkeypatch.setattr(ed, "MODEL_PATH", tmp_path / "missing-email-model.joblib")
    ed._ARTIFACT_CACHE.clear()
    p = clean_email(
        reply_to_address="b@other.org",
        reply_to_domain="other.org",
    )
    r = ed.detect_email(p, url_checker=None)
    assert r["label"] == "NEEDS REVIEW"
    assert r["text_label"] == "NEEDS REVIEW"
    assert r["text_model_status"] == "unavailable"
    assert r["text_probabilities"] is None
    assert r["reply_recommendation"]["decision"] == "REVIEW"
    assert r["evidence"]["medium"] > 0
    assert any("text model unavailable" in line.lower() for line in r["indicators"])


def test_missing_email_text_model_is_review_despite_strong_evidence(monkeypatch, tmp_path):
    monkeypatch.setattr(ed, "MODEL_PATH", tmp_path / "missing-email-model.joblib")
    ed._ARTIFACT_CACHE.clear()
    p = clean_email(
        from_name="PayPal Support",
        from_address="x@gmail.com",
        from_domain="gmail.com",
    )
    r = ed.detect_email(p, url_checker=None)
    assert r["label"] == "NEEDS REVIEW"
    assert r["reason"] == "text_model_unavailable"
    assert r["text_model_status"] == "unavailable"
    assert r["reply_recommendation"]["decision"] == "REVIEW"


def test_real_model_loads_and_gives_probabilities():
    if not ed.MODEL_PATH.exists():
        print("     (skipped: {} not found)".format(ed.MODEL_PATH.name))
        return
    artifact = ed.load_artifact()
    r = ed.detect_email(ep.parse_eml_file(SAMPLES / "sample_legitimate_SYNTHETIC.eml"),
                        artifact=artifact, url_checker=None)
    probs = r["text_probabilities"]
    assert probs is not None and abs(sum(probs.values()) - 1.0) < 0.01
    assert r["label"] in {"LEGITIMATE", "SPAM", "PHISHING", "NEEDS REVIEW"}


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print("PASS", name)
        except Exception as error:                     # noqa: BLE001
            failed += 1
            print("FAIL", name, "->", type(error).__name__, error)
    print("ALL {} TESTS PASSED".format(len(tests)) if not failed else "{} OF {} TESTS FAILED".format(failed, len(tests)))
    sys.exit(1 if failed else 0)