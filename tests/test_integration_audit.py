import sys
from pathlib import Path
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.agent.workflow import run_agent
from src.detection.url_detector import detect_url
from src.detection.message_detector import detect_message
from src.email_security.email_recommender import recommend_email
from src.email_security.gmail_oauth import READONLY_SCOPE
from src.email_security import gmail_oauth
import src.detection.url_detector as url_detector
import src.detection.message_detector as message_detector
import src.email_security.email_detector as email_detector
import src.agent.groq_explainer as groq


SAMPLES = PROJECT_ROOT / "tests" / "sample_emails"


def test_recommender_uses_all_email_outcomes():
    assert recommend_email({"label": "LEGITIMATE"})["decision"] == "YES"
    assert recommend_email({"label": "SPAM"})["decision"] == "NO"
    assert recommend_email({"label": "PHISHING"})["decision"] == "NO"
    assert recommend_email({"label": "NEEDS REVIEW"})["decision"] == "REVIEW"


def test_groq_draft_gate_refuses_every_non_legitimate_label():
    for label in ("SPAM", "PHISHING", "NEEDS REVIEW"):
        r = groq.generate_reply_draft(
            {"label": label, "reply_recommendation": {"decision": "NO" if label != "NEEDS REVIEW" else "REVIEW"}},
            "Original email body.",
        )
        assert r["status"] == "refused"


def test_groq_draft_accepts_only_legitimate_yes():
    r = groq.generate_reply_draft(
        {"label": "LEGITIMATE", "reply_recommendation": {"decision": "YES"}},
        "Original email body.",
    )
    assert r["status"] in {"draft", "unavailable"}
    if r["status"] == "draft":
        assert r["draft"]


def test_real_phishing_eml_full_workflow():
    raw = (SAMPLES / "sample_phishing_SYNTHETIC.eml").read_text(encoding="utf-8")
    with patch.object(groq, "generate_explanation", return_value="Test explanation"):
        result = run_agent(raw)
    detection = result["detection"]
    assert detection["category"] == "EMAIL"
    assert detection["label"] == "PHISHING"
    assert detection["reply_recommendation"]["decision"] == "NO"


def test_real_legitimate_eml_full_workflow():
    raw = (SAMPLES / "sample_legitimate_SYNTHETIC.eml").read_text(encoding="utf-8")
    with patch.object(groq, "generate_explanation", return_value="Test explanation"):
        result = run_agent(raw)
    detection = result["detection"]
    assert detection["category"] == "EMAIL"
    assert detection["label"] in {"LEGITIMATE", "NEEDS REVIEW"}
    assert detection["reply_recommendation"]["decision"] in {"YES", "REVIEW"}


def test_gmail_scope_readonly_only():
    assert READONLY_SCOPE == "https://www.googleapis.com/auth/gmail.readonly"
    status = gmail_oauth.dependency_status()
    assert status["available"] is True


def test_independent_url_predictions():
    assert detect_url("https://www.google.com")["prediction"] == "LEGITIMATE"
    assert detect_url("http://secure-login-verify-account.paypal-update.example.com/signin//confirm?user=1")["prediction"] == "PHISHING"


def test_independent_message_predictions():
    urgent = detect_message("URGENT: verify your password now")
    assert urgent["prediction"] in {"PHISHING", "NEEDS REVIEW"}
    greeting = detect_message("Hello, how are you?")
    assert greeting["prediction"] in {"LIKELY LEGITIMATE", "NEEDS REVIEW"}


def test_existing_url_and_message_detectors_return_shapes():
    url = detect_url("https://example.com")
    message = detect_message("Your package has been delivered.")
    for result in (url, message):
        assert isinstance(result, dict)
        assert "prediction" in result
        assert "risk_score" in result
        assert isinstance(result["indicators"], list)


def test_workflow_starts_when_url_model_is_missing(monkeypatch, tmp_path):
    monkeypatch.setattr(url_detector, "MODEL_PATH", tmp_path / "missing-url-model.pkl")
    url_detector._reset_model_cache_for_tests()
    with patch.object(groq, "generate_explanation", return_value="Test explanation"):
        result = run_agent("https://www.google.com")
    assert result["detection"]["prediction"] == "UNAVAILABLE"
    assert result["detection"]["risk_score"] is None
    assert message_detector.detect_message("Hello, how are you?")["prediction"] in {
        "LIKELY LEGITIMATE",
        "NEEDS REVIEW",
    }
    url_detector._reset_model_cache_for_tests()


def test_workflow_starts_when_message_model_is_missing(monkeypatch, tmp_path):
    monkeypatch.setattr(message_detector, "MODEL_PATH", tmp_path / "missing-message-model.joblib")
    message_detector._reset_message_model_cache_for_tests()
    with patch.object(groq, "generate_explanation", return_value="Test explanation"):
        result = run_agent("Hello, how are you?")
    assert result["detection"]["prediction"] == "NEEDS REVIEW"
    assert result["detection"]["ml_model_status"] == "missing"
    assert detect_url("https://www.google.com")["prediction"] in {
        "LEGITIMATE",
        "PHISHING",
        "UNAVAILABLE",
    }
    message_detector._reset_message_model_cache_for_tests()


def test_workflow_starts_when_email_model_is_missing(monkeypatch, tmp_path):
    monkeypatch.setattr(email_detector, "MODEL_PATH", tmp_path / "missing-email-model.joblib")
    email_detector._ARTIFACT_CACHE.clear()
    raw = (SAMPLES / "sample_legitimate_SYNTHETIC.eml").read_text(encoding="utf-8")
    with patch.object(groq, "generate_explanation", return_value="Test explanation"):
        result = run_agent(raw)
    detection = result["detection"]
    assert detection["label"] == "NEEDS REVIEW"
    assert detection["text_model_status"] == "unavailable"
    assert detection["reply_recommendation"]["decision"] == "REVIEW"
    assert detect_message("Hello, how are you?")["prediction"] in {
        "LIKELY LEGITIMATE",
        "NEEDS REVIEW",
    }


if __name__ == "__main__":
    tests = [(name, fn) for name, fn in sorted(globals().items()) if name.startswith("test_") and callable(fn)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print("PASS", name)
        except Exception as error:
            failed += 1
            print("FAIL", name, "->", type(error).__name__, error)
    raise SystemExit(1 if failed else 0)
