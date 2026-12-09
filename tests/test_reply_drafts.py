import sys
from pathlib import Path
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import src.agent.groq_explainer as ge  # noqa: E402


class FakeChoices:
    def __init__(self, content):
        self.choices = [type("Choice", (), {
            "message": type("Message", (), {"content": content})()
        })()]


class FakeClient:
    def __init__(self, *args, **kwargs):
        self.chat = type("Chat", (), {
            "completions": type("Completions", (), {
                "create": lambda self, **kwargs: FakeChoices("Thank you. I confirm receipt.")
            })()
        })()

    def close(self):
        pass


def test_refuses_phishing_email():
    r = ge.generate_reply_draft(
        {"label": "PHISHING", "reply_recommendation": {"decision": "NO"}},
        "Verify your password immediately.",
    )
    assert r["status"] == "refused"
    assert r["reason"] == "email_not_legitimate"
    assert r["draft"] is None


def test_refuses_spam_email():
    r = ge.generate_reply_draft(
        {"label": "SPAM", "reply_recommendation": {"decision": "NO"}},
        "Buy this product now.",
    )
    assert r["status"] == "refused"


def test_refuses_review_email():
    r = ge.generate_reply_draft(
        {"label": "NEEDS REVIEW", "reply_recommendation": {"decision": "REVIEW"}},
        "Could you please send the report?",
    )
    assert r["status"] == "refused"


def test_drafts_only_with_legitimate_label_and_yes_recommendation():
    original_key = ge.GROQ_API_KEY
    ge.GROQ_API_KEY = "test-key"
    try:
        with patch.object(ge, "Groq", FakeClient):
            r = ge.generate_reply_draft(
                {
                    "label": "LEGITIMATE",
                    "reply_recommendation": {"decision": "YES"},
                },
                "Meeting notes are attached. Please review them.",
                "Confirm that I received the notes.",
            )
        assert r["status"] == "draft"
        assert r["draft"] == "Thank you. I confirm receipt."
    finally:
        ge.GROQ_API_KEY = original_key


def test_missing_email_text_is_refused():
    r = ge.generate_reply_draft(
        {"label": "LEGITIMATE", "reply_recommendation": {"decision": "YES"}},
        "",
    )
    assert r["status"] == "refused"
    assert r["reason"] == "missing_email_text"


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
