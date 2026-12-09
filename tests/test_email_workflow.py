import sys
from pathlib import Path
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.agent import workflow


SAMPLES = PROJECT_ROOT / "tests" / "sample_emails"


def test_understand_input_classifies_email():
    raw = (SAMPLES / "sample_legitimate_SYNTHETIC.eml").read_text(encoding="utf-8")
    state = workflow.understand_input({"input_text": raw})
    assert state["input_type"] == "email"


def test_understand_input_keeps_url_and_message_routes():
    url_state = workflow.understand_input({"input_text": "https://www.google.com"})
    message_state = workflow.understand_input({"input_text": "Hello, how are you?"})
    assert url_state["input_type"] == "url"
    assert message_state["input_type"] == "message"


def test_run_agent_uses_email_branch():
    raw = (SAMPLES / "sample_legitimate_SYNTHETIC.eml").read_text(encoding="utf-8")
    with patch.object(workflow, "generate_explanation", return_value="Test explanation"):
        result = workflow.run_agent(raw)
    detection = result["detection"]
    assert detection["category"] == "EMAIL"
    assert detection["label"] in {"LEGITIMATE", "SPAM", "PHISHING", "NEEDS REVIEW"}
    assert detection["reply_recommendation"]["decision"] in {"YES", "NO", "REVIEW"}
    assert detection["agent_review"]["status"] in {"PASSED", "REQUIRES_REVIEW"}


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
