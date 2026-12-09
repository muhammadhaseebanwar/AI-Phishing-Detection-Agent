import base64
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.email_security import gmail_oauth


class FakeMessages:
    def __init__(self):
        self.raw = base64.urlsafe_b64encode(b"From: a@b.com\r\nSubject: Test\r\n\r\nHello").decode("ascii")

    def list(self, **kwargs):
        return type("Request", (), {
            "execute": lambda *args, **execute_kwargs: {"messages": [{"id": "m1"}, {"id": "m2"}]}
        })()

    def get(self, **kwargs):
        return type("Request", (), {
            "execute": lambda *args, **execute_kwargs: {"id": kwargs["id"], "raw": self.raw}
        })()


class FakeUsers:
    def __init__(self):
        self.messages_api = FakeMessages()

    def messages(self):
        return self.messages_api


class FakeService:
    def users(self):
        return FakeUsers()


def test_readonly_scope_is_exact():
    assert gmail_oauth.READONLY_SCOPE == "https://www.googleapis.com/auth/gmail.readonly"


def test_missing_credentials_is_reported():
    r = gmail_oauth.authenticate(
        credentials_path=PROJECT_ROOT / "data" / "missing_gmail_credentials.json",
        token_path=PROJECT_ROOT / "data" / "missing_gmail_token.json",
        open_browser=False,
    )
    assert r["status"] == "missing_credentials"
    assert r["service"] is None


def test_dependency_status_available_after_install():
    r = gmail_oauth.dependency_status()
    assert r["available"] is True


def test_list_message_ids():
    ids = gmail_oauth.list_message_ids(FakeService(), max_results=10)
    assert ids == ["m1", "m2"]


def test_fetch_raw_message():
    raw = gmail_oauth.fetch_raw_message(FakeService(), "m1")
    assert raw.startswith(b"From: a@b.com")


def test_fetch_requires_message_id():
    try:
        gmail_oauth.fetch_raw_message(FakeService(), "")
    except ValueError:
        return
    raise AssertionError("empty message id was accepted")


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
