"""
Tests for src/email_security/email_parser.py

Run from the project root:
    python tests\\test_email_parser.py
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.email_security import email_parser as ep   # noqa: E402

SAMPLES = PROJECT_ROOT / "tests" / "sample_emails"


def build(headers, body, ctype="text/plain; charset=utf-8"):
    head = "".join("{}: {}\r\n".format(k, v) for k, v in headers)
    return (head + "MIME-Version: 1.0\r\nContent-Type: {}\r\n\r\n{}".format(ctype, body)).encode("utf-8")


def test_basic_fields():
    raw = build([("From", '"Sara Khan" <Sara@Example.com>'), ("Subject", "Hello"),
                 ("Reply-To", "other@else.org")], "Hi there")
    p = ep.parse_email_bytes(raw)
    assert p["from_name"] == "Sara Khan"
    assert p["from_address"] == "sara@example.com"
    assert p["from_domain"] == "example.com"
    assert p["reply_to_domain"] == "else.org"
    assert p["subject"] == "Hello"
    assert p["body"].strip() == "Hi there"


def test_mime_encoded_subject():
    raw = build([("From", "a@b.com"), ("Subject", "=?UTF-8?B?SGVsbG8gV29ybGQ=?=")], "x")
    assert ep.parse_email_bytes(raw)["subject"] == "Hello World"


def test_html_links_keep_visible_text():
    html = '<p>Hi</p><a href="http://evil.example/x">https://bank.com/login</a>'
    raw = build([("From", "a@b.com"), ("Subject", "s")], html, "text/html; charset=utf-8")
    p = ep.parse_email_bytes(raw)
    assert p["has_html"] is True
    assert {"url": "http://evil.example/x", "text": "https://bank.com/login", "source": "html"} in p["links"]
    assert "Hi" in p["body"]


def test_plain_text_urls_and_trailing_punctuation():
    raw = build([("From", "a@b.com"), ("Subject", "s")], "See https://example.com/a, and www.test.org.")
    urls = [l["url"] for l in ep.parse_email_bytes(raw)["links"]]
    assert "https://example.com/a" in urls
    assert "www.test.org" in urls


def test_mailto_is_not_a_link():
    html = '<a href="mailto:x@y.com">mail</a>'
    raw = build([("From", "a@b.com"), ("Subject", "s")], html, "text/html")
    assert ep.parse_email_bytes(raw)["links"] == []


def test_script_text_is_not_in_body():
    html = "<script>alert('x')</script><p>Real text</p>"
    raw = build([("From", "a@b.com"), ("Subject", "s")], html, "text/html")
    body = ep.parse_email_bytes(raw)["body"]
    assert "alert" not in body and "Real text" in body


def test_authentication_results_read():
    raw = build([("From", "a@b.com"), ("Subject", "s"),
                 ("Authentication-Results", "mx.google.com; spf=pass x=y; dkim=fail; dmarc=pass (p=NONE)")], "x")
    a = ep.parse_email_bytes(raw)["auth"]
    assert (a["spf"], a["dkim"], a["dmarc"]) == ("pass", "fail", "pass")
    assert a["source"] == "Authentication-Results"


def test_topmost_authentication_results_wins():
    raw = build([("Authentication-Results", "mx.google.com; dmarc=fail"),
                 ("Authentication-Results", "attacker.example; dmarc=pass"),
                 ("From", "a@b.com"), ("Subject", "s")], "x")
    assert ep.parse_email_bytes(raw)["auth"]["dmarc"] == "fail"


def test_missing_auth_is_marked_missing():
    raw = build([("From", "a@b.com"), ("Subject", "s")], "x")
    a = ep.parse_email_bytes(raw)["auth"]
    assert a["source"] == "none" and a["dmarc"] == "missing"


def test_sample_phishing_file():
    p = ep.parse_eml_file(SAMPLES / "sample_phishing_SYNTHETIC.eml")
    assert p["from_domain"] == "paypa1-secure.com"
    assert p["auth"]["dmarc"] == "fail"
    assert any(a["filename"] == "invoice.pdf.exe" for a in p["attachments"])
    assert any(l["url"].startswith("http://198.51.100.7") for l in p["links"])


def test_sample_legitimate_file():
    p = ep.parse_eml_file(SAMPLES / "sample_legitimate_SYNTHETIC.eml")
    assert p["from_address"] == "sara.khan@example-university.edu"
    assert p["auth"]["dmarc"] == "pass"
    assert p["attachments"] == []
    assert any("example-university.edu/projects" in l["url"] for l in p["links"])


def test_garbage_input_does_not_crash():
    p = ep.parse_email_bytes(b"\x00\xff not an email at all")
    assert isinstance(p["links"], list) and isinstance(p["attachments"], list)
    p = ep.parse_email_bytes(b"")
    assert p["from_address"] == ""


def test_unknown_charset_does_not_crash():
    raw = build([("From", "a@b.com"), ("Subject", "s")], "caf\xe9", "text/plain; charset=made-up-charset")
    assert isinstance(ep.parse_email_bytes(raw)["body"], str)


def test_huge_body_is_cut():
    raw = build([("From", "a@b.com"), ("Subject", "s")], "a" * (ep.MAX_BODY_CHARS + 5000))
    assert len(ep.parse_email_bytes(raw)["body"]) <= ep.MAX_BODY_CHARS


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