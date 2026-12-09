"""Run from project root:  python tests\\test_text_cleaning.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.email_security.text_cleaning import clean_email_text, decode_mime_words


def test_urls_emails_numbers():
    out = clean_email_text("Hi", "Visit http://evil.com/login or mail bob@evil.com in 2016, call 713-555-1234")
    assert "evil" not in out
    assert "2016" not in out and "713" not in out
    assert "urltoken" in out and "emailtoken" in out and "numtoken" in out


def test_header_lines_removed():
    out = clean_email_text("x", "Date: Wed, 21 Aug 2002\nFrom: Chris <c@x.com>\nMessage-ID: <1.2@x.com>\nPlease review the report")
    assert "chris" not in out.lower()
    assert "please review the report" in out.lower()


def test_blocked_tokens():
    out = clean_email_text("Enron news", "Vince and Louise at monkey.org sent opensuse list")
    for word in ("enron", "vince", "louise", "monkey", "opensuse"):
        assert word not in out.lower(), word


def test_blocked_tokens_step4():
    out = clean_email_text("perl list", "Kaminski and Tony talked about gas at monkey.org")
    for word in ("kaminski", "tony", "gas", "perl", "org"):
        assert word not in out.lower().split(), word


def test_blocked_tokens_step5():
    out = clean_email_text("energy", "Houston python list about energy")
    for word in ("houston", "python", "energy"):
        assert word not in out.lower().split(), word


def test_blocked_is_whole_word_only():
    assert "projected" in clean_email_text("s", "projected results")      # contains 'ect' inside a word
    assert "connect" in clean_email_text("s", "please connect now")
    assert "organization" in clean_email_text("s", "your organization")
    assert "gasoline" in clean_email_text("s", "gasoline prices")


def test_mime_subject_decoded():
    assert decode_mime_words("=?UTF-8?B?SGVsbG8gd29ybGQ=?=") == "Hello world"
    assert "utf" not in clean_email_text("=?UTF-8?B?SGVsbG8gd29ybGQ=?=", "body text here").lower()


def test_real_signals_kept():
    out = clean_email_text("Verify your account", "Dear customer, kindly update your payment details now")
    for word in ("verify", "account", "dear customer", "kindly", "payment"):
        assert word in out.lower(), word


def test_empty_and_none():
    assert clean_email_text(None, None).startswith("subject:")
    assert clean_email_text("", "").startswith("subject:")


def test_long_body_is_cut():
    assert len(clean_email_text("s", "word " * 100000)) < 7000


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print("PASS", t.__name__)
    print("ALL {} TESTS PASSED".format(len(tests)))