"""
Tests for src/email_security/email_evidence.py

Run from the project root:
    python tests\\test_email_evidence.py
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.email_security import email_evidence as ev   # noqa: E402
from src.email_security import email_parser as ep     # noqa: E402

SAMPLES = PROJECT_ROOT / "tests" / "sample_emails"


def make(**kw):
    """Build a parsed-email dictionary by hand."""
    base = {
        "from_name": "", "from_address": "a@example.com", "from_domain": "example.com",
        "reply_to_address": "", "reply_to_domain": "", "subject": "s", "body": "text",
        "links": [], "attachments": [],
        "auth": {"spf": "missing", "dkim": "missing", "dmarc": "missing", "source": "none"},
    }
    base.update(kw)
    return base


def ids(result):
    return {f["id"] for f in result["findings"]}


def test_registered_domain():
    assert ev.registered_domain("mail.google.com") == "google.com"
    assert ev.registered_domain("shop.bank.co.uk") == "bank.co.uk"
    assert ev.registered_domain("example.com") == "example.com"


def test_display_name_spoof():
    r = ev.analyze_evidence(make(from_name="PayPal Support", from_address="x@gmail.com", from_domain="gmail.com"))
    assert "display_name_spoof" in ids(r) and r["verdict"] == "BLOCK"


def test_real_brand_domain_is_not_flagged():
    r = ev.analyze_evidence(make(from_name="PayPal", from_address="service@paypal.com", from_domain="paypal.com"))
    assert "display_name_spoof" not in ids(r) and "lookalike_sender_domain" not in ids(r)


def test_typo_domain():
    r = ev.analyze_evidence(make(from_address="a@paypa1.com", from_domain="paypa1.com"))
    assert "lookalike_sender_domain" in ids(r)


def test_typo_plus_extra_words_domain():
    r = ev.analyze_evidence(make(from_address="a@paypa1-secure.com", from_domain="paypa1-secure.com"))
    assert "lookalike_sender_domain" in ids(r)


def test_brand_text_but_ip_link():
    links = [{"url": "http://198.51.100.7/x", "text": "https://www.paypal.com/signin", "source": "html"}]
    assert "link_text_mismatch" in ids(ev.analyze_evidence(make(links=links)))


def test_brand_plus_words_domain():
    r = ev.analyze_evidence(make(from_address="a@paypal-security.net", from_domain="paypal-security.net"))
    assert "lookalike_sender_domain" in ids(r)


def test_brand_as_subdomain_of_other_site():
    r = ev.analyze_evidence(make(from_address="a@paypal.com.evil.ru", from_domain="paypal.com.evil.ru"))
    assert "lookalike_sender_domain" in ids(r)


def test_normal_company_names_not_flagged():
    for domain in ("example-university.edu", "mycompany.com", "grouppay.org", "newsletter.substack.com"):
        r = ev.analyze_evidence(make(from_address="a@" + domain, from_domain=domain))
        assert "lookalike_sender_domain" not in ids(r), domain


def test_provider_subdomains_not_flagged():
    for domain in ("contoso.onmicrosoft.com", "mail.amazonses.com", "mail.google.com"):
        r = ev.analyze_evidence(make(from_address="a@" + domain, from_domain=domain))
        assert "lookalike_sender_domain" not in ids(r), domain


def test_reply_to_mismatch():
    r = ev.analyze_evidence(make(reply_to_address="b@other.org", reply_to_domain="other.org"))
    assert "reply_to_mismatch" in ids(r) and r["verdict"] == "CAUTION"


def test_reply_to_same_organisation_ok():
    r = ev.analyze_evidence(make(reply_to_address="b@support.example.com", reply_to_domain="support.example.com"))
    assert "reply_to_mismatch" not in ids(r)


def test_link_text_mismatch():
    links = [{"url": "http://evil.example/x", "text": "https://www.bank.com/login", "source": "html"}]
    r = ev.analyze_evidence(make(links=links))
    assert "link_text_mismatch" in ids(r)


def test_link_text_matching_is_ok():
    links = [{"url": "https://www.bank.com/login?x=1", "text": "bank.com/login", "source": "html"}]
    r = ev.analyze_evidence(make(links=links))
    assert "link_text_mismatch" not in ids(r)


def test_click_here_text_is_ok():
    links = [{"url": "https://www.bank.com/login", "text": "Click here", "source": "html"}]
    assert "link_text_mismatch" not in ids(ev.analyze_evidence(make(links=links)))


def test_ip_at_and_shortener_links():
    links = [{"url": "http://198.51.100.7/a", "text": "", "source": "text"},
             {"url": "http://google.com@evil.example/", "text": "", "source": "text"},
             {"url": "https://bit.ly/abc", "text": "", "source": "text"}]
    found = ids(ev.analyze_evidence(make(links=links)))
    assert {"link_ip", "link_at_trick", "link_shortener"} <= found


def test_lookalike_link():
    links = [{"url": "https://paypal-login.example.net/x", "text": "", "source": "text"}]
    assert "link_lookalike" in ids(ev.analyze_evidence(make(links=links)))


def test_attachments():
    atts = [{"filename": "invoice.pdf.exe", "content_type": "x", "size": 1},
            {"filename": "setup.exe", "content_type": "x", "size": 1},
            {"filename": "files.zip", "content_type": "x", "size": 1},
            {"filename": "report.pdf", "content_type": "application/pdf", "size": 1}]
    r = ev.analyze_evidence(make(attachments=atts))
    found = ids(r)
    assert {"attachment_double_ext", "attachment_dangerous", "attachment_risky"} <= found
    assert sum(1 for f in r["findings"] if f["id"].startswith("attachment")) == 3   # pdf is fine


def test_auth_failures():
    auth = {"spf": "fail", "dkim": "none", "dmarc": "fail", "source": "Authentication-Results"}
    r = ev.analyze_evidence(make(auth=auth))
    assert {"auth_fail_spf", "auth_fail_dmarc"} <= ids(r)
    assert r["auth_ok"] is False and r["verdict"] == "BLOCK"


def test_auth_dmarc_pass_is_positive():
    auth = {"spf": "pass", "dkim": "pass", "dmarc": "pass", "source": "Authentication-Results"}
    r = ev.analyze_evidence(make(auth=auth))
    assert "auth_dmarc_pass" in ids(r) and r["auth_ok"] is True


def test_spf_dkim_pass_without_dmarc_is_not_auth_ok():
    auth = {"spf": "pass", "dkim": "pass", "dmarc": "none", "source": "Authentication-Results"}
    r = ev.analyze_evidence(make(auth=auth))
    assert r["auth_ok"] is False and "auth_partial_pass" in ids(r)


def test_missing_auth_is_low_not_ok():
    r = ev.analyze_evidence(make())
    assert "auth_missing" in ids(r) and r["auth_ok"] is False and r["verdict"] == "NO_WARNINGS"


def test_known_contact():
    r = ev.analyze_evidence(make(from_address="friend@example.com"), known_contacts={"Friend@Example.com"})
    assert r["known_contact"] is True


def test_no_sender():
    r = ev.analyze_evidence(make(from_address="", from_domain=""))
    assert "no_sender" in ids(r)


def test_sample_phishing_is_blocked():
    r = ev.analyze_evidence(ep.parse_eml_file(SAMPLES / "sample_phishing_SYNTHETIC.eml"))
    assert r["verdict"] == "BLOCK"
    assert {"display_name_spoof", "lookalike_sender_domain", "link_ip", "link_text_mismatch",
            "attachment_double_ext", "auth_fail_spf", "auth_fail_dmarc", "reply_to_mismatch"} <= ids(r)


def test_sample_legitimate_has_no_warnings():
    r = ev.analyze_evidence(ep.parse_eml_file(SAMPLES / "sample_legitimate_SYNTHETIC.eml"))
    assert r["verdict"] == "NO_WARNINGS" and r["auth_ok"] is True
    assert r["high"] == 0 and r["medium"] == 0


def test_findings_sorted_high_first():
    r = ev.analyze_evidence(ep.parse_eml_file(SAMPLES / "sample_phishing_SYNTHETIC.eml"))
    order = [f["severity"] for f in r["findings"]]
    assert order == sorted(order, key=["HIGH", "MEDIUM", "LOW", "POSITIVE"].index)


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