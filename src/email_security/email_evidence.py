"""
Step 7b - Email evidence checks (rules, no training data, nothing to fake).

Takes the dictionary from email_parser.py and lists clear findings, each with a
severity and a plain-English message:

    HIGH      strong sign of a fake / dangerous email
    MEDIUM    suspicious, a human should look
    LOW       weak or missing evidence
    POSITIVE  evidence in favour of the sender

IMPORTANT - what this module does NOT do:
  * It never says an email is "safe". 'NO_WARNINGS' only means these rules found
    nothing. The final YES / NO / REVIEW decision comes in a later step and also
    uses the text model.
  * It does not open links or attachments, and does not check domain age or
    online reputation. Its brand list is small and easy to extend (BRANDS below).

Try it from the project root:
    python src\\email_security\\email_evidence.py path\\to\\mail.eml
"""

import ipaddress
import re
import sys
from urllib.parse import urlsplit

# Brand word -> registered domains that really belong to that brand.
# Extend this list for the companies your users care about.
BRANDS = {
    "paypal": {"paypal.com", "paypal.me"},
    "microsoft": {"microsoft.com", "outlook.com", "office.com", "live.com",
                  "microsoftonline.com", "office365.com", "hotmail.com",
                  "onmicrosoft.com", "sharepoint.com"},
    "apple": {"apple.com", "icloud.com"},
    "amazon": {"amazon.com", "amazon.co.uk", "amazon.de", "amazon.in", "amazon.ca",
               "amazonses.com", "amazonaws.com"},
    "google": {"google.com", "gmail.com", "youtube.com", "googlemail.com",
               "googleusercontent.com", "googleapis.com", "googlegroups.com"},
    "netflix": {"netflix.com"},
    "facebook": {"facebook.com", "facebookmail.com", "meta.com"},
    "instagram": {"instagram.com"},
    "linkedin": {"linkedin.com"},
    "dropbox": {"dropbox.com", "dropboxmail.com"},
    "docusign": {"docusign.com", "docusign.net"},
    "dhl": {"dhl.com", "dhl.de"},
    "fedex": {"fedex.com"},
    "ups": {"ups.com"},
    "usaa": {"usaa.com"},
    "wellsfargo": {"wellsfargo.com"},
    "bankofamerica": {"bankofamerica.com"},
    "paytm": {"paytm.com"},
    "easypaisa": {"easypaisa.com.pk"},
    "jazzcash": {"jazzcash.com.pk"},
}

SHORTENERS = {
    "bit.ly", "tinyurl.com", "t.co", "goo.gl", "ow.ly", "is.gd", "buff.ly",
    "rebrand.ly", "cutt.ly", "shorturl.at", "tiny.cc", "rb.gy",
}

DANGEROUS_EXT = {
    "exe", "scr", "js", "jse", "vbs", "vbe", "bat", "cmd", "com", "pif", "jar",
    "msi", "ps1", "lnk", "hta", "reg", "wsf", "dll", "cpl",
}
RISKY_EXT = {
    "zip", "rar", "7z", "gz", "tar", "iso", "img", "cab", "ace",     # archives / disk images
    "html", "htm", "svg",                                            # can hold fake login pages
    "docm", "xlsm", "pptm", "xlam", "dotm",                          # Office macros
}
DOC_EXT = {"pdf", "doc", "docx", "xls", "xlsx", "ppt", "pptx", "txt", "jpg", "jpeg", "png"}

# two-part endings so 'bank.co.uk' is treated as the registered domain
TWO_PART_SUFFIXES = {
    "co.uk", "org.uk", "ac.uk", "gov.uk", "com.au", "net.au", "co.in", "com.pk",
    "co.jp", "com.br", "co.za", "com.cn", "com.sg", "co.nz",
}

VISIBLE_URL_RE = re.compile(r"(?:https?://)?((?:[a-z0-9\-]+\.)+[a-z]{2,})(?:[/:?#]\S*)?", re.IGNORECASE)


# ------------------------------------------------------------------
# helpers
# ------------------------------------------------------------------

def registered_domain(host):
    host = (host or "").lower().strip(".")
    if _is_ip(host):                      # an IP address has no registered domain
        return host
    parts = host.split(".")
    if len(parts) <= 2:
        return host
    if ".".join(parts[-2:]) in TWO_PART_SUFFIXES and len(parts) >= 3:
        return ".".join(parts[-3:])
    return ".".join(parts[-2:])


def _host_of(url):
    url = url.strip()
    if "://" not in url:
        url = "//" + url
    try:
        parts = urlsplit(url)
        return (parts.hostname or "").lower(), parts
    except ValueError:
        return "", None


def _is_ip(host):
    try:
        ipaddress.ip_address(host)
        return True
    except ValueError:
        return False


def edit_distance(a, b):
    if a == b:
        return 0
    if abs(len(a) - len(b)) > 3:
        return 99
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (ca != cb)))
        previous = current
    return previous[-1]


def _normalize_lookalike(text):
    """paypa1 -> paypal, rnicrosoft -> microsoft, g00gle -> google."""
    text = text.lower().replace("rn", "m").replace("vv", "w")
    return text.translate(str.maketrans({"0": "o", "1": "l", "3": "e", "5": "s", "$": "s"}))


def brand_problem(host):
    """
    If a host pretends to be a known brand, return (brand, kind); else None.
    kind: 'typo' (paypa1.com) or 'contains' (paypal-security.net, paypal.com.evil.ru)
    """
    host = (host or "").lower()
    if not host or _is_ip(host):
        return None
    reg = registered_domain(host)
    base = reg.split(".")[0]
    tokens = [t for t in re.split(r"[.\-_]", host) if t]
    squashed = re.sub(r"[^a-z0-9]", "", host)
    for brand, real_domains in BRANDS.items():
        if reg in real_domains:
            continue
        if brand in tokens or (len(brand) >= 5 and brand in squashed):
            return brand, "contains"
        if len(brand) >= 5:
            # check the main name and each hyphen-separated piece (paypa1-secure -> paypa1)
            pieces = {base} | {t for t in re.split(r"[\-_]", base) if len(t) >= 5}
            for piece in pieces:
                norm = _normalize_lookalike(piece)
                if norm == brand or edit_distance(norm, brand) <= 1 or edit_distance(piece, brand) <= 1:
                    return brand, "typo"
    return None


def _finding(fid, severity, message):
    return {"id": fid, "severity": severity, "message": message}


# ------------------------------------------------------------------
# the checks
# ------------------------------------------------------------------

def check_sender(parsed):
    out = []
    addr, domain = parsed["from_address"], parsed["from_domain"]
    if not addr:
        out.append(_finding("no_sender", "MEDIUM", "The email has no readable sender address."))
        return out

    reg = registered_domain(domain)

    # 1. display name claims a brand the sender domain does not own
    name_words = set(re.findall(r"[a-z0-9]+", parsed["from_name"].lower()))
    name_squashed = re.sub(r"[^a-z0-9]", "", parsed["from_name"].lower())
    for brand, real_domains in BRANDS.items():
        claimed = brand in name_words or (len(brand) >= 5 and brand in name_squashed)
        if claimed and reg not in real_domains:
            out.append(_finding(
                "display_name_spoof", "HIGH",
                "Sender name says '{}' but the address is from '{}', which is not a known {} domain.".format(
                    parsed["from_name"], domain, brand)))
            break

    # 2. the sender domain itself looks like a brand (typo or brand + extra words)
    problem = brand_problem(domain)
    if problem:
        brand, kind = problem
        if kind == "typo":
            msg = "Sender domain '{}' looks like a misspelling of {}.".format(domain, brand)
        else:
            msg = "Sender domain '{}' contains the brand name '{}' but is not its real domain.".format(domain, brand)
        out.append(_finding("lookalike_sender_domain", "HIGH", msg))

    if domain.startswith("xn--") or ".xn--" in domain:
        out.append(_finding("punycode_sender", "MEDIUM",
                            "Sender domain '{}' uses punycode (can hide look-alike letters).".format(domain)))

    # 3. Reply-To points somewhere else
    if parsed["reply_to_address"] and registered_domain(parsed["reply_to_domain"]) != reg:
        out.append(_finding(
            "reply_to_mismatch", "MEDIUM",
            "Replies would go to '{}', not to the sender's own domain '{}'.".format(
                parsed["reply_to_address"], domain)))
    return out


def check_links(parsed):
    out = []
    seen = set()

    def add(fid, severity, message):
        if (fid, message) not in seen:
            seen.add((fid, message))
            out.append(_finding(fid, severity, message))

    for link in parsed["links"]:
        url, shown = link["url"], link["text"]
        host, parts = _host_of(url)
        if not host or parts is None:
            continue
        reg = registered_domain(host)

        if parts.username is not None or "@" in (parts.netloc or ""):
            add("link_at_trick", "HIGH", "Link '{}' hides its real destination behind an '@' sign.".format(url[:80]))
        if _is_ip(host):
            add("link_ip", "HIGH", "Link goes to a raw IP address: {}".format(host))
        if reg in SHORTENERS:
            add("link_shortener", "MEDIUM", "Link uses a URL shortener ({}); the real destination is hidden.".format(reg))
        if host.startswith("xn--") or ".xn--" in host:
            add("link_punycode", "MEDIUM", "Link domain '{}' uses punycode.".format(host))

        problem = brand_problem(host)
        if problem:
            brand, kind = problem
            add("link_lookalike", "HIGH",
                "Link domain '{}' imitates {} but is not its real domain.".format(host, brand))

        # visible text shows one site, the link goes to another
        if shown:
            match = VISIBLE_URL_RE.search(shown)
            if match:
                shown_reg = registered_domain(match.group(1).lower())
                if shown_reg != reg:
                    add("link_text_mismatch", "HIGH",
                        "Link text shows '{}' but it really goes to '{}'.".format(shown_reg, reg))
    return out


def check_attachments(parsed):
    out = []
    for item in parsed["attachments"]:
        name = item["filename"].lower()
        parts = name.split(".")
        ext = parts[-1] if len(parts) > 1 else ""
        label = item["filename"] or "(no name)"
        if ext in DANGEROUS_EXT:
            if len(parts) > 2 and parts[-2] in DOC_EXT:
                out.append(_finding("attachment_double_ext", "HIGH",
                                    "Attachment '{}' pretends to be a document but is a program.".format(label)))
            else:
                out.append(_finding("attachment_dangerous", "HIGH",
                                    "Attachment '{}' is an executable or script type (.{}).".format(label, ext)))
        elif ext in RISKY_EXT:
            out.append(_finding("attachment_risky", "MEDIUM",
                                "Attachment '{}' is a risky type (.{}): archive, web page or macro file.".format(label, ext)))
    return out


def check_authentication(parsed):
    out = []
    auth = parsed["auth"]
    spf, dkim, dmarc = auth["spf"], auth["dkim"], auth["dmarc"]

    for name, value in (("SPF", spf), ("DKIM", dkim), ("DMARC", dmarc)):
        if value in ("fail",):
            out.append(_finding("auth_fail_" + name.lower(), "HIGH",
                                "{} check FAILED: the sender may be forged.".format(name)))
        elif value == "softfail":
            out.append(_finding("auth_softfail_" + name.lower(), "MEDIUM",
                                "{} check gave 'softfail' (the sender is probably not authorised).".format(name)))
        elif value in ("temperror", "permerror"):
            out.append(_finding("auth_error_" + name.lower(), "LOW",
                                "{} check could not be completed ({}).".format(name, value)))

    if auth["source"] == "none":
        out.append(_finding("auth_missing", "LOW",
                            "No SPF / DKIM / DMARC results found, so the sender could not be verified."))
    elif dmarc == "pass":
        out.append(_finding("auth_dmarc_pass", "POSITIVE",
                            "DMARC passed: the mail provider verified the sender's domain."))
    elif spf == "pass" and dkim == "pass":
        out.append(_finding("auth_partial_pass", "LOW",
                            "SPF and DKIM passed but DMARC did not, so the visible sender is not fully verified."))
    return out


def check_known_contact(parsed, known_contacts):
    if known_contacts and parsed["from_address"] in {c.lower() for c in known_contacts}:
        return [_finding("known_contact", "POSITIVE",
                         "The sender address is in your known-contacts list.")]
    return []


# ------------------------------------------------------------------
# public function
# ------------------------------------------------------------------

def analyze_evidence(parsed, known_contacts=None):
    """
    parsed: dictionary from email_parser. known_contacts: optional set of addresses.
    Returns a dictionary:
        findings   list of {id, severity, message}
        high, medium, low   counts
        auth_ok    True only when DMARC passed and nothing failed
        known_contact  True if sender is in known_contacts
        verdict    'BLOCK' (any HIGH) | 'CAUTION' (any MEDIUM) | 'NO_WARNINGS'
    'NO_WARNINGS' does NOT mean safe.
    """
    findings = []
    findings += check_sender(parsed)
    findings += check_links(parsed)
    findings += check_attachments(parsed)
    findings += check_authentication(parsed)
    findings += check_known_contact(parsed, known_contacts)

    count = lambda level: sum(1 for f in findings if f["severity"] == level)   # noqa: E731
    high, medium, low = count("HIGH"), count("MEDIUM"), count("LOW")
    auth = parsed["auth"]
    auth_ok = auth["dmarc"] == "pass" and "fail" not in (auth["spf"], auth["dkim"])

    if high:
        verdict = "BLOCK"
    elif medium:
        verdict = "CAUTION"
    else:
        verdict = "NO_WARNINGS"

    order = {"HIGH": 0, "MEDIUM": 1, "LOW": 2, "POSITIVE": 3}
    findings.sort(key=lambda f: order[f["severity"]])
    return {
        "findings": findings,
        "high": high,
        "medium": medium,
        "low": low,
        "auth_ok": auth_ok,
        "known_contact": any(f["id"] == "known_contact" for f in findings),
        "verdict": verdict,
    }


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage: python src\\email_security\\email_evidence.py path\\to\\mail.eml")
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from src.email_security import email_parser

    parsed = email_parser.parse_eml_file(sys.argv[1])
    print("\n".join(email_parser.summary_lines(parsed)))
    result = analyze_evidence(parsed)
    print("\nEVIDENCE VERDICT: {}   (high={}, medium={}, low={}, auth_ok={})".format(
        result["verdict"], result["high"], result["medium"], result["low"], result["auth_ok"]))
    for finding in result["findings"]:
        print("  [{}] {}".format(finding["severity"], finding["message"]))
    if not result["findings"]:
        print("  (no findings)")
    print("\nNote: NO_WARNINGS does not mean safe. It only means these rules found nothing.")