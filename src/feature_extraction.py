
import re
import ipaddress
from urllib.parse import urlparse


SUSPICIOUS_WORDS = [
    "login", "verify", "account", "update",
    "secure", "banking", "password", "signin",
    "confirm", "wallet", "free", "bonus",
    "suspended", "recover", "validate"
]


def extract_url_features(url):
    url = str(url).strip()

    if url.startswith("//"):
        parse_url = "https:" + url
    elif "://" not in url:
        try:
            bare_address = ipaddress.ip_address(url)
            if bare_address.version == 6:
                parse_url = "https://[" + url + "]"
            else:
                parse_url = "https://" + url
        except ValueError:
            parse_url = "https://" + url
    else:
        parse_url = url

    parsed = urlparse(parse_url)
    hostname = parsed.hostname or ""
    path = parsed.path or ""

    try:
        ipaddress.ip_address(hostname)
        has_ip = 1
    except ValueError:
        has_ip = 0

    try:
        has_port = int(parsed.port is not None)
    except ValueError:
        has_port = 0

    features = {
        "url_length": len(url),
        "hostname_length": len(hostname),
        "path_length": len(path),
        "count_dots": url.count("."),
        "count_hyphens": url.count("-"),
        "count_at": url.count("@"),
        "count_question": url.count("?"),
        "count_equal": url.count("="),
        "count_underscore": url.count("_"),
        "count_percent": url.count("%"),
        "count_digits": sum(c.isdigit() for c in url),
        "count_letters": sum(c.isalpha() for c in url),
        "count_slashes": url.count("/"),
        "count_subdomains": max(0, len(hostname.split(".")) - 2),
        "has_https": int(parsed.scheme.lower() == "https"),
        "has_ip": has_ip,
        "has_punycode": int("xn--" in hostname.lower()),
        "has_port": has_port,
        "has_suspicious_word": int(
            any(word in url.lower() for word in SUSPICIOUS_WORDS)
        ),
        "suspicious_word_count": sum(
            url.lower().count(word) for word in SUSPICIOUS_WORDS
        ),
        "has_double_slash_in_path": int("//" in path)
    }

    return features


def extract_features_from_urls(urls):
    import pandas as pd

    return pd.DataFrame(
        [extract_url_features(url) for url in urls]
    )


def extract_improved_url_features(urls):
    """
    Existing structural URL features plus lightweight hostname and scheme signals.
    """
    import pandas as pd
    from urllib.parse import urlparse

    rows = []
    suspicious_tlds = {".zip", ".ru", ".click", ".top", ".buzz", ".work", ".xyz", ".monster"}

    for url in urls:
        row = extract_url_features(url)
        text = str(url).strip()
        if text.startswith("//"):
            parse_url = "https:" + text
        elif "://" not in text:
            try:
                bare_address = ipaddress.ip_address(text)
                if bare_address.version == 6:
                    parse_url = "https://[" + text + "]"
                else:
                    parse_url = "https://" + text
            except ValueError:
                parse_url = "https://" + text
        else:
            parse_url = text
        parsed = urlparse(parse_url)
        hostname = (parsed.hostname or "").lower().strip(".")
        labels = hostname.split(".") if hostname else []

        row["hostname_digit_count"] = sum(char.isdigit() for char in hostname)
        row["hostname_vowel_ratio"] = (
            sum(char in "aeiou" for char in hostname) / max(len(hostname), 1)
        )
        row["label_count"] = len(labels)
        row["max_label_length"] = max([len(label) for label in labels], default=0)
        try:
            ipaddress.ip_address(hostname)
            row["has_ip"] = 1
        except ValueError:
            row["has_ip"] = 0
        row["suspicious_tld"] = int(
            any(hostname.endswith(tld) for tld in suspicious_tlds)
        )
        row["http_without_www"] = int(
            parsed.scheme.lower() == "http"
            and not hostname.startswith("www.")
        )
        rows.append(row)

    return pd.DataFrame(rows)

