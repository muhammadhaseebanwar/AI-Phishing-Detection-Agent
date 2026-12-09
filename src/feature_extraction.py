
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

    parsed = urlparse(url if "://" in url else "//" + url)
    hostname = parsed.hostname or ""
    path = parsed.path or ""

    try:
        ipaddress.ip_address(hostname)
        has_ip = 1
    except ValueError:
        has_ip = 0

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
        "has_port": int(parsed.port is not None) if parsed.port else 0,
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
        parsed = urlparse(text if "://" in text else "//" + text)
        hostname = (parsed.hostname or "").lower().strip(".")
        labels = hostname.split(".") if hostname else []

        row["hostname_digit_count"] = sum(char.isdigit() for char in hostname)
        row["hostname_vowel_ratio"] = (
            sum(char in "aeiou" for char in hostname) / max(len(hostname), 1)
        )
        row["label_count"] = len(labels)
        row["max_label_length"] = max([len(label) for label in labels], default=0)
        row["has_ip"] = int(bool(re.search(r"(?:\d+\.){3}\d+", hostname)))
        row["suspicious_tld"] = int(
            any(hostname.endswith(tld) for tld in suspicious_tlds)
        )
        row["http_without_www"] = int(
            parsed.scheme.lower() == "http"
            and not hostname.startswith("www.")
        )
        rows.append(row)

    return pd.DataFrame(rows)

