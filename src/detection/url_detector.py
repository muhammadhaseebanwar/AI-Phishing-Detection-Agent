
import ipaddress
import pickle
import re
import sys
from pathlib import Path
from urllib.parse import urlsplit

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

import joblib
from src.feature_extraction import extract_features_from_urls, extract_improved_url_features


MODEL_PATH = PROJECT_ROOT / "models" / "phishing_model.pkl"

model = None
_MODEL_STATUS = "unchecked"
_MODEL_LOAD_ERROR = None


def _load_model():
    """Load and cache the URL model only when URL detection is requested."""
    global model, _MODEL_STATUS, _MODEL_LOAD_ERROR

    if _MODEL_STATUS in ("ready", "missing", "incompatible", "load_error"):
        if _MODEL_STATUS == "ready":
            return model
        return None

    if not MODEL_PATH.exists():
        _MODEL_STATUS = "missing"
        _MODEL_LOAD_ERROR = "URL model file is missing: {}".format(MODEL_PATH)
        return None

    try:
        loaded_model = joblib.load(MODEL_PATH)
    except (EOFError, pickle.UnpicklingError, OSError) as error:
        _MODEL_STATUS = "load_error"
        _MODEL_LOAD_ERROR = "URL model could not be loaded safely: {}".format(type(error).__name__)
        return None

    classes = getattr(loaded_model, "classes_", None)
    predict_proba = getattr(loaded_model, "predict_proba", None)
    if classes is None or not callable(predict_proba) or set(list(classes)) != {0, 1}:
        _MODEL_STATUS = "incompatible"
        _MODEL_LOAD_ERROR = "URL model is incompatible with the expected 0/1 phishing classes"
        return None

    model = loaded_model
    _MODEL_STATUS = "ready"
    _MODEL_LOAD_ERROR = None
    return model


def _reset_model_cache_for_tests():
    global model, _MODEL_STATUS, _MODEL_LOAD_ERROR
    model = None
    _MODEL_STATUS = "unchecked"
    _MODEL_LOAD_ERROR = None


def unavailable_result(url, reason):
    indicator = "URL model unavailable: {}".format(reason)
    return {
        "url": url,
        "prediction": "UNAVAILABLE",
        "risk_score": None,
        "model_prediction": "UNAVAILABLE",
        "model_risk_score": None,
        "model_status": _MODEL_STATUS,
        "indicators": [indicator],
    }

EXPECTED_FEATURE_NAMES = [
    "url_length",
    "hostname_length",
    "path_length",
    "count_dots",
    "count_hyphens",
    "count_at",
    "count_question",
    "count_equal",
    "count_underscore",
    "count_percent",
    "count_digits",
    "count_letters",
    "count_slashes",
    "count_subdomains",
    "has_https",
    "has_ip",
    "has_punycode",
    "has_port",
    "has_suspicious_word",
    "suspicious_word_count",
    "has_double_slash_in_path",
    "hostname_digit_count",
    "hostname_vowel_ratio",
    "label_count",
    "max_label_length",
    "suspicious_tld",
    "http_without_www",
]

HOSTNAME_LABEL_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?$")

KNOWN_PUBLIC_SUFFIXES = {
    "com", "org", "net", "edu", "gov", "mil", "io", "co", "info", "biz",
    "us", "uk", "de", "fr", "jp", "cn", "in", "au", "ca", "nz", "sg",
}


def get_registered_domain(hostname):
    """Use a small verified suffix table, not a full Public Suffix List."""
    labels = hostname.rstrip(".").lower().split(".")
    if len(labels) >= 3 and ".".join(labels[-2:]) in {
        "co.uk", "org.uk", "ac.uk", "gov.uk", "com.au", "net.au",
        "com.br", "co.in", "com.in", "com.pk", "co.jp", "com.cn",
    }:
        return ".".join(labels[-3:])
    if len(labels) >= 2:
        return ".".join(labels[-2:])
    return hostname.lower()


def contains_brand_lookalike(hostname):
    """Flag a domain-shaped brand name inside a subdomain, not a brand in its own domain."""
    labels = hostname.rstrip(".").lower().split(".")
    registered = get_registered_domain(hostname)
    if not registered:
        return False

    registered_labels = registered.split(".")
    subdomain_labels = labels[:-len(registered_labels)]
    if not subdomain_labels:
        return False

    full_host = ".".join(labels)
    for index, label in enumerate(subdomain_labels[:-1]):
        following = subdomain_labels[index + 1]
        if following in KNOWN_PUBLIC_SUFFIXES:
            return True

    # Also catch a domain-looking sequence using a dot in the raw hostname.
    for index in range(len(subdomain_labels) - 1):
        if subdomain_labels[index + 1] in KNOWN_PUBLIC_SUFFIXES:
            candidate = subdomain_labels[index] + "." + subdomain_labels[index + 1]
            if candidate and candidate + "." in full_host:
                return True
    return False


def controlled_result(url, prediction, indicators):
    return {
        "url": url,
        "prediction": prediction,
        "risk_score": 0.0,
        "model_prediction": "UNAVAILABLE",
        "model_risk_score": 0.0,
        "model_status": "not_applicable",
        "indicators": indicators,
    }


def normalize_url(url):
    if not isinstance(url, str):
        return None, "The URL must be a string."

    url = url.strip()
    if not url:
        return None, "Please enter a valid URL."

    if any(character.isspace() for character in url):
        return None, "The URL contains spaces or whitespace."

    if url.startswith("//"):
        normalized = "https:" + url
    elif "://" not in url:
        try:
            bare_address = ipaddress.ip_address(url)
            if bare_address.version == 6:
                normalized = "https://[" + url + "]"
            else:
                normalized = "https://" + url
        except ValueError:
            normalized = "https://" + url
    else:
        normalized = url

    try:
        parsed = urlsplit(normalized)
    except ValueError:
        return None, "The URL has malformed syntax."

    if parsed.scheme.lower() not in ("http", "https"):
        return None, "Only HTTP and HTTPS URLs are supported."

    try:
        hostname = parsed.hostname
        port = parsed.port
    except ValueError:
        return None, "The URL contains an invalid port or hostname."

    if not hostname:
        return None, "The URL must contain a valid hostname."

    if port is not None and not 1 <= port <= 65535:
        return None, "The URL contains an invalid port."

    hostname_for_validation = hostname.rstrip(".").lower()
    if not hostname_for_validation:
        return None, "The URL must contain a valid hostname."

    try:
        ipaddress.ip_address(hostname_for_validation)
        valid_hostname = True
    except ValueError:
        valid_hostname = False
        if ":" in hostname_for_validation:
            return None, "The URL contains a malformed IPv6 address."

        try:
            ascii_hostname = hostname_for_validation.encode("idna").decode("ascii").lower()
        except UnicodeError:
            return None, "The URL contains an invalid hostname."

        if len(ascii_hostname) > 253:
            return None, "The URL hostname is too long."

        labels = ascii_hostname.split(".")
        valid_hostname = all(HOSTNAME_LABEL_RE.fullmatch(label) for label in labels)

    if not valid_hostname:
        return None, "The URL contains an invalid hostname."

    return normalized, None


def verify_model_schema(features):
    model_feature_names = getattr(model, "feature_names_in_", None)
    if model_feature_names is None:
        return False
    if list(model_feature_names) != EXPECTED_FEATURE_NAMES:
        return False
    if getattr(model, "n_features_in_", None) != len(EXPECTED_FEATURE_NAMES):
        return False
    if list(features.columns) != EXPECTED_FEATURE_NAMES:
        return False
    return True


def detect_url(url):
    normalized_url, error = normalize_url(url)
    if error:
        return controlled_result(
            "" if not isinstance(url, str) else url.strip(),
            "INVALID",
            ["Invalid URL: " + error],
        )

    url = normalized_url

    active_model = _load_model()
    if active_model is None:
        return unavailable_result(url, _MODEL_LOAD_ERROR or "URL model is unavailable")

    try:
        features = extract_improved_url_features([url])
    except Exception:
        return controlled_result(
            url,
            "UNANALYZED",
            ["URL could not be processed safely."],
        )

    if not verify_model_schema(features):
        return controlled_result(
            url,
            "UNANALYZED",
            ["URL model feature compatibility check failed."],
        )

    feature_data = features.iloc[0]

    try:
        prediction = int(model.predict(features)[0])
        probabilities = model.predict_proba(features)[0]
    except Exception:
        return controlled_result(
            url,
            "UNANALYZED",
            ["URL model prediction could not be completed safely."],
        )

    phishing_index = list(model.classes_).index(0)
    model_risk_score = float(probabilities[phishing_index]) * 100
    risk_score = model_risk_score
    model_prediction = "PHISHING" if prediction == 0 else "LEGITIMATE"

    if prediction == 0:
        result = "PHISHING"
    else:
        result = "LEGITIMATE"

    indicators = []

    if feature_data["has_ip"] == 1:
        indicators.append("URL uses an IP address instead of a domain name")

    if feature_data["has_punycode"] == 1:
        indicators.append("URL contains punycode characters")

    if feature_data["count_at"] > 0:
        indicators.append("URL contains an @ symbol")

    if feature_data["has_suspicious_word"] == 1:
        indicators.append("URL contains suspicious keywords")

    if feature_data["count_subdomains"] >= 3:
        indicators.append("URL contains multiple subdomains")

    if feature_data["url_length"] > 75:
        indicators.append("URL has an unusually long structure")

    if feature_data["count_hyphens"] >= 4:
        indicators.append("URL contains many hyphens")

    if feature_data["has_double_slash_in_path"] == 1:
        indicators.append("URL contains double slashes in its path")

    if not indicators:
        indicators.append(
            "No warning indicators detected by the current URL checks"
        )

    try:
        parsed = urlsplit(url)
        hostname = (parsed.hostname or "").lower().rstrip(".")
        port = parsed.port
    except ValueError:
        hostname = ""
        port = None

    brand_lookalike = contains_brand_lookalike(hostname) if hostname else False
    unusual_port = port is not None and port not in (80, 443)
    registered_domain = get_registered_domain(hostname) if hostname else ""
    exact_registered_domain = bool(
        hostname
        and (
            hostname == registered_domain
            or hostname == "www." + registered_domain
        )
    )
    strong_indicators = (
        feature_data["has_ip"] == 1
        or feature_data["has_punycode"] == 1
        or feature_data["count_at"] > 0
        or feature_data["suspicious_tld"] == 1
        or brand_lookalike
    )

    if brand_lookalike:
        indicators.append(
            "Registered domain is unrelated to a domain-looking brand name in the subdomain"
        )
        result = "PHISHING"
        risk_score = max(risk_score, 90.0)
    elif (
        parsed.scheme.lower() == "https"
        and exact_registered_domain
        and not strong_indicators
    ):
        indicators.append(
            "The hostname matches its registered domain rather than a brand name in an unrelated subdomain"
        )
        if result == "PHISHING":
            result = "LEGITIMATE"
            risk_score = min(risk_score, 55.0)

    if unusual_port:
        indicators.append("URL uses an unusual port")

    indicators.append(
        "Risk score is an uncalibrated model score, not a real-world probability"
    )

    return {
        "url": url,
        "prediction": result,
        "risk_score": round(risk_score, 2),
        "model_prediction": model_prediction,
        "model_risk_score": round(model_risk_score, 2),
        "indicators": indicators
    }


if __name__ == "__main__":

    result = detect_url("www.google.com")

    print("\nURL Detection Result")
    print("--------------------")
    print("URL:", result["url"])
    print("Prediction:", result["prediction"])
    print("Phishing Risk Score:", str(result["risk_score"]) + "%")

    print("\nDetected Indicators:")
    for indicator in result["indicators"]:
        print("-", indicator)
