import pytest
import importlib
from pathlib import Path

import src.detection.url_detector as url_detector
from src.detection.url_detector import detect_url, get_registered_domain
from src.feature_extraction import extract_features_from_urls, extract_improved_url_features


def test_google_com_is_normalized_to_https():
    result = detect_url("google.com")
    assert result["url"] == "https://google.com"
    assert result["prediction"] in {"PHISHING", "LEGITIMATE", "UNANALYZED"}
    assert set(("url", "prediction", "risk_score", "indicators")).issubset(result)


def test_www_google_com_is_normalized_and_analyzed():
    result = detect_url("www.google.com")
    assert result["url"] == "https://www.google.com"
    assert result["prediction"] in {"PHISHING", "LEGITIMATE", "UNANALYZED"}


@pytest.mark.parametrize(
    ("raw", "normalized"),
    [
        ("http://google.com", "http://google.com"),
        ("https://google.com", "https://google.com"),
    ],
)
def test_explicit_http_and_https_schemes_are_preserved(raw, normalized):
    result = detect_url(raw)
    assert result["url"] == normalized
    assert not result["url"].startswith("https://" + "http://")


def test_protocol_relative_url_uses_https():
    result = detect_url("//google.com")
    assert result["url"] == "https://google.com"


def test_ipv4_address_is_detected():
    features = extract_improved_url_features(["https://127.0.0.1/login"])
    assert features.iloc[0]["has_ip"] == 1
    result = detect_url("http://127.0.0.1/login")
    assert "URL uses an IP address instead of a domain name" in result["indicators"]


def test_ipv6_address_is_detected():
    features = extract_improved_url_features(["https://[2001:db8::1]/login"])
    assert features.iloc[0]["has_ip"] == 1
    result = detect_url("https://[2001:db8::1]/login")
    assert "URL uses an IP address instead of a domain name" in result["indicators"]


def test_bare_ipv6_address_is_normalized_and_detected():
    features = extract_improved_url_features(["2001:db8::1"])
    assert features.iloc[0]["has_ip"] == 1
    result = detect_url("2001:db8::1")
    assert result["url"] == "https://[2001:db8::1]"
    assert "URL uses an IP address instead of a domain name" in result["indicators"]


def test_punycode_domain_is_reported():
    result = detect_url("https://xn--p1ai.example.com/login")
    assert "URL contains punycode characters" in result["indicators"]


def test_valid_unusual_port_is_processed():
    result = detect_url("https://example.com:8443/login")
    assert result["prediction"] in {"PHISHING", "LEGITIMATE", "UNANALYZED"}
    assert result["url"] == "https://example.com:8443/login"


@pytest.mark.parametrize(
    "url",
    [
        "https://example.com:99999/login",
        "http://[bad",
        "",
        "   ",
        None,
        123,
    ],
)
def test_invalid_input_returns_controlled_result(url):
    result = detect_url(url)
    assert set(("url", "prediction", "risk_score", "indicators")).issubset(result)
    assert result["prediction"] == "INVALID"
    assert result["risk_score"] == 0.0
    assert isinstance(result["indicators"], list)


def test_ordinary_domain_is_not_classified_as_ip():
    features = extract_improved_url_features(["https://www.google.com"])
    assert features.iloc[0]["has_ip"] == 0


def test_brand_name_inside_unrelated_registered_domain_is_phishing():
    result = detect_url("https://paypal.com.account-security.example.org/login/verify")
    assert result["prediction"] == "PHISHING"
    assert result["risk_score"] >= 90
    assert any("Registered domain" in indicator for indicator in result["indicators"])


def test_unusual_port_does_not_override_phishing_prediction(monkeypatch):
    class PhishingModel:
        classes_ = [0, 1]
        feature_names_in_ = url_detector.EXPECTED_FEATURE_NAMES
        n_features_in_ = len(feature_names_in_)

        def predict(self, features):
            return [0]

        def predict_proba(self, features):
            return [[0.99, 0.01]]

    model = PhishingModel()
    monkeypatch.setattr(url_detector, "model", model)
    monkeypatch.setattr(url_detector, "_load_model", lambda: model)

    result = detect_url("https://portal.example.org:8443/login")

    assert result["model_prediction"] == "PHISHING"
    assert result["prediction"] == "PHISHING"
    assert result["risk_score"] == result["model_risk_score"]
    assert any("unusual port" in indicator.lower() for indicator in result["indicators"])


def test_legacy_trainer_targets_a_separate_model_file(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "src"))
    trainer = importlib.import_module("model_training")

    assert trainer.MODEL_PATH == Path("models/phishing_model_legacy.pkl")
    assert trainer.MODEL_PATH != Path("models/phishing_model.pkl")


def test_exact_registered_domain_with_suspicious_keywords_is_not_auto_phishing():
    result = detect_url("https://www.microsoft.com/security/account")
    assert result["prediction"] == "LEGITIMATE"
    assert result["risk_score"] <= 55


def test_unusual_port_with_brand_lookalike_remains_phishing():
    result = detect_url("https://microsoft.com.security.example.org:8443/login")
    assert result["prediction"] == "PHISHING"
    assert result["risk_score"] >= 90


def test_https_alone_is_not_treated_as_safe():
    result = detect_url("https://paypal.com.account-security.example.org/login")
    assert result["prediction"] == "PHISHING"


def test_registered_domain_handles_two_label_public_suffix():
    assert get_registered_domain("shop.bank.co.uk") == "bank.co.uk"
    assert get_registered_domain("example.com") == "example.com"


def test_risk_is_marked_as_uncalibrated_model_score():
    result = detect_url("https://paypal.com.account-security.example.org/login")
    assert any("uncalibrated" in indicator.lower() for indicator in result["indicators"])


def test_missing_url_model_returns_explicit_unavailable(monkeypatch, tmp_path):
    monkeypatch.setattr(url_detector, "MODEL_PATH", tmp_path / "missing-url-model.pkl")
    url_detector._reset_model_cache_for_tests()
    try:
        result = detect_url("https://www.google.com")
        assert result["prediction"] == "UNAVAILABLE"
        assert result["risk_score"] is None
        assert result["model_prediction"] == "UNAVAILABLE"
        assert result["model_risk_score"] is None
        assert result["model_status"] == "missing"
        assert any("unavailable" in indicator.lower() for indicator in result["indicators"])
    finally:
        url_detector._reset_model_cache_for_tests()


def test_invalid_url_is_invalid_even_when_url_model_is_missing(monkeypatch, tmp_path):
    monkeypatch.setattr(url_detector, "MODEL_PATH", tmp_path / "missing-url-model.pkl")
    url_detector._reset_model_cache_for_tests()
    try:
        result = detect_url("https://example.com:99999/login")
        assert result["prediction"] == "INVALID"
        assert result["risk_score"] == 0.0
    finally:
        url_detector._reset_model_cache_for_tests()


def test_incompatible_url_model_returns_explicit_unavailable(monkeypatch):
    class IncompatibleModel:
        classes_ = ["safe", "unsafe"]
        def predict_proba(self, features):
            return [[0.5, 0.5]]

    monkeypatch.setattr(url_detector.joblib, "load", lambda _path: IncompatibleModel())
    monkeypatch.setattr(url_detector, "MODEL_PATH", url_detector.MODEL_PATH)
    url_detector._reset_model_cache_for_tests()
    try:
        result = detect_url("https://www.google.com")
        assert result["prediction"] == "UNAVAILABLE"
        assert result["risk_score"] is None
        assert result["model_status"] == "incompatible"
    finally:
        url_detector._reset_model_cache_for_tests()


@pytest.mark.parametrize(
    ("raw", "expected_model_prediction", "expected_final_prediction"),
    [
        ("google.com", "PHISHING", "LEGITIMATE"),
        ("www.microsoft.com/security/account", "PHISHING", "LEGITIMATE"),
        ("microsoft.com:8443/security/account", "PHISHING", "LEGITIMATE"),
    ],
)
def test_url_model_score_is_separate_from_final_risk(
    raw,
    expected_model_prediction,
    expected_final_prediction,
):
    result = detect_url(raw)
    assert result["model_prediction"] == expected_model_prediction
    assert isinstance(result["model_risk_score"], float)
    assert result["model_risk_score"] >= 90
    assert result["prediction"] == expected_final_prediction
    assert "uncalibrated" in " ".join(result["indicators"]).lower()
