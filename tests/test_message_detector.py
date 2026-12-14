import pytest

import src.detection.message_detector as message_detector


def low_margin_ml(prediction):
    return {
        "prediction": prediction,
        "decision_scores": {
            "safe": 0.2,
            "spam": 0.45,
            "scam": 0.6,
        },
        "decision_margin": 0.15,
        "uncertainty_level": "LOW",
        "requires_review": True,
        "uncertainty_threshold": 0.5,
    }


@pytest.mark.parametrize(
    ("prediction", "minimum_risk"),
    [
        ("scam", 55),
        ("spam", 30),
    ],
)
def test_low_margin_scam_and_spam_keep_ml_risk(monkeypatch, prediction, minimum_risk):
    monkeypatch.setattr(
        message_detector,
        "classify_message_ml",
        lambda _message: low_margin_ml(prediction),
    )

    result = message_detector.detect_message("Please review this urgent message.")

    assert result["prediction"] == "NEEDS REVIEW"
    assert result["category"] == "REVIEW"
    assert result["ml_risk_index"] >= minimum_risk
    assert result["risk_score"] >= minimum_risk
    assert result["ml_uncertainty_level"] == "LOW"
    assert "not a probability" in " ".join(result["indicators"]).lower()


def test_low_margin_safe_is_review_without_suspicious_ml_risk(monkeypatch):
    monkeypatch.setattr(
        message_detector,
        "classify_message_ml",
        lambda _message: low_margin_ml("safe"),
    )

    result = message_detector.detect_message("Can we discuss this tomorrow?")

    assert result["prediction"] == "NEEDS REVIEW"
    assert result["ml_risk_index"] == 0
    assert result["risk_score"] == 0


@pytest.mark.parametrize(
    ("message", "category"),
    [
        ("Send me the OTP you just received.", "PHISHING"),
        ("Approve the MFA login request now.", "PHISHING"),
        ("Scan this QR code to finish login verification.", "PHISHING"),
        ("Buy Amazon gift cards and send me the codes.", "FINANCIAL_SCAM"),
        ("The invoice is overdue. Please wire the payment now.", "FINANCIAL_SCAM"),
        ("Transfer the funds urgently. Do not call the CEO.", "PHISHING"),
        ("Update the bank account payment instructions immediately and keep this confidential.", "PHISHING"),
    ],
)
def test_extended_scam_rules_are_detected(message, category):
    category_scores, _ = message_detector.calculate_category_scores(message)
    assert category_scores[category] >= 40


@pytest.mark.parametrize(
    "message",
    [
        "Hello, how are you?",
        "Can we have lunch tomorrow?",
        "Please send the invoice for approval.",
        "We bought gift cards for the office team.",
        "The OTP is in the app, and I enabled MFA for our account.",
    ],
)
def test_normal_conversations_remain_low_risk(message):
    category_scores, _ = message_detector.calculate_category_scores(message)
    assert not any(score >= 40 for score in category_scores.values())


def test_raw_svm_margin_is_reported_as_margin_not_probability():
    result = message_detector.classify_message_ml("Hello, how are you?")

    assert "ml_decision_margin" not in result
    assert "decision_margin" in result
    assert result["uncertainty_threshold"] == 0.5
    assert "uncertainty_level" in result


def test_existing_message_result_fields_are_preserved():
    result = message_detector.detect_message("Hello, how are you?")

    required_fields = {
        "message",
        "prediction",
        "risk_score",
        "category",
        "categories",
        "category_scores",
        "message_risk_score",
        "ml_risk_index",
        "url_risk_score",
        "ml_classification",
        "ml_decision_scores",
        "ml_decision_margin",
        "ml_uncertainty_level",
        "ml_requires_review",
        "requires_human_review",
        "uncertainty_threshold",
        "review_status",
        "indicators",
        "evidence",
        "urls",
        "url_analysis",
    }
    assert required_fields.issubset(result)


def mock_ml(monkeypatch, prediction="safe", margin=1.2, requires_review=False):
    result = {
        "prediction": prediction,
        "decision_scores": {
            "safe": 1.0 if prediction == "safe" else 0.1,
            "spam": 1.0 if prediction == "spam" else 0.1,
            "scam": 1.0 if prediction == "scam" else 0.1,
        },
        "decision_margin": margin,
        "uncertainty_level": "LOW" if margin < 0.5 else ("MODERATE" if margin < 1.0 else "HIGH"),
        "requires_review": requires_review,
        "uncertainty_threshold": 0.5,
    }
    monkeypatch.setattr(message_detector, "classify_message_ml", lambda _message: result)


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        ("Never share your OTP or verification code with anyone.", "LIKELY LEGITIMATE"),
        ("Do not send the one-time password to anyone who calls you.", "LIKELY LEGITIMATE"),
        ("Please send me the OTP you received for this account now.", "PHISHING"),
        ("Share the verification code with me immediately.", "PHISHING"),
    ],
)
def test_otp_context_with_safe_ml(monkeypatch, message, expected):
    mock_ml(monkeypatch, "safe")
    result = message_detector.detect_message(message)
    assert result["prediction"] == expected
    assert result["requires_human_review"] is False
    assert result["review_status"] == "PASSED"
    assert result["risk_score"] >= (55 if expected == "PHISHING" else 0)


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        ("Only approve MFA login requests if you started the sign-in.", "LIKELY LEGITIMATE"),
        ("Never approve an unexpected multi-factor authentication prompt.", "LIKELY LEGITIMATE"),
        ("Approve the MFA login request now before it expires.", "PHISHING"),
        ("Accept this 2FA push notification immediately, it is urgent.", "PHISHING"),
    ],
)
def test_mfa_context_with_safe_ml(monkeypatch, message, expected):
    mock_ml(monkeypatch, "safe")
    result = message_detector.detect_message(message)
    assert result["prediction"] == expected
    assert result["review_status"] == "PASSED"
    assert result["risk_score"] >= (55 if expected == "PHISHING" else 0)


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        ("Never scan an unknown QR code from an unexpected email.", "LIKELY LEGITIMATE"),
        ("Only open a QR code when it comes from a trusted and official source.", "LIKELY LEGITIMATE"),
        ("Scan this QR code now to complete login verification.", "PHISHING"),
        ("Open the QR code and enter your password to verify approval.", "PHISHING"),
    ],
)
def test_qr_context_with_safe_ml(monkeypatch, message, expected):
    mock_ml(monkeypatch, "safe")
    result = message_detector.detect_message(message)
    assert result["prediction"] == expected
    assert result["risk_score"] >= (55 if expected == "PHISHING" else 0)


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        ("This is a normal invoice reminder. The balance is due Friday through our accounting portal.", "LIKELY LEGITIMATE"),
        ("Please remit the payment for invoice 1042 using the account on the official portal.", "LIKELY LEGITIMATE"),
        ("Invoice 1042 is overdue. Pay the outstanding balance by wire transfer to a new account now.", "FINANCIAL_SCAM"),
        ("The unpaid bill requires an urgent deposit to changed wire details.", "FINANCIAL_SCAM"),
    ],
)
def test_invoice_context_with_safe_ml(monkeypatch, message, expected):
    mock_ml(monkeypatch, "safe")
    result = message_detector.detect_message(message)
    assert result["prediction"] == expected
    assert result["risk_score"] >= (55 if expected == "FINANCIAL_SCAM" else 0)


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        ("We bought gift cards for the office team as a holiday reward.", "LIKELY LEGITIMATE"),
        ("I purchased prepaid cards for family gifts this year.", "LIKELY LEGITIMATE"),
        ("Buy five Amazon gift cards and send me the codes immediately.", "FINANCIAL_SCAM"),
        ("Purchase prepaid gift cards and provide the redemption codes.", "FINANCIAL_SCAM"),
    ],
)
def test_gift_card_context_with_safe_ml(monkeypatch, message, expected):
    mock_ml(monkeypatch, "safe")
    result = message_detector.detect_message(message)
    assert result["prediction"] == expected
    assert result["risk_score"] >= (55 if expected == "FINANCIAL_SCAM" else 0)


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        ("Please review the routine bank account update as listed on the portal.", "LIKELY LEGITIMATE"),
        ("The approved payment instructions match the existing billing details.", "LIKELY LEGITIMATE"),
        ("Update the wire details immediately and keep this confidential.", "PHISHING"),
        ("Change the payment instructions before calling anyone. It is urgent.", "PHISHING"),
    ],
)
def test_bank_change_context_with_safe_ml(monkeypatch, message, expected):
    mock_ml(monkeypatch, "safe")
    result = message_detector.detect_message(message)
    assert result["prediction"] == expected
    assert result["risk_score"] >= (55 if expected == "PHISHING" else 0)


@pytest.mark.parametrize("prediction", ["scam", "spam"])
def test_legitimate_context_overrides_scam_or_spam_ml(monkeypatch, prediction):
    mock_ml(monkeypatch, prediction, margin=1.4)
    result = message_detector.detect_message(
        "Never share your OTP. We also bought gift cards for the office team."
    )
    assert result["prediction"] == "NEEDS REVIEW"
    assert result["ml_classification"] == prediction
    assert result["ml_risk_index"] == 55
    assert result["requires_human_review"] is True
    assert result["review_status"] == "REQUIRES_REVIEW"


@pytest.mark.parametrize(
    ("message", "expected_category"),
    [
        ("Never share your OTP. Send me your OTP now.", "REVIEW"),
        ("Never approve unexpected MFA. Approve the MFA login request now.", "REVIEW"),
        ("Never scan unknown QR codes. Scan this QR code now to complete login.", "REVIEW"),
        ("This is a normal invoice reminder, but send payment to this new account now.", "REVIEW"),
        ("We bought gift cards for the team, but send me the redemption codes now.", "REVIEW"),
        ("This is a routine payment update, but keep the new wire details confidential.", "REVIEW"),
    ],
)
def test_mixed_legitimate_and_suspicious_language_requires_review(monkeypatch, message, expected_category):
    mock_ml(monkeypatch, "safe")
    result = message_detector.detect_message(message)
    assert result["prediction"] == "NEEDS REVIEW"
    assert result["category"] == expected_category
    assert result["requires_human_review"] is True
    assert result["review_status"] == "REQUIRES_REVIEW"
    assert any("conflicts" in indicator.lower() for indicator in result["indicators"])


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        ("Never share your OTP. I will hurt you and your family.", "THREAT"),
        ("Never share OTP details. I will leak your private photos unless you pay me.", "EXTORTION"),
    ],
)
def test_independent_threat_or_extortion_not_overridden(monkeypatch, message, expected):
    mock_ml(monkeypatch, "safe")
    result = message_detector.detect_message(message)
    assert result["prediction"] == expected
    assert result["category"] == expected
    assert result["requires_human_review"] is False
    assert result["review_status"] == "PASSED"


def test_embedded_phishing_url_not_suppressed_by_legitimate_context(monkeypatch):
    mock_ml(monkeypatch, "safe")
    monkeypatch.setattr(
        message_detector,
        "analyze_embedded_urls",
        lambda urls: [{
            "url": urls[0],
            "prediction": "PHISHING",
            "risk_score": 92.0,
            "indicators": ["Test phishing URL"],
            "analysis_status": "SUCCESS",
        }],
    )
    result = message_detector.detect_message(
        "Never share your OTP. Verify at http://verify.example.com/login"
    )
    assert result["prediction"] == "PHISHING"
    assert result["category"] == "PHISHING"
    assert result["url_risk_score"] == 92.0
    assert result["risk_score"] == 92.0
    assert result["requires_human_review"] is False
    assert result["review_status"] == "PASSED"


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        ("Never share your OTP. Send me the OTP received for this account now.", "REVIEW"),
        ("Only approve MFA if you started sign-in. Approve this MFA request immediately.", "REVIEW"),
        ("Only open a trusted QR code. Scan this QR code now to enter the password.", "REVIEW"),
        ("The normal invoice reminder uses the accounting portal. Pay this invoice to changed wire details now.", "REVIEW"),
        ("Gift cards are for family. Buy gift cards and send the redemption codes now.", "REVIEW"),
    ],
)
def test_category_specific_mixed_context_pairs_require_review(monkeypatch, message, expected):
    mock_ml(monkeypatch, "safe")
    result = message_detector.detect_message(message)
    assert result["prediction"] == "NEEDS REVIEW"
    assert result["category"] == expected
    assert result["requires_human_review"] is True


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        (
            "This university fee reminder announces a changed bank account. "
            "Please make a confidential urgent transfer to the replacement account.",
            "NEEDS REVIEW",
        ),
        (
            "The university has changed the tuition payment account. "
            "Transfer the fee confidentially today.",
            "NEEDS REVIEW",
        ),
    ],
)
def test_sophisticated_university_payment_scam_requires_review(monkeypatch, message, expected):
    mock_ml(monkeypatch, "safe")
    result = message_detector.detect_message(message)
    assert result["prediction"] == expected
    assert result["category"] == "REVIEW"
    assert result["requires_human_review"] is True


@pytest.mark.parametrize(
    "message",
    [
        (
            "Cybersecurity awareness: warning students never to share OTPs or passwords "
            "and to verify suspicious links before opening them."
        ),
        (
            "Security awareness training reminds employees not to share passwords or "
            "OTP codes and never to approve unexpected MFA prompts."
        ),
    ],
)
def test_security_awareness_content_is_legitimate(monkeypatch, message):
    mock_ml(monkeypatch, "safe")
    result = message_detector.detect_message(message)
    assert result["prediction"] == "LIKELY LEGITIMATE"
    assert result["risk_score"] == 0
    assert result["requires_human_review"] is False


@pytest.mark.parametrize(
    "message",
    [
        "Join our free premium channel today.",
        "Get an exclusive free loan offer. Reply STOP to unsubscribe.",
        "Subscribe to free investment deals and text STOP to opt out.",
    ],
)
def test_explicit_promotional_spam_is_classified_as_spam(monkeypatch, message):
    mock_ml(monkeypatch, "safe")
    result = message_detector.detect_message(message)
    assert result["prediction"] == "SPAM"
    assert result["category"] == "SPAM"


@pytest.mark.parametrize(
    "message",
    [
        "Hello, how are you?",
        "Please send the invoice for approval.",
        "I subscribed to the free membership for our office.",
    ],
)
def test_promotional_spam_rules_do_not_match_routine_legitimate_context(monkeypatch, message):
    mock_ml(monkeypatch, "safe")
    result = message_detector.detect_message(message)
    assert result["prediction"] in {"LIKELY LEGITIMATE", "NEEDS REVIEW"}


@pytest.mark.parametrize(
    "message",
    [
        "That way transport is less problematic. Feel free to join my birthday celebration.",
        "Join our genuine customer newsletter to receive free monthly product updates.",
        "Subscribe to our regular gardening club for seasonal tips and event invitations.",
    ],
)
def test_genuine_or_routine_join_language_is_not_promotional_spam(monkeypatch, message):
    mock_ml(monkeypatch, "safe")
    result = message_detector.detect_message(message)
    assert result["prediction"] in {"LIKELY LEGITIMATE", "NEEDS REVIEW"}


def test_missing_message_model_is_explicit_review(monkeypatch, tmp_path):
    monkeypatch.setattr(message_detector, "MODEL_PATH", tmp_path / "missing-message-model.joblib")
    message_detector._reset_message_model_cache_for_tests()
    try:
        result = message_detector.detect_message("Hello, how are you?")
        assert result["prediction"] == "NEEDS REVIEW"
        assert result["category"] == "REVIEW"
        assert result["ml_classification"] == "unavailable"
        assert result["ml_model_status"] == "missing"
        assert result["risk_score"] == 0
        assert result["requires_human_review"] is True
        assert any("model is unavailable" in indicator.lower() for indicator in result["indicators"])
    finally:
        message_detector._reset_message_model_cache_for_tests()


def test_message_rule_evidence_remains_visible_when_ml_is_missing(monkeypatch, tmp_path):
    monkeypatch.setattr(message_detector, "MODEL_PATH", tmp_path / "missing-message-model.joblib")
    message_detector._reset_message_model_cache_for_tests()
    try:
        result = message_detector.detect_message(
            "Send me the OTP you just received immediately."
        )
        assert result["prediction"] == "PHISHING"
        assert result["category"] == "PHISHING"
        assert result["ml_model_status"] == "missing"
        assert result["ml_classification"] == "unavailable"
        assert result["requires_human_review"] is False
    finally:
        message_detector._reset_message_model_cache_for_tests()


def test_missing_embedded_url_model_is_not_reported_as_safe(monkeypatch, tmp_path):
    monkeypatch.setattr(message_detector, "MODEL_PATH", tmp_path / "missing-message-model.joblib")
    message_detector._reset_message_model_cache_for_tests()
    monkeypatch.setattr(
        message_detector,
        "analyze_embedded_urls",
        lambda urls: [{
            "url": urls[0],
            "prediction": "UNAVAILABLE",
            "risk_score": None,
            "indicators": ["URL model unavailable"],
            "model_status": "missing",
            "analysis_status": "SUCCESS",
        }],
    )
    try:
        result = message_detector.detect_message(
            "Please review this link: https://example.com/account"
        )
        assert result["prediction"] == "NEEDS REVIEW"
        assert result["risk_score"] >= 0
        assert any("url model unavailable" in indicator.lower() for indicator in result["indicators"])
    finally:
        message_detector._reset_message_model_cache_for_tests()
