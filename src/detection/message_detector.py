
import pickle
import re
from pathlib import Path

import joblib

from src.detection.url_detector import detect_url


# ============================================================
# 1. LOAD TRAINED MACHINE LEARNING MODEL
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "message_candidates"
    / "linear_svm.joblib"
)

message_model = None
_MESSAGE_MODEL_STATUS = "unchecked"
_MESSAGE_MODEL_LOAD_ERROR = None


def _load_message_model():
    """Load and cache the message model only when message ML is requested."""
    global message_model, _MESSAGE_MODEL_STATUS, _MESSAGE_MODEL_LOAD_ERROR

    if _MESSAGE_MODEL_STATUS in ("ready", "missing", "incompatible", "load_error"):
        if _MESSAGE_MODEL_STATUS == "ready":
            return message_model
        return None

    if not MODEL_PATH.exists():
        _MESSAGE_MODEL_STATUS = "missing"
        _MESSAGE_MODEL_LOAD_ERROR = "Message model file is missing: {}".format(MODEL_PATH)
        return None

    try:
        loaded_model = joblib.load(MODEL_PATH)
    except (EOFError, pickle.UnpicklingError, OSError) as error:
        _MESSAGE_MODEL_STATUS = "load_error"
        _MESSAGE_MODEL_LOAD_ERROR = "Message model could not be loaded safely: {}".format(type(error).__name__)
        return None

    classes = getattr(loaded_model, "classes_", None)
    decision_function = getattr(loaded_model, "decision_function", None)
    if classes is None or not callable(decision_function) or set(list(classes)) != {"safe", "spam", "scam"}:
        _MESSAGE_MODEL_STATUS = "incompatible"
        _MESSAGE_MODEL_LOAD_ERROR = "Message model is incompatible with the expected safe/spam/scam classes"
        return None

    message_model = loaded_model
    _MESSAGE_MODEL_STATUS = "ready"
    _MESSAGE_MODEL_LOAD_ERROR = None
    return message_model


def _reset_message_model_cache_for_tests():
    global message_model, _MESSAGE_MODEL_STATUS, _MESSAGE_MODEL_LOAD_ERROR
    message_model = None
    _MESSAGE_MODEL_STATUS = "unchecked"
    _MESSAGE_MODEL_LOAD_ERROR = None


MODEL_CLASSES = ["safe", "spam", "scam"]

UNCERTAINTY_MARGIN_THRESHOLD = 0.5
UNCERTAINTY_HIGH_MARGIN_THRESHOLD = 1.0
STRONG_CATEGORY_SCORE_THRESHOLD = 55

# Operational heuristic weights, not probabilities.
ML_REVIEW_RISK_WEIGHTS = {
    "safe": 0,
    "spam": 30,
    "scam": 55
}
ML_RISK_WEIGHTS = {
    "safe": 0,
    "spam": 40,
    "scam": 70
}


# ============================================================
# 2. SECURITY RULES
# ============================================================

PATTERNS = {

    "PHISHING": [
        (
            r"\b(enter|send|share|provide|submit|reveal|verify|confirm|update)\b.{0,45}\b(password|otp|pin|cvv|verification code|login details|bank details)\b",
            45
        ),
        (
            r"\b(send|share|provide|text|reply with|forward)\b.{0,35}\b(otp|one[- ]time (?:password|code)|verification code|security code|2fa code)\b.{0,35}\b(account|verify|login|code|received|now)\b",
            60
        ),
        (
            r"\b(?:send|share|provide|text|reply with|forward)\b.{0,35}\b(?:verification code|security code|one[- ]time (?:password|code))\b.{0,35}\b(?:me|to me|immediately|now|urgent)\b",
            60
        ),
        (
            r"\b(approve|accept|confirm|deny|respond to)\b.{0,50}\b(mfa|multi[- ]factor authentication|multi factor|2fa|two[- ]factor|login approval|push notification)\b.{0,35}\b(now|immediately|urgent|unexpected|unknown)\b",
            55
        ),
        (
            r"\b(?:scan|open)\b.{0,35}\b(?:qr|qr code)\b.{0,70}\b(?:login|sign[- ]in|authenticate|verify|approval|password|otp|code|now|immediately|urgent)\b",
            55
        ),
        (
            r"\b(wire|transfer|send|deposit)\b.{0,60}\b(funds|money|payment|wire)\b.{0,50}\b(keep (?:this )?confidential|do not (?:call|email)|urgent|ceo|president|owner)\b",
            65
        ),
        (
            r"\b(?:update|change|redirect|replace)\b.{0,50}\b(?:bank account|wire details|payment details|payment instructions)\b.{0,50}\b(?:keep confidential|do not (?:call|email)|urgent|before (?:calling|contacting)|by text|by email|immediately)\b",
            55
        ),
        (
            r"\b(?:update|change|redirect|replace)\b.{0,35}\b(?:wire details|bank details|payment instructions)\b.{0,35}\b(?:confidential|urgent|immediately|do not call|do not email)\b",
            55
        ),
        (
            r"\b(?:changed|new|replacement|updated)\b.{0,40}\b(?:bank account|bank details|payment account|payment instructions)\b.{0,50}\b(?:confidential|urgent|immediately|secret|private)\b.{0,40}\b(?:transfer|wire|payment|deposit|fee)\b",
            65
        ),
        (
            r"\b(account|bank account)\b.{0,40}\b(suspended|blocked|locked|expired)\b",
            25
        ),
        (
            r"\b(click here|open this link|login here)\b",
            15
        ),
        (
            r"\b(verify|confirm|restore|unlock)\b.{0,40}\b(account|identity|login)\b",
            25
        ),
    ],

    "THREAT": [
        (
            r"\b(kill|murder|hurt|harm|attack|shoot|beat)\b.{0,60}\b(you|your|family|relatives|children)\b",
            60
        ),
        (
            r"\b(i will|i am going to|i'm going to)\b.{0,60}\b(kill|hurt|harm|attack|destroy)\b",
            60
        ),
        (
            r"\b(threaten|threatening|death threat)\b",
            40
        ),
        (
            r"\b(your family|your children|your relatives)\b.{0,60}\b(suffer|pay|regret|die)\b",
            50
        ),
    ],

    "EXTORTION": [
        (
            r"\b(pay me|send me|transfer me|give me)\b.{0,60}\b(money|cash|rupees|dollars|bitcoin|payment)\b",
            45
        ),
        (
            r"\b(or else|otherwise|unless you|if you don't|if you do not)\b",
            25
        ),
        (
            r"\b(leak|publish|expose|release|share)\b.{0,60}\b(private|personal|secret|intimate|confidential|photos|pictures|information|data)\b",
            55
        ),
        (
            r"\b(ransom|blackmail|extort|blackmailing)\b",
            65
        ),
        (
            r"\b(transfer|send|pay)\b.{0,50}\b(money|funds|rupees|dollars)\b.{0,50}\b(or else|otherwise|or i will)\b",
            45
        ),
    ],

    "FINANCIAL_SCAM": [
        (
            r"\b(you have won|you are a winner|congratulations.{0,30}won|selected as a winner)\b",
            35
        ),
        (
            r"\b(buy|purchase|get|provide)\b.{0,45}\b(apple|amazon|google|itunes|steam|prepaid)?\s*(gift|prepaid) cards?\b.{0,45}\b(send|text|email|share|codes?|redeem|scratch)\b",
            55
        ),
        (
            r"\b(invoice|payment|bill)\b.{0,50}\b(overdue|unpaid|past due|outstanding)\b.{0,40}\b(pay|wire|transfer|deposit)\b.{0,50}\b(new account|different account|bank details|wire details|changed|redirection|today|now)\b",
            55
        ),
        (
            r"\b(?:invoice|payment|bill)\b.{0,45}\b(?:urgent|immediately|today|now)\b.{0,35}\b(?:new account|changed (?:account|bank|wire)|wire details|bank details|different account)\b",
            55
        ),
        (
            r"\b(lottery|jackpot|free reward|cash reward)\b",
            25
        ),
        (
            r"\b(processing fee|registration fee|claim fee|advance fee)\b",
            40
        ),
        (
            r"\b(claim|receive|collect)\b.{0,50}\b(prize|reward|winnings|lottery money)\b",
            30
        ),
        (
            r"\b(pay|send|transfer)\b.{0,40}\b(fee|deposit|charges)\b.{0,50}\b(prize|reward|lottery|winnings)\b",
            40
        ),
    ],

    "SPAM": [
        (
            r"\b(?:unsubscribe|opt[- ]out|stop2end|reply\s+stop|text\s+stop)\b",
            35
        ),
        (
            r"\b(?:join|subscribe|enroll|register)\b.{0,35}\b(?:vip|premium|channel|plan|giveaway|offer|deals?|subscription|membership)\b",
            55
        ),
        (
            r"\b(?:free|exclusive|limited)\b.{0,45}\b(?:offer|deal|lead|loan|credit|admission|cashback|prize|reward|chip|trades)\b",
            40
        ),
        (
            r"\b(?:free|cheap|lowest|best)\b.{0,35}\b(?:software|software deal|subscription|trial|membership)\b",
            35
        ),
    ]
}


# Context patterns help separate advice and routine administration from a
# demand or attempted redirection. They are used as negative evidence only;
# they do not override an embedded-URL finding or an independent strong rule.
LEGITIMATE_CONTEXT_PATTERNS = {
    "OTP_WARNING": [
        r"\b(?:never|don't|do not|avoid)\b.{0,25}\b(?:share|send|provide|give|disclose)\b.{0,25}\b(?:the )?(?:otp|one[- ]time (?:password|code)|verification code|security code)\b",
        r"\b(?:otp|one[- ]time (?:password|code)|verification code|security code)\b.{0,25}\b(?:do not|never|should not|must not)\b.{0,15}\b(?:share|send|provide|disclose)\b",
        r"\b(?:cybersecurity|security|phishing)\b.{0,35}\b(?:awareness|training|education|warning)\b.{0,60}\b(?:otp|password|passwords|suspicious links?|phishing)\b",
        r"\b(?:warning|teach|training|remind)\b.{0,30}\b(?:students|employees|staff|users)\b.{0,50}\b(?:otp|password|passwords|phishing|suspicious links?)\b",
    ],
    "MFA_SAFE": [
        r"\b(?:approve|accept|confirm)\b.{0,20}\bmfa\b.{0,35}\b(?:only if|only after|if you (?:started|initiated|recognize))\b",
        r"\b(?:never|do not|don't)\b.{0,20}\b(?:approve|accept|confirm)\b.{0,20}\b(?:unexpected|unknown|suspicious)\b.{0,20}\bmfa\b",
        r"\b(?:safe|safe practice|security guidance)\b.{0,35}\b(?:mfa|multi[- ]factor|2fa|two[- ]factor)\b",
    ],
    "QR_SAFE": [
        r"\b(?:never|do not|don't|avoid)\b.{0,20}\b(?:scan|open)\b.{0,20}\b(?:unknown|unexpected|suspicious|random)\b.{0,20}\b(?:qr|qr code)\b",
        r"\b(?:scan|open)\b.{0,20}\b(?:the )?qr(?: code)?\b.{0,35}\b(?:from|through)\b.{0,15}\b(?:trusted|official|known|verified)\b",
        r"\b(?:only|never|do not|don't|avoid)\b.{0,20}\b(?:open|scan)\b.{0,20}\b(?:a )?(?:trusted|official|known|verified|unknown|unexpected|safe)\b.{0,20}\b(?:qr|qr code)\b",
        r"\b(?:qr|qr code)\b.{0,25}\b(?:is|use)\b.{0,20}\b(?:security|safety|verification)\b.{0,20}\b(?:not|without)\b",
        r"\b(?:sign[- ]in|login)\b.{0,30}\b(?:screen|page|instructions)\b.{0,30}\b(?:asks|shows|tells)\b.{0,20}\b(?:you )?(?:scan|open)\b.{0,20}\b(?:qr|qr code)\b",
    ],
    "INVOICE_ROUTINE": [
        r"\b(?:invoice|payment|bill)\b.{0,40}\b(?:reminder|due|payable|thank you|regular|monthly|normal)\b.{0,40}\b(?:by|before|on|no later than)\b",
        r"\b(?:please|kindly)\b.{0,20}\b(?:pay|remit|settle)\b.{0,30}\b(?:invoice|balance|bill|payment)\b.{0,30}\b(?:accounting|portal|official)\b",
        r"\b(?:normal|routine|regular)\b.{0,20}\b(?:invoice|payment|bill)\b.{0,30}\b(?:reminder|update|notification)\b",
    ],
    "GIFT_ROUTINE": [
        r"\b(?:we|our team|the office|team|family)\b.{0,25}\b(?:bought|purchase|purchased|received|using|use)\b.{0,35}\b(?:gift|prepaid|amazon|google|apple|itunes|steam)\b.{0,15}\bcards?\b",
        r"\b(?:gifts?|gift cards?|prepaid cards?)\b.{0,30}\b(?:for|to)\b.{0,20}\b(?:employees|team|family|friends|office|holiday|reward)\b",
    ],
    "BANK_ROUTINE": [
        r"\b(?:bank account|payment instructions|wire details|billing details)\b.{0,40}\b(?:as (?:listed|shown)|on (?:the )?(?:portal|invoice)|from (?:the )?(?:vendor|supplier)|existing|approved|verified)\b",
        r"\b(?:normal|routine|regular|administrative)\b.{0,30}\b(?:bank account|payment|wire|billing)\b.{0,30}\b(?:update|change|verification|review)\b",
    ],
}


def matches_any(message, patterns):
    return any(re.search(pattern, message, re.IGNORECASE) for pattern in patterns)


def has_conflicting_suspicious_context(message):
    """Return True only when legitimate context accompanies a concrete demand."""
    text = message.lower()
    otp_context = matches_any(text, LEGITIMATE_CONTEXT_PATTERNS["OTP_WARNING"])
    mfa_context = matches_any(text, LEGITIMATE_CONTEXT_PATTERNS["MFA_SAFE"])
    qr_context = matches_any(text, LEGITIMATE_CONTEXT_PATTERNS["QR_SAFE"])
    invoice_context = matches_any(text, LEGITIMATE_CONTEXT_PATTERNS["INVOICE_ROUTINE"])
    gift_context = matches_any(text, LEGITIMATE_CONTEXT_PATTERNS["GIFT_ROUTINE"])
    bank_context = matches_any(text, LEGITIMATE_CONTEXT_PATTERNS["BANK_ROUTINE"])

    otp_demand = False
    otp_demand_patterns = [
        r"\b(?:send|share|provide|text|reply with|forward)\b.{0,35}\b(?:otp|one[- ]time (?:password|code)|verification code|security code)\b",
        r"\b(?:send|share|provide)\b.{0,35}\b(?:me|to me)\b.{0,35}\b(?:otp|one[- ]time (?:password|code)|verification code|security code)\b",
    ]
    for sentence in re.split(r"[.!?\n]+", text):
        if matches_any(sentence, LEGITIMATE_CONTEXT_PATTERNS["OTP_WARNING"]):
            continue
        if matches_any(sentence, otp_demand_patterns):
            otp_demand = True
            break
    mfa_demand = matches_any(text, [
        r"\b(?:approve|accept|confirm)\b.{0,35}\b(?:mfa|multi[- ]factor|2fa|two[- ]factor|login approval|push notification)\b.{0,35}\b(?:now|immediately|urgent|unexpected|unknown)\b",
    ])
    qr_demand = matches_any(text, [
        r"\b(?:scan|open)\b.{0,35}\b(?:qr|qr code)\b.{0,35}\b(?:login|sign[- ]in|authenticate|verify|approval|password|otp|code)\b.{0,35}\b(?:now|immediately|urgent|password|otp|code)\b",
    ])
    invoice_redirection = matches_any(text, [
        r"\b(?:new account|different account|changed account|wire details|bank details|changed wire|redirection)\b",
    ]) and matches_any(text, [
        r"\b(?:invoice|payment|bill)\b",
        r"\b(?:pay|wire|transfer|deposit)\b",
    ])
    gift_demand = matches_any(text, [
        r"\b(?:buy|purchase|get|provide)\b.{0,45}\b(?:gift|prepaid|apple|amazon|google|itunes|steam)\b.{0,25}\bcards?\b.{0,45}\b(?:send|share|text|email|provide|codes?|redemption|redeem)\b",
        r"\b(?:send|share|text|email|provide)\b.{0,35}\b(?:gift|prepaid|redemption)\b.{0,25}\b(?:codes?|card numbers?|redemption)\b",
        r"\b(?:send|share|provide|text)\b.{0,50}\b(?:redemption )?(?:codes?|card numbers?)\b",
    ])
    bank_redirection = matches_any(text, [
        r"\b(?:update|change|redirect|replace)\b.{0,40}\b(?:wire details|bank details|payment instructions|bank account)\b",
        r"\b(?:new|changed|different)\b.{0,20}\b(?:wire|bank)\b.{0,20}\b(?:details|account|instructions)\b",
        r"\b(?:fee|tuition|university|school|invoice)\b.{0,60}\b(?:changed|new|replacement)\b.{0,30}\b(?:bank account|bank details|wire details|payment instructions)\b",
        r"\b(?:confidential|secret|keep private)\b.{0,50}\b(?:transfer|wire|payment|deposit)\b",
    ]) and matches_any(text, [
        r"\b(?:confidential|urgent|immediately|do not call|do not email|before calling|new account|changed account)\b",
    ])
    payment_change = matches_any(text, [
        r"\b(?:changed|new|replacement|updated)\b.{0,40}\b(?:bank account|bank details|wire details|payment account|payment instructions)\b",
        r"\b(?:university|tuition|fee|school|invoice)\b.{0,60}\b(?:changed|new|replacement)\b.{0,40}\b(?:account|details|instructions)\b",
    ])
    urgent_confidential_payment = matches_any(text, [
        r"\b(?:confidential|secret|private)\b.{0,50}\b(?:urgent|immediately|today)\b.{0,40}\b(?:transfer|wire|payment|deposit|fee)\b",
        r"\b(?:urgent|immediately|today)\b.{0,50}\b(?:confidential|secret|private)\b.{0,40}\b(?:transfer|wire|payment|deposit|fee)\b",
        r"\b(?:confidentially|privately)\b.{0,40}\b(?:transfer|wire|pay|deposit|send)\b",
        r"\b(?:transfer|wire|pay|deposit|send)\b.{0,40}\b(?:fee|payment|money|funds)\b.{0,40}\b(?:confidentially|privately|confidential|secret)\b",
    ])
    sophisticated_payment_conflict = payment_change and urgent_confidential_payment

    return bool(
        (otp_context and otp_demand)
        or (mfa_context and mfa_demand)
        or (qr_context and qr_demand)
        or (invoice_context and invoice_redirection)
        or (gift_context and gift_demand)
        or (bank_context and bank_redirection)
        or sophisticated_payment_conflict
    )


def has_legitimate_context(message):
    text = message.lower()

    otp_warning = matches_any(text, LEGITIMATE_CONTEXT_PATTERNS["OTP_WARNING"])
    mfa_safe = matches_any(text, LEGITIMATE_CONTEXT_PATTERNS["MFA_SAFE"])
    qr_safe = matches_any(text, LEGITIMATE_CONTEXT_PATTERNS["QR_SAFE"])
    invoice_routine = matches_any(text, LEGITIMATE_CONTEXT_PATTERNS["INVOICE_ROUTINE"])
    gift_routine = matches_any(text, LEGITIMATE_CONTEXT_PATTERNS["GIFT_ROUTINE"])
    bank_routine = matches_any(text, LEGITIMATE_CONTEXT_PATTERNS["BANK_ROUTINE"])

    otp_demand = matches_any(text, [
        r"\b(?:send|share|provide|text|reply with|forward)\b.{0,35}\b(?:otp|one[- ]time (?:password|code)|verification code|security code)\b",
        r"\b(?:share|send|provide|text|reply with|forward)\b.{0,35}\b(?:me|to me)\b.{0,35}\b(?:otp|one[- ]time (?:password|code)|verification code|security code)\b",
    ])
    mfa_demand = matches_any(text, [
        r"\b(?:approve|accept|confirm)\b.{0,35}\b(?:mfa|multi[- ]factor|2fa|two[- ]factor|login approval|push notification)\b.{0,35}\b(?:now|immediately|urgent|unexpected|unknown)\b",
    ])
    qr_demand = matches_any(text, [
        r"\b(?:scan|open)\b.{0,35}\b(?:qr|qr code)\b.{0,35}\b(?:login|sign[- ]in|authenticate|verify|approval)\b.{0,35}\b(?:now|immediately|urgent|password|otp|code)\b",
    ])

    # Routine or safety context remains context even when the same message
    # contains a separate suspicious demand. This allows the caller to classify
    # the conflict as human review instead of choosing either interpretation.
    if (
        otp_warning
        or mfa_safe
        or qr_safe
        or invoice_routine
        or gift_routine
        or bank_routine
    ):
        return True

    return False


# ============================================================
# 3. URL EXTRACTION SETTINGS
# ============================================================

URL_PATTERN = re.compile(
    r"https?://[^\s<>\"']+|www\.[^\s<>\"']+",
    re.IGNORECASE
)

URL_TRAILING_CHARS = ".,!?;:)]}"


# ============================================================
# 4. MACHINE LEARNING CLASSIFICATION
# ============================================================

def classify_message_ml(message):

    active_model = _load_message_model()
    if active_model is None:
        return {
            "prediction": "UNAVAILABLE",
            "decision_scores": {},
            "decision_margin": None,
            "uncertainty_level": "UNKNOWN",
            "requires_review": True,
            "uncertainty_threshold": UNCERTAINTY_MARGIN_THRESHOLD,
            "model_status": _MESSAGE_MODEL_STATUS,
            "model_error": _MESSAGE_MODEL_LOAD_ERROR,
        }

    prediction = active_model.predict([message])[0]

    decision_values = active_model.decision_function([message])[0]

    model_classes = list(active_model.classes_)
    class_decision_scores = {
        label: float(score)
        for label, score in zip(
            model_classes,
            decision_values
        )
    }

    ranked_scores = sorted(
        class_decision_scores.values(),
        reverse=True
    )

    if len(ranked_scores) >= 2:
        decision_margin = ranked_scores[0] - ranked_scores[1]
    else:
        decision_margin = None

    requires_review = (
        decision_margin is None
        or decision_margin < UNCERTAINTY_MARGIN_THRESHOLD
    )

    if decision_margin is None:
        uncertainty_level = "UNKNOWN"
    elif decision_margin < UNCERTAINTY_MARGIN_THRESHOLD:
        uncertainty_level = "LOW"
    elif decision_margin < UNCERTAINTY_HIGH_MARGIN_THRESHOLD:
        uncertainty_level = "MODERATE"
    else:
        uncertainty_level = "HIGH"

    return {
        "prediction": str(prediction),
        "decision_scores": class_decision_scores,
        "decision_margin": (
            round(float(decision_margin), 4)
            if decision_margin is not None
            else None
        ),
        "uncertainty_level": uncertainty_level,
        "requires_review": requires_review,
        "uncertainty_threshold": UNCERTAINTY_MARGIN_THRESHOLD,
        "model_status": "ready",
        "model_error": None,
    }


# ============================================================
# 5. RULE-BASED CATEGORY ANALYSIS
# ============================================================

def calculate_category_scores(message):

    scores = {}
    evidence = {}

    for category, rules in PATTERNS.items():

        score = 0
        matched = []

        for pattern, weight in rules:

            if re.search(pattern, message, re.IGNORECASE):

                score += weight
                matched.append(pattern)

        scores[category] = min(score, 100)
        evidence[category] = matched

    return scores, evidence


# ============================================================
# 6. EXTRACT URLS FROM MESSAGE
# ============================================================

def extract_message_urls(message):

    extracted = URL_PATTERN.findall(message)

    cleaned_urls = []

    for url in extracted:

        url = url.rstrip(URL_TRAILING_CHARS)

        if url and url not in cleaned_urls:
            cleaned_urls.append(url)

    return cleaned_urls


# ============================================================
# 7. ANALYZE EMBEDDED URLS
# ============================================================

def analyze_embedded_urls(urls):

    results = []

    for url in urls:

        try:

            result = detect_url(url)

            results.append({
                "url": result["url"],
                "prediction": result["prediction"],
                "risk_score": result["risk_score"],
                "indicators": result["indicators"],
                "model_status": result.get("model_status", "ready"),
                "analysis_status": "SUCCESS"
            })

        except Exception as error:

            results.append({
                "url": url,
                "prediction": "UNANALYZED",
                "risk_score": None,
                "indicators": [],
                "analysis_status": "FAILED",
                "error": str(error)
            })

    return results


# ============================================================
# 8. MAIN MESSAGE DETECTOR
# ============================================================

def detect_message(message):

    if not isinstance(message, str) or not message.strip():
        raise ValueError("Please enter a valid message.")

    message = message.strip()

    # Machine learning classification
    ml_result = classify_message_ml(message)
    ml_prediction = ml_result["prediction"].lower()
    ml_unavailable = (
        ml_prediction == "unavailable"
        or ml_result.get("model_status") in ("missing", "incompatible", "load_error")
    )

    # Rule-based category analysis
    category_scores, evidence = calculate_category_scores(message)
    legitimate_context = has_legitimate_context(message)
    conflicting_context = has_conflicting_suspicious_context(message)

    # Embedded URL analysis
    urls = extract_message_urls(message)
    greeting_pattern = re.compile(
        r"^(?:hello|hi|hey|good morning|good afternoon|good evening)"
        r"(?:[,\s]+(?:how are you|hope you are (?:well|doing well)))?[.!?]?$",
        re.IGNORECASE,
    )
    routine_greeting = (
        bool(greeting_pattern.fullmatch(message.strip()))
        and not urls
        and not any(category_scores.values())
    )
    url_analysis = analyze_embedded_urls(urls)

    phishing_url_detected = any(
        result["prediction"] == "PHISHING"
        for result in url_analysis
    )

    url_risk_scores = [
        result["risk_score"]
        for result in url_analysis
        if result["risk_score"] is not None
    ]

    maximum_url_risk = max(url_risk_scores, default=0)

    # Category descriptions
    category_descriptions = {

        "PHISHING":
            "Possible credential theft or deceptive account request",

        "THREAT":
            "Threatening language or possible intent to cause harm",

        "EXTORTION":
            "Possible coercion, blackmail or demand under threat",

        "FINANCIAL_SCAM":
            "Possible fraudulent prize or financial offer",

        "SPAM":
            "Possible unsolicited promotional or bulk message",

        "SCAM":
            "Machine learning model identified scam-like content",
    }

    # Identify strong rule-based categories
    active_categories = [
        category
        for category, score in category_scores.items()
        if score >= 40
    ]

    strong_active_categories = [
        category
        for category, score in category_scores.items()
        if score >= STRONG_CATEGORY_SCORE_THRESHOLD
    ]

    if phishing_url_detected and "PHISHING" not in strong_active_categories:
        strong_active_categories.append("PHISHING")
    if phishing_url_detected and "PHISHING" not in active_categories:
        active_categories.append("PHISHING")

    if (
        legitimate_context
        and not conflicting_context
        and not phishing_url_detected
    ):
        active_categories = [
            category
            for category in active_categories
            if category in ("THREAT", "EXTORTION")
        ]

    # Legitimate context is only a weak negative signal. It must never erase
    # independent threat evidence or embedded-URL evidence.
    independent_security_categories = [
        category
        for category in ("THREAT", "EXTORTION")
        if category_scores.get(category, 0) >= 40
    ]

    mixed_context_conflict = bool(
        conflicting_context
        or (
            legitimate_context
            and ml_prediction in ("scam", "spam")
        )
    )

    # Select primary category
    if independent_security_categories:

        primary_category = max(
            independent_security_categories,
            key=lambda category: category_scores.get(category, 0)
        )

    elif phishing_url_detected:

        primary_category = "PHISHING"

    elif ml_unavailable and strong_active_categories:

        primary_category = max(
            strong_active_categories,
            key=lambda category: category_scores.get(category, 0)
        )

    elif ml_unavailable:

        primary_category = "REVIEW"

    elif routine_greeting:

        primary_category = "NONE"

    elif mixed_context_conflict:

        primary_category = "REVIEW"

    elif legitimate_context:

        primary_category = "NONE"

    elif strong_active_categories:

        primary_category = max(
            strong_active_categories,
            key=lambda category: category_scores.get(category, 0)
        )

    elif ml_result["requires_review"]:

        primary_category = "REVIEW"

    elif ml_prediction == "scam":

        primary_category = "SCAM"

    elif ml_prediction == "spam":

        primary_category = "SPAM"

    else:

        primary_category = "NONE"

    # Determine whether human review is necessary
    strong_security_categories = [
        "THREAT",
        "EXTORTION",
        "PHISHING",
        "FINANCIAL_SCAM"
    ]

    strong_security_detection = (
        primary_category in strong_security_categories
    )

    requires_human_review = (
        (
            ml_result["requires_review"]
            or mixed_context_conflict
            or ml_unavailable
        )
        and not strong_security_detection
        and not phishing_url_detected
    )

    # Final prediction
    if independent_security_categories:

        final_prediction = primary_category

    elif phishing_url_detected:

        final_prediction = "PHISHING"

    elif ml_unavailable and strong_security_detection:

        final_prediction = primary_category

    elif ml_unavailable:

        final_prediction = "NEEDS REVIEW"

    elif routine_greeting:

        final_prediction = "LIKELY LEGITIMATE"

    elif mixed_context_conflict:

        final_prediction = "NEEDS REVIEW"

    elif legitimate_context:

        final_prediction = "LIKELY LEGITIMATE"

    elif strong_security_detection:

        final_prediction = primary_category

    elif primary_category == "SPAM":

        final_prediction = "SPAM"

    elif requires_human_review:

        final_prediction = "NEEDS REVIEW"

    elif ml_prediction == "scam":

        final_prediction = "SCAM"

    elif ml_prediction == "spam":

        final_prediction = "SPAM"

    else:

        final_prediction = "LIKELY LEGITIMATE"

    # Operational risk index (not probability)
    independent_rule_risk = max(
        category_scores.get("THREAT", 0),
        category_scores.get("EXTORTION", 0),
    )
    if (
        legitimate_context
        and not conflicting_context
        and independent_rule_risk == 0
    ):
        message_risk_score = 0
    else:
        message_risk_score = max(
            category_scores.values(),
            default=0
        )

    if routine_greeting:
        ml_risk_index = 0
    elif ml_unavailable:
        ml_risk_index = 0
    elif mixed_context_conflict:
        ml_risk_index = 55
    elif legitimate_context:
        ml_risk_index = 0
    else:
        weights = (
            ML_REVIEW_RISK_WEIGHTS
            if ml_result["requires_review"]
            else ML_RISK_WEIGHTS
        )
        ml_risk_index = weights.get(ml_prediction, 0)

    risk_score = max(
        message_risk_score,
        maximum_url_risk,
        ml_risk_index
    )

    # Generate indicators
    indicators = [
        category_descriptions[category]
        for category in active_categories
    ]

    if routine_greeting:
        indicators.append(
            "Routine greeting detected with no URLs or malicious patterns"
        )

    if legitimate_context:
        indicators.append(
            "The wording appears to contain safety guidance or routine administrative context"
        )

    if mixed_context_conflict:
        indicators.append(
            "Legitimate context conflicts with suspicious scam, credential, or payment evidence"
        )

    if ml_unavailable:
        indicators.append(
            "Message ML model is unavailable: {}. ML classification was not performed.".format(
                ml_result.get("model_error") or "the production model could not be loaded"
            )
        )

    if routine_greeting:
        pass
    elif legitimate_context:
        pass
    elif ml_result["requires_review"]:

        indicators.append(
            f"ML leading classification is '{ml_prediction}', "
            "but the raw decision margin is below the uncertainty threshold "
            "(this margin is not a probability)"
        )

    elif ml_prediction == "scam":

        indicators.append(
            "Machine learning classifier identified scam-like content"
        )

    elif ml_prediction == "spam":

        indicators.append(
            "Machine learning classifier identified spam-like content"
        )

    if urls:
        indicators.append(
            "Message contains one or more links"
        )

    if phishing_url_detected:
        indicators.append(
            "Embedded URL classified as phishing by the URL model"
        )

    unavailable_url_analysis = [
        result for result in url_analysis
        if result.get("model_status") in ("missing", "incompatible", "load_error", "unavailable")
    ]
    if unavailable_url_analysis:
        indicators.append(
            "Embedded URL model unavailable; URL evidence was not analyzed"
        )

    if requires_human_review:
        indicators.append(
            "Human verification is required before confirming the classification"
        )

    if not indicators:
        indicators.append(
            "No strong malicious patterns detected"
        )

    # Return complete result
    return {

        "message": message,

        "prediction": final_prediction,

        "risk_score": round(float(risk_score), 2),

        "category": primary_category,

        "categories": active_categories,

        "category_scores": category_scores,

        "message_risk_score": message_risk_score,

        "ml_risk_index": ml_risk_index,

        "url_risk_score": round(float(maximum_url_risk), 2),

        "ml_classification": ml_prediction,

        "ml_decision_scores": ml_result["decision_scores"],

        "ml_decision_margin": ml_result["decision_margin"],

        "ml_uncertainty_level": ml_result["uncertainty_level"],

        "ml_requires_review": ml_result["requires_review"],

        "ml_model_status": ml_result.get("model_status", "ready"),

        "ml_model_error": ml_result.get("model_error"),

        "requires_human_review": requires_human_review,

        "uncertainty_threshold": ml_result["uncertainty_threshold"],

        "review_status": (
            "REQUIRES_REVIEW"
            if requires_human_review
            else "PASSED"
        ),

        "indicators": indicators,

        "evidence": evidence,

        "urls": urls,

        "url_analysis": url_analysis
    }


# ============================================================
# 9. DIRECT TESTING
# ============================================================

if __name__ == "__main__":

    test_messages = [

        "urgent password need, send it",

        "give me your acc password, i am company owner",

        "Your account is blocked. Verify your password immediately.",

        "Congratulations! You have won a lottery. Pay the processing fee.",

        "Pay me 50000 rupees or I will expose your private information.",

        "I will hurt you and your family.",

        "Hello, how are you? I hope you are doing well.",

        "Your package has been delivered. Thank you for shopping."
    ]

    print("\nSMART AI MESSAGE DETECTOR")
    print("=" * 60)

    for test_message in test_messages:

        result = detect_message(test_message)

        print("\n" + "=" * 60)
        print("MESSAGE:", test_message)
        print("PREDICTION:", result["prediction"])
        print("ML CLASSIFICATION:", result["ml_classification"])
        print("ML DECISION SCORES:", result["ml_decision_scores"])
        print("RISK INDEX:", result["risk_score"])
        print("CATEGORY:", result["category"])

        print(
            "DECISION MARGIN:",
            result["ml_decision_margin"]
        )

        print(
            "REVIEW STATUS:",
            result["review_status"]
        )

        print("INDICATORS:")

        for indicator in result["indicators"]:
            print("-", indicator)
