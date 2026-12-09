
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

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Trained message model not found: {MODEL_PATH}"
    )

message_model = joblib.load(MODEL_PATH)

MODEL_CLASSES = list(message_model.classes_)

UNCERTAINTY_MARGIN_THRESHOLD = 0.5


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
    ]
}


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

    prediction = message_model.predict([message])[0]

    decision_values = message_model.decision_function([message])[0]

    class_decision_scores = {
        label: float(score)
        for label, score in zip(
            MODEL_CLASSES,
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

    return {
        "prediction": str(prediction),
        "decision_scores": class_decision_scores,
        "decision_margin": (
            round(float(decision_margin), 4)
            if decision_margin is not None
            else None
        ),
        "requires_review": requires_review,
        "uncertainty_threshold": UNCERTAINTY_MARGIN_THRESHOLD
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

    # Rule-based category analysis
    category_scores, evidence = calculate_category_scores(message)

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

        "SCAM":
            "Machine learning model identified scam-like content",

        "SPAM":
            "Machine learning model identified spam-like content"
    }

    # Identify strong rule-based categories
    active_categories = [
        category
        for category, score in category_scores.items()
        if score >= 40
    ]

    if phishing_url_detected and "PHISHING" not in active_categories:
        active_categories.append("PHISHING")

    # Select primary category
    if routine_greeting:

        primary_category = "NONE"

    elif active_categories:

        primary_category = max(
            active_categories,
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
        ml_result["requires_review"]
        and not strong_security_detection
    )

    # Final prediction
    if routine_greeting:

        final_prediction = "LIKELY LEGITIMATE"

    elif strong_security_detection:

        final_prediction = primary_category

    elif requires_human_review:

        final_prediction = "NEEDS REVIEW"

    elif ml_prediction == "scam":

        final_prediction = "SCAM"

    elif ml_prediction == "spam":

        final_prediction = "SPAM"

    else:

        final_prediction = "LIKELY LEGITIMATE"

    # Operational risk index (not probability)
    message_risk_score = max(
        category_scores.values(),
        default=0
    )

    ml_risk_weights = {
        "safe": 0,
        "spam": 40,
        "scam": 70
    }

    if routine_greeting:
        ml_risk_index = 0
    else:
        ml_risk_index = (
            0
            if requires_human_review
            else ml_risk_weights.get(ml_prediction, 0)
        )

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

    if routine_greeting:
        pass
    elif ml_result["requires_review"]:

        indicators.append(
            f"ML leading classification is '{ml_prediction}', "
            "but the decision margin is too low for a reliable decision"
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

        "ml_requires_review": ml_result["requires_review"],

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
