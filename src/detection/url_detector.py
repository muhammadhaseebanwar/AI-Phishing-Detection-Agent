
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

import joblib
from src.feature_extraction import extract_features_from_urls, extract_improved_url_features


MODEL_PATH = PROJECT_ROOT / "models" / "phishing_model.pkl"

model = joblib.load(MODEL_PATH)


def detect_url(url):

    if not isinstance(url, str) or not url.strip():
        raise ValueError("Please enter a valid URL.")

    url = url.strip()

    if "://" not in url:
        url = "https://" + url

    if getattr(model, "n_features_in_", len(extract_features_from_urls([url]).columns)) > len(extract_features_from_urls([url]).columns):
        features = extract_improved_url_features([url])
    else:
        features = extract_features_from_urls([url])
    feature_data = features.iloc[0]

    prediction = int(model.predict(features)[0])
    probabilities = model.predict_proba(features)[0]

    phishing_index = list(model.classes_).index(0)
    risk_score = float(probabilities[phishing_index]) * 100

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

    return {
        "url": url,
        "prediction": result,
        "risk_score": round(risk_score, 2),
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
