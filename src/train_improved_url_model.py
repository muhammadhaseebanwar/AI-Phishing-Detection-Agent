import json
import sys
import joblib
import pandas as pd
from pathlib import Path
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.feature_extraction import extract_features_from_urls, extract_improved_url_features
TRAIN_FILE = PROJECT_ROOT / "data" / "processed" / "train.csv"
TEST_FILE = PROJECT_ROOT / "data" / "processed" / "test.csv"
BASELINE_PATH = PROJECT_ROOT / "models" / "phishing_model.pkl"
CANDIDATE_PATH = PROJECT_ROOT / "models" / "phishing_model_improved.joblib"
REPORT_PATH = PROJECT_ROOT / "reports" / "url_model_improvement.json"


def metrics(model, X, y):
    predictions = model.predict(X)
    return {
        "accuracy": float(accuracy_score(y, predictions)),
        "macro_f1": float(f1_score(y, predictions, average="macro")),
        "phishing_recall": float(recall_score(y, predictions, pos_label=0)),
        "legitimate_recall": float(recall_score(y, predictions, pos_label=1)),
        "confusion_matrix": confusion_matrix(y, predictions, labels=[0, 1]).tolist(),
    }


def main():
    if not BASELINE_PATH.exists():
        raise FileNotFoundError("Baseline URL model not found: {}".format(BASELINE_PATH))

    train = pd.read_csv(TRAIN_FILE)
    test = pd.read_csv(TEST_FILE)

    baseline = joblib.load(BASELINE_PATH)
    baseline_test_features = extract_features_from_urls(test["url"])
    baseline_metrics = metrics(baseline, baseline_test_features, test["label"])

    candidate = ExtraTreesClassifier(
        n_estimators=300,
        min_samples_leaf=2,
        max_features="sqrt",
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    candidate.fit(
        extract_improved_url_features(train["url"]),
        train["label"],
    )

    candidate_test_metrics = metrics(
        candidate,
        extract_improved_url_features(test["url"]),
        test["label"],
    )

    CANDIDATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(candidate, CANDIDATE_PATH)

    promote = (
        candidate_test_metrics["accuracy"] >= baseline_metrics["accuracy"]
        and candidate_test_metrics["phishing_recall"] >= baseline_metrics["phishing_recall"]
        and candidate_test_metrics["legitimate_recall"] >= baseline_metrics["legitimate_recall"]
    )

    if promote:
        backup_path = BASELINE_PATH.with_suffix(".baseline.pkl")
        joblib.dump(baseline, backup_path)
        joblib.dump(candidate, BASELINE_PATH)

    report = {
        "baseline": baseline_metrics,
        "candidate": candidate_test_metrics,
        "candidate_path": str(CANDIDATE_PATH),
        "promoted": promote,
        "promotion_rule": (
            "candidate accuracy and both class recalls must not be worse"
        ),
    }
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
