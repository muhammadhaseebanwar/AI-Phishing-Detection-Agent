import json
import joblib
import pandas as pd
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "message_dataset"
MODEL_DIR = PROJECT_ROOT / "models" / "message_candidates"
REPORT_PATH = PROJECT_ROOT / "reports" / "message_model_improvement.json"
BASELINE_PATH = MODEL_DIR / "linear_svm.joblib"
CANDIDATE_PATH = MODEL_DIR / "improved_linear_svm.joblib"


def load_split(name):
    df = pd.read_csv(DATA_DIR / "{}.csv".format(name))
    return df["text"].fillna("").astype(str), df["label"].astype(str)


def create_model(C):
    features = FeatureUnion([
        ("word", TfidfVectorizer(
            lowercase=True,
            strip_accents="unicode",
            ngram_range=(1, 2),
            min_df=2,
            max_features=150000,
            sublinear_tf=True,
        )),
        ("char", TfidfVectorizer(
            analyzer="char",
            ngram_range=(3, 5),
            min_df=2,
            max_features=100000,
            sublinear_tf=True,
        )),
    ])
    return Pipeline([
        ("features", features),
        ("classifier", LinearSVC(C=C, class_weight="balanced", random_state=42)),
    ])


def metrics(model, X, y):
    predictions = model.predict(X)
    return {
        "accuracy": float(accuracy_score(y, predictions)),
        "macro_f1": float(f1_score(y, predictions, average="macro")),
        "weighted_f1": float(f1_score(y, predictions, average="weighted")),
        "confusion_matrix": confusion_matrix(
            y,
            predictions,
            labels=["safe", "spam", "scam"],
        ).tolist(),
    }


def main():
    if not BASELINE_PATH.exists():
        raise FileNotFoundError("Baseline message model not found: {}".format(BASELINE_PATH))

    X_train, y_train = load_split("train")
    X_validation, y_validation = load_split("validation")
    X_test, y_test = load_split("test")

    baseline = joblib.load(BASELINE_PATH)
    baseline_validation = metrics(baseline, X_validation, y_validation)
    baseline_test = metrics(baseline, X_test, y_test)

    candidates = {}
    trained = {}
    for C in (0.5, 1.0, 2.0):
        model = create_model(C)
        model.fit(X_train, y_train)
        validation_metrics = metrics(model, X_validation, y_validation)
        candidates[C] = validation_metrics
        trained[C] = model

    best_C = max(candidates, key=lambda C: candidates[C]["macro_f1"])
    candidate = trained[best_C]
    candidate_test = metrics(candidate, X_test, y_test)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(candidate, CANDIDATE_PATH)

    promote = (
        candidates[best_C]["macro_f1"] >= baseline_validation["macro_f1"]
        and candidate_test["macro_f1"] >= baseline_test["macro_f1"]
        and candidate_test["accuracy"] >= baseline_test["accuracy"]
    )

    smoke_samples = [
        "Hello, how are you?",
        "Your package has been delivered. Thank you.",
        "URGENT: verify your password now",
    ]
    baseline_smoke_predictions = baseline.predict(smoke_samples).tolist()
    candidate_smoke_predictions = candidate.predict(smoke_samples).tolist()
    smoke_unchanged = baseline_smoke_predictions == candidate_smoke_predictions
    promote = promote and smoke_unchanged

    if promote:
        backup_path = BASELINE_PATH.with_suffix(".baseline.joblib")
        joblib.dump(baseline, backup_path)
        joblib.dump(candidate, BASELINE_PATH)

    report = {
        "baseline_validation": baseline_validation,
        "baseline_test": baseline_test,
        "candidate_validation": candidates[best_C],
        "candidate_test": candidate_test,
        "selected_C": best_C,
        "candidate_path": str(CANDIDATE_PATH),
        "promoted": promote,
        "promotion_rule": (
            "validation/test macro-F1 and test accuracy must not be worse, "
            "and focused smoke predictions must match the baseline"
        ),
        "smoke_samples": smoke_samples,
        "baseline_smoke_predictions": baseline_smoke_predictions,
        "candidate_smoke_predictions": candidate_smoke_predictions,
    }
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
