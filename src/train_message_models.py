
import json
from pathlib import Path

import joblib
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data" / "message_dataset"
MODEL_DIR = PROJECT_ROOT / "models" / "message_candidates"
REPORT_DIR = PROJECT_ROOT / "reports"

TRAIN_FILE = DATA_DIR / "train.csv"
VALIDATION_FILE = DATA_DIR / "validation.csv"
TEST_FILE = DATA_DIR / "test.csv"

CLASSES = ["safe", "spam", "scam"]


def load_data():
    print("=" * 60)
    print("LOADING MESSAGE DATASETS")
    print("=" * 60)

    train_df = pd.read_csv(TRAIN_FILE)
    validation_df = pd.read_csv(VALIDATION_FILE)
    test_df = pd.read_csv(TEST_FILE)

    X_train = train_df["text"].fillna("").astype(str)
    y_train = train_df["label"].astype(str)

    X_validation = validation_df["text"].fillna("").astype(str)
    y_validation = validation_df["label"].astype(str)

    X_test = test_df["text"].fillna("").astype(str)
    y_test = test_df["label"].astype(str)

    print("Training records:", len(X_train))
    print("Validation records:", len(X_validation))
    print("Test records:", len(X_test))

    return (
        X_train,
        y_train,
        X_validation,
        y_validation,
        X_test,
        y_test
    )


def create_models():

    models = {

        "logistic_regression": Pipeline([
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    strip_accents="unicode",
                    ngram_range=(1, 2),
                    min_df=2,
                    max_features=150000,
                    sublinear_tf=True
                )
            ),
            (
                "classifier",
                LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced",
                    random_state=42
                )
            )
        ]),

        "linear_svm": Pipeline([
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    strip_accents="unicode",
                    ngram_range=(1, 2),
                    min_df=2,
                    max_features=150000,
                    sublinear_tf=True
                )
            ),
            (
                "classifier",
                LinearSVC(
                    class_weight="balanced",
                    random_state=42
                )
            )
        ])

    }

    return models


def evaluate_model(name, model, X_validation, y_validation):

    predictions = model.predict(X_validation)

    accuracy = accuracy_score(y_validation, predictions)

    macro_f1 = f1_score(
        y_validation,
        predictions,
        average="macro"
    )

    weighted_f1 = f1_score(
        y_validation,
        predictions,
        average="weighted"
    )

    report = classification_report(
        y_validation,
        predictions,
        labels=CLASSES,
        output_dict=True,
        zero_division=0
    )

    matrix = confusion_matrix(
        y_validation,
        predictions,
        labels=CLASSES
    )

    print("\n" + "=" * 60)
    print("MODEL:", name.upper())
    print("=" * 60)

    print(f"Accuracy: {accuracy * 100:.2f}%")
    print(f"Macro F1: {macro_f1:.4f}")
    print(f"Weighted F1: {weighted_f1:.4f}")

    print("\nClassification Report:")

    print(
        classification_report(
            y_validation,
            predictions,
            labels=CLASSES,
            zero_division=0
        )
    )

    print("Confusion Matrix:")
    print(matrix)

    return {
        "accuracy": float(accuracy),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
        "classification_report": report,
        "confusion_matrix": matrix.tolist()
    }


def evaluate_test_model(name, model, X_test, y_test):

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    macro_f1 = f1_score(
        y_test,
        predictions,
        average="macro"
    )

    weighted_f1 = f1_score(
        y_test,
        predictions,
        average="weighted"
    )

    report = classification_report(
        y_test,
        predictions,
        labels=CLASSES,
        output_dict=True,
        zero_division=0
    )

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=CLASSES
    )

    print("\n" + "=" * 60)
    print("FINAL TEST EVALUATION")
    print("=" * 60)

    print("Selected model:", name)
    print(f"Test Accuracy: {accuracy * 100:.2f}%")
    print(f"Test Macro F1: {macro_f1:.4f}")
    print(f"Test Weighted F1: {weighted_f1:.4f}")

    print("\nTest Classification Report:")

    print(
        classification_report(
            y_test,
            predictions,
            labels=CLASSES,
            zero_division=0
        )
    )

    print("Test Confusion Matrix:")
    print(matrix)

    return {
        "accuracy": float(accuracy),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
        "classification_report": report,
        "confusion_matrix": matrix.tolist()
    }


def main():

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    (
        X_train,
        y_train,
        X_validation,
        y_validation,
        X_test,
        y_test
    ) = load_data()

    models = create_models()

    results = {}

    print("\n" + "=" * 60)
    print("TRAINING AND VALIDATION")
    print("=" * 60)

    for name, model in models.items():

        print("\nTraining:", name)

        model.fit(X_train, y_train)

        metrics = evaluate_model(
            name,
            model,
            X_validation,
            y_validation
        )

        results[name] = metrics

        model_path = MODEL_DIR / f"{name}.joblib"

        joblib.dump(model, model_path)

        print("\nCandidate model saved:", model_path)

    comparison = {
        name: {
            "accuracy": metrics["accuracy"],
            "macro_f1": metrics["macro_f1"],
            "weighted_f1": metrics["weighted_f1"]
        }
        for name, metrics in results.items()
    }

    best_model_name = max(
        results,
        key=lambda name: results[name]["macro_f1"]
    )

    print("\n" + "=" * 60)
    print("MODEL COMPARISON")
    print("=" * 60)

    for name, metrics in comparison.items():

        print(
            f"{name}: "
            f"Accuracy={metrics['accuracy'] * 100:.2f}%, "
            f"Macro F1={metrics['macro_f1']:.4f}"
        )

    print("\nBest validation candidate:", best_model_name)

    # Evaluate the selected candidate once on the untouched test set.

    best_model = models[best_model_name]

    test_results = evaluate_test_model(
        best_model_name,
        best_model,
        X_test,
        y_test
    )

    output = {
        "dataset": "rasheq/scam-shield-sms",
        "training_records": len(X_train),
        "validation_records": len(X_validation),
        "test_records": len(X_test),
        "classes": CLASSES,
        "comparison": comparison,
        "selected_candidate": best_model_name,
        "selection_metric": "validation_macro_f1",
        "validation_results": results,
        "test_results": test_results
    }

    report_path = REPORT_DIR / "message_model_comparison.json"

    with open(report_path, "w", encoding="utf-8") as file:
        json.dump(output, file, indent=4)

    print("\n" + "=" * 60)
    print("TRAINING AND EVALUATION COMPLETED")
    print("=" * 60)

    print("Selected candidate:", best_model_name)
    print("Comparison report:", report_path)

    print("\nIMPORTANT:")
    print("Candidate models were saved separately.")
    print("No production message model was replaced.")
    print("The test set was used only for final evaluation.")


if __name__ == "__main__":
    main()
