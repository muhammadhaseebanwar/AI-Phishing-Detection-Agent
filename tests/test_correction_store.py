import csv
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.learning import correction_store as cs


def test_record_and_load_pending_correction():
    with tempfile.TemporaryDirectory() as directory:
        store = Path(directory) / "corrections.json"
        record = cs.record_correction(
            "Hello, this is a legitimate email.",
            "email",
            "NEEDS REVIEW",
            "YES",
            evidence={"user": "confirmed legitimate"},
            store_path=store,
            original_risk_score=72.5,
        )
        assert record["status"] == "pending"
        assert record["original_risk_score"] == 72.5
        assert record["created_at"]
        assert cs.stats(store)["pending"] == 1
        rows = cs.load(store)
        assert rows[0]["corrected_label"] == "YES"


def test_duplicate_correction_updates_instead_of_duplicate():
    with tempfile.TemporaryDirectory() as directory:
        store = Path(directory) / "corrections.json"
        cs.record_correction("hello", "message", "safe", "NO", store_path=store)
        cs.record_correction("HELLO", "message", "spam", "REVIEW", store_path=store)
        assert len(cs.load(store)) == 1
        assert cs.load(store)[0]["corrected_label"] == "REVIEW"


def test_approval_required_before_export():
    with tempfile.TemporaryDirectory() as directory:
        store = Path(directory) / "corrections.json"
        output = Path(directory) / "approved.csv"
        record = cs.record_correction(
            "Pay me now",
            "message",
            "safe",
            "NO",
            store_path=store,
            original_risk_score=88.2,
        )

        assert cs.export_approved_csv(output, store) == 0
        cs.set_status(record["id"], "approved", store, approved_by="test")
        assert cs.export_approved_csv(output, store) == 1

        with output.open("r", encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.reader(handle))
        assert rows[0] == [
            "input_type",
            "input",
            "corrected_label",
            "original_prediction",
            "original_risk_score",
            "approved_at",
        ]
        assert rows[1][0:5] == ["message", "Pay me now", "NO", "safe", "88.2"]


def test_invalid_correction_label_is_rejected():
    try:
        cs.record_correction("text", "email", "LEGITIMATE", "MAYBE")
    except ValueError:
        return
    raise AssertionError("invalid correction label was accepted")


if __name__ == "__main__":
    tests = [(name, fn) for name, fn in sorted(globals().items()) if name.startswith("test_") and callable(fn)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print("PASS", name)
        except Exception as error:
            failed += 1
            print("FAIL", name, "->", type(error).__name__, error)
    raise SystemExit(1 if failed else 0)
