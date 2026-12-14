"""
Controlled correction queue.

Corrections are stored only after explicit user action. They remain PENDING
until a maintainer approves them. This module never retrains or replaces a
model automatically.
"""

import csv
import hashlib
import json
import threading
from datetime import datetime, timezone
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_STORE = PROJECT_ROOT / "data" / "corrections.json"
VALID_CORRECTIONS = {
    "YES", "NO", "REVIEW",
    "LEGITIMATE", "SPAM", "PHISHING", "NEEDS REVIEW",
    "safe", "spam", "scam",
}
_LOCK = threading.Lock()


def now_iso():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def load(store_path=None):
    path = Path(store_path or DEFAULT_STORE)
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except (OSError, json.JSONDecodeError):
        return []


def save(records, store_path=None):
    path = Path(store_path or DEFAULT_STORE)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def record_correction(input_text, input_type, original_prediction, corrected_label,
                      evidence=None, store_path=None, original_risk_score=None):
    if not isinstance(input_text, str) or not input_text.strip():
        raise ValueError("Corrected input text is required.")
    if not isinstance(input_type, str) or not input_type.strip():
        raise ValueError("Input type is required.")
    if corrected_label not in VALID_CORRECTIONS:
        raise ValueError("Unsupported corrected label: {}".format(corrected_label))

    normalized = " ".join(input_text.strip().lower().split())
    fingerprint = hashlib.sha256(normalized.encode("utf-8")).hexdigest()

    record = {
        "id": fingerprint,
        "created_at": now_iso(),
        "status": "pending",
        "input_type": input_type,
        "input": input_text.strip(),
        "original_prediction": original_prediction,
        "original_risk_score": original_risk_score,
        "corrected_label": corrected_label,
        "evidence": evidence or {},
        "approved_at": None,
        "approved_by": None,
    }

    with _LOCK:
        records = load(store_path)
        existing = next((row for row in records if row.get("id") == fingerprint), None)
        if existing is not None:
            existing["status"] = "pending"
            existing["original_prediction"] = original_prediction
            existing["original_risk_score"] = original_risk_score
            existing["corrected_label"] = corrected_label
            existing["evidence"] = evidence or {}
            existing["updated_at"] = now_iso()
        else:
            records.insert(0, record)
        save(records, store_path)
        return existing or record


def set_status(correction_id, status, store_path=None, approved_by=None):
    if status not in {"approved", "rejected", "pending"}:
        raise ValueError("Unsupported correction status.")

    with _LOCK:
        records = load(store_path)
        record = next((row for row in records if row.get("id") == correction_id), None)
        if record is None:
            return None
        record["status"] = status
        record["updated_at"] = now_iso()
        if status == "approved":
            record["approved_at"] = now_iso()
            record["approved_by"] = approved_by
        else:
            record["approved_at"] = None
            record["approved_by"] = None
        save(records, store_path)
        return record


def stats(store_path=None):
    records = load(store_path)
    result = {"pending": 0, "approved": 0, "rejected": 0, "total": len(records)}
    for record in records:
        status = record.get("status")
        if status in result:
            result[status] += 1
    return result


def export_approved_csv(output_path, store_path=None):
    records = [row for row in load(store_path) if row.get("status") == "approved"]
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "input_type",
            "input",
            "corrected_label",
            "original_prediction",
            "original_risk_score",
            "approved_at",
        ])
        for row in records:
            writer.writerow([
                row.get("input_type"),
                row.get("input"),
                row.get("corrected_label"),
                row.get("original_prediction"),
                row.get("original_risk_score"),
                row.get("approved_at"),
            ])
    return len(records)
