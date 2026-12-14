"""
Step 8 - Email detector.

Combines THREE independent signals into one decision:
    1. the calibrated text model   (models/email_text_v4.joblib, from train_v4.py)
    2. the evidence rules          (email_evidence.py: sender, links, attachments, SPF/DKIM/DMARC)
    3. the URL model               (src/detection/url_detector.py, one check per link; weak signal)

Output label: LEGITIMATE | SPAM | PHISHING | NEEDS REVIEW

Safety rules (the order below is the order the code checks them):
    1. Strong deception evidence (fake sender name, look-alike domain, lying link, raw-IP link,
       '@' trick, executable attachment)
         - text model says LEGITIMATE -> NEEDS REVIEW  (the signals disagree: a human decides)
         - otherwise                  -> PHISHING
    2. Text model says PHISHING                         -> PHISHING
    3. Failed SPF / DKIM / DMARC (no deception found)
         - text model says SPAM       -> SPAM
         - otherwise                  -> NEEDS REVIEW  (forwarded or misconfigured mail also fails)
    4. Text model says SPAM                             -> SPAM
    5. Text model says LEGITIMATE
         - any MEDIUM evidence, or the URL model flags a link -> NEEDS REVIEW
         - otherwise                                           -> LEGITIMATE
    6. Text model says NEEDS REVIEW                     -> NEEDS REVIEW  (never upgraded here)

Why rule 6: your own Step 6 test showed a text-only 'probably legitimate' is not safe enough
on a new kind of mail (the unseen-source test failed on Enron). We have no labeled real-world
data yet to prove that clean headers make it safe, so we do NOT invent that rule.

This file does NOT decide whether to reply. That is the next step (recommender).

Run from the project root:
    python src\\email_security\\email_detector.py path\\to\\mail.eml
    python src\\email_security\\email_detector.py --folder path\\to\\folder_with_eml_files
"""

import pickle
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib                                                      # noqa: E402
import numpy as np                                                 # noqa: E402

from src.email_security import email_evidence, email_parser        # noqa: E402
from src.email_security import text_model as tm                    # noqa: E402
from src.email_security.text_cleaning import clean_email_text, CLEANING_VERSION   # noqa: E402
from src.email_security.email_recommender import recommend_email   # noqa: E402

MODEL_PATH = PROJECT_ROOT / "models" / "email_text_v4.joblib"
MAX_URLS = 10
MIN_BODY_CHARS = 10          # same minimum the dataset builder used

# Evidence ids that are independent proof of deception (not just a failed check).
STRONG_DECEPTION_IDS = {
    "display_name_spoof", "lookalike_sender_domain", "link_lookalike",
    "link_text_mismatch", "link_at_trick", "link_ip",
    "attachment_double_ext", "attachment_dangerous",
}

TEXT_REASON_TEXT = {
    "text_model_unavailable": "The email text model is unavailable; no text-based ML label was produced.",
    "phishing_confident": "The text model is confident this reads like phishing.",
    "possible_phishing": "The text model sees some phishing-like wording (not confident).",
    "legitimate_confident": "The text model is very confident the wording looks like normal mail.",
    "probably_legitimate": "The wording looks normal, but the text model is not sure enough to approve it alone.",
    "spam_confident": "The text model is confident this reads like spam.",
    "low_confidence": "The text model is not sure what this email is.",
    "empty_body": "The email has too little text to analyse.",
}

_ARTIFACT_CACHE = {}


class EmailModelUnavailableError(ValueError):
    pass


# ------------------------------------------------------------------
# model loading
# ------------------------------------------------------------------

def load_artifact(path=None):
    """Load and validate the saved text model. Cached after the first call."""
    path = Path(path or MODEL_PATH)
    if str(path) in _ARTIFACT_CACHE:
        return _ARTIFACT_CACHE[str(path)]
    if not path.exists():
        raise FileNotFoundError(
            "Email model not found: {}\nRun: python src\\email_security\\train_v4.py".format(path))
    try:
        artifact = joblib.load(path)
    except (EOFError, pickle.UnpicklingError, OSError) as error:
        raise EmailModelUnavailableError(
            "Email text model could not be loaded safely: {}".format(type(error).__name__)
        ) from error
    validate_artifact(artifact)
    _ARTIFACT_CACHE[str(path)] = artifact
    return artifact


def validate_artifact(artifact):
    for key in ("model", "thresholds", "classes"):
        if key not in artifact:
            raise EmailModelUnavailableError(
                "Email model file is missing '{}'. Re-run train_v4.py.".format(key)
            )
    if list(artifact["classes"]) != list(tm.CLASSES):
        raise EmailModelUnavailableError(
            "Email model classes {} do not match {}.".format(artifact["classes"], tm.CLASSES)
        )
    for key in ("PHISHING", "PHISH_REVIEW_FLOOR", "LEGITIMATE", "SPAM"):
        if key not in artifact["thresholds"]:
            raise EmailModelUnavailableError(
                "Email model thresholds are missing '{}'.".format(key)
            )
    version = artifact.get("cleaning_version")
    if version is not None and version != CLEANING_VERSION:
        raise EmailModelUnavailableError(
            "Model was trained with text cleaning '{}' but the code now uses '{}'. "
            "Re-run train_v4.py so training and use match.".format(version, CLEANING_VERSION))


# ------------------------------------------------------------------
# text model
# ------------------------------------------------------------------

def classify_text(parsed, artifact):
    body = parsed["body"] or ""
    if len(body.strip()) < MIN_BODY_CHARS:
        return {"label": tm.NEEDS_REVIEW, "reason": "empty_body",
                "probabilities": None}
    text = clean_email_text(parsed["subject"], body)
    proba = tm.predict_proba(artifact, [text])
    labels, reasons = tm.decide_batch(proba, artifact["thresholds"])
    return {
        "label": str(labels[0]),
        "reason": str(reasons[0]),
        "probabilities": {c: round(float(p), 4) for c, p in zip(tm.CLASSES, proba[0])},
    }


# ------------------------------------------------------------------
# URL model (weak signal, optional)
# ------------------------------------------------------------------

def _default_url_checker():
    try:
        from src.detection.url_detector import detect_url
        return detect_url
    except Exception:                                   # model missing, import error, ...
        return None


def check_urls(links, url_checker):
    """Run the URL model on up to MAX_URLS unique links. Never raises."""
    results, seen = [], set()
    if url_checker is None:
        return results, "unavailable"
    for link in links:
        url = link["url"]
        if url in seen:
            continue
        seen.add(url)
        if len(results) >= MAX_URLS:
            break
        try:
            r = url_checker(url)
            results.append({"url": url, "prediction": r.get("prediction"),
                            "risk_score": r.get("risk_score"), "status": "OK"})
        except Exception as error:                      # noqa: BLE001
            results.append({"url": url, "prediction": None, "risk_score": None,
                            "status": "FAILED: {}".format(error)})
    return results, "ok"


# ------------------------------------------------------------------
# fusion rules
# ------------------------------------------------------------------

def fuse(text_label, text_reason, evidence, url_flagged):
    """Returns (label, reason). See the rule list at the top of this file."""
    findings = evidence["findings"]
    strong = [f for f in findings if f["severity"] == "HIGH" and f["id"] in STRONG_DECEPTION_IDS]
    other_high = [f for f in findings if f["severity"] == "HIGH" and f["id"] not in STRONG_DECEPTION_IDS]
    has_medium = evidence["medium"] > 0

    if strong:
        if text_label == "LEGITIMATE":
            return tm.NEEDS_REVIEW, "conflict_text_legit_but_deceptive_evidence"
        if text_label == "PHISHING":
            return "PHISHING", "text_and_evidence_agree"
        return "PHISHING", "deceptive_evidence"
    if text_label == "PHISHING":
        return "PHISHING", "text_phishing"
    if other_high:
        if text_label == "SPAM":
            return "SPAM", "text_spam_and_authentication_failed"
        return tm.NEEDS_REVIEW, "authentication_failed"
    if text_label == "SPAM":
        return "SPAM", "text_spam"
    if text_label == "LEGITIMATE":
        if has_medium or url_flagged:
            return tm.NEEDS_REVIEW, "evidence_caution"
        return "LEGITIMATE", "text_legitimate_no_warnings"
    return tm.NEEDS_REVIEW, "text_" + text_reason


# ------------------------------------------------------------------
# public functions
# ------------------------------------------------------------------

def detect_email(parsed, known_contacts=None, artifact=None, url_checker="default"):
    """
    parsed: dictionary from email_parser.
    artifact: loaded model (default: load models/email_text_v4.joblib).
    url_checker: function(url) -> dict, None to skip, or 'default' for the project URL detector.
    """
    text_model_unavailable = False
    text_model_error = None
    try:
        artifact = artifact or load_artifact()
    except (FileNotFoundError, EmailModelUnavailableError) as error:
        artifact = None
        text_model_unavailable = True
        text_model_error = str(error)

    if url_checker == "default":
        url_checker = _default_url_checker()

    if text_model_unavailable:
        text = {
            "label": tm.NEEDS_REVIEW,
            "reason": "text_model_unavailable",
            "probabilities": None,
        }
    else:
        text = classify_text(parsed, artifact)
    evidence = email_evidence.analyze_evidence(parsed, known_contacts)
    url_results, url_status = check_urls(parsed["links"], url_checker)
    flagged = [r for r in url_results if r["prediction"] == "PHISHING"]

    label, reason = fuse(text["label"], text["reason"], evidence, bool(flagged))

    if text_model_unavailable:
        label = tm.NEEDS_REVIEW
        reason = "text_model_unavailable"

    indicators = []
    indicators.append(TEXT_REASON_TEXT.get(text["reason"], text["reason"]))
    for finding in evidence["findings"]:
        if finding["severity"] in ("HIGH", "MEDIUM", "LOW", "POSITIVE"):
            indicators.append("[{}] {}".format(finding["severity"], finding["message"]))
    for r in flagged:
        indicators.append("[MEDIUM] The URL model flagged this link: {} (a weak signal).".format(r["url"]))
    if text_model_unavailable:
        indicators.append(
            "[HIGH] Email text model unavailable: {} No text-based ML label was produced.".format(
                text_model_error or "the production model could not be loaded"
            )
        )
    unavailable_url_results = [
        r for r in url_results
        if r["prediction"] in ("UNAVAILABLE", "UNANALYZED")
    ]
    if unavailable_url_results:
        indicators.append(
            "[LOW] The URL model was unavailable for {} link(s); URL evidence was not scored.".format(
                len(unavailable_url_results)
            )
        )
    if url_status == "unavailable" and parsed["links"]:
        indicators.append("[LOW] The URL model was not available, so links were not scored.")

    result = {
        "label": label,
        "reason": reason,
        "needs_human_review": label == tm.NEEDS_REVIEW,
        "text_label": text["label"],
        "text_reason": text["reason"],
        "text_probabilities": text["probabilities"],
        "text_model_status": "unavailable" if text_model_unavailable else "ready",
        "text_model_error": text_model_error,
        "evidence": evidence,
        "url_analysis": url_results,
        "url_model_status": url_status,
        "indicators": indicators,
        "from_name": parsed["from_name"],
        "from_address": parsed["from_address"],
        "subject": parsed["subject"],
    }
    result["reply_recommendation"] = recommend_email(result)
    return result


def detect_email_bytes(raw, **kwargs):
    return detect_email(email_parser.parse_email_bytes(raw), **kwargs)


def detect_email_file(path, **kwargs):
    return detect_email(email_parser.parse_eml_file(path), **kwargs)


# ------------------------------------------------------------------
# command line
# ------------------------------------------------------------------

def _print_result(result):
    print("From    : {} <{}>".format(result["from_name"], result["from_address"]))
    print("Subject : {}".format(result["subject"]))
    print("\nFINAL LABEL : {}   (reason: {})".format(result["label"], result["reason"]))
    recommendation = result["reply_recommendation"]
    print("Reply recommendation: {}   ({})".format(
        recommendation["decision"], recommendation["reason"]))
    print("Text model  : {}  probabilities={}".format(result["text_label"], result["text_probabilities"]))
    print("Evidence    : {}".format(result["evidence"]["verdict"]))
    print("URL model   : {} ({} link(s) checked)".format(result["url_model_status"], len(result["url_analysis"])))
    print("\nIndicators:")
    for line in result["indicators"]:
        print("  - " + line)


def main(argv):
    if len(argv) == 3 and argv[1] == "--folder":
        folder = Path(argv[2])
        files = sorted(folder.glob("*.eml"))
        if not files:
            sys.exit("No .eml files found in {}".format(folder))
        artifact = load_artifact()
        url_checker = _default_url_checker()
        print("{:<42}{:<14}{:<14}{}".format("file", "FINAL", "text model", "evidence"))
        counts = {}
        for path in files:
            try:
                r = detect_email_file(path, artifact=artifact, url_checker=url_checker)
            except Exception as error:                  # noqa: BLE001
                print("{:<42}ERROR {}".format(path.name[:40], error))
                continue
            counts[r["label"]] = counts.get(r["label"], 0) + 1
            print("{:<42}{:<14}{:<14}{}".format(path.name[:40], r["label"], r["text_label"], r["evidence"]["verdict"]))
        print("\nTotals:", counts)
        return
    if len(argv) != 2:
        sys.exit("Usage: python src\\email_security\\email_detector.py path\\to\\mail.eml\n"
                 "   or: python src\\email_security\\email_detector.py --folder path\\to\\folder")
    _print_result(detect_email_file(argv[1]))
    print("\nNote: this is a detection label, not advice on replying. The reply recommender is the next step.")


if __name__ == "__main__":
    main(sys.argv)