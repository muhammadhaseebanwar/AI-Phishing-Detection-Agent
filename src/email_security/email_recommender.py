"""
Email reply recommender.

This is a decision-layer policy over email_detector labels. It is intentionally
separate from model training and evidence detection so reply advice stays easy
to inspect and test.

Policy:
  LEGITIMATE  -> YES
  PHISHING    -> NO
  SPAM        -> NO
  NEEDS REVIEW -> REVIEW
"""

YES = "YES"
NO = "NO"
REVIEW = "REVIEW"

VALID_LABELS = {"LEGITIMATE", "PHISHING", "SPAM", "NEEDS REVIEW"}


def recommend_email(detection):
    """
    Return a reply recommendation for one email_detector result.

    Returns:
      {
        "decision": "YES" | "NO" | "REVIEW",
        "reason": short machine-readable reason,
        "message": plain-English explanation,
        "source_label": original email detector label,
      }
    """
    if not isinstance(detection, dict):
        raise TypeError("Email detection result must be a dictionary.")

    label = detection.get("label")
    if not isinstance(label, str) or label not in VALID_LABELS:
        return {
            "decision": REVIEW,
            "reason": "invalid_or_missing_detector_label",
            "message": "The email detector did not provide a valid label, so this email requires review.",
            "source_label": label,
        }

    if label == "LEGITIMATE":
        return {
            "decision": YES,
            "reason": "detector_legitimate",
            "message": "The email detector classified this email as legitimate.",
            "source_label": label,
        }

    if label == "PHISHING":
        return {
            "decision": NO,
            "reason": "detector_phishing",
            "message": "Do not reply. The email detector classified this email as phishing.",
            "source_label": label,
        }

    if label == "SPAM":
        return {
            "decision": NO,
            "reason": "detector_spam",
            "message": "Do not reply. The email detector classified this email as spam.",
            "source_label": label,
        }

    return {
        "decision": REVIEW,
        "reason": str(detection.get("reason") or "human_review_required"),
        "message": "This email requires human review before replying.",
        "source_label": label,
    }
