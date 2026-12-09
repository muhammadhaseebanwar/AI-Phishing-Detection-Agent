"""
Shared text cleaning for the email module.

The SAME function is used when training the model and when analysing a live
email (Gmail), so training and real use always see text in the same format.

Why this exists (found in Step 3):
  The raw datasets contain "fingerprints" - years, names and website names that
  identify the dataset, not the email type. A model that learns them looks
  accurate but fails on real mail. This module removes those clues.
"""

import re
from email.header import decode_header, make_header

CLEANING_VERSION = "v4"
MAX_BODY_CHARS = 5000

# Words that identify a dataset or its owner, not phishing / spam / legit.
# Found in Step 3 (Part C). Extend this list if a new fingerprint word appears.
BLOCKED_TOKENS = [
    "enron", "vince", "louise", "hpl", "ect",      # Enron company / employees
    "jose", "monkey",                              # Nazario corpus owner / website
    "opensuse", "perl",                            # mailing lists in SpamAssassin
    "utf",                                         # encoding leftovers
    # added after Step 4 (Part C still showed them):
    "kaminski", "tony", "gas",                     # Enron employee / Enron business
    "org",                                         # left over from monkey.org
    # added after Step 5 (Part C still showed them):
    "houston", "energy", "python",                 # Enron business / a mailing list
]

URL_RE = re.compile(r"(?:https?://|ftp://|www\.)\S+", re.IGNORECASE)
EMAIL_RE = re.compile(r"[\w.+\-]+@[\w\-]+(?:\.[\w\-]+)+")
NUMBER_RE = re.compile(r"\d+(?:[.,:/\-]\d+)*")
ANGLE_ID_RE = re.compile(r"<[^<>\s]+@[^<>\s]+>")
MIME_WORD_RE = re.compile(r"=\?[^?\s]+\?[bBqQ]\?[^?\s]*\?=")
HEADER_LINE_RE = re.compile(
    r"^[ \t]*(?:from|to|cc|bcc|date|sent|subject|message-id|received|return-path|"
    r"delivered-to|reply-to|in-reply-to|references|mime-version|content-[\w\-]+|"
    r"x-[\w\-]+|list-[\w\-]+|user-agent|errors-to|precedence|sender)[ \t]*:.*$",
    re.IGNORECASE | re.MULTILINE,
)
BLOCKED_RE = re.compile(r"\b(?:" + "|".join(BLOCKED_TOKENS) + r")\b", re.IGNORECASE)
SPACE_RE = re.compile(r"\s+")


def decode_mime_words(text):
    """'=?UTF-8?B?...?=' -> readable text (falls back to removing it)."""
    if "=?" not in text:
        return text
    try:
        return str(make_header(decode_header(text)))
    except Exception:
        return MIME_WORD_RE.sub(" ", text)


def _mask(text):
    text = URL_RE.sub(" urltoken ", text)
    text = ANGLE_ID_RE.sub(" ", text)
    text = EMAIL_RE.sub(" emailtoken ", text)
    text = NUMBER_RE.sub(" numtoken ", text)
    text = BLOCKED_RE.sub(" ", text)
    return SPACE_RE.sub(" ", text).strip()


def clean_email_text(subject, body):
    """Return one cleaned string made from subject + body (used by the text model)."""
    subject = decode_mime_words(str(subject or ""))
    body = str(body or "")[:MAX_BODY_CHARS]
    body = HEADER_LINE_RE.sub(" ", body)
    return "subject: " + _mask(subject) + " . " + _mask(body)