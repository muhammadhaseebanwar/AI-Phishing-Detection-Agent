"""
Step 7a - Email parser.

Reads a raw email (.eml file or bytes) and returns ONE plain dictionary with
everything the later steps need: sender, Reply-To, subject, body text, links
(with the text the reader sees), attachments and the SPF / DKIM / DMARC results.

Uses only the Python standard library. It never opens links or attachments.

Try it from the project root:
    python src\\email_security\\email_parser.py path\\to\\mail.eml

Important about SPF / DKIM / DMARC:
  These results are only trustworthy when they were written by YOUR mail
  provider (Gmail adds an 'Authentication-Results: mx.google.com ...' header).
  We read the TOPMOST such header, because the receiving server adds it last.
"""

import re
import sys
from email import policy
from email.parser import BytesParser
from email.utils import parseaddr
from html.parser import HTMLParser
from pathlib import Path

MAX_BODY_CHARS = 200_000
MAX_LINKS = 200

URL_RE = re.compile(r"(?:https?://|www\.)[^\s<>\"'\)\]]+", re.IGNORECASE)
AUTH_RESULT_RE = {
    "spf": re.compile(r"\bspf=(\w+)", re.IGNORECASE),
    "dkim": re.compile(r"\bdkim=(\w+)", re.IGNORECASE),
    "dmarc": re.compile(r"\bdmarc=(\w+)", re.IGNORECASE),
}
TRAILING_PUNCT = ".,;:!?"


# ------------------------------------------------------------------
# HTML helper: visible text + links with their visible text
# ------------------------------------------------------------------

class _HtmlReader(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.text_parts = []
        self.links = []            # (href, visible_text)
        self._skip = 0
        self._href = None
        self._anchor_text = []

    def handle_starttag(self, tag, attrs):
        tag = tag.lower()
        if tag in ("script", "style"):
            self._skip += 1
        elif tag == "a":
            self._href = dict(attrs).get("href")
            self._anchor_text = []
        elif tag in ("br", "p", "div", "tr", "li"):
            self.text_parts.append("\n")

    def handle_endtag(self, tag):
        tag = tag.lower()
        if tag in ("script", "style") and self._skip:
            self._skip -= 1
        elif tag == "a" and self._href is not None:
            text = " ".join("".join(self._anchor_text).split())
            self.links.append((self._href.strip(), text))
            self._href = None
            self._anchor_text = []

    def handle_data(self, data):
        if self._skip:
            return
        self.text_parts.append(data)
        if self._href is not None:
            self._anchor_text.append(data)


def html_to_text_and_links(html):
    reader = _HtmlReader()
    try:
        reader.feed(html)
        reader.close()
    except Exception:
        pass
    text = "".join(reader.text_parts)
    text = re.sub(r"[ \t\r\f\v]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n\n", text).strip()
    return text, reader.links


# ------------------------------------------------------------------
# small helpers
# ------------------------------------------------------------------

def _part_text(part):
    """Decoded text of a MIME part. Never raises."""
    try:
        return part.get_content()
    except Exception:
        pass
    try:
        payload = part.get_payload(decode=True) or b""
        charset = part.get_content_charset() or "utf-8"
        try:
            return payload.decode(charset, errors="replace")
        except LookupError:
            return payload.decode("utf-8", errors="replace")
    except Exception:
        return ""


def _header(msg, name):
    try:
        value = msg[name]
    except Exception:
        return ""
    return str(value).strip() if value is not None else ""


def _address(header_value):
    name, addr = parseaddr(header_value or "")
    addr = addr.strip().lower()
    domain = addr.rsplit("@", 1)[1] if "@" in addr else ""
    return name.strip(), addr, domain


def _clean_url(url):
    return url.strip().rstrip(TRAILING_PUNCT)


def read_auth_results(msg):
    """Return {'spf','dkim','dmarc','source'}; unknown values are 'missing'."""
    result = {"spf": "missing", "dkim": "missing", "dmarc": "missing", "source": "none"}
    headers = msg.get_all("Authentication-Results") or []
    if headers:
        text = str(headers[0])                      # topmost = added by the last server
        for key, pattern in AUTH_RESULT_RE.items():
            match = pattern.search(text)
            if match:
                result[key] = match.group(1).lower()
        result["source"] = "Authentication-Results"
    if result["spf"] == "missing":
        received = _header(msg, "Received-SPF")
        if received:
            result["spf"] = received.split()[0].lower()
            if result["source"] == "none":
                result["source"] = "Received-SPF"
    return result


def _collect_links(html_links, text_bodies):
    links, seen = [], set()

    def add(url, text, source):
        url = _clean_url(url)
        low = url.lower()
        if not url or low.startswith(("mailto:", "tel:", "#", "javascript:", "cid:")):
            return
        key = (url, text)
        if key in seen or len(links) >= MAX_LINKS:
            return
        seen.add(key)
        links.append({"url": url, "text": text, "source": source})

    for href, text in html_links:
        add(href, text, "html")
    for body in text_bodies:
        for match in URL_RE.findall(body):
            add(match, "", "text")
    return links


# ------------------------------------------------------------------
# main parser
# ------------------------------------------------------------------

def parse_email_bytes(raw):
    """raw: bytes of a full email. Returns a dictionary (see keys below)."""
    msg = BytesParser(policy=policy.default).parsebytes(raw)

    from_name, from_addr, from_domain = _address(_header(msg, "From"))
    _, reply_addr, reply_domain = _address(_header(msg, "Reply-To"))
    _, return_addr, return_domain = _address(_header(msg, "Return-Path"))

    plain_text, html_text, html_links = "", "", []
    try:
        plain_part = msg.get_body(preferencelist=("plain",))
        if plain_part is not None:
            plain_text = str(_part_text(plain_part))
    except Exception:
        pass
    try:
        html_part = msg.get_body(preferencelist=("html",))
        if html_part is not None:
            html_raw = str(_part_text(html_part))
            html_text, html_links = html_to_text_and_links(html_raw)
    except Exception:
        pass

    body = (plain_text.strip() or html_text)[:MAX_BODY_CHARS]

    attachments = []
    for part in msg.walk():
        if part.is_multipart():
            continue
        filename = None
        try:
            filename = part.get_filename()
        except Exception:
            pass
        disposition = (part.get_content_disposition() or "").lower()
        if not filename and disposition != "attachment":
            continue
        try:
            size = len(part.get_payload(decode=True) or b"")
        except Exception:
            size = 0
        attachments.append({
            "filename": str(filename or ""),
            "content_type": part.get_content_type(),
            "size": size,
        })

    links = _collect_links(html_links, [plain_text, html_text])

    return {
        "from_name": from_name,
        "from_address": from_addr,
        "from_domain": from_domain,
        "reply_to_address": reply_addr,
        "reply_to_domain": reply_domain,
        "return_path_address": return_addr,
        "return_path_domain": return_domain,
        "subject": _header(msg, "Subject"),
        "date": _header(msg, "Date"),
        "message_id": _header(msg, "Message-ID"),
        "body": body,
        "has_html": bool(html_text or html_links),
        "links": links,
        "attachments": attachments,
        "auth": read_auth_results(msg),
    }


def parse_eml_file(path):
    return parse_email_bytes(Path(path).read_bytes())


def summary_lines(parsed):
    auth = parsed["auth"]
    lines = [
        "From        : {} <{}>".format(parsed["from_name"], parsed["from_address"]),
        "Reply-To    : {}".format(parsed["reply_to_address"] or "(none)"),
        "Subject     : {}".format(parsed["subject"]),
        "Auth        : spf={} dkim={} dmarc={} (from {})".format(
            auth["spf"], auth["dkim"], auth["dmarc"], auth["source"]),
        "Body chars  : {}".format(len(parsed["body"])),
        "Links       : {}".format(len(parsed["links"])),
    ]
    for link in parsed["links"][:10]:
        shown = " (shown as: {!r})".format(link["text"]) if link["text"] else ""
        lines.append("   - " + link["url"] + shown)
    lines.append("Attachments : {}".format(len(parsed["attachments"])))
    for item in parsed["attachments"]:
        lines.append("   - {} ({}, {} bytes)".format(item["filename"], item["content_type"], item["size"]))
    return lines


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage: python src\\email_security\\email_parser.py path\\to\\mail.eml")
    print("\n".join(summary_lines(parse_eml_file(sys.argv[1]))))