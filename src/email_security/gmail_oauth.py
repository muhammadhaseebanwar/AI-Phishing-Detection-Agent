"""
Gmail read-only OAuth integration.

This module only requests gmail.readonly scope. It can authenticate, list
messages and download raw RFC 2822 message bytes for the existing parser.
It never drafts, sends, deletes or modifies Gmail messages.
"""

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CREDENTIALS = PROJECT_ROOT / "data" / "gmail_credentials.json"
DEFAULT_TOKEN = PROJECT_ROOT / "data" / "gmail_token.json"
READONLY_SCOPE = "https://www.googleapis.com/auth/gmail.readonly"


def dependency_status():
    try:
        import google.auth  # noqa: F401
        from google_auth_oauthlib.flow import InstalledAppFlow  # noqa: F401
        from googleapiclient.discovery import build  # noqa: F401
    except Exception as error:
        return {
            "available": False,
            "error": "{}: {}".format(type(error).__name__, error),
        }
    return {"available": True, "error": None}


def authenticate(credentials_path=None, token_path=None, open_browser=True):
    dependencies = dependency_status()
    if not dependencies["available"]:
        return {
            "status": "unavailable",
            "reason": "missing_dependencies",
            "error": dependencies["error"],
            "service": None,
            "creds": None,
        }

    credentials_path = Path(credentials_path or DEFAULT_CREDENTIALS)
    token_path = Path(token_path or DEFAULT_TOKEN)

    if not credentials_path.exists():
        return {
            "status": "missing_credentials",
            "reason": "missing_client_credentials",
            "error": "OAuth client file not found: {}".format(credentials_path),
            "service": None,
            "creds": None,
        }

    try:
        from google.auth.transport.requests import Request
        from google.oauth2.credentials import Credentials
        from google_auth_oauthlib.flow import InstalledAppFlow
        from googleapiclient.discovery import build

        creds = None
        if token_path.exists():
            creds = Credentials.from_authorized_user_file(str(token_path), [READONLY_SCOPE])

        if creds is None or not creds.valid:
            if creds is not None and creds.expired and creds.refresh_token:
                creds.refresh(Request())
            else:
                flow = InstalledAppFlow.from_client_secrets_file(
                    str(credentials_path),
                    [READONLY_SCOPE],
                )
                creds = flow.run_local_server(
                    port=0,
                    open_browser=bool(open_browser),
                    authorization_prompt_message="Sign in to Gmail for read-only analysis:",
                    success_message="Gmail read-only sign-in complete. You may close this browser tab.",
                )

            token_path.parent.mkdir(parents=True, exist_ok=True)
            token_path.write_text(creds.to_json(), encoding="utf-8")

        service = build("gmail", "v1", credentials=creds, cache_discovery=False)
        return {
            "status": "connected",
            "reason": "gmail_readonly_connected",
            "error": None,
            "service": service,
            "creds": creds,
            "token_path": str(token_path),
        }
    except Exception as error:
        return {
            "status": "error",
            "reason": "oauth_error",
            "error": "{}: {}".format(type(error).__name__, error),
            "service": None,
            "creds": None,
        }


def list_message_ids(service, max_results=20, query=""):
    if service is None:
        raise TypeError("Gmail service is required.")
    response = service.users().messages().list(
        userId="me",
        maxResults=max(1, min(int(max_results), 500)),
        q=str(query or ""),
    ).execute()
    return [item["id"] for item in response.get("messages", [])]


def fetch_raw_message(service, message_id):
    if service is None:
        raise TypeError("Gmail service is required.")
    if not isinstance(message_id, str) or not message_id.strip():
        raise ValueError("Gmail message id is required.")
    import base64

    message = service.users().messages().get(
        userId="me",
        id=message_id,
        format="raw",
    ).execute()

    encoded = message.get("raw")
    if not encoded:
        raise ValueError("Gmail returned no raw MIME content for this message.")

    return base64.urlsafe_b64decode(encoded.encode("ascii") + b"=" * (-len(encoded) % 4))
