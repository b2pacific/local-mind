"""Gmail API access: OAuth, incremental listing, and RFC822 -> event-row parsing."""
import base64
import email
import email.policy
import email.utils
import json
import re
from html.parser import HTMLParser
from pathlib import Path

from ..config import die

SCOPES = ["https://www.googleapis.com/auth/gmail.readonly"]
BULK_LABELS = {"CATEGORY_PROMOTIONS", "CATEGORY_SOCIAL", "CATEGORY_FORUMS"}
# Local parts no human ever reads mail at. Also handed to Postgres by prefs.py, so it
# stays a plain string: alternation, ?, ^ and (?:) mean the same thing in both engines.
MACHINE_MAILBOX = (
    r"^(?:no[-_.]?reply|do[-_.]?not[-_.]?reply|notifications?|notify|alerts?|mailer|"
    r"bounces?|billing|receipts?|invoices?|payments?|orders?|order[-_.]\w+|"
    r"shipping|shipment|delivery|tracking|accounts?|security|verify|verification|"
    r"otp|statements?|rewards?|support|updates?|news(?:letter)?s?)@")
NOREPLY_RE = re.compile(MACHINE_MAILBOX, re.I)


def _google():
    try:
        from google.auth.transport.requests import Request
        from google.oauth2.credentials import Credentials
        from google_auth_oauthlib.flow import InstalledAppFlow
        from googleapiclient.discovery import build
    except ImportError:
        die("Google client libraries are missing. Run: pip install -r requirements.txt")
    return Request, Credentials, InstalledAppFlow, build


def service(cfg, interactive=False):
    """Return an authenticated Gmail client, running the OAuth flow if needed."""
    Request, Credentials, InstalledAppFlow, build = _google()
    token_path = Path(cfg["gmail_token"])
    creds = None
    if token_path.exists():
        creds = Credentials.from_authorized_user_file(str(token_path), SCOPES)
    if creds and creds.expired and creds.refresh_token:
        try:
            creds.refresh(Request())
        except Exception as e:                              # noqa: BLE001
            # Refresh tokens for an app in "Testing" status expire after 7 days.
            if not interactive:
                die("the stored Gmail token is no longer valid (%s).\n"
                    "  Re-authorize with: python -m agent gmail-auth\n"
                    "  If this keeps happening weekly, the OAuth consent screen is in\n"
                    "  Testing status, which expires refresh tokens after 7 days." % e)
            print("stored token could not be refreshed (%s); re-authorizing" % e)
            creds = None
    if not creds or not creds.valid:
        if not interactive:
            die("not authorized yet. Run: python -m agent gmail-auth")
        secrets = Path(cfg["gmail_credentials"])
        if not secrets.exists():
            die("%s not found.\n"
                "  Google Cloud console -> APIs & Services -> Credentials ->\n"
                "  Create OAuth client ID -> Desktop app -> download JSON here.\n"
                "  Enable the Gmail API for the project first." % secrets)
        creds = InstalledAppFlow.from_client_secrets_file(
            str(secrets), SCOPES).run_local_server(port=0)
    token_path.parent.mkdir(parents=True, exist_ok=True)
    token_path.write_text(creds.to_json(), encoding="utf-8")
    return build("gmail", "v1", credentials=creds, cache_discovery=False)


def my_address(svc):
    return svc.users().getProfile(userId="me").execute()["emailAddress"].lower()


def query(cfg, days=None):
    """Build the Gmail search string. `days` wins over the gmail_since config key."""
    q = (cfg.get("gmail_query") or "").strip()
    if days:
        q = (q + " newer_than:%dd" % int(days)).strip()
    elif cfg.get("gmail_since"):
        q = (q + " after:" + cfg["gmail_since"].replace("-", "/")).strip()
    return q


def list_ids(svc, q, include_spam_trash=False):
    """All message ids matching q, newest first."""
    token, out = None, []
    while True:
        resp = svc.users().messages().list(
            userId="me", q=q or None, maxResults=500, pageToken=token,
            includeSpamTrash=include_spam_trash).execute()
        out.extend(m["id"] for m in resp.get("messages", []))
        token = resp.get("nextPageToken")
        if not token:
            return out


# What I did to a message, asked as a search rather than inferred. The keys are the
# signal names that reach event_signals; this layer takes no view of what they mean.
# Each value is a Gmail query, so adding a signal is adding a line, not a rule.
STATE_QUERIES = {
    "trashed":  "in:trash",
    "spammed":  "in:spam",
    "starred":  "is:starred",
    "archived": "-in:inbox -in:trash -in:spam -in:sent -in:drafts",
    "opened":   "is:read -in:sent -in:drafts",
}


def observe_states(svc, cfg, only=None):
    """Current state of the mailbox, as {signal: set(message id)}.

    Retroactive and idempotent: it reports where every message sits right now, so a
    message trashed months ago is seen on the next pass. `gmail_query`/`gmail_since`
    are applied so this never looks outside the window being archived.
    """
    window = query(cfg)
    out = {}
    for signal, q in STATE_QUERIES.items():
        if only and signal not in only:
            continue
        full = (q + " " + window).strip() if window else q
        out[signal] = set(list_ids(svc, full, include_spam_trash=True))
    return out


def deletions_since(svc, start_history_id):
    """Ids deleted outright since a checkpoint, or None if the checkpoint is too old.

    A message emptied from the trash is gone from every search, so absence is the only
    evidence left; the history feed is the one place it is still reported.
    """
    from googleapiclient.errors import HttpError
    token, ids = None, set()
    try:
        while True:
            resp = svc.users().history().list(
                userId="me", startHistoryId=start_history_id,
                historyTypes=["messageDeleted"], pageToken=token).execute()
            for h in resp.get("history", []):
                for gone in h.get("messagesDeleted", []):
                    ids.add(gone["message"]["id"])
            token = resp.get("nextPageToken")
            if not token:
                return sorted(ids)
    except HttpError as e:
        if e.resp.status == 404:
            return None
        raise


def history_since(svc, start_history_id):
    """Ids added since start_history_id, or None if that checkpoint is too old."""
    from googleapiclient.errors import HttpError
    token, ids = None, set()
    latest = start_history_id
    try:
        while True:
            resp = svc.users().history().list(
                userId="me", startHistoryId=start_history_id,
                historyTypes=["messageAdded", "labelAdded"],
                pageToken=token).execute()
            for h in resp.get("history", []):
                latest = max(latest, int(h.get("id", 0)))
                for added in h.get("messagesAdded", []):
                    ids.add(added["message"]["id"])
                # A draft that is sent may keep its id, and drafts are not archived.
                for moved in h.get("labelsAdded", []):
                    if "SENT" in (moved.get("labelIds") or []):
                        ids.add(moved["message"]["id"])
            token = resp.get("nextPageToken")
            if not token:
                return sorted(ids), max(int(resp.get("historyId", latest)), latest)
    except HttpError as e:
        if e.resp.status == 404:
            return None, None          # checkpoint expired; caller does a full list
        raise


def matching(svc, ids, q, since=None):
    """The ids that the configured search would have returned.

    The history feed takes no query, so without this a narrowed archive narrows only
    its first sync. `since` is epoch seconds and only bounds the listing.
    """
    if not q or not ids:
        return ids
    if since:
        q = "(%s) after:%d" % (q, int(since) - 2 * 86400)
    wanted = set(list_ids(svc, q, include_spam_trash=True))
    return [i for i in ids if i in wanted]


def current_history_id(svc):
    return int(svc.users().getProfile(userId="me").execute()["historyId"])


def fetch(svc, ids, batch_size=50):
    """Yield raw Gmail Message resources for ids, in batches."""
    from googleapiclient.errors import HttpError

    def missed(exc):
        # Deleted since it was listed, as every autosaved draft is. That is an answer,
        # not a failure: asking again will never find it.
        return not (isinstance(exc, HttpError) and int(exc.resp.status) in (404, 410))

    for start in range(0, len(ids), batch_size):
        window = ids[start:start + batch_size]
        got, failed = [], []

        def collect(_rid, response, exc, got=got, failed=failed):
            if exc is not None:
                if missed(exc):
                    failed.append(exc)
            else:
                got.append(response)

        batch = svc.new_batch_http_request(callback=collect)
        for mid in window:
            batch.add(svc.users().messages().get(userId="me", id=mid, format="raw"))
        try:
            batch.execute()
        except HttpError:
            # Fall back to one-at-a-time so a single bad message can't stall the batch.
            got, failed = [], []
            for mid in window:
                try:
                    got.append(svc.users().messages().get(
                        userId="me", id=mid, format="raw").execute())
                except HttpError as e:
                    if missed(e):
                        failed.append(e)
        yield got, failed


class _Stripper(HTMLParser):
    SKIP = {"script", "style", "head"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts, self.skip = [], 0

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self.skip += 1
        elif tag in ("p", "div", "br", "tr", "li", "h1", "h2", "h3"):
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in self.SKIP and self.skip:
            self.skip -= 1

    def handle_data(self, data):
        if not self.skip:
            self.parts.append(data)


def html_to_text(html):
    s = _Stripper()
    try:
        s.feed(html)
        s.close()
    except Exception:                                       # noqa: BLE001
        return re.sub(r"<[^>]+>", " ", html)
    return "".join(s.parts)


QUOTE_START = re.compile(
    r"^(?:On\s.{10,200}\swrote:\s*$|-{2,}\s*(?:Original Message|Forwarded message)"
    r"|_{10,}$|From:\s.+\sSent:\s)", re.M | re.I)
SIG_SPLIT = re.compile(r"^-- $", re.M)


def clean_body(text):
    """Drop quoted replies and signatures so chunks hold only the new content."""
    m = QUOTE_START.search(text)
    if m and m.start() > 0:
        text = text[:m.start()]
    text = SIG_SPLIT.split(text, 1)[0]
    lines = [ln for ln in text.splitlines() if not ln.lstrip().startswith(">")]
    text = "\n".join(lines)
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _body_text(msg):
    try:
        part = msg.get_body(preferencelist=("plain", "html"))
    except Exception:                                       # noqa: BLE001
        part = None
    if part is None:
        return ""
    try:
        content = part.get_content()
    except Exception:                                       # noqa: BLE001
        payload = part.get_payload(decode=True) or b""
        content = payload.decode(part.get_content_charset() or "utf-8", "replace")
    if part.get_content_type() == "text/html":
        content = html_to_text(content)
    return content


def _addrs(msg, header):
    out = []
    for name, addr in email.utils.getaddresses(msg.get_all(header, [])):
        if addr:
            out.append((name.strip(), addr.strip().lower()))
    return out


def classify(msg, labels):
    if BULK_LABELS & set(labels):
        return "bulk"
    if msg.get("List-Unsubscribe") or msg.get("List-Id"):
        return "bulk"
    if (msg.get("Precedence") or "").lower() in ("bulk", "list", "junk"):
        return "bulk"
    sender = (_addrs(msg, "From") or [("", "")])[0][1]
    if "CATEGORY_UPDATES" in labels or (sender and NOREPLY_RE.match(sender)):
        return "transactional"
    return "human"


def parse_message(raw_msg, my_emails):
    """Gmail Message resource -> dict shaped for the events table, or None to skip."""
    raw = base64.urlsafe_b64decode(raw_msg["raw"].encode("ascii"))
    msg = email.message_from_bytes(raw, policy=email.policy.default)
    labels = raw_msg.get("labelIds", []) or []

    frm = _addrs(msg, "From")
    sender_name, sender = frm[0] if frm else ("", "")
    to = _addrs(msg, "To") + _addrs(msg, "Cc")

    ts = None
    if msg.get("Date"):
        try:
            ts = email.utils.parsedate_to_datetime(msg["Date"])
        except (TypeError, ValueError):
            ts = None
    if ts is None:
        from datetime import datetime, timezone
        ts = datetime.fromtimestamp(int(raw_msg["internalDate"]) / 1000, timezone.utc)
    if ts.tzinfo is None:
        from datetime import timezone
        ts = ts.replace(tzinfo=timezone.utc)

    body = clean_body(_body_text(msg))
    subject = (msg.get("Subject") or "").strip()
    return {
        "source": "gmail",
        "external_id": raw_msg["id"],
        "ts": ts,
        "thread_id": raw_msg.get("threadId"),
        "sender": sender,
        "recipients": [a for _, a in to],
        "subject": subject,
        "text": (subject + "\n\n" + body).strip() if subject else body,
        "kind": classify(msg, labels),
        "from_me": "SENT" in labels or (sender in my_emails),
        "raw": json.dumps({
            "labels": labels,
            "snippet": raw_msg.get("snippet", ""),
            "size": raw_msg.get("sizeEstimate"),
            "message_id": msg.get("Message-ID"),
            "in_reply_to": msg.get("In-Reply-To"),
            "sender_name": sender_name,
            "to": [{"name": n, "addr": a} for n, a in to],
        }),
    }
