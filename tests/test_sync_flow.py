"""Sync control flow: full backfill, --limit resumability, and incremental history.

    python tests/test_sync_flow.py

Drives the real gmail.py / ingest.py code against a fake that mimics the slice of the
Gmail API the pipeline uses, so the logic that decides *what to fetch* and *when to
advance the checkpoint* is tested without a mailbox. Needs Postgres; no model.
"""
import base64
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent import db, ingest                               # noqa: E402
from agent.sources import gmail                            # noqa: E402
from agent.config import load                              # noqa: E402

ME = "me@example.com"
fails = []


def check(name, got, want):
    ok = want(got) if callable(want) else got == want
    print("  %-46s %s  (%r)" % (name, "ok " if ok else "FAIL", got))
    if not ok:
        fails.append(name)


def msg(mid, subject):
    raw = ("From: Someone <someone@example.com>\nTo: %s\nSubject: %s\n"
           "Date: Mon, 3 Mar 2025 10:02:11 +0530\n"
           "Content-Type: text/plain; charset=utf-8\n\nBody of %s\n"
           % (ME, subject, subject))
    return {"id": mid, "threadId": "t-" + mid, "labelIds": ["INBOX"],
            "snippet": subject, "sizeEstimate": len(raw), "internalDate": "1741000331000",
            "raw": base64.urlsafe_b64encode(raw.encode()).decode("ascii")}


class _Req:
    def __init__(self, fn, tag=None):
        self._fn, self.tag = fn, tag

    def execute(self):
        return self._fn()


class _Resp(dict):
    """Stands in for httplib2.Response, which HttpError inspects on construction."""

    def __init__(self, status, reason="Not Found"):
        super().__init__(status=status)
        self.status, self.reason = status, reason


class _Batch:
    def __init__(self, svc, callback):
        self.svc, self.callback, self.reqs = svc, callback, []

    def add(self, req):
        self.reqs.append(req)

    def execute(self):
        for req in self.reqs:
            self.callback(None, req.execute(), None)


class _Messages:
    def __init__(self, svc):
        self.svc = svc

    def list(self, userId, q=None, maxResults=None, pageToken=None,
             includeSpamTrash=None):
        self.svc.queries.append(q)
        return _Req(lambda: {"messages": [{"id": i} for i in self.svc.order]})

    def get(self, userId, id, format=None):
        self.svc.fetched.append(id)
        return _Req(lambda: self.svc.msgs[id], tag=id)


class _History:
    def __init__(self, svc):
        self.svc = svc

    def list(self, userId, startHistoryId=None, historyTypes=None, pageToken=None):
        def run():
            if self.svc.added is None:
                from googleapiclient.errors import HttpError
                raise HttpError(_Resp(404), b"startHistoryId is too old")
            return {"historyId": str(self.svc.history_id),
                    "history": [{"id": str(self.svc.history_id),
                                 "messagesAdded": [{"message": {"id": i}}
                                                   for i in self.svc.added]}]}
        return _Req(run)


class FakeGmail:
    """Just enough of the Gmail API for list / history / batch-get."""

    def __init__(self, messages, history_id=1000):
        self.msgs = {m["id"]: m for m in messages}
        self.order = [m["id"] for m in messages]       # newest first, as Gmail lists
        self.history_id = history_id
        self.added = []                                # ids for the history branch
        self.queries, self.fetched = [], []

    def users(self):
        return self

    def getProfile(self, userId):
        return _Req(lambda: {"emailAddress": ME, "historyId": str(self.history_id)})

    def messages(self):
        return _Messages(self)

    def history(self):
        return _History(self)

    def new_batch_http_request(self, callback):
        return _Batch(self, callback)


def checkpoint(conn):
    return (db.get_state(conn, "gmail") or {}).get("history_id")


def main():
    cfg = load()
    cfg["my_emails"] = [ME]
    base = cfg["db_url"].rsplit("/", 1)[0]
    cfg["db_url"] = base + "/personal_agent_synctest"

    admin = db.connect({**cfg, "db_url": base + "/postgres"})
    with admin.cursor() as cur:
        cur.execute("DROP DATABASE IF EXISTS personal_agent_synctest WITH (FORCE)")
        cur.execute("CREATE DATABASE personal_agent_synctest")
    admin.close()

    fake = FakeGmail([msg("m%d" % i, "Message %d" % i) for i in range(5)])
    gmail.service = lambda _cfg, interactive=False: fake      # inject the fake

    conn = db.connect(cfg)
    try:
        db.init_schema(cfg, conn)

        # --- the query builder -------------------------------------------------
        check("days wins over gmail_since",
              gmail.query({"gmail_query": "", "gmail_since": "2023-01-01"}, days=7),
              "newer_than:7d")
        check("gmail_since becomes after:",
              gmail.query({"gmail_query": "", "gmail_since": "2023-01-01"}),
              "after:2023/01/01")
        check("gmail_query is preserved",
              gmail.query({"gmail_query": "-in:spam", "gmail_since": ""}, days=30),
              "-in:spam newer_than:30d")
        check("no window means no query",
              gmail.query({"gmail_query": "", "gmail_since": ""}), "")

        # --- first sync, limited: must NOT advance the checkpoint --------------
        check("first sync with --limit 2 ingests 2",
              ingest.gmail_sync(cfg, conn, limit=2, days=30), 2)
        check("--days reached the Gmail query",
              fake.queries[-1], "newer_than:30d")
        check("checkpoint withheld while mail is unfetched", checkpoint(conn), None)

        # --- resuming picks up where it left off ------------------------------
        check("re-run with --limit 2 ingests the next 2",
              ingest.gmail_sync(cfg, conn, limit=2), 2)
        check("checkpoint still withheld", checkpoint(conn), None)
        check("no message fetched twice", len(set(fake.fetched)), len(fake.fetched))

        # --- finishing the backfill advances the checkpoint -------------------
        check("final run ingests the remainder", ingest.gmail_sync(cfg, conn), 1)
        check("checkpoint set once the backfill completed", checkpoint(conn), 1000)
        check("whole mailbox in the event log",
              db.scalar(conn, "SELECT count(*) FROM events WHERE source = 'gmail'"), 5)

        # --- incremental: only the new message is fetched ---------------------
        fake.msgs["m9"] = msg("m9", "Brand new")
        fake.order.insert(0, "m9")
        fake.added = ["m9"]
        fake.history_id = 1500
        before = len(fake.fetched)
        check("incremental sync ingests only the new mail",
              ingest.gmail_sync(cfg, conn), 1)
        check("incremental fetched exactly one message",
              len(fake.fetched) - before, 1)
        check("checkpoint advanced", checkpoint(conn), 1500)

        # --- an expired checkpoint falls back to a full list ------------------
        fake.added = None                      # history() now raises 404
        check("expired checkpoint re-lists without duplicating",
              ingest.gmail_sync(cfg, conn), 0)
        check("event log unchanged by the re-list",
              db.scalar(conn, "SELECT count(*) FROM events WHERE source = 'gmail'"), 6)
        check("re-list is idempotent on (source, external_id)", db.scalar(
            conn, "SELECT count(DISTINCT external_id) FROM events "
                  "WHERE source = 'gmail'"), 6)
    finally:
        conn.close()
        admin = db.connect({**cfg, "db_url": base + "/postgres"})
        with admin.cursor() as cur:
            cur.execute("DROP DATABASE IF EXISTS personal_agent_synctest WITH (FORCE)")
        admin.close()

    print("\n%s" % ("FAILED: " + ", ".join(fails) if fails else "all checks passed"))
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
