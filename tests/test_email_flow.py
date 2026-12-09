"""Gmail ingest -> identity -> index -> retrieval, on synthetic but realistic mail.

    python tests/test_email_flow.py

Exercises every step the real pipeline takes after the Gmail API hands over a message,
so it covers everything except the OAuth call and the network fetch. Uses a throwaway
database and real embeddings from the configured model; falls back to mock embeddings
with --mock. The grounded-answer step runs only if the chat model is installed.
"""
import base64
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent import db, identity, index, ingest, reason, retrieve   # noqa: E402
from agent.sources import gmail                            # noqa: E402
from agent.config import load                              # noqa: E402

ME = "me@example.com"
fails = []


def check(name, got, want):
    ok = want(got) if callable(want) else got == want
    print("  %-40s %s  (%r)" % (name, "ok " if ok else "FAIL", got))
    if not ok:
        fails.append(name)


def message(mid, thread, labels, headers, body):
    raw = "".join("%s: %s\n" % kv for kv in headers.items()) + "\n" + body
    return {"id": mid, "threadId": thread, "labelIds": labels,
            "snippet": body[:60], "sizeEstimate": len(raw),
            "internalDate": "1741000331000",
            "raw": base64.urlsafe_b64encode(raw.encode("utf-8")).decode("ascii")}


MAIL = [
    message("e1", "t-price", ["INBOX"], {
        "From": "Rahul Sharma <rahul.s@gmail.com>",
        "To": "%s" % ME, "Subject": "Pricing for Q3",
        "Date": "Mon, 3 Mar 2025 10:02:11 +0530",
        "Content-Type": "text/plain; charset=utf-8",
    }, "I think we hold the enterprise tier at 40k per year.\n"
       "Dropping to 30k signals panic to the people already paying full price.\n"),
    message("e2", "t-price", ["SENT"], {
        "From": "Alex <%s>" % ME, "To": "rahul.s@gmail.com",
        "Subject": "Re: Pricing for Q3",
        "Date": "Mon, 3 Mar 2025 12:40:00 +0530",
        "Content-Type": "text/plain; charset=utf-8",
    }, "Agreed, 40k it is. Let us revisit in September once we have ten logos.\n\n"
       "On Mon, 3 Mar 2025 at 10:02, Rahul Sharma <rahul.s@gmail.com> wrote:\n"
       "> I think we hold the enterprise tier at 40k per year.\n"),
    message("e3", "t-inv", ["INBOX"], {
        "From": "Nina Costa <nina@northwind.io>",
        "To": "%s, rahul.s@gmail.com" % ME, "Subject": "Investor update draft",
        "Date": "Tue, 11 Mar 2025 09:15:00 +0530",
        "Content-Type": "text/plain; charset=utf-8",
    }, "Draft attached in spirit. The hiring plan says two engineers in April.\n"
       "I would also mention the Lisbon office move.\n"),
    message("e4", "t-stripe", ["INBOX", "CATEGORY_UPDATES"], {
        "From": "Stripe <no-reply@stripe.com>", "To": ME,
        "Subject": "Your invoice 4412 is paid",
        "Date": "Wed, 12 Mar 2025 02:00:00 +0530",
        "Content-Type": "text/plain; charset=utf-8",
    }, "Invoice 4412 for INR 12,400 was paid on 12 March for the Northwind "
       "subscription.\n"),
    message("e5", "t-promo", ["INBOX", "CATEGORY_PROMOTIONS"], {
        "From": "Deals <deals@shopping.example>", "To": ME,
        "Subject": "50% off absolutely everything",
        "List-Unsubscribe": "<https://shopping.example/u>",
        "Date": "Wed, 12 Mar 2025 06:00:00 +0530",
        "Content-Type": "text/html; charset=utf-8",
    }, "<html><body><h1>Mega sale</h1><p>Enterprise pricing never beaten</p>"
       "</body></html>"),
]


def main():
    cfg = load()
    if "--mock" in sys.argv:
        cfg["backend"] = "mock"
    cfg["my_emails"] = [ME]
    cfg["index_sources"] = ["gmail"]
    base = cfg["db_url"].rsplit("/", 1)[0]
    cfg["db_url"] = base + "/personal_agent_mailtest"

    admin = db.connect({**cfg, "db_url": base + "/postgres"})
    with admin.cursor() as cur:
        cur.execute("DROP DATABASE IF EXISTS personal_agent_mailtest WITH (FORCE)")
        cur.execute("CREATE DATABASE personal_agent_mailtest")
    admin.close()

    conn = db.connect(cfg)
    try:
        db.init_schema(cfg, conn)

        rows = [gmail.parse_message(m, {ME}) for m in MAIL]
        check("mail ingested", ingest.insert_many(conn, rows), 5)
        check("re-ingest is idempotent", ingest.insert_many(conn, rows), 0)
        check("classified human", db.scalar(
            conn, "SELECT count(*) FROM events WHERE kind = 'human'"), 3)
        check("classified transactional", db.scalar(
            conn, "SELECT count(*) FROM events WHERE kind = 'transactional'"), 1)
        check("classified bulk", db.scalar(
            conn, "SELECT count(*) FROM events WHERE kind = 'bulk'"), 1)
        check("my own mail flagged from_me", db.scalar(
            conn, "SELECT count(*) FROM events WHERE from_me"), 1)
        check("quoted reply stripped", db.scalar(
            conn, "SELECT text NOT LIKE '%%I think we hold%%' FROM events "
                  "WHERE external_id = 'e2'"), True)
        check("thread grouping kept", db.scalar(
            conn, "SELECT count(*) FROM events WHERE thread_id = 't-price'"), 2)

        identity.run(cfg, conn)
        check("entity per correspondent", db.scalar(
            conn, "SELECT count(*) FROM entities WHERE NOT is_me"), lambda n: n >= 3)
        check("me resolved from my address", db.scalar(
            conn, "SELECT count(*) FROM entities WHERE is_me"), 1)
        check("display name beats raw address", db.scalar(
            conn, "SELECT display_name FROM entities e JOIN identifiers i "
                  "ON i.entity_id = e.id WHERE i.value = 'rahul.s@gmail.com'"),
              "Rahul Sharma")
        check("recipients linked too", db.scalar(
            conn, "SELECT count(*) FROM event_entities WHERE role = 'recipient'"),
              lambda n: n >= 5)

        index.run(cfg, conn)
        check("bulk mail stayed out of the index", db.scalar(
            conn, "SELECT count(*) FROM chunks c JOIN events e ON e.id = c.event_id "
                  "WHERE e.kind = 'bulk'"), 0)
        check("human + transactional indexed", db.scalar(
            conn, "SELECT count(DISTINCT event_id) FROM chunks"), 4)

        hits = retrieve.retrieve(cfg, conn, "what price did we settle on?", top_k=3)
        ids = [db.scalar(conn, "SELECT external_id FROM events WHERE id = %s", (h[1],))
               for h in hits]
        check("pricing question finds the pricing thread",
              ids, lambda got: "e1" in got or "e2" in got)
        check("promo mail never retrieved", "e5" in ids, False)

        rahul = retrieve.find_entity(conn, "rahul")[0][0]
        hits = retrieve.retrieve(cfg, conn, "pricing", entity_id=rahul, top_k=10)
        senders = {db.scalar(conn, "SELECT thread_id FROM events WHERE id = %s", (h[1],))
                   for h in hits}
        check("entity filter restricts to Rahul's threads",
              senders <= {"t-price", "t-inv"}, True)

        hits = retrieve.retrieve(cfg, conn, "invoice amount", top_k=5)
        texts = " ".join(h[2] for h in hits)
        check("transactional mail is searchable", "12,400" in texts, True)

        from datetime import datetime, timezone
        hits = retrieve.retrieve(cfg, conn, "pricing", top_k=10,
                                since=datetime(2025, 3, 10, tzinfo=timezone.utc))
        check("date filter excludes older mail",
              all(h[3] >= datetime(2025, 3, 10, tzinfo=timezone.utc) for h in hits), True)

        if cfg["backend"] != "mock" and _chat_model_present(cfg):
            print("\n  -- grounded answer from %s --" % cfg["model"])
            text = reason.answer(cfg, conn, "What price did Rahul and I agree on, "
                                            "and when did we say we would revisit it?")
            check("answer cites an excerpt", "[1" in (text or ""), True)
            check("answer mentions the figure", "40" in (text or ""), True)
            check("answer logged with its sources", db.scalar(
                conn, "SELECT count(*) FROM agent_actions WHERE kind = 'answer'"), 1)
            check("the answer kept its citation map", db.scalar(
                conn, "SELECT payload->'event_ids' <> '[]'::jsonb FROM agent_actions "
                      "WHERE kind = 'answer' ORDER BY id DESC LIMIT 1"), True)
        else:
            print("\n  (skipping the answer step: chat model %r not installed)"
                  % cfg["model"])
    finally:
        conn.close()
        admin = db.connect({**cfg, "db_url": base + "/postgres"})
        with admin.cursor() as cur:
            cur.execute("DROP DATABASE IF EXISTS personal_agent_mailtest WITH (FORCE)")
        admin.close()

    print("\n%s" % ("FAILED: " + ", ".join(fails) if fails else "all checks passed"))
    return 1 if fails else 0


def _chat_model_present(cfg):
    import json
    import urllib.request
    try:
        with urllib.request.urlopen(cfg["base_url"].rstrip("/") + "/api/tags",
                                    timeout=5) as r:
            names = {m["name"] for m in json.loads(r.read())["models"]}
    except Exception:                                       # noqa: BLE001
        return False
    return cfg["model"] in names or cfg["model"] + ":latest" in names


if __name__ == "__main__":
    raise SystemExit(main())
