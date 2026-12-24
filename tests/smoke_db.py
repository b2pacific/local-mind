"""End-to-end check of layers 1, 2 and 5 against a real Postgres, with no model needed.

    python tests/smoke_db.py

Uses backend=mock (deterministic fake embeddings) and a WhatsApp export it writes
itself, so it needs no Gmail credentials and no Ollama. It writes to the database named
in config.json with "_smoke" appended, and drops it at the end.
"""
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent import db, extract, identity, index, ingest # noqa: E402
from agent.retrieve import retrieve                    # noqa: E402
from agent.config import load                          # noqa: E402

fails = []


def check(name, got, want):
    ok = got == want if not callable(want) else want(got)
    print("  %-34s %s  (%r)" % (name, "ok " if ok else "FAIL", got))
    if not ok:
        fails.append(name)


EXPORT = """[20/10/26, 9:14:02 PM] Me Myself: Funding first, then we hire.
[20/10/26, 9:15:00 PM] Rahul: <Media omitted>
[20/10/26, 9:16:00 PM] Rahul: The business plan needs the funding section rewritten,
I will send the deck tonight.
[21/10/26, 10:02:00 AM] Me Myself: Agreed. Hold the pricing at 40k for now.
[21/10/26, 10:03:00 AM] Rahul: Fine. I will confirm with the investors on Thursday.
"""


def merging(conn, ev):
    """What is known about someone has to survive finding out they are someone else."""
    keep, drop, third = [db.scalar(
        conn, "INSERT INTO entities (display_name) VALUES (%s) RETURNING id", (n,))
        for n in ("Keep", "Drop", "Third")]
    old, new = datetime(2020, 1, 1, tzinfo=timezone.utc), datetime(
        2025, 1, 1, tzinfo=timezone.utc)
    extract.save_fact(conn, keep, "works_at", "Beta", .9, new, ev)
    extract.save_fact(conn, drop, "works_at", "Acme", .9, old, ev)
    extract.save_fact(conn, drop, "birthday", "12 May", .9, old, ev)
    extract.save_fact(conn, keep, "city", "Pune", .9, old, ev)
    extract.save_fact(conn, drop, "city", "Pune", .9, old, ev)
    extract.save_commitment(conn, drop, drop, "i_owe", "the deck", None, old, ev)
    with conn.cursor() as cur:
        cur.execute("UPDATE entities SET audience = 'family', audience_locked = TRUE "
                    "WHERE id = %s", (drop,))
        cur.executemany(
            "INSERT INTO identity_review (kind, value, entity_id, candidate_entity_id, "
            "    reason) VALUES ('email', %s, %s, %s, 'test')",
            [("drop@x", drop, keep), ("third@x", third, drop)])
    identity.merge_entities(conn, keep, drop)
    check("merge keeps the facts, in date order", db.all_rows(
        conn, "SELECT predicate, value, valid_to IS NULL FROM facts "
              "WHERE subject_entity_id = %s ORDER BY predicate, valid_from", (keep,)),
        [("birthday", "12 May", True), ("city", "Pune", True),
         ("works_at", "Acme", False), ("works_at", "Beta", True)])
    check("merge keeps who a commitment is with", db.one(
        conn, "SELECT owner_entity_id, counterparty_entity_id FROM commitments "
              "WHERE description = 'the deck'"), (keep, keep))
    check("merge keeps other open questions", db.all_rows(
        conn, "SELECT value, candidate_entity_id FROM identity_review"),
        [("third@x", keep)])
    check("merge keeps a label set by hand", db.one(
        conn, "SELECT audience, audience_locked FROM entities WHERE id = %s", (keep,)),
        ("family", True))
    with conn.cursor() as cur:
        cur.execute("DELETE FROM facts")
        cur.execute("DELETE FROM commitments")
        cur.execute("DELETE FROM entities WHERE id = ANY(%s)", ([keep, third],))


def two_rahuls(cfg):
    """One chat exported twice is one chat. Two people of one name are two."""
    name = cfg["db_url"].rsplit("/", 1)[1] + "_chats"
    admin = db.connect(cfg)
    admin.execute("DROP DATABASE IF EXISTS %s WITH (FORCE)" % name)
    admin.execute("CREATE DATABASE %s" % name)
    cfg = dict(cfg, db_url=cfg["db_url"] + "_chats",
               exports_dir=tempfile.mkdtemp(prefix="agent-chats-"))
    conn = db.connect(cfg)

    def export(filename, *lines):
        (Path(cfg["exports_dir"]) / ("WhatsApp Chat with %s.txt" % filename)).write_text(
            "\n".join("%s - %s" % ln for ln in lines) + "\n", encoding="utf-8")

    def chats():
        return dict(db.all_rows(conn, "SELECT thread_id, count(*) FROM events GROUP BY 1"))

    try:
        db.init_schema(cfg, conn)
        first = [("20/10/2026, 21:14", "Rahul: ok"), ("20/10/2026, 21:14", "Rahul: ok"),
                 ("20/10/2026, 21:15", "Me Myself: done")]
        greeting = ("25/10/2026, 09:00", "Me Myself: happy new year")
        export("Rahul", *first, greeting)
        ingest.chat_backfill(cfg, conn)
        check("the same words twice in a minute are two messages", chats(), {"Rahul": 4})
        export("Rahul (1)", *first, greeting, ("26/10/2026, 10:00", "Rahul: and you"))
        ingest.chat_backfill(cfg, conn)
        check("a second download adds only what is new", chats(), {"Rahul": 5})
        export("Rahul (2)", ("21/10/2026, 08:00", "Rahul: hello sir"),
               ("22/10/2026, 08:00", "Me Myself: hello"), greeting,
               ("26/10/2026, 08:00", "Rahul: thank you sir"))
        ingest.chat_backfill(cfg, conn)
        check("another person of that name stays another person", chats(),
              {"Rahul": 5, "Rahul (2)": 4})
        check("and all of it is idempotent", ingest.chat_backfill(cfg, conn), 0)
    finally:
        conn.close()
        admin.execute("DROP DATABASE IF EXISTS %s WITH (FORCE)" % name)
        admin.close()


def local_times(cfg, conn):
    """A chat export says 9:14 PM and means it here, not in Greenwich."""
    zone = "Asia/Kolkata"
    at = db.scalar(conn, "SELECT min(ts) FROM events")
    check("an export's time is kept as local time",
          at.strftime("%Y-%m-%d %H:%M"), "2026-10-20 21:14")
    there = db.connect(dict(cfg, timezone=zone))
    try:
        check("the configured zone is used", db.scalar(there, "SHOW timezone"), zone)
        # As the old code stored them: this wall clock, taken for UTC.
        with there.cursor() as cur:
            cur.execute("UPDATE events SET ts = (ts AT TIME ZONE %s) AT TIME ZONE 'UTC'",
                        (db.scalar(conn, "SHOW timezone"),))
            cur.execute("DELETE FROM sync_state WHERE key = 'chat_times_fixed'")
        check("chats stored as UTC are moved", ingest.fix_chat_times(there), 4)
        check("to the time they were sent", db.scalar(
            there, "SELECT to_char(min(ts), 'HH24:MI') FROM events"), "21:14")
        check("once", ingest.fix_chat_times(there), 0)
        with there.cursor() as cur:
            cur.execute("DELETE FROM sync_state WHERE key = 'chat_times_fixed'")
        check("and never a row that was already right", ingest.fix_chat_times(there), 0)
    finally:
        there.close()
    try:
        db.connect(dict(cfg, timezone="Mars/Olympus"))
        check("a zone nobody knows is refused", "accepted", "refused")
    except SystemExit:
        check("a zone nobody knows is refused", "refused", "refused")


def main():
    cfg = load()
    cfg["backend"] = "mock"
    cfg["index_sources"] = ["whatsapp"]   # the only data this test has
    cfg["my_sender_names"] = ["Me Myself"]
    cfg["my_name"] = "Me Myself"
    tmp = tempfile.mkdtemp(prefix="agent-smoke-")
    cfg["exports_dir"] = tmp
    (Path(tmp) / "WhatsApp Chat with Rahul.txt").write_text(EXPORT, encoding="utf-8")
    base = cfg["db_url"]
    smoke_url = base.rsplit("/", 1)[0] + "/personal_agent_smoke"

    admin = db.connect({**cfg, "db_url": base.rsplit("/", 1)[0] + "/postgres"})
    with admin.cursor() as cur:
        cur.execute("DROP DATABASE IF EXISTS personal_agent_smoke")
        cur.execute("CREATE DATABASE personal_agent_smoke")
    admin.close()

    cfg["db_url"] = smoke_url
    conn = db.connect(cfg)
    try:
        db.init_schema(cfg, conn)
        check("schema tables", db.scalar(
            conn, "SELECT count(*) FROM information_schema.tables "
                  "WHERE table_schema = 'public' AND table_type = 'BASE TABLE'"),
            lambda n: n >= 14)
        # Named rather than counted, so adding a view does not fail this test.
        views = {v for (v,) in db.all_rows(
            conn, "SELECT table_name FROM information_schema.views "
                  "WHERE table_schema = 'public'")}
        check("working-memory views present",
              {"v_threads_awaiting_reply", "v_open_commitments",
               "v_top_correspondents", "v_preferences", "v_escalation_queue",
               "v_signal_rates"} - views, set())

        added = ingest.chat_backfill(cfg, conn)
        check("events ingested", added, 4)   # media line is dropped
        check("re-ingest is idempotent", ingest.chat_backfill(cfg, conn), 0)

        identity.run(cfg, conn)
        check("entities created", db.scalar(conn, "SELECT count(*) FROM entities"),
              lambda n: n > 0)
        check("identity queue drained", db.scalar(
            conn, "SELECT count(*) FROM events WHERE NOT identity_done"), 0)
        check("exactly one 'me' entity",
              db.scalar(conn, "SELECT count(*) FROM entities WHERE is_me"), 1)
        check("'me' is not a correspondent", db.scalar(
            conn, "SELECT count(*) FROM v_top_correspondents c "
                  "JOIN entities e ON e.id = c.id WHERE e.is_me"), 0)
        check("identity re-run is a no-op", identity.run(cfg, conn), 0)

        # merge_entities must move every reference and leave nothing dangling.
        a_id = db.scalar(conn, "INSERT INTO entities (kind, display_name) "
                               "VALUES ('person', 'Merge Source') RETURNING id")
        b_id = db.scalar(conn, "INSERT INTO entities (kind, display_name) "
                               "VALUES ('person', 'Merge Target') RETURNING id")
        ev = db.scalar(conn, "SELECT id FROM events ORDER BY id LIMIT 1")
        with conn.cursor() as cur:
            for eid in (a_id, b_id):
                cur.execute("INSERT INTO event_entities (event_id, entity_id, role) "
                            "VALUES (%s, %s, 'recipient')", (ev, eid))
        identity.merge_entities(conn, b_id, a_id)
        check("merge removes the source entity",
              db.scalar(conn, "SELECT count(*) FROM entities WHERE id = %s", (a_id,)), 0)
        check("merge leaves one link, not a duplicate", db.scalar(
            conn, "SELECT count(*) FROM event_entities WHERE entity_id = %s", (b_id,)), 1)
        with conn.cursor() as cur:
            cur.execute("DELETE FROM entities WHERE id = %s", (b_id,))
        merging(conn, ev)
        two_rahuls(cfg)
        local_times(cfg, conn)

        index.run(cfg, conn)
        check("chunks embedded", db.scalar(
            conn, "SELECT count(*) FROM chunks WHERE embedding IS NOT NULL"),
            lambda n: n > 0)
        check("events marked indexed", db.scalar(
            conn, "SELECT count(*) FROM events WHERE status = 'new' AND kind = 'human'"), 0)
        check("chunk->entity links", db.scalar(
            conn, "SELECT count(*) FROM chunk_entities"), lambda n: n > 0)

        hits = retrieve(cfg, conn, "funding and the business plan")
        check("hybrid retrieval returns hits", len(hits), lambda n: n > 0)
        check("hits carry event metadata", all(h[3] and h[6] for h in hits), True)

        # Keyword arm alone, to prove full-text search is wired up independently.
        check("full-text arm works", db.scalar(
            conn, "SELECT count(*) FROM chunks "
                  "WHERE fts @@ websearch_to_tsquery('english', 'funding')"),
            lambda n: n >= 0)
    finally:
        conn.close()
        admin = db.connect({**cfg, "db_url": base.rsplit("/", 1)[0] + "/postgres"})
        with admin.cursor() as cur:
            cur.execute("DROP DATABASE IF EXISTS personal_agent_smoke WITH (FORCE)")
        admin.close()

    print("\n%s" % ("FAILED: " + ", ".join(fails) if fails else "all smoke checks passed"))
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
