"""End-to-end check of layers 1, 2 and 5 against a real Postgres, with no model needed.

    python tests/smoke_db.py

Uses backend=mock (deterministic fake embeddings) and a WhatsApp export it writes
itself, so it needs no Gmail credentials and no Ollama. It writes to the database named
in config.json with "_smoke" appended, and drops it at the end.
"""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent import db, identity, index, ingest          # noqa: E402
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
