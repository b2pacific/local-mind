"""Search over chats, summaries and one quiet correspondent in a loud archive.

    python tests/test_search_flow.py

The embedding is a stand-in that counts words, so "near" means shares words, and what
is ranked where can be worked out by hand. Needs Postgres, no model. Throwaway database,
dropped at the end.
"""
import json
import random
import re
import sys
import tempfile
import zlib
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent import db, episodes, identity, index, ingest, llm        # noqa: E402
from agent import reason, retrieve, tools                           # noqa: E402
from agent.config import load                                       # noqa: E402

DB = "personal_agent_searchtest"
T0 = datetime(2025, 3, 3, 10, tzinfo=timezone.utc)
fails = []


def check(name, got, want):
    ok = want(got) if callable(want) else got == want
    print("  %-60s %s  (%s)" % (name, "ok " if ok else "FAIL", repr(got)[:90]))
    if not ok:
        fails.append(name)


def by_words(cfg, texts):
    out = []
    for text in texts:
        v = [0.001] * int(cfg["embed_dim"])
        for w in re.findall(r"\w+", text.lower()):
            v[zlib.crc32(w.encode()) % len(v)] += 1.0
        out.append(v)
    return out


def say(conn, thread, lines, start=T0, source="whatsapp"):
    """lines: (minutes after start, sender, text). "Me" is me."""
    n = db.scalar(conn, "SELECT count(*) FROM events") or 0
    return ingest.insert_many(conn, [{
        "source": source, "external_id": "x%d" % (n + i), "thread_id": thread,
        "ts": start + timedelta(minutes=at), "sender": who, "recipients": [],
        "subject": None if source == "whatsapp" else thread, "from_me": who == "Me",
        "kind": "human", "text": text, "raw": json.dumps({})}
        for i, (at, who, text) in enumerate(lines)])


def main():
    cfg = load()
    cfg.update(backend="mock", my_name="Me", my_sender_names=["Me"], my_emails=[],
               index_sources=["gmail", "whatsapp"], index_kinds=["human"],
               chunk_chars=200, segment_gap_hours=6, embed_batch=4,
               work_dir=tempfile.mkdtemp(prefix="agent-search-"))
    base = cfg["db_url"].rsplit("/", 1)[0]
    cfg["db_url"] = base + "/" + DB
    admin = db.connect({**cfg, "db_url": base + "/postgres"})
    admin.execute("DROP DATABASE IF EXISTS %s WITH (FORCE)" % DB)
    admin.execute("CREATE DATABASE %s" % DB)
    llm.embed = by_words

    conn = db.connect(cfg)

    def chunks(thread="Rahul"):
        return [t for (t,) in db.all_rows(
            conn, "SELECT c.text FROM chunks c JOIN events e ON e.id = c.event_id "
                  "WHERE e.thread_id = %s ORDER BY c.ts, c.ord", (thread,))]

    def find(query, **args):
        cites = reason.Citations()
        return tools.search_archive(cfg, conn, dict(args, query=query), cites.cite), cites

    try:
        db.init_schema(cfg, conn)

        print("a chat is indexed as conversation")
        say(conn, "Rahul", [
            (0, "Rahul", "did the doctor look at the knee"),
            (1, "Me", "yes"), (2, "Me", "a sprain, two weeks off football"),
            (900, "Rahul", "ok"),
            (2000, "Rahul", "landlord wants a deposit of two lakh"),
            (2001, "Me", "offer him one and a half")])
        identity.run(cfg, conn)
        index.run(cfg, conn)
        check("one chunk per stretch, with who said what", chunks(), [
            "Rahul: did the doctor look at the knee\nMe: yes\n"
            "Me: a sprain, two weeks off football",
            "Rahul: landlord wants a deposit of two lakh\nMe: offer him one and a half"])
        check("nothing is left in the queue", db.scalar(
            conn, "SELECT count(*) FROM events WHERE status = 'new'"), 0)
        check("and nothing is redone", index.run(cfg, conn), 0)
        check("both of us are in it", db.scalar(
            conn, "SELECT min(n) FROM (SELECT count(*) AS n FROM chunk_entities "
                  "GROUP BY chunk_id) t"), 2)

        say(conn, "Rahul", [(2010, "Rahul", "he said yes to that"),
                            (5000, "Rahul", "x" * 90), (5001, "Me", "y" * 90),
                            (5002, "Me", "z" * 90)])
        identity.run(cfg, conn)
        index.run(cfg, conn)
        got = chunks()
        check("a stretch that went on is redone, not repeated",
              [sum("landlord" in t for t in got), "he said yes" in got[1]], [1, True])
        check("a full chunk starts another", len(got), 4)
        whole = got
        with conn.cursor() as cur:
            cur.execute("DELETE FROM chunks")
            cur.execute("UPDATE events SET status = 'new'")
        index.run(cfg, conn)
        check("in one go or bit by bit, the chunks are the same", chunks(), whole)

        text, cites = find("what was wrong with the knee")
        check("a question finds the conversation", "sprain" in text, True)
        check("and says which chat", "chat with Rahul" in text, True)
        first = db.scalar(conn, "SELECT id FROM events WHERE text LIKE 'did the doctor%%'")
        check("citing its first message", cites.order[0], first)

        real = llm.embed
        calls = []

        def dies(cfg_, texts):
            calls.append(1)
            if len(calls) > 2:
                raise RuntimeError("model went away")
            return real(cfg_, texts)

        say(conn, "Long", [(i * 600, "Asha", "message number %d about something or other" % i)
                           for i in range(12)])
        llm.embed = dies
        try:
            index.run(cfg, conn)
        except RuntimeError:
            pass
        llm.embed = real
        part = len(chunks("Long"))
        index.run(cfg, conn)
        check("an interrupted chat is finished next time",
              (0 < part < 12, len(chunks("Long"))), (True, 12))

        print("\nread_thread opens a chat where the excerpt is")
        ids = [i for (i,) in db.all_rows(
            conn, "SELECT id FROM events WHERE thread_id = 'Long' ORDER BY ts")]
        say(conn, "Long", [(9000 + i, "Asha", "later %d" % i) for i in range(60)])
        last = db.scalar(conn, "SELECT id FROM events WHERE text = 'later 50'")
        shown = tools.read_thread(cfg, conn, {"event_id": last}, lambda e: e)
        check("around it, not from the beginning",
              ("later 50" in shown, "later 36" in shown, "number 0 " in shown),
              (True, True, False))
        shown = tools.read_thread(cfg, conn, {"event_id": ids[0]}, lambda e: e)
        check("and from the first message when that is the one",
              "number 0 " in shown, True)

        print("\nsummaries are searched too")
        say(conn, "lease", [(0, "nina@x.io", "The draft is attached for the flat."),
                            (60, "nina@x.io", "Any thoughts on clause nine?")],
            source="gmail")
        mock, episodes._summarize = episodes._summarize, lambda _c, prompt, _l: (
            "Tenancy renewal negotiated with Nina." if "clause nine" in prompt
            else "An ordinary day.")
        try:
            episodes.threads(cfg, conn)
            index.run(cfg, conn)
            text, cites = find("tenancy renewal")
            newest = db.scalar(conn, "SELECT id FROM events WHERE text LIKE 'Any th%%'")
            check("a summary answers in words nobody wrote",
                  "Tenancy renewal negotiated" in text, True)
            check("it is marked as one", "written by the agent, not a quote" in text, True)
            check("and cites a real message", newest in cites.order, True)
            episodes._summarize = lambda *_a: "Parking dispute settled."
            say(conn, "lease", [(120, "nina@x.io", "Parking is agreed.")], source="gmail")
            episodes.threads(cfg, conn)
            check("a rewritten summary is embedded again", db.scalar(
                conn, "SELECT count(*) FROM episodes WHERE embedding IS NULL"), 1)
            index.run(cfg, conn)
            check("and only then found by what it says now",
                  "Parking dispute settled" in find("parking dispute")[0], True)
            check("dates narrow summaries as well", "Parking dispute" in find(
                "parking dispute", since="2025-06-01")[0], False)
        finally:
            episodes._summarize = mock

        print("\none quiet person in a loud archive")
        with conn.cursor() as cur:
            cur.execute("INSERT INTO entities (display_name) VALUES ('Quiet One')")
            cur.execute("INSERT INTO entities (display_name) VALUES ('Loud One')")
        quiet, loud = [db.scalar(conn, "SELECT id FROM entities WHERE display_name = %s",
                                 (n,)) for n in ("Quiet One", "Loud One")]
        rng = random.Random(7)

        def about(words, spread):
            return db.vec_literal([x + rng.gauss(0, spread)
                                   for x in by_words(cfg, [words])[0]])

        rows = [(i, loud, about("budget plan", 0.03)) for i in range(1200)]
        rows.append((1200, quiet, about("budget sailing boats harbour wind", 0.03)))
        with conn.cursor() as cur:
            cur.execute("INSERT INTO events (source, external_id, ts, kind, text, status) "
                        "SELECT 'gmail', 'n' || g, now(), 'human', 'zz', 'indexed' "
                        "FROM generate_series(0, 1200) g")
            cur.executemany(
                "WITH c AS (INSERT INTO chunks (event_id, ord, text, ts, source, kind, "
                "  embedding) SELECT id, 0, 'zz', ts, source, kind, %s::vector "
                "  FROM events WHERE external_id = 'n' || %s RETURNING id) "
                "INSERT INTO chunk_entities SELECT id, %s FROM c",
                [(vec, i, who) for i, who, vec in rows])
            cur.execute("ANALYZE chunks")
            cur.execute("SET enable_seqscan = off")
            cur.execute("SET enable_sort = off")
        hits = retrieve.retrieve(cfg, conn, "budget plan", entity_id=quiet)
        check("a filter does not lose them behind everyone nearer", len(hits), 1)
    finally:
        conn.close()
        admin.execute("DROP DATABASE IF EXISTS %s WITH (FORCE)" % DB)
        admin.close()

    print("\n%s" % ("FAILED: " + ", ".join(fails) if fails else "all checks passed"))
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
