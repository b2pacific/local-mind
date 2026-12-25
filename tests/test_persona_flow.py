"""The persona pipeline, over mail and chat at once.

    python tests/test_persona_flow.py

Synthetic data only: two WhatsApp chats and one mail thread, written here. backend=mock,
so no model is needed; the mock path runs the same validation, grouping and counting
code the real one does. Needs Postgres. Throwaway database, dropped at the end.
"""
import base64
import sys
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent import db, identity, ingest, persona, segment        # noqa: E402
from agent.config import load                                  # noqa: E402
from agent.sources import gmail                                 # noqa: E402

ME = "me@example.com"
DB = "personal_agent_personatest"
fails = []


def check(name, got, want):
    ok = want(got) if callable(want) else got == want
    print("  %-52s %s  (%r)" % (name, "ok " if ok else "FAIL", got))
    if not ok:
        fails.append(name)


def chat_export(other, days_ago, lines):
    """A WhatsApp export whose messages land `days_ago` in the past.

    A conversation dated today is the one the suite calls *live*, and it has to still
    be live whenever the suite runs. Pinning it to 09:00 like the older ones made this
    file pass before 15:00 UTC and fail after it: segment_gap_hours is 6, so by the
    evening a 09:00 conversation has gone quiet long enough to be cut, and the segment
    it then produces throws off every count after it. Today's goes next to now.
    """
    day = datetime.now() - timedelta(days=days_ago)
    base = (day.replace(hour=9, minute=0, second=0) if days_ago
            else day - timedelta(minutes=len(lines) + 1))
    out = []
    for i, (who, text) in enumerate(lines):
        stamp = base + timedelta(minutes=i)
        out.append("[%s] %s: %s"
                   % (stamp.strftime("%d/%m/%y, %-I:%M:%S %p"), who, text))
    return other, "\n".join(out) + "\n"


CHATS = [
    chat_export("Rahul", 3, [
        ("Me Myself", "Bhai funding first, then we hire."),
        ("Rahul", "But the team is stretched already."),
        ("Me Myself", "Jaldi karna hai, deck bhejo tonight."),
        ("Rahul", "Okay, tonight."),
        ("Me Myself", "And keep the pricing at 40k, don't move it."),
    ]),
    chat_export("Amma", 5, [
        ("Amma", "Did you eat?"),
        ("Me Myself", "Haan ma, khaya. Don't worry."),
        ("Amma", "Come home on Sunday."),
        ("Me Myself", "Sunday pakka. I will come by evening."),
        ("Me Myself", "Tell appa also."),
    ]),
]

MAIL_BODY = [
    ("them", "Can we hold the lease signing until the funding closes?"),
    ("me", "No. Sign it this week. The funding is a separate track and I do not want "
           "the landlord renegotiating in April."),
    ("them", "Understood, I will sign on Thursday."),
    ("me", "Good. Send me the scan the same day please."),
]


def mail(mid, i, who, body, days_ago):
    when = datetime.now(timezone.utc) - timedelta(days=days_ago, minutes=-i)
    sent = who == "me"
    headers = {
        "From": "Me <%s>" % ME if sent else "Rahul Sharma <rahul.s@gmail.com>",
        "To": "Rahul Sharma <rahul.s@gmail.com>" if sent else ME,
        "Subject": "Office lease",
        "Date": when.strftime("%a, %d %b %Y %H:%M:%S +0000"),
        "Content-Type": "text/plain; charset=utf-8",
    }
    raw = "".join("%s: %s\n" % kv for kv in headers.items()) + "\n" + body + "\n"
    return {"id": mid, "threadId": "t-lease", "labelIds": ["SENT"] if sent else ["INBOX"],
            "snippet": body[:40], "sizeEstimate": len(raw),
            "internalDate": str(int(when.timestamp() * 1000)),
            "raw": base64.urlsafe_b64encode(raw.encode("utf-8")).decode("ascii")}


def main():
    cfg = load()
    cfg["backend"] = "mock"
    cfg["my_name"] = "Me Myself"
    cfg["my_emails"] = [ME]
    cfg["my_sender_names"] = ["Me Myself"]
    cfg["segment_min_me_messages"] = 2
    cfg["persona_min_count"] = 1
    cfg["audiences"] = {}
    tmp = tempfile.mkdtemp(prefix="agent-persona-")
    cfg["exports_dir"] = tmp
    cfg["work_dir"] = tempfile.mkdtemp(prefix="agent-persona-work-")
    for name, text in CHATS:
        (Path(tmp) / ("WhatsApp Chat with %s.txt" % name)).write_text(
            text, encoding="utf-8")

    base = cfg["db_url"].rsplit("/", 1)[0]
    cfg["db_url"] = base + "/" + DB
    admin = db.connect({**cfg, "db_url": base + "/postgres"})
    with admin.cursor() as cur:
        cur.execute("DROP DATABASE IF EXISTS %s WITH (FORCE)" % DB)
        cur.execute("CREATE DATABASE %s" % DB)
    admin.close()

    conn = db.connect(cfg)
    try:
        db.init_schema(cfg, conn)
        ingest.chat_backfill(cfg, conn)
        ingest.insert_many(conn, [gmail.parse_message(
            mail("m%d" % i, i, who, body, 7), {ME})
            for i, (who, body) in enumerate(MAIL_BODY)])
        identity.run(cfg, conn)

        # ------------------------------------------------- segmenting, both sources
        segment.run(cfg, conn)
        check("segments cut from both sources", sorted(
            r[0] for r in db.all_rows(conn, "SELECT DISTINCT source FROM segments")),
            ["gmail", "whatsapp"])
        check("one segment per settled conversation",
              db.scalar(conn, "SELECT count(*) FROM segments"), 3)
        check("segments link their events", db.scalar(
            conn, "SELECT count(*) FROM segment_events"), lambda n: n >= 13)
        check("every segment has enough of my messages", db.scalar(
            conn, "SELECT min(me_messages) FROM segments"), lambda n: n >= 2)

        text = db.scalar(conn, "SELECT text FROM segments WHERE source = 'whatsapp' "
                               "AND thread_id = 'Rahul'")
        check("my lines are labelled ME", "| ME: Bhai funding first" in text, True)
        check("the other person is anonymized", "Person A" in text, True)
        check("their real name is gone", "Rahul" in text, False)
        check("my own name is not in the transcript", "Me Myself" in text, False)
        mailtext = db.scalar(conn, "SELECT text FROM segments WHERE source = 'gmail'")
        check("mail addresses are scrubbed", "@" in mailtext, False)
        check("quotes are recoverable for validation",
              any("bhai funding first" in q for q in segment.my_quotes(text)), True)

        # A conversation still in progress is not a segment yet.
        live = chat_export("Live One", 0, [("Me Myself", "one"), ("Live One", "two"),
                                           ("Me Myself", "three")])
        (Path(tmp) / "WhatsApp Chat with Live One.txt").write_text(live[1],
                                                                   encoding="utf-8")
        ingest.chat_backfill(cfg, conn)
        identity.run(cfg, conn)
        segment.run(cfg, conn)
        check("a live conversation is left alone", db.scalar(
            conn, "SELECT count(*) FROM segments WHERE thread_id = 'Live One'"), 0)

        # ------------------------------------------------------------- audiences
        check("unlabeled segments are the default", db.scalar(
            conn, "SELECT count(*) FROM segments WHERE audience = 'unlabeled'"), 3)
        check("nothing unlabeled is sampled", persona.sample(cfg, conn, 10), [])
        with conn.cursor() as cur:
            cur.execute("UPDATE entities SET audience = 'work_colleague' "
                        "WHERE display_name ILIKE '%Rahul%'")
            cur.execute("UPDATE entities SET audience = 'family' "
                        "WHERE display_name = 'Amma'")
        segment.run(cfg, conn)
        check("audiences reach the segments", sorted(
            r[0] for r in db.all_rows(conn, "SELECT DISTINCT audience FROM segments")),
            ["family", "work_colleague"])
        check("the sample is now non-empty",
              len(persona.sample(cfg, conn, 10)), 3)
        check("the sample is deterministic",
              persona.sample(cfg, conn, 10), persona.sample(cfg, conn, 10))

        # ----------------------------------------------------------------- map
        persona.run_map(cfg, conn)
        check("every segment was mapped", db.scalar(
            conn, "SELECT count(*) FROM segments WHERE NOT mapped"), 0)
        check("observations recorded", db.scalar(
            conn, "SELECT count(*) FROM persona_observations"), 3)
        check("observations carry their audience", sorted(
            r[0] for r in db.all_rows(
                conn, "SELECT DISTINCT audience FROM persona_observations")),
            ["family", "work_colleague"])
        check("every observation has evidence", db.scalar(
            conn, "SELECT count(*) FROM persona_observations "
                  "WHERE jsonb_array_length(evidence) = 0"), 0)
        check("mapping again has nothing to do", persona.run_map(cfg, conn), 0)

        # The verbatim gate is the whole point: check it directly.
        quotes = segment.my_quotes(text)
        good = {"observations": [{"category": "communication_style",
                                  "pattern": "ME gives instructions in one short line.",
                                  "evidence": ["Jaldi karna hai, deck bhejo tonight."]}]}
        bad = {"observations": [{"category": "communication_style",
                                 "pattern": "ME is unfailingly warm and encouraging.",
                                 "evidence": ["You are doing wonderfully, keep going"]}]}
        theirs = {"observations": [{"category": "relationship_behavior",
                                    "pattern": "ME worries about the team's workload.",
                                    "evidence": ["But the team is stretched already."]}]}
        wrongcat = {"observations": [{"category": "vibes",
                                      "pattern": "ME has a certain energy about them.",
                                      "evidence": ["Bhai funding first, then we hire."]}]}
        check("a quoted observation is kept",
              len(persona.validate(good, quotes, 8)[0]), 1)
        check("an invented quote is dropped",
              len(persona.validate(bad, quotes, 8)[0]), 0)
        check("a quote from the other person is dropped",
              len(persona.validate(theirs, quotes, 8)[0]), 0)
        check("an unknown category is dropped",
              len(persona.validate(wrongcat, quotes, 8)[0]), 0)
        check("the drop reason is reported",
              persona.validate(bad, quotes, 8)[1], lambda d: len(d) == 1)

        # -------------------------------------------------------------- reduce
        persona.run_reduce(cfg, conn)
        check("patterns written", db.scalar(
            conn, "SELECT count(*) FROM persona_patterns"), lambda n: n > 0)
        check("counts come from the groups, not the model", db.scalar(
            conn, "SELECT sum(count) FROM persona_patterns"), 3)
        check("audiences are unioned across conversations", db.scalar(
            conn, "SELECT count(*) FROM persona_patterns "
                  "WHERE array_length(audiences, 1) = 2"), 1)
        check("reducing twice does not inflate the counts",
              (persona.run_reduce(cfg, conn),
               db.scalar(conn, "SELECT sum(count) FROM persona_patterns"))[1], 3)

        # ---------------------------------------------------------- synthesize
        written = persona.run_synthesize(cfg, conn)
        check("a core module and one per audience", sorted(written or []),
              ["core", "family", "work_colleague"])
        check("modules stored", db.scalar(
            conn, "SELECT count(*) FROM persona_modules"), 3)
        check("the draft file is written",
              (Path(cfg["work_dir"]) / "persona_draft.md").exists(), True)
        check("synthesizing again replaces, never duplicates",
              (persona.run_synthesize(cfg, conn),
               db.scalar(conn, "SELECT count(*) FROM persona_modules"))[1], 3)

        # ---------------------------------------------------------------- build
        check("build is a no-op when nothing changed", persona.build(cfg, conn), None)
        # Past the cap there are always segments nobody will read.
        with conn.cursor() as cur:
            for table in ("persona_observations", "persona_patterns", "persona_modules"):
                cur.execute("DELETE FROM " + table)
            cur.execute("DELETE FROM sync_state WHERE key = 'persona'")
            cur.execute("UPDATE segments SET mapped = FALSE, audience = 'family'")
            cur.execute("UPDATE entities SET audience = 'family' WHERE NOT is_me")
        capped = dict(cfg, persona_per_audience=2)
        check("it waits while there is still something to read",
              persona.build(capped, conn, limit=1), None)
        check("and is written once the cap is reached, whatever is left",
              (sorted(persona.build(capped, conn, limit=1) or []), db.scalar(
                  conn, "SELECT count(*) FROM segments WHERE NOT mapped")),
              (["core", "family"], 1))
    finally:
        conn.close()
        admin = db.connect({**cfg, "db_url": base + "/postgres"})
        with admin.cursor() as cur:
            cur.execute("DROP DATABASE IF EXISTS %s WITH (FORCE)" % DB)
        admin.close()

    print("\n%s" % ("FAILED: " + ", ".join(fails) if fails else "all checks passed"))
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
