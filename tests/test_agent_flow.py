"""The autonomous half: extract -> episodes -> brief, the tools, and the loop's clock.

    python tests/test_agent_flow.py

Uses backend=mock, so every model call takes the deterministic path and no model has
to be installed. Needs Postgres. Runs in a throwaway database and drops it afterwards.
"""
import base64
import sys
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent import brief, daemon, db, episodes, extract, identity   # noqa: E402
from agent import index, ingest, llm, reason, tools                # noqa: E402
from agent.config import load                                     # noqa: E402
from agent.sources import gmail                                   # noqa: E402

ME = "me@example.com"
DB = "personal_agent_agenttest"
fails = []


def check(name, got, want):
    ok = want(got) if callable(want) else got == want
    print("  %-46s %s  (%r)" % (name, "ok " if ok else "FAIL", got))
    if not ok:
        fails.append(name)


def message(mid, thread, labels, headers, body):
    raw = "".join("%s: %s\n" % kv for kv in headers.items()) + "\n" + body
    return {"id": mid, "threadId": thread, "labelIds": labels,
            "snippet": body[:60], "sizeEstimate": len(raw),
            "internalDate": "1741000331000",
            "raw": base64.urlsafe_b64encode(raw.encode("utf-8")).decode("ascii")}


MAIL = [
    message("a1", "t-lease", ["INBOX"], {
        "From": "Rahul Sharma <rahul.s@gmail.com>", "To": ME,
        "Subject": "Office lease in Lisbon",
        "Date": "Mon, 3 Mar 2025 10:02:11 +0530",
        "Content-Type": "text/plain; charset=utf-8",
    }, "I moved to Lisbon last month and the new office lease is ready to sign.\n"
       "Can you send the signed copy and the deposit of INR 2,00,000 by 20 March?\n"),
    message("a2", "t-lease", ["SENT"], {
        "From": "Me <%s>" % ME, "To": "Rahul Sharma <rahul.s@gmail.com>",
        "Subject": "Re: Office lease in Lisbon",
        "Date": "Mon, 3 Mar 2025 11:30:00 +0530",
        "Content-Type": "text/plain; charset=utf-8",
    }, "I will send the signed lease and the deposit before 20 March.\n"
       "I am also hiring two engineers in April for the new floor.\n"),
    message("a3", "t-invest", ["INBOX"], {
        "From": "Nina Costa <nina@northwind.io>", "To": ME,
        "Subject": "Investor update draft",
        "Date": "Tue, 11 Mar 2025 09:00:00 +0530",
        "Content-Type": "text/plain; charset=utf-8",
    }, "The investor update needs the hiring plan and the Lisbon office move.\n"
       "I will circulate the draft to the board on Thursday without fail.\n"),
]


def main():
    cfg = load()
    cfg["backend"] = "mock"
    cfg["my_emails"] = [ME]
    cfg["my_name"] = "Me"
    cfg["timezone"] = "Asia/Kolkata"            # where the mail below was written
    cfg["index_sources"] = ["gmail"]
    cfg["gmail_token"] = "/nonexistent/token.json"     # so the sync pass fails cleanly
    cfg["work_dir"] = tempfile.mkdtemp(prefix="agent-test-")   # keep work/ untouched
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
        ingest.insert_many(conn, [gmail.parse_message(m, {ME}) for m in MAIL])
        identity.run(cfg, conn)
        index.run(cfg, conn)

        # ---------------------------------------------------------- layers 3 and 4
        extract.run(cfg, conn)
        check("facts written", db.scalar(conn, "SELECT count(*) FROM facts"),
              lambda n: n > 0)
        check("commitments written",
              db.scalar(conn, "SELECT count(*) FROM commitments"), lambda n: n > 0)
        check("every read event is marked done", db.scalar(
            conn, "SELECT count(*) FROM events WHERE kind = 'human' "
                  "AND NOT extract_done AND length(text) >= %s",
            (cfg["extract_min_chars"],)), 0)
        check("facts belong to a real entity", db.scalar(
            conn, "SELECT count(*) FROM facts f LEFT JOIN entities e "
                  "ON e.id = f.subject_entity_id WHERE e.id IS NULL"), 0)
        check("a second pass has nothing to read", extract.run(cfg, conn), 0)
        check("re-reading an event does not duplicate its facts", db.scalar(
            conn, "SELECT count(*) FROM (SELECT source_event_id, predicate, value, "
                  "count(*) FROM facts GROUP BY 1,2,3 HAVING count(*) > 1) d"), 0)

        # A new value for a predicate closes the old row instead of overwriting it.
        me_id = db.scalar(conn, "SELECT id FROM entities WHERE is_me")
        t1 = datetime(2025, 1, 1, tzinfo=timezone.utc)
        t2 = datetime(2025, 6, 1, tzinfo=timezone.utc)
        ev = db.scalar(conn, "SELECT id FROM events ORDER BY id LIMIT 1")
        extract.save_fact(conn, me_id, "lives_in", "Pune", 0.9, t1, ev)
        extract.save_fact(conn, me_id, "lives_in", "Lisbon", 0.9, t2, ev)
        check("superseded fact keeps its history", db.scalar(
            conn, "SELECT valid_to FROM facts WHERE subject_entity_id = %s "
                  "AND predicate = 'lives_in' AND value = 'Pune'", (me_id,)), t2)
        check("current fact is the new one", db.scalar(
            conn, "SELECT value FROM facts WHERE subject_entity_id = %s "
                  "AND predicate = 'lives_in' AND valid_to IS NULL", (me_id,)),
              "Lisbon")
        check("unchanged value is not re-inserted",
              extract.save_fact(conn, me_id, "lives_in", "Lisbon", 0.9, t2, ev),
              False)

        # Mail is read newest first, so the older value usually arrives second.
        def history(predicate):
            return db.all_rows(
                conn, "SELECT value, valid_from, valid_to FROM facts WHERE predicate = %s "
                      "ORDER BY valid_from, id", (predicate,))

        t0 = datetime(2024, 1, 1, tzinfo=timezone.utc)
        for value, when in (("Beta", t2), ("Acme", t0), ("Gap", t1)):
            extract.save_fact(conn, me_id, "works_at", value, 0.9, when, ev)
        in_order = [("Acme", t0, t1), ("Gap", t1, t2), ("Beta", t2, None)]
        check("an older message does not replace a newer fact",
              history("works_at"), in_order)
        extract.save_fact(conn, me_id, "role", "CTO", 0.9, t2, ev)
        earlier = db.scalar(conn, "SELECT max(id) FROM events")
        extract.save_fact(conn, me_id, "role", "CTO", 0.9, t0, earlier)
        check("the same fact said earlier starts earlier", history("role"),
              [("CTO", t0, None)])
        # What the old order left behind, and db-init over the top of it.
        with conn.cursor() as cur:
            cur.execute("UPDATE facts SET valid_to = %s WHERE value = 'Beta'", (t0,))
            cur.execute("UPDATE facts SET valid_to = NULL WHERE value = 'Acme'")
        db.init_schema(cfg, conn)
        check("db-init repairs facts closed in the wrong order",
              history("works_at"), in_order)

        real = llm.json_object
        llm.json_object = lambda *_a, **_k: {
            "facts": [{"about": "me", "predicate": "phone", "value": 12345,
                       "confidence": "high"}], "commitments": []}
        try:
            with conn.cursor() as cur:
                cur.execute("UPDATE events SET extract_done = FALSE")
            extract.run(cfg, conn)
        finally:
            llm.json_object = real
        check("a confidence that is not a number does not stop the pass",
              [v for v, _f, _t in history("phone")], ["12345"])

        # ---------------------------------------------------------------- layer 6
        episodes.run(cfg, conn)
        # t-lease has two messages; t-invest has one, so it is not yet a conversation.
        check("thread episodes written", db.scalar(
            conn, "SELECT count(*) FROM episodes WHERE kind = 'thread'"), 1)
        check("a one-message thread gets no episode", db.scalar(
            conn, "SELECT count(*) FROM episodes WHERE thread_id = 't-invest'"), 0)
        check("every day gets a rollup", db.scalar(
            conn, "SELECT count(*) FROM episodes WHERE kind = 'day'"), 2)
        check("episodes link their events", db.scalar(
            conn, "SELECT count(*) FROM episode_events"), lambda n: n >= 3)
        check("settled threads are not re-summarized", episodes.threads(cfg, conn), 0)
        check("settled days are not re-summarized", episodes.days(cfg, conn), 0)
        # Rollups written before times were local begin at another midnight.
        with conn.cursor() as cur:
            cur.execute("UPDATE episodes SET period_start = period_start "
                        "+ interval '5 hours 30 minutes', "
                        "period_end = period_end - interval '1 day' WHERE kind = 'day'")
        episodes.days(cfg, conn)
        check("a day keeps one rollup when its midnight moves", db.scalar(
            conn, "SELECT count(*) FROM episodes WHERE kind = 'day'"), 2)
        check("and then settles", episodes.days(cfg, conn), 0)

        # ---------------------------------------------------------------- the tools
        seen = {}
        cite = reason.Citations().cite
        for name, args in (("search_archive", {"query": "office lease deposit"}),
                           ("find_person", {"name": "rahul"}),
                           ("recent_messages", {"limit": 5}),
                           ("open_commitments", {}),
                           ("known_facts", {"person": "me"}),
                           ("awaiting_reply", {"limit": 5}),
                           ("read_thread", {"event_id": ev})):
            seen[name] = tools.run_tool(cfg, conn, name, args, cite)
        check("search_archive finds the lease thread",
              "lease" in seen["search_archive"].lower(), True)
        check("search_archive numbers its excerpts", "[1]" in seen["search_archive"],
              True)
        check("find_person resolves Rahul", "Rahul" in seen["find_person"], True)
        check("open_commitments lists something",
              "commitment" in seen["open_commitments"].lower(), True)
        check("known_facts answers for me", "facts about" in seen["known_facts"], True)
        check("read_thread returns the exchange",
              "thread" in seen["read_thread"].lower(), True)
        check("an unknown tool is an observation, not a crash",
              tools.run_tool(cfg, conn, "nope", {}, cite).startswith("No tool"), True)
        check("a tool with junk args does not crash",
              isinstance(tools.run_tool(cfg, conn, "read_thread", {"event_id": "x"},
                                        cite), str), True)

        # The model sees [2], never an event id, so [2] has to be what it can ask for.
        real_run, opened, plan = tools.run_tool, [], [
            {"tool": "search_archive", "args": {"query": "office lease investor"}},
            {"tool": "read_thread", "args": {"excerpt": 2}},
            {"tool": "read_thread", "args": {"event_id": 2}},
            {"tool": "read_thread", "args": {"excerpt": 99}}]

        def spy(cfg_, conn_, name, args, cite_):
            out = real_run(cfg_, conn_, name, args, cite_)
            if name == "read_thread":
                opened.append((args.get("event_id"), out))
            return out

        llm.json_object = lambda *_a, **_k: plan.pop(0)
        tools.run_tool = spy
        try:
            told = reason.converse(cfg, conn, "q?", max_steps=4)
        finally:
            llm.json_object, tools.run_tool = real, real_run
        second = next(s["event_id"] for s in told["sources"] if s["n"] == 2)
        rounds, prompts = [], []

        def again(_cfg, prompt, *_a, **_k):
            rounds.append(1)
            prompts.append(prompt)
            return {"tool": "recent_messages", "args": {"limit": 5 + len(rounds)}}

        llm.json_object = again
        try:
            told_again = reason.converse(cfg, conn, "what is new?", max_steps=4)
        finally:
            llm.json_object = real
        check("the same call again ends the looking",
              ([s["tool"] for s in told_again["steps"]], len(rounds)),
              (["recent_messages"], 2))
        check("it knows what day it is",
              db.scalar(conn, "SELECT now()").strftime("%Y-%m-%d") in prompts[0], True)
        check("read_thread opens the excerpt it was given",
              [e for e, _o in opened], [second, second, None])
        check("and says what it needs when there is no such excerpt",
              "number of an excerpt" in opened[2][1], True)

        check("until a date includes that date",
              "[" in tools.recent_messages(cfg, conn, {"since": "2025-03-11",
                                                       "until": "2025-03-11"}, cite),
              True)

        # ------------------------------------------------- closing a commitment
        with conn.cursor() as cur:
            cur.execute("DELETE FROM commitments")
        first, reply = [db.scalar(conn, "SELECT id FROM events WHERE external_id = %s",
                                  (x,)) for x in ("a1", "a2")]
        rahul = db.scalar(conn, "SELECT id FROM entities WHERE display_name LIKE 'Rahul%%'")
        when = db.scalar(conn, "SELECT ts FROM events WHERE id = %s", (first,))
        extract.save_commitment(conn, me_id, rahul, "i_owe", "send the signed lease",
                                None, when, first)

        def lease():
            return db.one(conn, "SELECT status, suggested_quote, suggested_event_id "
                                "FROM commitments WHERE description LIKE '%%signed lease%%'")

        prompts = []

        def says(**reply_):
            def fake(_cfg, prompt, *_a, **_k):
                prompts.append(prompt)
                return reply_ or None
            llm.json_object = fake
            try:
                return extract.check_open(cfg, conn)
            finally:
                llm.json_object = real

        check("a reply that cannot be read is tried again", (says(), says()), (0, 0))
        check("it was asked both times", len(prompts), 2)
        check("it is shown only what came later",
              ("before 20 March" in prompts[0], "I moved to Lisbon" in prompts[0]),
              (True, False))
        check("a quote nobody wrote is not evidence",
              (says(done=True, quote="I have sent it all"), lease()),
              (0, ("open", None, None)))
        check("a message is only paid for once",
              (says(done=True, quote="signed lease"), len(prompts)), (0, 3))
        with conn.cursor() as cur:
            cur.execute("UPDATE commitments SET checked_event_id = 0")
        check("a real quote is a question, not an answer",
              (says(done=True, quote="the Signed  lease"), lease()),
              (1, ("open", "the Signed lease", reply)))
        shown = tools.run_tool(cfg, conn, "open_commitments", {}, cite)
        check("the chat hears it is unconfirmed", "not confirmed" in shown, True)
        cid = db.scalar(conn, "SELECT id FROM commitments")
        check("not yet leaves it open and stops asking",
              (extract.answer(conn, cid, "keep"), lease(),
               says(done=True, quote="signed lease")), ("open", ("open", None, None), 0))
        check("done closes it", (extract.answer(conn, cid, "done"), lease()[0]),
              ("done", "done"))
        check("nothing else is an answer", extract.answer(conn, cid, "delete"), None)
        check("reworded, it stays closed", extract.save_commitment(
            conn, me_id, rahul, "i_owe", "send signed lease", None, when, first), False)
        check("another promise in that message does not", extract.save_commitment(
            conn, me_id, rahul, "i_owe", "pay the deposit", None, when, first), True)

        # ------------------------------------------------------- the reasoning loop
        text = reason.answer(cfg, conn, "what do I owe on the office lease?")
        check("the loop produced an answer", bool(text and text.strip()), True)
        logged = db.one(conn, "SELECT payload FROM agent_actions "
                              "WHERE kind = 'answer' ORDER BY id DESC LIMIT 1")
        check("the answer logged its tools",
              "search_archive" in (logged[0].get("tools") or []), True)
        check("the answer logged the events it used",
              len(logged[0].get("event_ids") or []), lambda n: n > 0)
        check("a filtered question seeds the search",
              bool(reason.answer(cfg, conn, "lease", entity_id=me_id,
                                 since=datetime(2025, 1, 1, tzinfo=timezone.utc))),
              True)

        # ---------------------------------------------------------------- the brief
        text = brief.run(cfg, conn, write_file=False)
        check("brief written", bool(text), True)
        check("brief covers commitments", "Commitments" in (text or ""), True)
        check("brief logged", db.scalar(
            conn, "SELECT count(*) FROM agent_actions WHERE kind = 'brief'"), 1)

        # ------------------------------------------------------------ the loop clock
        # `brief` ships disabled (schedule 0), so "every pass" means every pass with
        # a non-zero interval. Derived from the schedule, not restated here.
        enabled = [t for t in daemon.ORDER if int(cfg["schedule"].get(t, 0)) > 0]
        check("brief is disabled by default", "brief" in enabled, False)
        check("prefs runs after the fit it reads",
              daemon.ORDER.index("attention") < daemon.ORDER.index("prefs"), True)
        check("every enabled pass is due on a fresh database",
              daemon.due(cfg, conn), enabled)
        check("a failed pass is recorded, not raised",
              daemon.run_pass(cfg, conn, "sync"), False)
        check("a failed pass still moves its clock",
              "sync" in daemon.due(cfg, conn), False)
        check("the failure is visible in status",
              any("FAILED" in line for _t, line in daemon.status_lines(cfg, conn)),
              True)
        daemon.run_pass(cfg, conn, "persona")
        check("a run pass is no longer due", "persona" in daemon.due(cfg, conn), False)
        check("a pass comes due again once its interval passes",
              daemon.due(cfg, conn, now=datetime.now(timezone.utc)
                         + timedelta(days=2)), enabled)
        check("serve --once runs only what is due",
              daemon.serve(cfg, conn, once=True, only=["episodes"]), None)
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
