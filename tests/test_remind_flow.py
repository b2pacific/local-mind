"""Reminders: read right, said once, and never lost.

    python tests/test_remind_flow.py

The reading is plain code, checked against a fixed clock. The rest needs Postgres, no
model, and shows no banner: the notifier is a stand-in. Throwaway database, dropped at
the end.
"""
import sys
import tempfile
import threading
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent import chat, db, reason, remind                          # noqa: E402
from agent.config import load                                       # noqa: E402

DB = "personal_agent_remindtest"
TZ = ZoneInfo("America/New_York")
NOW = datetime(2026, 12, 25, 14, 20, tzinfo=TZ)                     # a Friday
fails = []


def check(name, got, want):
    ok = want(got) if callable(want) else got == want
    print("  %-60s %s  (%s)" % (name[:60], "ok " if ok else "FAIL", repr(got)[:90]))
    if not ok:
        fails.append(name)


READS = [
    ("remind me to call the plumber tomorrow at 10", "call the plumber", "12-26 10:00"),
    ("Remind me tomorrow at 10 to call the plumber.", "call the plumber", "12-26 10:00"),
    ("tomorrow at 10 remind me to call the plumber", "call the plumber", "12-26 10:00"),
    ("remind me about the plumber", "the plumber", "12-26 09:00"),
    ("remind me in 20 minutes to check the oven", "check the oven", "12-25 14:40"),
    ("remind me to stretch in half an hour", "stretch", "12-25 14:50"),
    ("remind me in 2 hours to move the car", "move the car", "12-25 16:20"),
    ("remind me in 3 days at 8am to water the plants", "water the plants", "12-28 08:00"),
    ("remind me in a week to call back", "call back", "01-01 14:20"),
    ("remind me on monday to pay rent", "pay rent", "12-28 09:00"),
    ("remind me on friday to pay rent", "pay rent", "01-01 09:00"),
    ("remind me next friday morning to renew the passport", "renew the passport",
     "01-01 09:00"),
    ("can you remind me at 6pm to call mom?", "call mom", "12-25 18:00"),
    ("remind me at 6 to call mom", "call mom", "12-25 18:00"),
    ("remind me at 9 to call mom", "call mom", "12-25 21:00"),
    ("remind me at 8 in the morning to run", "run", "12-26 08:00"),
    ("remind me at 1pm to eat", "eat", "12-26 13:00"),
    ("remind me tonight at 9 to take the bins out", "take the bins out", "12-25 21:00"),
    ("remind me tonight to take the bins out", "take the bins out", "12-25 20:00"),
    ("remind me today to write", "write", "12-25 15:20"),
    ("set a reminder for 3 Jan 9:30 am: dentist", "dentist", "01-03 09:30"),
    ("remind me January 3rd at noon to eat", "eat", "01-03 12:00"),
    ("remind me on the 15th to file taxes", "file taxes", "01-15 09:00"),
    ("remind me on the 31st to file taxes", "file taxes", "12-31 09:00"),
    ("remind me on 2027-02-01 to renew", "renew", "02-01 09:00"),
    ("please remind me to read the monday report tomorrow, thanks",
     "read the monday report", "12-26 09:00"),
    ("remind me to send the lease when I get home", "send the lease when I get home",
     "12-26 09:00"),
    ("remind me to buy 2 tickets for the 7:30 show at 5pm",
     "buy 2 tickets for the 7:30 show", "12-25 17:00"),
    ("remind me to book a table for 6", "book a table", "12-25 18:00"),
    ("remind me to ask Amma about the wedding in may", "ask Amma about the wedding in may",
     "12-26 09:00"),
]
NOT_ASKED = ["remind me what Rahul said about the deposit", "can you remind me who Vikram is?",
             "Nina wrote: remind me tomorrow", "what reminders do I have?",
             "did he remind me about it?"]
NO_TIME = ["remind me at 25 to run", "remind me on 30 feb to run", "remind me on 2020-01-01 "
           "to run", "remind me today at 9am to run", "remind me in 999999999 weeks to run"]


def main():
    print("reading a request")
    for message, what, when in READS:
        got = remind.read(message, NOW)
        check(message, got and got[1] and (got[0], got[1].strftime("%m-%d %H:%M")),
              (what, when))
    for message in NOT_ASKED:
        check(message, remind.read(message, NOW), None)
    for message in NO_TIME:
        check(message, remind.read(message, NOW)[1], None)
    eve = datetime(2027, 3, 13, 23, 30, tzinfo=TZ)
    check("an hour is an hour when the clocks change",
          remind.read("remind me in 3 hours to x", eve)[1].strftime("%H:%M"), "03:30")

    cfg = load()
    cfg.update(backend="mock", remind_hour=0,
               work_dir=tempfile.mkdtemp(prefix="agent-remind-"))
    base = cfg["db_url"].rsplit("/", 1)[0]
    cfg["db_url"] = base + "/" + DB
    admin = db.connect({**cfg, "db_url": base + "/postgres"})
    admin.execute("DROP DATABASE IF EXISTS %s WITH (FORCE)" % DB)
    admin.execute("CREATE DATABASE %s" % DB)
    said = []
    real, remind.notify = remind.notify, lambda _c, title, text: said.append((title, text))
    conn = db.connect(cfg)
    try:
        db.init_schema(cfg, conn)
        print("\nsetting one")
        got = reason.converse(cfg, conn, "remind me in 20 minutes to check the oven")
        rid, text, due = db.one(conn, "SELECT id, text, due_at FROM reminders")
        check("the reply says what was stored", (remind.say(due) in got["text"], text),
              (True, "check the oven"))
        session = chat.new_session(conn)
        turn = chat.turn(cfg, conn, session, "remind me about the plumber")
        check("one with no time says it chose one", "named no time" in turn["text"], True)
        check("it does not count as a search", turn["gate"]["searched"], False)
        chat.turn(cfg, conn, session, "remind me tomorrow")
        chat.turn(cfg, conn, session, "remind me today at 25 to run")
        check("nothing is stored without a subject or a time", db.scalar(
            conn, "SELECT count(*) FROM reminders"), 2)

        print("\nwhen it falls due")
        check("not before", (remind.fire(cfg, conn), said), (0, []))
        conn.execute("UPDATE reminders SET due_at = now() - interval '1 second' "
                     "WHERE id = %s", (rid,))
        remind.fire(cfg, conn)
        remind.fire(cfg, conn)
        check("it is said once", said, [("Reminder", "check the oven")])
        check("and stays on the page, first", [(r["text"], r["due"])
                                               for r in remind.panel(conn)],
              [("check the oven", True), ("the plumber", False)])
        check("putting it off", (remind.answer(cfg, conn, rid, "hour"),
                                 remind.panel(conn)[0]["due"]), ("waiting", False))
        check("one still waiting cannot be put off", remind.answer(cfg, conn, rid, "hour"),
              None)
        conn.execute("UPDATE reminders SET due_at = now() - interval '3 hours' "
                     "WHERE id = %s", (rid,))
        remind.fire(cfg, conn)
        check("a late one says when it was for", "(was for " in said[-1][1], True)
        check("done is done", (remind.answer(cfg, conn, rid, "done"),
                               remind.answer(cfg, conn, rid, "done")), ("done", None))
        check("nonsense is refused", remind.answer(cfg, conn, rid, "explode"), None)

        print("\ncommitments")
        del said[:]
        for what, days, status, quote in (
                ("today", 0, "open", None), ("yesterday", -1, "open", None),
                ("long ago", -30, "open", None), ("tomorrow", 1, "open", None),
                ("closed", 0, "done", None), ("looks done", 0, "open", "sent it")):
            conn.execute("INSERT INTO commitments (description, due_at, status, "
                         "suggested_quote) VALUES (%s, current_date + %s, %s, %s)",
                         (what, days, status, quote))
        remind.fire(dict(cfg, remind_commitments=False), conn)
        check("not when turned off", said, [])
        remind.fire(cfg, conn)
        remind.fire(cfg, conn)
        check("one banner for all that fell due, once", (
            len(said), said[0][1].endswith("(and 1 more, in the chat)")), (1, True))
        check("only the ones due and still open", sorted(w for (w,) in db.all_rows(
            conn, "SELECT description FROM commitments WHERE reminded_at IS NOT NULL")),
            ["today", "yesterday"])

        print("\nthe thread outlives the database going away")
        real_tick, remind.TICK_S = remind.TICK_S, 0.1
        stop = threading.Event()
        thread = threading.Thread(target=remind.loop, args=(cfg, stop), daemon=True)
        thread.start()
        time.sleep(0.5)
        db.all_rows(conn, "SELECT pg_terminate_backend(pid) FROM pg_stat_activity "
                          "WHERE datname = %s AND pid <> pg_backend_pid()", (DB,))
        conn.execute("INSERT INTO reminders (text, due_at) VALUES ('after', now())")
        until = time.time() + 10
        while ("Reminder", "after") not in said and time.time() < until:
            time.sleep(0.1)
        stop.set()
        thread.join(5)
        remind.TICK_S = real_tick
        check("and still says the next one", (said[-1], thread.is_alive()),
              (("Reminder", "after"), False))

        print("\nthe notifier")
        ran = []
        run, remind.subprocess.run = remind.subprocess.run, lambda cmd, **_k: ran.append(cmd)
        where, remind.sys.platform = remind.sys.platform, "darwin"
        try:
            nasty = '" & (do shell script "id") & "'
            try:
                real(cfg, "Reminder", nasty)
            except AttributeError:
                pass                                # the stand-in returns nothing
            check("words are handed over, never run", (ran[0][-1], any(
                nasty in part for part in ran[0][:-1])), (nasty, False))
            del ran[:]
            check("it can be turned off", (real(dict(cfg, remind_notify=False), "a", "b"),
                                           ran), (False, []))
        finally:
            remind.subprocess.run, remind.sys.platform = run, where
    finally:
        remind.notify = real
        conn.close()
        admin.execute("DROP DATABASE IF EXISTS %s WITH (FORCE)" % DB)
        admin.close()

    print("\n%s" % ("FAILED: " + ", ".join(fails) if fails else "all checks passed"))
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
