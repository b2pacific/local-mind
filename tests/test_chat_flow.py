"""The chat: the real HTTP server, driven over the loopback it refuses to leave.

    python tests/test_chat_flow.py

Starts the actual ThreadingHTTPServer on an ephemeral port, talks to it with urllib,
and checks the page, the turns, the citations, the verdict loop and the pass fence.
backend=mock, so no model is needed. Needs Postgres. Throwaway database, dropped at the
end.
"""
import base64
import json
import socket
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone
from http.server import ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent import act, attention, chat, cli, daemon, db, extract    # noqa: E402
from agent import gate, identity, index, ingest, llm                # noqa: E402
from agent import reason, tools                                    # noqa: E402
from agent import runtime                                          # noqa: E402
from agent.config import Unavailable, load                                       # noqa: E402
from agent.sources import gmail                                      # noqa: E402

ME = "me@example.com"
DB = "personal_agent_chattest"
fails = []


def check(name, got, want):
    ok = want(got) if callable(want) else got == want
    print("  %-56s %s  (%r)" % (name, "ok " if ok else "FAIL", repr(got)[:60]))
    if not ok:
        fails.append(name)


def msg(mid, thread, sender, to, subject, body, labels, when):
    headers = {
        "From": "<%s>" % sender, "To": "<%s>" % to, "Subject": subject,
        "Date": when.strftime("%a, %d %b %Y %H:%M:%S +0000"),
        "Content-Type": "text/plain; charset=utf-8",
    }
    raw = "".join("%s: %s\n" % kv for kv in headers.items()) + "\n" + body + "\n"
    return {"id": mid, "threadId": thread, "labelIds": labels,
            "snippet": body[:40], "sizeEstimate": len(raw),
            "internalDate": str(int(when.timestamp() * 1000)),
            "raw": base64.urlsafe_b64encode(raw.encode("utf-8")).decode("ascii")}


def archive():
    out, n = [], 0
    # Midnight today, so every timestamp below is a fixed hour regardless of when the
    # suite runs. hour_sin/hour_cos are real sensors; letting them drift with the wall
    # clock made this file pass or fail by time of day.
    now = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
    for i in range(12):
        when = (now - timedelta(days=40 - i * 3)).replace(hour=10)
        n += 1
        out.append(msg("in%d" % n, "t-%d" % i, "priya@client.com", ME,
                       "Lease question %d" % i,
                       "Can you confirm the office lease signing date this week?",
                       ["INBOX"], when))
        if i < 9:
            n += 1
            out.append(msg("my%d" % n, "t-%d" % i, ME, "priya@client.com",
                           "Re: Lease question %d" % i,
                           "Yes, Thursday works. I will send the scan the same day.",
                           ["SENT"], when + timedelta(hours=1)))
    for i in range(10):
        when = (now - timedelta(days=30 - i * 2)).replace(hour=3)
        n += 1
        out.append(msg("b%d" % n, "tb-%d" % i, "deals@shop.com", ME,
                       "Sale %d" % i, "Everything discounted, come and see.",
                       ["INBOX", "CATEGORY_PROMOTIONS", "UNREAD"], when))
    return out


def post(url, payload):
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode(), method="POST",
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.status, json.loads(r.read())


def get(url):
    with urllib.request.urlopen(url, timeout=60) as r:
        return r.status, r.read(), dict(r.headers)


def outages(cfg, conn, root):
    """The model and the database both go away sometimes. Neither is the end."""
    session = chat.new_session(conn)
    down = dict(cfg, backend="ollama", base_url="http://127.0.0.1:9")
    for name, call in (("chat", lambda: llm.chat(down, "s", "u")),
                       ("embed", lambda: llm.embed(down, ["x"])),
                       ("a tool call", lambda: llm._tool_call(down, "s", "u", []))):
        try:
            call()
            check("%s says the model is down" % name, "answered", "raised")
        except Unavailable as e:
            check("%s says the model is down" % name, "Is it running?" in str(e), True)

    real = reason.converse

    def gone(*_a, **_k):
        raise Unavailable("cannot reach the model server")

    reason.converse = gone
    try:
        post(root + "/api/chat", {"session": session, "message": "anyone there?"})
        check("the chat says so instead of hanging up", "answered", 503)
    except urllib.error.HTTPError as e:
        check("the chat says so instead of hanging up",
              (e.code, "model server" in json.loads(e.read())["error"]), (503, True))
    finally:
        reason.converse = real
    check("the question is kept", [r[1] for r in chat.history(conn, session)],
          ["anyone there?"])

    with conn.cursor() as cur:
        cur.execute("UPDATE events SET status = 'indexed'")
    check("indexing nothing does not need the model",
          index.run(dict(down, index_sources=["gmail"]), conn), 0)

    # A scheduler whose connection is cut opens another and does the pass again.
    ran, stop = [], threading.Event()

    def cut(_cfg, its):
        ran.append(its.info.backend_pid)
        if len(ran) == 1:
            db.scalar(conn, "SELECT pg_terminate_backend(%s)", (ran[0],))
            db.scalar(its, "SELECT 1")
        stop.set()

    kept = daemon.PASSES["gate"]
    daemon.PASSES["gate"] = cut
    with conn.cursor() as cur:
        cur.execute("DELETE FROM sync_state WHERE key = 'schedule'")
    loop = threading.Thread(target=daemon.loop, daemon=True, args=(
        dict(cfg, schedule={"gate": 3600}, serve_tick_s=5), None, stop))
    try:
        loop.start()
        loop.join(timeout=25)
    finally:
        stop.set()
        daemon.PASSES["gate"] = kept
    check("the scheduler outlives a dropped connection",
          (loop.is_alive(), len(set(ran))), (False, 2))


def leftovers(cfg, conn):
    """A task the last run never finished."""
    session = chat.new_session(conn)
    task = act._new_task(conn, "web", "find a flight", session)
    act._propose(conn, task, "May I?", {"action": "click"})
    check("a task left running is closed at the next start", act.recover(conn), 1)
    check("its question is withdrawn", act.pending(conn), [])
    check("and the conversation is told",
          chat.history(conn, session)[-1][1].startswith("Failed — find a flight"), True)
    check("once", act.recover(conn), 0)


def the_page(conn, root):
    """What the page does with an answer that arrives after its turn is over."""
    from playwright.sync_api import sync_playwright
    session = chat.new_session(conn)
    chat.add_turn(conn, session, "user", "look it up")
    with conn.cursor() as cur:
        cur.execute("INSERT INTO commitments (description, suggested_quote) "
                    "VALUES ('the lease scan', '<b>sent</b> it'), ('the other', NULL)")
    with sync_playwright() as p:
        browser = p.chromium.launch()
        try:
            page = browser.new_page()
            page.goto(root + "/")
            page.wait_for_selector("#turns >> text=look it up")
            check("the gate's label is the configured one",
                  "/%d)" % load()["gate_min_labels"] in page.inner_text("#stat")
                  or "gate fitted" in page.inner_text("#stat"), True)
            elsewhere = chat.new_session(conn)
            chat.add_turn(conn, elsewhere, "user", "another window")
            chat.add_turn(conn, session, "agent", "Done — it is on Tuesday")
            chat.add_turn(conn, elsewhere, "agent", "another window too")
            page.evaluate("refresh()")
            page.wait_for_timeout(500)
            text = page.inner_text("#turns")
            check("a late answer appears, and only in its own conversation",
                  ("on Tuesday" in text, "another window" in text), (True, False))
            row = page.locator(".owe", has_text="the lease scan")
            check("a finished commitment is shown with its evidence, as text",
                  ("<b>sent</b> it" in row.inner_text(), row.locator("b").count()),
                  (True, 0))
            row.locator("[data-said=done]").click()
            page.wait_for_selector(".closed")
            check("one click closes it", db.scalar(
                conn, "SELECT status FROM commitments WHERE description = "
                      "'the lease scan'"), "done")
            page.click(".closed [data-said=open]")
            page.wait_for_selector(".closed", state="detached")
            check("and another takes that back", db.one(
                conn, "SELECT status, closed_at FROM commitments WHERE description = "
                      "'the lease scan'"), ("open", None))
            page.evaluate("poll()")
            page.wait_for_function("polling === null", timeout=9000)
            check("watching a pass ends when the pass does", True, True)
            page.fill("#input", "what about the lease?")
            page.click("#send")
            page.wait_for_function("!busy", timeout=20000)
            page.wait_for_timeout(600)
            check("an exchange is shown once", page.inner_text("#turns").count(
                "what about the lease?"), 1)
            page.route("**/api/chat", lambda r: r.fulfill(
                status=503, content_type="application/json",
                body='{"error": "the model is down"}'))
            page.fill("#input", "try this")
            page.click("#send")
            page.wait_for_function("!busy", timeout=20000)
            page.evaluate("refresh()")
            page.wait_for_timeout(500)
            check("a failure says why and gives the message back",
                  ("the model is down" in page.inner_text("#turns"),
                   page.input_value("#input")), (True, "try this"))
        finally:
            browser.close()


def as_it_happens(cfg, conn, root):
    """An answer heard while it is written, and a commitment closed by saying so."""
    def lines(message, session):
        req = urllib.request.Request(
            root + "/api/chat", headers={"Content-Type": "application/json"},
            data=json.dumps({"session": session, "message": message,
                             "stream": True}).encode())
        with urllib.request.urlopen(req, timeout=60) as res:
            return [json.loads(line) for line in res]

    print("\nas it happens")
    session = chat.new_session(conn)
    got = lines("what about the lease?", session)
    check("the tools, then the words, then the whole turn",
          [next(iter(e)) for e in got], ["step", "text", "done"])
    check("and the turn is the stored one", got[-1]["done"]["text"],
          chat.history(conn, session)[-1][1])
    real = llm.chat

    def fails_late(*args, on_text=None, **kw):
        if not on_text:
            return real(*args, **kw)    # choosing a step, not answering
        on_text("half an ans")
        raise Unavailable("the model went away")

    llm.chat = fails_late
    try:
        got = lines("and then?", session)
    finally:
        llm.chat = real
    check("a failure half way is said, not left hanging", got[-1],
          {"error": "the model went away"})

    released, answered = threading.Event(), threading.Event()

    def slow(*args, on_text=None, **kw):
        if not on_text:
            return real(*args, **kw)    # choosing a step, not answering
        on_text("one")
        released.wait(10)
        for _ in range(50):
            on_text("two " * 5000)
        answered.set()
        return "the whole answer"

    llm.chat = slow
    try:
        body = json.dumps({"session": session, "message": "walk away",
                           "stream": True}).encode()
        sock = socket.create_connection(("127.0.0.1", int(root.rsplit(":", 1)[1])))
        sock.sendall(b"POST /api/chat HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: "
                     b"application/json\r\nContent-Length: %d\r\n\r\n%s"
                     % (len(body), body))
        seen = b""
        while b'"one"' not in seen:
            seen += sock.recv(4096)
        sock.close()
        released.set()
        answered.wait(10)
        for _ in range(50):
            if chat.history(conn, session)[-1][1] == "the whole answer":
                break
            time.sleep(0.1)
    finally:
        llm.chat = real
    check("closing the page does not lose the answer",
          chat.history(conn, session)[-1][1], "the whole answer")
    check("thinking is never shown, even half of it",
          [llm._visible(t) for t in ("<thi", "<think>hm", "<think>hm</think>Yes", "a <b",
                                     "Yes<think>")], ["", "", "Yes", "a <b", "Yes"])

    with conn.cursor() as cur:
        cur.execute("INSERT INTO commitments (description) VALUES ('call the plumber') "
                    "RETURNING id")
        cid = cur.fetchone()[0]
    real_step, asked = llm.json_object, []

    def hears(number, when="past", which="ticks it off"):
        def model(_cfg, prompt, *_a, tag=None, **_k):
            asked.append(tag)
            return {"heard": {"number": number, "when": when}, "tick": {"which": which}
                    }.get(tag, {"tool": "answer", "answer": "ok"})
        return model

    def suggestions():
        return db.all_rows(conn, "SELECT status, suggested_quote FROM commitments "
                                 "WHERE id = %s", (cid,))[0]

    try:
        for said in ((0,), (99,), ("1",), (None,), (1, "not yet"),
                     (1, "past", "still to do"), (1, "past", None)):
            llm.json_object = hears(*said)
            lines("nice weather", session)
        check("nothing is marked unless both answers say so", suggestions(),
              ("open", None))
        del asked[:]
        lines("did I call the plumber?", session)
        check("a question is not even considered",
              "heard" in asked, False)
        llm.json_object = hears(1)              # the newest is listed first
        got = lines("I called the plumber", session)
    finally:
        llm.json_object = real_step
    check("saying so closes nothing, and keeps my words", suggestions(),
          ("open", "I called the plumber"))
    check("and it does not go looking", [s["tool"] for s in got[-1]["done"]["steps"]],
          ["mark_done"])
    check("nor does it count as a search", db.scalar(
        conn, "SELECT searched FROM chat_turns WHERE id = %s", (got[-1]["done"]["turn"],)),
        False)
    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        browser = p.chromium.launch()
        try:
            page = browser.new_page()
            page.goto(root + "/")
            page.click(".finish [data-said=done]")
            page.wait_for_function("!document.querySelector('.finish button')")
            check("the button under the answer does", db.scalar(
                conn, "SELECT status FROM commitments WHERE id = %s", (cid,)), "done")

            page.click("#fresh")
            page.wait_for_function("document.querySelector('#past').value === ''")
            check("a new conversation is empty", page.inner_text("#turns"), "")
            page.select_option("#past", str(session))
            page.wait_for_selector("#turns >> text=I called the plumber")
            check("and the old one is a choice away",
                  page.evaluate("session"), session)
            hold = threading.Event()

            def slow_answer(*args, on_text=None, **kw):
                if not on_text:
                    return real(*args, **kw)    # choosing a step, not answering
                on_text("The lease is <i>nearly")
                hold.wait(10)
                return "The lease is nearly signed."

            llm.chat = slow_answer
            try:
                page.fill("#input", "how is the lease?")
                page.click("#send")
                page.wait_for_selector("text=The lease is <i>nearly")
                check("words are on the page before the answer is finished",
                      page.is_disabled("#send"), True)
                hold.set()
                page.wait_for_function("!busy", timeout=20000)
                page.wait_for_timeout(500)
                check("then the finished one, once", page.inner_text("#turns").count(
                    "The lease is"), 1)
            finally:
                hold.set()
                llm.chat = real
        finally:
            browser.close()
    with conn.cursor() as cur:
        cur.execute("DELETE FROM commitments WHERE id = %s", (cid,))


def reading_and_tidying(cfg, conn, root):
    """What a citation opens, and conversations found, renamed and deleted."""
    print("\ncitations and conversations")
    start = datetime(2025, 5, 1, 9, tzinfo=timezone.utc)
    ingest.insert_many(conn, [{
        "source": "whatsapp", "external_id": "talk%d" % i, "thread_id": "Talk",
        "ts": start + timedelta(minutes=i), "sender": "Asha", "recipients": [],
        "subject": None, "from_me": i % 2 == 1, "kind": "human",
        "text": "<b>line %d</b>" % i, "raw": "{}"} for i in range(30)])
    line = db.scalar(conn, "SELECT id FROM events WHERE external_id = 'talk15'")
    mail = db.scalar(conn, "SELECT id FROM events WHERE source = 'gmail' LIMIT 1")
    got = chat.message(cfg, conn, line)["messages"]
    check("a chat line comes with what surrounds it",
          ([m["text"] for m in got if m["cited"]], got[0]["text"], len(got)),
          (["<b>line 15</b>"], "<b>line 9</b>", 18))
    check("a mail comes alone, and in full", chat.message(cfg, conn, mail)["messages"][0][
        "text"], db.scalar(conn, "SELECT text FROM events WHERE id = %s", (mail,)))
    for bad in ("999999", "x", ""):
        try:
            get(root + "/api/message?id=" + bad)
            check("no such message (%r)" % bad, "served", "refused")
        except urllib.error.HTTPError as e:
            check("no such message (%r)" % bad, e.code, 404)

    keep, lose = chat.new_session(conn), chat.new_session(conn)
    for sid, asked in ((keep, "the same question"), (lose, "the same question"),
                       (lose, "only about zebras")):
        chat.add_turn(conn, sid, "user", asked)
        conn.execute("INSERT INTO agent_actions (kind, question) VALUES ('answer', %s)",
                     (asked,))
    chat.add_turn(conn, lose, "agent", "See [1, 7].",
                  steps=[{"tool": "search_archive", "args": {}}],
                  sources=[{"n": 1, "event_id": line, "ts": "2025-05-01 09:15",
                            "source": "whatsapp", "sender": "Asha", "subject": ""}])
    check("found by what was said, whatever the case",
          [s["id"] for s in chat.sessions(conn, words="ZEBRAS")], [lose])
    check("a wildcard is only a character", chat.sessions(conn, words="%z"), [])
    check("a name cannot be blank", chat.rename(conn, lose, "  "), None)
    task = act._new_task(conn, "web", "look up zebras", lose)
    try:
        post(root + "/api/forget", {"id": lose})
        check("not while its browser task runs", "deleted", "refused")
    except urllib.error.HTTPError as e:
        check("not while its browser task runs", e.code, 409)
    conn.execute("UPDATE act_tasks SET status = 'done' WHERE id = %s", (task,))

    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        browser = p.chromium.launch()
        try:
            page = browser.new_page()
            page.goto(root + "/")
            page.wait_for_selector("#turns .cite")
            check("only a number with a source can be pressed",
                  page.locator("#turns .cite").all_inner_texts(), ["1"])
            page.click("#turns .cite")
            page.wait_for_selector("#original .cited")
            check("it opens the message, as text",
                  page.inner_text("#original .cited .text"), "<b>line 15</b>")
            page.click("#original [data-close]")
            page.click("#manage")
            page.fill("#words", "zebras")
            page.wait_for_function(
                "document.querySelectorAll('#convs .conv').length === 1")
            answers = ["Zebra facts", None]
            page.on("dialog", lambda d: d.accept(answers.pop(0) or ""))
            page.click("[data-do=rename]")
            page.wait_for_selector("#convs >> text=Zebra facts")
            check("renamed", db.scalar(conn, "SELECT title FROM chat_sessions "
                                             "WHERE id = %s", (lose,)), "Zebra facts")
            page.click("[data-do=forget]")
            page.wait_for_selector("#convs >> text=Nothing found")
            check("deleting the open one moves to the latest left",
                  page.evaluate("session"), chat.latest_session(conn))
        finally:
            browser.close()
    check("nothing of it is kept", [db.scalar(conn, q) for q in (
        "SELECT count(*) FROM chat_turns WHERE text LIKE '%%zebras%%'",
        "SELECT count(*) FROM agent_actions WHERE question LIKE '%%zebras%%'",
        "SELECT count(*) FROM act_tasks WHERE task LIKE '%%zebras%%'")], [0, 0, 0])
    check("what another conversation also asked is", db.scalar(
        conn, "SELECT count(*) FROM agent_actions WHERE question = 'the same question'"),
        2)
    chat.forget(conn, keep)
    conn.execute("DELETE FROM events WHERE thread_id = 'Talk'")


def starting_over(cfg, conn):
    """reset --derived: everything learned goes, everything said stays."""
    args = cli.build_parser().parse_args(["reset", "--derived", "--yes"])
    vector = db.vec_literal([0.1] * int(cfg["embed_dim"]))
    with conn.cursor() as cur:
        cur.execute("DELETE FROM escalations")
        cur.execute("INSERT INTO escalations (event_id, score, status) SELECT id, 1, "
                    "CASE WHEN row_number() OVER (ORDER BY id) = 1 THEN 'right' "
                    "ELSE 'open' END FROM events ORDER BY id LIMIT 3")
        cur.execute("UPDATE chat_turns SET embedding = %s::vector "
                    "WHERE needed IS NOT NULL", (vector,))
    for key in ("gmail", "prefs_stated_watermark", "schedule", "persona"):
        db.set_state(conn, key, {"event_id": 9})

    def counts():
        return [db.scalar(conn, "SELECT count(*) FROM " + t)
                for t in ("events", "chat_turns", "event_signals", "entities")]

    extract.answer(conn, db.scalar(conn, "SELECT id FROM commitments WHERE "
                                         "description = 'the lease scan'"), "dropped")
    before = counts()
    cli.cmd_reset(cfg, conn, args)
    check("reset --derived keeps what was seen and said", counts(), before)
    check("and the verdicts, but not the open queue",
          db.all_rows(conn, "SELECT status FROM escalations"), [("right",)])
    check("and the commitments I closed, but no others", db.all_rows(
        conn, "SELECT description, status FROM commitments"),
        [("the lease scan", "dropped")])
    check("it forgets how far each layer had read", db.all_rows(
        conn, "SELECT key FROM sync_state WHERE key <> 'chat_times_fixed'"),
        [("gmail",)])
    check("no ruling is usable until it is embedded again", gate.labelled(conn), [])
    gate.run_fit(cfg, conn)
    check("and the gate does that itself", len(gate.labelled(conn)), lambda n: n >= 1)


def main():
    cfg = load()
    cfg["backend"] = "mock"
    cfg["my_name"] = "Me Myself"
    cfg["my_emails"] = [ME]
    cfg["attention_min_labels"] = 10
    # Five messages are held out to choose the cut-off, so which five decides whether
    # anything clears it. This is a split where something does.
    cfg["attention_seed"] = 41
    cfg["attention_signal_min_messages"] = 2
    cfg["work_dir"] = tempfile.mkdtemp(prefix="agent-chat-work-")

    base = cfg["db_url"].rsplit("/", 1)[0]
    cfg["db_url"] = base + "/" + DB
    admin = db.connect({**cfg, "db_url": base + "/postgres"})
    with admin.cursor() as cur:
        cur.execute("DROP DATABASE IF EXISTS %s WITH (FORCE)" % DB)
        cur.execute("CREATE DATABASE %s" % DB)
    admin.close()

    conn = db.connect(cfg)
    httpd = None
    try:
        db.init_schema(cfg, conn)
        rows = [gmail.parse_message(m, {ME}) for m in archive()]
        ingest.insert_many(conn, rows)
        identity.run(cfg, conn)
        ingest.record_signals(
            conn, "gmail",
            [(r["external_id"], "trashed") for r in rows if "shop.com" in r["sender"]])
        attention.run_features(cfg, conn)
        attention.run_signal_directions(cfg, conn)
        attention.run_train(cfg, conn)
        attention.run_escalate(cfg, conn)

        # ---------------------------------------------- the server, really running
        passes = chat.Passes(cfg)
        httpd = ThreadingHTTPServer(("127.0.0.1", 0), chat.handler(cfg, passes))
        port = httpd.server_address[1]
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        root = "http://127.0.0.1:%d" % port

        status, body, headers = get(root + "/")
        page = body.decode("utf-8")
        check("the page is served", status, 200)
        check("it is a complete document", page.startswith("<!doctype html>"), True)
        check("it loads nothing from the network",
              "http://" in page or "https://" in page, False)
        check("it refuses to be framed",
              headers.get("X-Frame-Options"), "DENY")
        check("it is never cached", headers.get("Cache-Control"), "no-store")

        status, state = 0, None
        status, body, _h = get(root + "/api/state")
        state = json.loads(body)
        check("state opens a session", bool(state.get("session")), True)
        check("state carries the queue", isinstance(state.get("queue"), list), True)
        check("state names the passes it will run",
              "sync" in (state.get("names") or []), True)
        check("the overview counts the archive",
              state["overview"]["messages"], len(rows))

        # ------------------------------ another website can address this port too
        def knock(path, headers, payload=None):
            req = urllib.request.Request(
                root + path, headers=headers,
                data=None if payload is None else json.dumps(payload).encode())
            try:
                with urllib.request.urlopen(req, timeout=30) as r:
                    return r.status
            except urllib.error.HTTPError as e:
                return e.code

        as_json = {"Content-Type": "application/json"}
        here = "127.0.0.1:%d" % port
        check("a hostname pointed at loopback cannot read the archive",
              knock("/api/state", {"Host": "evil.example:%d" % port}), 403)
        check("localhost still can",
              knock("/api/state", {"Host": "localhost:%d" % port}), 200)
        check("another site cannot post",
              knock("/api/session", dict(as_json, Origin="https://evil.example"), {}),
              403)
        check("nor can another port on this machine",
              knock("/api/session", dict(as_json, Origin="http://127.0.0.1:1"), {}), 403)
        check("nor a page with no origin to give",
              knock("/api/session", dict(as_json, Origin="null"), {}), 403)
        check("a form cannot, because it cannot send json",
              knock("/api/session", {"Content-Type": "text/plain"}, {}), 403)
        check("the page itself can",
              knock("/api/session", dict(as_json, Origin="http://" + here), {}), 200)
        check("with --expose an address is served and a name is not",
              [bool(chat.foreign({"Host": h}, "0.0.0.0"))
               for h in ("192.168.1.20:8765", "evil.example")], [False, True])

        # --------------------------------------------------------- a real exchange
        status, first = post(root + "/api/chat",
                             {"session": state["session"],
                              "message": "what do I owe Priya on the lease?"})
        check("a turn comes back", status, 200)
        check("it answered", bool(first.get("text")), True)
        check("it says which tools it used",
              bool(first.get("steps")), True)
        check("it cites what it read",
              all({"n", "event_id", "ts"} <= set(s) for s in first["sources"]), True)

        status, second = post(root + "/api/chat",
                              {"session": first["session"],
                               "message": "and what about last month?"})
        check("a second turn reuses the session",
              second["session"], first["session"])
        stored = chat.history(conn, first["session"])
        check("both exchanges were recorded", len(stored), 4)
        check("the roles alternate",
              [r for r, _t, _s, _src, _c, _i in stored],
              ["user", "agent", "user", "agent"])
        check("the follow-up saw the earlier turns",
              len([1 for role, _t, _s, _src, _c, _i in stored
                   if role == "user"]), 2)

        # ------------------------- what the archive said may not choose a web search
        fresh = chat.new_session(conn)
        check("a new conversation has not read the archive",
              chat.archive_seen(conn, fresh), False)
        chat.add_turn(conn, fresh, "agent", "x", steps=[{"tool": "browse", "args": {}}])
        check("browsing alone does not count", chat.archive_seen(conn, fresh), False)
        check("a conversation that searched has",
              chat.archive_seen(conn, first["session"]), True)

        asked, real_run, real_step = [], tools.run_tool, llm.json_object

        def plan(*names):
            left = list(names)
            llm.json_object = lambda *_a, **_k: (
                {"tool": left.pop(0), "args": {"task": "t", "query": "q",
                                               "_confirm": False}}
                if left else {"tool": "answer", "answer": "ok"})

        def spy(cfg_, conn_, name, args, cite):
            if name == "browse":
                asked.append(args.get("_confirm"))
                return "found"
            return real_run(cfg_, conn_, name, args, cite)

        tools.run_tool = spy
        try:
            plan("browse")
            reason.converse(cfg, conn, "q")
            plan("search_archive", "browse")
            reason.converse(cfg, conn, "q")
            plan("browse")
            reason.converse(cfg, conn, "q", archive_seen=True)
        finally:
            tools.run_tool, llm.json_object = real_run, real_step
        check("a task is confirmed once the archive was read, whatever the model says",
              asked, [False, True, True])

        # ------------------------------------------------------- the verdict fence
        open_now = chat.queue(conn)
        if open_now:
            status, verdict = post(root + "/api/verdict",
                                   {"id": open_now[0]["id"], "status": "wrong"})
            check("a verdict is accepted", status, 200)
            check("it feeds the fit", verdict["verdicts"], lambda n: n >= 1)
            check("and leaves the queue",
                  [e["id"] for e in verdict["queue"]],
                  lambda ids: open_now[0]["id"] not in ids)
            check("a verdict can be changed, so a slip is not permanent",
                  chat.verdict(conn, open_now[0]["id"], "right"), lambda n: n >= 1)
        else:
            check("the queue had something to vote on", open_now, lambda q: bool(q))

        try:
            post(root + "/api/verdict", {"id": 999999, "status": "wrong"})
            check("a verdict on nothing is refused", "accepted", "refused")
        except urllib.error.HTTPError as e:
            check("a verdict on nothing is refused", e.code, 400)

        try:
            post(root + "/api/verdict", {"id": open_now[0]["id"] if open_now else 1,
                                         "status": "delete everything"})
            check("only right and wrong are verdicts", "accepted", "refused")
        except urllib.error.HTTPError as e:
            check("only right and wrong are verdicts", e.code, 400)



        # -------------------------------- a greeting is not a question for the archive
        # The loop used to force a search whenever it had gathered nothing, so "hi"
        # came back as a report about an unrelated email. A chosen answer is now
        # distinguished from a loop that failed.
        real_json = llm.json_object
        calls = []

        def answers_at_once(cfg_, prompt, schema, **kw):
            calls.append(prompt)
            return {"thought": "nothing to look up", "tool": "answer",
                    "args": {}, "answer": "Hello. Ask me about your mail."}

        llm.json_object = answers_at_once
        try:
            greeted = reason.converse(cfg, conn, "hi")
        finally:
            llm.json_object = real_json
        check("a greeting runs no tool", greeted["steps"], [])
        check("and cites nothing", greeted["sources"], [])
        check("and still gets a reply", bool(greeted["text"].strip()), True)
        check("the loop was asked once, not four times", len(calls), 1)
        check("the step prompt offers the no-tool option",
              "with no tool call at all" in calls[0], True)
        check("but names no kind of message to skip",
              [w for w in ("greeting", "thanks", "acknowledgement", "pleasantr",
                           "small talk", "chit")
               if w in reason.STEP_PROMPT.lower()], [])

        # A loop that genuinely fails still falls back to one search, as before.
        def returns_nothing(cfg_, prompt, schema, **kw):
            return None

        llm.json_object = returns_nothing
        try:
            broken = reason.converse(cfg, conn, "what did Priya say about the lease?")
        finally:
            llm.json_object = real_json
        check("an unusable step still falls back to a search",
              [s["tool"] for s in broken["steps"]], ["search_archive"])

        # The no-evidence reply is forbidden from claiming anything about the archive.
        # The no-search reply answers like any assistant, and draws its one line
        # around claims about this person's life rather than around knowledge.
        check("the reply prompt still fences off their own life",
              all(w in reason.REPLY_PROMPT
                  for w in ("THEIR mail", "plans, dates", "You have not looked")), True)
        check("but lets it answer and draft otherwise",
              all(w in reason.REPLY_PROMPT
                  for w in ("Use what you know", "write it")), True)
        # Opening with it is what made the model recite it: "I have no information
        # about Alex 1 because I have not looked."
        check("and never opens by announcing that nothing was looked up",
              [w for w in ("Nothing was looked up", "no evidence in front of you")
               if w in reason.REPLY_PROMPT], [])
        check("and keeps the person's name out of the prohibitions",
              "{NAME}" in reason.REPLY_PROMPT, False)


        # ----------------------------------- my verdict on whether it should have looked
        searched_turn = db.scalar(
            conn, "SELECT id FROM chat_turns WHERE role = 'user' AND searched "
                  "ORDER BY id LIMIT 1")
        check("a searching turn was recorded for the gate",
              searched_turn, lambda v: v is not None)
        status, ruled = post(root + "/api/needed",
                             {"turn": searched_turn, "needed": False})
        check("a verdict on a turn is accepted", status, 200)
        check("it counts", ruled["ruled"], 1)
        check("and it overrides what was inferred from the citation count",
              db.scalar(conn, "SELECT needed FROM chat_turns WHERE id = %s",
                        (searched_turn,)), False)
        pool = gate.labelled(conn)
        check("the gate reads the verdict, not the guess",
              any(y == 0.0 for _v, y in pool), True)
        status, flipped = post(root + "/api/needed",
                               {"turn": searched_turn, "needed": True})
        check("a verdict can be changed",
              db.scalar(conn, "SELECT needed FROM chat_turns WHERE id = %s",
                        (searched_turn,)), True)
        try:
            post(root + "/api/needed", {"turn": 999999, "needed": True})
            check("a verdict on no turn is refused", "accepted", "refused")
        except urllib.error.HTTPError as e:
            check("a verdict on no turn is refused", e.code, 400)

        # ------------------------------------- decisions the agent will not take alone
        pair = db.all_rows(
            conn, "SELECT id, display_name FROM entities WHERE NOT is_me ORDER BY id")
        check("there are entities to confuse", len(pair), lambda n: n >= 2)
        review_id = db.scalar(
            conn,
            "INSERT INTO identity_review (kind, value, display_name, entity_id, "
            "    candidate_entity_id, reason) "
            "VALUES ('email', 'p.sharma@client.com', 'P Sharma', %s, %s, "
            "        'display name resembles existing entity') RETURNING id",
            (pair[0][0], pair[1][0]))
        status, body, _h = get(root + "/api/state")
        state2 = json.loads(body)
        check("the chat surfaces the decision",
              [r["id"] for r in state2["reviews"]], [review_id])
        check("and counts it where you will see it",
              state2["overview"]["decisions"], 1)

        status, decided = post(root + "/api/review",
                               {"id": review_id, "action": "reject"})
        check("keeping them apart is accepted", status, 200)
        check("the decision leaves the queue", decided["left"], 0)
        check("both people survive a reject",
              db.scalar(conn, "SELECT count(*) FROM entities WHERE NOT is_me"),
              len(pair))

        merge_id = db.scalar(
            conn,
            "INSERT INTO identity_review (kind, value, display_name, entity_id, "
            "    candidate_entity_id, reason) "
            "VALUES ('email', 'p2@client.com', 'P2', %s, %s, 'test') RETURNING id",
            (pair[0][0], pair[1][0]))
        status, merged = post(root + "/api/review",
                              {"id": merge_id, "action": "merge"})
        check("merging is accepted", status, 200)
        check("merging really removes an entity",
              db.scalar(conn, "SELECT count(*) FROM entities WHERE NOT is_me"),
              len(pair) - 1)
        check("no reference is orphaned by the merge",
              db.scalar(conn, "SELECT count(*) FROM event_entities ee "
                              "LEFT JOIN entities e ON e.id = ee.entity_id "
                              "WHERE e.id IS NULL"), 0)

        try:
            post(root + "/api/review", {"id": merge_id, "action": "merge"})
            check("a decision cannot be taken twice", "accepted", "refused")
        except urllib.error.HTTPError as e:
            check("a decision cannot be taken twice", e.code, 400)
        try:
            post(root + "/api/review", {"id": review_id, "action": "drop table"})
            check("only merge and reject are decisions", "accepted", "refused")
        except urllib.error.HTTPError as e:
            check("only merge and reject are decisions", e.code, 400)

        try:
            post(root + "/api/commitment", {"id": 999999, "said": "done"})
            check("closing nothing is refused", "accepted", "refused")
        except urllib.error.HTTPError as e:
            check("closing nothing is refused", e.code, 400)

        # ------------------------------------------ overruling a clustered label
        who = db.scalar(conn, "SELECT id FROM entities WHERE NOT is_me LIMIT 1")
        status, labelled = post(root + "/api/relabel",
                                {"id": who, "label": "My Co-founder!"})
        check("a label I give is normalized", labelled["label"], "my_co_founder")
        check("and it locks against re-clustering",
              db.scalar(conn, "SELECT audience_locked FROM entities WHERE id = %s",
                        (who,)), True)
        status, released = post(root + "/api/relabel", {"id": who, "label": ""})
        check("an empty label hands them back to the clustering",
              db.scalar(conn, "SELECT audience_locked FROM entities WHERE id = %s",
                        (who,)), False)
        try:
            post(root + "/api/relabel", {"id": 999999, "label": "x"})
            check("relabelling nobody is refused", "accepted", "refused")
        except urllib.error.HTTPError as e:
            check("relabelling nobody is refused", e.code, 400)

        # --------------------------------------------------------- the pass fence
        # A local-only pass: `sync` would reach for Gmail from a background thread.
        ok, detail = passes.start("audiences")
        check("a known pass starts", ok, True)
        ok2, detail2 = passes.start("extract")
        check("only one pass runs at a time", ok2, False)
        ok3, detail3 = passes.start("rm -rf /")
        check("an unknown pass is refused", ok3, False)
        check("and says so plainly", "no pass called" in detail3, True)

        try:
            post(root + "/api/nonsense", {})
            check("an unknown endpoint 404s", "served", "404")
        except urllib.error.HTTPError as e:
            check("an unknown endpoint 404s", e.code, 404)


        # ------------------------------ the agent: scheduler and chat, one process
        agent = runtime.Agent({**cfg, "schedule": {"audiences": 0}})
        bound = agent.start_chat("127.0.0.1", 0, False)
        threading.Thread(target=agent.httpd.serve_forever, daemon=True).start()
        agent.start_scheduler()
        time.sleep(0.6)
        check("the scheduler runs beside the chat",
              agent.scheduler_state()["running"], True)
        with urllib.request.urlopen(
                "http://127.0.0.1:%d/api/state" % bound, timeout=30) as r:
            live = json.loads(r.read())
        check("the page reports the scheduler as on",
              live["scheduler"]["running"], True)
        agent.shutdown()
        agent.scheduler.join(timeout=20)
        check("one shutdown stops both", agent.scheduler.is_alive(), False)
        agent.httpd.server_close()
        check("the chat alone leaves the scheduler off",
              runtime.Agent(cfg).scheduler_state(),
              {"running": False, "enabled": False})

        # ------------------------------------------------- things that go wrong
        long = chat.new_session(conn)
        for i in range(6):
            chat.add_turn(conn, long, "user", "turn %d" % i)
        check("a long conversation remembers its end, in order",
              [r[1] for r in chat.history(conn, long, limit=3)],
              ["turn 3", "turn 4", "turn 5"])
        while passes.state()["running"]:
            time.sleep(0.1)
        outages(cfg, conn, root)
        leftovers(cfg, conn)
        the_page(conn, root)
        as_it_happens(cfg, conn, root)
        reading_and_tidying(cfg, conn, root)
        starting_over(cfg, conn)

        # ------------------------------------------ it never leaves this machine
        src = Path("agent/chat.py").read_text(encoding="utf-8")
        check("the host is asserted loopback before listening",
              "assert_loopback(host, expose)" in src, True)
        for host in ("10.0.0.5", "0.0.0.0", "192.168.1.20"):
            try:
                chat.assert_loopback(host, False)
                fails.append("refuses %s" % host)
                print("  refuses %-46s FAIL" % host)
            except SystemExit:
                print("  refuses %-46s ok " % host)
        check("--expose is the only way past it",
              chat.assert_loopback("10.0.0.5", True), None)
        check("the chat sends no mail and holds no send scope",
              "send" in src.lower() and "gmail.send" in src, False)
    finally:
        if httpd:
            httpd.shutdown()
            httpd.server_close()
        conn.close()
        admin = db.connect({**cfg, "db_url": base + "/postgres"})
        with admin.cursor() as cur:
            cur.execute("DROP DATABASE IF EXISTS %s WITH (FORCE)" % DB)
        admin.close()

    print("\n%d check(s) failed" % len(fails) if fails else "\nall checks passed")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
