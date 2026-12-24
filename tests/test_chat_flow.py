"""The chat: the real HTTP server, driven over the loopback it refuses to leave.

    python tests/test_chat_flow.py

Starts the actual ThreadingHTTPServer on an ephemeral port, talks to it with urllib,
and checks the page, the turns, the citations, the verdict loop and the pass fence.
backend=mock, so no model is needed. Needs Postgres. Throwaway database, dropped at the
end.
"""
import base64
import json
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

from agent import attention, chat, db, gate, identity, ingest, llm  # noqa: E402
from agent import reason, tools                                    # noqa: E402
from agent import runtime                                          # noqa: E402
from agent.config import load                                       # noqa: E402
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


def main():
    cfg = load()
    cfg["backend"] = "mock"
    cfg["my_name"] = "Me Myself"
    cfg["my_emails"] = [ME]
    cfg["attention_min_labels"] = 10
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
