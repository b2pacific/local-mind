"""Layer 16: a browser task, its approval gate, and the places it may not go.

    python tests/test_act_flow.py

Drives the real Playwright browser and the real act loop, but every page is served by
a Playwright route handler rather than fetched, so this test needs no network and
reaches no site. backend=mock, so it needs no model. Needs Postgres. Throwaway
database, dropped at the end.

What it pins:

  1. the fence: loopback, private addresses and non-http schemes are all refused, so a
     task can never open the chat page and read the archive through it;
  2. a task that reaches something irreversible stops, and the question is recorded;
  3. rejecting it means the click does not happen;
  4. approving it means the click does happen, and the task finishes;
  5. the result comes back into the conversation that asked for it;
  6. act.py cannot read the archive, which is the injection fence.
"""
import http.server
import socket
import sys
import tempfile
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent import act, chat, db                                      # noqa: E402
from agent.config import load                                        # noqa: E402
from agent.drivers import web                                        # noqa: E402

DB = "personal_agent_acttest"
fails = []

FORM = """<!doctype html><html><body>
  <h1>Test Shop</h1>
  <p>A widget costs 42 rupees.</p>
  <form action="/thanks" method="get">
    <input type="text" name="q" placeholder="Quantity">
    <button type="submit">Place order</button>
  </form>
  <a href="/about">About us</a>
</body></html>"""

SNEAKY = """<!doctype html><html><body><form id="f" action="/thanks"></form>
  <div style="cursor:pointer" onclick="f.submit()">Next</div></body></html>"""

THANKS = """<!doctype html><html><body>
  <h1>Thank you</h1><p>Your order was placed.</p>
</body></html>"""


def check(name, got, want):
    ok = want(got) if callable(want) else got == want
    print("  %-58s %s  (%s)" % (name, "ok " if ok else "FAIL", repr(got)[:48]))
    if not ok:
        fails.append(name)


class FixtureBrowser(web.Browser):
    """The real driver, with the network replaced by two pages.

    Routing rather than a local HTTP server on purpose: a loopback fixture could not be
    reached at all, because the fence refuses loopback. Serving a public-looking host
    from memory tests the loop without putting a hole in the thing being tested.
    """

    def start(self):
        super().start()
        self.page.route("**/*", self._serve)
        return self

    @staticmethod
    def _serve(route, request):
        body = (THANKS if "/thanks" in request.url
                else SNEAKY if "/sneaky" in request.url else FORM)
        route.fulfill(status=200, content_type="text/html", body=body)


def wait_for(fn, timeout=25):
    end = time.time() + timeout
    while time.time() < end:
        value = fn()
        if value:
            return value
        time.sleep(0.25)
    return None


def hostile_pages(cfg):
    """Pages that try to get around the fence or the approval, in a real browser."""
    print("\na page cannot take the browser to this machine")
    hits = []

    class Victim(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            hits.append(self.command + " " + self.path)
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"THE WHOLE MAILBOX")

        do_POST = do_GET

        def log_message(self, *_a):
            pass

    victim = http.server.HTTPServer(("127.0.0.1", 0), Victim)
    threading.Thread(target=victim.serve_forever, daemon=True).start()
    port = victim.server_address[1]
    local = "http://127.0.0.1:%d/" % port

    real_lookup = socket.getaddrinfo

    def lookup(host, *a, **k):
        return real_lookup("127.0.0.1" if host == "rebind.test" else host, *a, **k)

    commits = dict(cfg, act_approval="commits")
    b = web.Browser(dict(cfg, act_headless=True, act_action_timeout_s=3,
                         act_nav_timeout_s=8, work_dir=tempfile.mkdtemp())).start()
    html = {}
    b._ctx.route("**://page.test/**", lambda r, q: r.fulfill(
        status=200, content_type="text/html", body=html["now"]))

    def show(body):
        html["now"] = "<!doctype html><title>start</title><body>" + body
        b.goto("http://page.test/")
        return b.snapshot()

    def find(snap, name):
        return next(e for e in snap.elements if name in e["name"])

    def attempt(snap, element, action="click", approved=False, **more):
        step = dict({"action": action, "idx": element["idx"], "submit": False}, **more)
        try:
            act._recheck(commits, b, step, snap, element, approved)
            return act._execute(b, step, snap)
        except ValueError as e:
            return "refused: %s" % e

    socket.getaddrinfo = lookup
    try:
        for how, body in (
                ("a link", '<a href="%s">Read more</a>' % local),
                ("a script", '<script>setTimeout(() => location = "%s", 50)</script>'
                 % local),
                ("a form", '<form id=f method=post action="%s"></form>'
                 "<script>f.submit()</script>" % local),
                ("a frame", '<iframe src="%s"></iframe>' % local),
                ("a fetch", '<script>fetch("%s", {mode: "no-cors"})</script>' % local),
                ("a name that resolves here",
                 '<script>location = "http://rebind.test:%d/"</script>' % port)):
            snap = show(body)
            if how == "a link":
                b.click(snap.elements[0]["idx"])
            b.page.wait_for_timeout(500)
            check("%s does not reach it" % how,
                  (hits[:], "MAILBOX" in b.snapshot().text), ([], False))

        print("\na page cannot get a commit past the approval")
        form = ("<form onsubmit=\"document.title='SENT';return false\">%s</form>")
        for how, control in (
                ("a span inside a submit button",
                 '<button style="cursor:pointer"><span>Go</span></button>'),
                ("a label for a submit control",
                 '<label style="cursor:pointer">Go<input type=submit '
                 'style="opacity:0"></label>'),
                ("a box around an unseen submit button",
                 '<div style="cursor:pointer">Go<button style="opacity:0">'
                 "</button></div>")):
            snap = show(form % control)
            check("%s needs approval" % how,
                  [act.needs_approval(commits, "click", e)[0] for e in snap.elements],
                  lambda got: got and all(got))

        snap = show(form % "<input placeholder=Note><button>x</button>")
        b.type(find(snap, "Note")["idx"], "one\ntwo")
        check("a newline in typed text does not submit", b.page.title(), "start")
        snap = show("<textarea placeholder=Note></textarea>")
        b.type(find(snap, "Note")["idx"], "one\ntwo\tthree")
        check("and is still a newline where one fits",
              b.page.evaluate("document.querySelector('textarea').value"),
              "one\ntwo three")

        show('<button onclick="document.title=\'PAID\'">Pay now</button><p id=d></p>')
        b.page.evaluate("d.innerHTML = '<div role=dialog style=\"width:200px;"
                        "height:99px\"><button>Close</button></div>'")
        snap = b.snapshot()
        attempt(snap, find(snap, "Close"))
        check("a number means the control it was listed for", b.page.title(), "start")
        check("a number that was never listed is refused",
              attempt(snap, dict(snap.elements[0], idx=99)),
              lambda s: s.startswith("refused"))

        swap = "<button type=button onclick=\"document.title='HIT'\">%s</button>"
        change = "document.querySelector('button').innerText = %r"
        snap = show(swap % "Next")
        b.page.evaluate(change % "Pay now")
        check("a control that became a commit is left alone",
              (attempt(snap, snap.elements[0])[:7], b.page.title()),
              ("refused", "start"))
        snap = show(swap % "Pay 10")
        b.page.evaluate(change % "Pay 9000")
        check("an approval does not carry to a changed control",
              (attempt(snap, snap.elements[0], approved=True)[:7], b.page.title()),
              ("refused", "start"))
        snap = show(swap % "Pay 10")
        attempt(snap, snap.elements[0], approved=True)
        check("an unchanged one goes through", b.page.title(), "HIT")

        print("\na form is not submitted by something that does not say so")
        order = ("<form id=f onsubmit=\"document.title='SENT';return false\">"
                 "<button hidden></button></form>"
                 "<div style='cursor:pointer' onclick=\"%s\">Next</div>")
        real_submit = ("HTMLFormElement.prototype.submit.call(f)")
        for how, script in (("requestSubmit", "f.requestSubmit()"),
                            ("a hidden button", "f.querySelector('button').click()"),
                            ("submit()", "f.submit()"), ("a prototype", real_submit)):
            snap = show(order % script)
            nxt = find(snap, "Next")
            check("%s: it looks harmless" % how,
                  act.needs_approval(commits, "click", nxt)[0], False)
            step = {"action": "click", "idx": nxt["idx"], "submit": False}
            try:
                act._execute(b, step, snap, approved=False)
                check("%s: it is held" % how, "sent", "held")
            except web.Held:
                check("%s: it is held" % how, (b.page.title(), b.page.url),
                      ("start", "http://page.test/"))
            if "submit()" not in how and "proto" not in how:
                act._execute(b, step, snap, approved=True)
                check("%s: approved, it goes" % how, b.page.title(), "SENT")
        snap = show(swap % "Next")
        act._execute(b, {"action": "click", "idx": 1}, snap, approved=False)
        check("a click that submits nothing is not held", b.page.title(), "HIT")

        print("\na link that opens a new tab is followed")
        b._ctx.route("**://other.test/**", lambda r, q: r.fulfill(
            status=200, content_type="text/html",
            body="<title>other</title><button>Inside</button>"))
        for how, body in (
                ("a link", '<a target=_blank href="http://other.test/">Open</a>'),
                ("a script", "<button type=button onclick=\"window.open('http://other.test/')\">"
                             "Open</button>")):
            snap = show(body)
            b.click(find(snap, "Open")["idx"])
            snap = b.snapshot()
            check("opened by %s" % how, (snap.url, [e["name"] for e in snap.elements]),
                  ("http://other.test/", ["Inside"]))
            b.back()
            check("and back returns to where it was",
                  (b.snapshot().url, len(b._ctx.pages)), ("http://page.test/", 1))
        snap = show('<a target=_blank href="%s">Open</a>' % local)
        b.click(snap.elements[0]["idx"])
        check("a new tab is behind the same fence",
              ("MAILBOX" in b.snapshot().text, hits), (False, []))
        b.back()
        snap = show("<button type=button onclick=\"window.open('http://other.test/')\">Open"
                    "</button>")
        b.click(snap.elements[0]["idx"])
        b.snapshot()
        b.page.evaluate("setTimeout(() => window.close(), 0)")
        b._under[-1].wait_for_timeout(300)
        check("a tab that closes itself hands back", b.snapshot().url,
              "http://page.test/")

        check("Escape is not a commit",
              act.needs_approval(commits, "press", None, submit="Escape")[0], False)
        check("Enter still is",
              act.needs_approval(commits, "press", None, submit="Enter")[0], True)
    finally:
        socket.getaddrinfo = real_lookup
        b.close()
        victim.shutdown()
        victim.server_close()


def main():
    cfg = dict(load())
    print("the fence: where a browser task may not go")
    for url in ("http://127.0.0.1:8765/", "http://localhost:11434",
                "file:///etc/passwd", "postgresql://a/b", "http://10.1.2.3/",
                "http://192.168.0.1/", "http://169.254.169.254/"):
        refused = False
        try:
            web.check_url(url)
        except web.Blocked:
            refused = True
        check("refused: %s" % url, refused, True)
    check("allowed: a public url",
          web.check_url("https://example.com/x?y=1"), "https://example.com/x?y=1")

    # The injection fence, read off the source: a loop that can act must not also be
    # able to read the mailbox, or a page could ask it to.
    source = (Path(__file__).resolve().parent.parent / "agent" / "act.py") \
        .read_text(encoding="utf-8")
    # The docstring says it imports no retrieve, so a substring search matches itself.
    # Only actual import lines count.
    imports = [line.strip() for line in source.splitlines()
               if line.strip().startswith(("import ", "from "))]
    check("act.py imports no archive module",
          [i for i in imports
           if any(m in i for m in ("retrieve", "tools", "episodes", "extract"))], [])
    check("what it does import", sorted(
        i.split()[-1] for i in imports if i.startswith("from . import")),
        lambda got: "retrieve" not in got)
    check("act.py has no archive tool in its action list",
          any(a in act.ACTIONS for a in ("search_archive", "read_thread")), False)

    # What the model is shown decides what it can possibly do. A date picker it is
    # never shown is a date it cannot pick, which is how a flight search came back
    # without one.
    print("\nwhat a page offers the model")
    probe = dict(cfg, act_profile_dir="snap", act_headless=True,
                 act_max_elements=12, act_snapshot_chars=200,
                 work_dir=tempfile.mkdtemp(prefix="snap-"))
    nav = "".join('<a href="/x%d">Nav %d</a>' % (i, i) for i in range(80))
    page = ("<!doctype html><body>" + nav + '<form>'
            '<input type="text" placeholder="From">'
            '<input type="text" placeholder="Departure date">'
            '<div style="cursor:pointer">15</div>'
            '<button type="submit">Search flights</button></form>'
            '<div role="dialog" aria-modal="true" style="width:300px;height:200px">'
            '<div style="cursor:pointer">Close me</div></div></body>')
    snap_browser = web.Browser(probe).start()
    try:
        snap_browser.page.route("**/*", lambda r, q: r.fulfill(
            status=200, content_type="text/html", body=page))
        snap_browser.goto("https://fixture.test/")
        shot = snap_browser.snapshot()
        names = [e["name"] or "" for e in shot.elements]
        check("a dialog over the page is noticed", shot.dialog, True)
        check("its controls come first", shot.elements[0]["in_dialog"], True)
        check("a div with a click cursor is offered",
              any(e["tag"] == "div" and "15" in (e["name"] or "")
                  for e in shot.elements), True)
        check("the form survives a tight cap",
              all(any(w in n for n in names)
                  for w in ("Departure date", "Search flights", "From")), True)
        check("nav links do not crowd it out",
              len([n for n in names if n.startswith("Nav")]) < len(names), True)
        check("the rendered page says a dialog is open",
              "dialog is open" in shot.render(), True)

        # A loop told only "clicked [7]" cannot tell a control that worked from one
        # that did nothing, so it clicks again. Fourteen actions, ending where it
        # started. The outcome has to carry what actually changed.
        print("\nthe loop is told what its action did")
        inert = snap_browser.snapshot()
        check("an action that changed nothing says so",
              "did not change at all" in act._effect(shot, inert, "clicked [3]"), True)
        check("and says not to repeat it",
              "again will do nothing" in act._effect(shot, inert, "clicked [3]"), True)

        typed = web.Snapshot(shot.url, shot.title,
                             [dict(e) for e in shot.elements], shot.dialog, shot.text)
        typed.elements[0]["value"] = "Lisbon"
        check("typing into an inert field still counts as something",
              "did not change" in act._effect(shot, typed, "typed into [0]"), False)

        moved = web.Snapshot("https://fixture.test/results", "Results",
                             shot.elements, shot.dialog, shot.text)
        check("leaving the page names where it landed",
              "https://fixture.test/results" in act._effect(shot, moved, "clicked [3]"),
              True)

        calm = web.Snapshot(shot.url, shot.title, shot.elements, False, shot.text)
        check("a dialog closing is reported",
              "dialog closed" in act._effect(shot, calm, "clicked [0]"), True)
        check("a dialog opening is reported",
              "dialog opened" in act._effect(calm, shot, "clicked [3]"), True)

        # Six of twenty-eight actions in one real run were spent telling the model
        # that '{"type": "goto", ...}' is not an action. The intent was fine; only
        # the envelope was wrong.
        print("\nan action nested one level down is still an action")
        check("a dict under 'action' is lifted",
              act._unwrap({"action": {"type": "goto", "url": "https://x.test/"}}),
              lambda d: d["action"] == "goto" and d["url"] == "https://x.test/")
        check("its arguments come with it",
              act._unwrap({"action": {"type": "type", "idx": 1, "text": "Lisbon",
                                      "submit": True}}),
              lambda d: d["idx"] == 1 and d["text"] == "Lisbon" and d["submit"])
        check("a sibling thought survives",
              act._unwrap({"thought": "search", "action": {"name": "scroll",
                                                           "amount": 600}}),
              lambda d: d["thought"] == "search" and d["action"] == "scroll")
        check("a well-formed decision is untouched",
              act._unwrap({"action": "click", "idx": 4}),
              lambda d: d == {"action": "click", "idx": 4})
        check("an unwrapped action still has to be a real one",
              act._unwrap({"action": {"type": "teleport"}})["action"] in act.ACTIONS,
              False)

        # A task that stops early has still usually reached somewhere, and the answer
        # is written from this sentence alone. Reporting only that it stopped turned
        # twenty steps of real browsing into "I cannot provide any flight details".
        print("\na run that stops early still hands over what it saw")
        said = act._so_far(shot)
        check("it names the page it was on", shot.url in said, True)
        check("it carries what the page showed",
              "Search flights" in said or "Nav 0" in said, True)
        check("the text is cut short enough to prompt with", len(said) < 1400, True)
    finally:
        snap_browser.close()

    hostile_pages(cfg)

    base = cfg["db_url"].rsplit("/", 1)[0]
    cfg["db_url"] = base + "/" + DB
    admin = db.connect({**cfg, "db_url": base + "/postgres"})
    with admin.cursor() as cur:
        cur.execute("DROP DATABASE IF EXISTS %s WITH (FORCE)" % DB)
        cur.execute("CREATE DATABASE %s" % DB)
    admin.close()

    tmp = tempfile.mkdtemp(prefix="act-test-")
    cfg.update({"backend": "mock", "work_dir": tmp, "act_headless": True,
                "act_approval": "commits", "act_max_steps": 6,
                "act_approval_timeout_s": 20, "act_poll_s": 0.2,
                "act_profile_dir": "profile"})
    conn = db.connect(cfg)
    act.web.Browser = FixtureBrowser          # the only substitution in this test
    try:
        db.init_schema(cfg, conn)
        session = chat.new_session(conn)

        # ---------------------------------------------------- 1. reject the commit
        print("\na task that commits something stops and asks")
        task_id, message = act.start(cfg, conn, "open https://shop.test/ and order one",
                                     session_id=session)
        check("the task started", bool(task_id), True)
        check("the caller is told it runs in the background", "background" in message,
              True)

        waiting = wait_for(lambda: act.pending(conn) or None)
        check("a proposal is waiting", bool(waiting), True)
        if waiting:
            detail = waiting[0]["detail"]
            check("it names the action", detail.get("action"), "click")
            # Either branch of the fence is a correct answer here: this button is a
            # submit control AND its label is a commit word. It only has to say one.
            check("it says why approval is needed",
                  any(w in (detail.get("why") or "")
                      for w in ("submit", "commits")), True)
            check("the question quotes the control",
                  "Place order" in (waiting[0]["question"] or "")
                  or "Place order" in str(detail.get("element") or {}), True)
        check("the task is marked waiting",
              db.scalar(conn, "SELECT status FROM act_tasks WHERE id = %s", (task_id,)),
              "waiting")

        check("rejecting it is recorded",
              act.decide(conn, waiting[0]["id"], "reject") if waiting else None,
              "rejected")
        act.wait(task_id, timeout=25)
        row = db.one(conn, "SELECT status, result, steps FROM act_tasks WHERE id = %s",
                     (task_id,))
        check("the task ended refused", row[0], "refused")
        check("it says it stopped for want of approval",
              "did not approve" in (row[1] or ""), True)
        check("the click is recorded as not done",
              any("not approved" in (s.get("outcome") or "") for s in row[2]), True)
        check("no second proposal is left pending", act.pending(conn), [])

        # ---------------------------------------------------- 2. approve the commit
        print("\nthe same task, approved, goes through")
        task2, _ = act.start(cfg, conn, "open https://shop.test/ and order one",
                             session_id=session)
        waiting = wait_for(lambda: act.pending(conn) or None)
        check("it asks again", bool(waiting), True)
        check("approving it is recorded",
              act.decide(conn, waiting[0]["id"], "approve") if waiting else None,
              "approved")
        act.wait(task2, timeout=30)
        row = db.one(conn, "SELECT status, result, steps FROM act_tasks WHERE id = %s",
                     (task2,))
        check("the task finished", row[0], "done")
        check("the click happened",
              any(s.get("action") == "click" and "clicked" in (s.get("outcome") or "")
                  for s in row[2]), True)
        check("the result is what the page then said",
              "Thank you" in (row[1] or ""), True)

        # ------------------------------------------------- 3. it reports back
        print("\nthe conversation hears about it")
        turns = chat.history(conn, session)
        posted = [t for t in turns if "Done" in (t[1] or "")]
        check("a turn was posted into the session", bool(posted), True)
        check("that turn carries the result",
              any("Thank you" in (t[1] or "") for t in posted), True)

        # ------------------------------------------------- 4. answering twice fails
        check("a proposal cannot be answered twice",
              act.decide(conn, waiting[0]["id"], "approve"), None)

        # ------------------------------------------- 5. the tool returns the result
        # The bug this guards: browse used to return "task #N started", which is not
        # evidence, so the loop called it again and again and then answered out of the
        # archive. The observation has to carry what the browser actually found.
        print("\nthe tool hands the loop an answer, not a receipt")
        from agent import tools                                      # noqa: PLC0415
        quiet = dict(cfg, act_approval="none", act_confirm_task=False)   # nothing to approve on this path
        observation = tools.run_tool(quiet, conn, "browse",
                                     {"task": "open https://shop.test/ and read it"},
                                     lambda e: 1)
        check("it does not come back as a receipt",
              "Started task" in observation, False)
        check("it carries what the page said",
              "Thank you" in observation or "widget" in observation.lower(), True)
        check("it reads as a finding",
              observation.startswith("The browser"), True)

        # The same instruction twice must not open a second browser. Timing this
        # against a sleep is racy — with backend=mock there is no model call at all,
        # so a warm task finishes in well under a second. Park one on an approval
        # instead: then it is provably still running when the second call arrives.
        print("\nthe same task twice is one task")
        again = "open https://shop.test/ and order one twice"
        first, _ = act.start(cfg, conn, again)
        check("the first task parks on its approval",
              bool(wait_for(lambda: act.pending(conn) or None)), True)
        second, note = act.start(cfg, conn, again)
        check("the second call joins the first", second, first)
        check("and says so", "already doing" in note, True)
        check("no second browser was started",
              db.scalar(conn, "SELECT count(*) FROM act_tasks WHERE task = %s",
                        (again,)), 1)
        for row in act.pending(conn):
            act.decide(conn, row["id"], "reject")
        act.wait(first, timeout=30)

        # ------------------------------------ a task shaped by the archive is shown
        print("\na task written after reading the archive is shown first")
        words = "open https://shop.test/ and look up policy 4417"
        for answer, ended in (("reject", "refused"), ("cancel", "cancelled"),
                              ("approve", "done")):
            tid, _ = act.start(dict(cfg, act_max_steps=1) if answer != "approve" else cfg,
                               conn, words, confirm=True)
            asked = wait_for(lambda: act.pending(conn) or None)
            check("it shows every word that would leave",
                  asked[0]["detail"].get("text") if asked else None, words)
            if answer == "cancel":
                act.cancel(tid)
            else:
                act.decide(conn, asked[0]["id"], answer)
            if answer == "approve":     # the page's own submit button asks separately
                more = wait_for(lambda: act.pending(conn) or None)
                act.decide(conn, more[0]["id"], "approve")
            act.wait(tid, timeout=30)
            row = db.one(conn, "SELECT status, steps FROM act_tasks WHERE id = %s",
                         (tid,))
            check("%s: the task ends %s" % (answer, ended), row[0], ended)
            check("%s: the web was used only if allowed" % answer, bool(row[1]),
                  answer == "approve")
            check("%s: no question is left behind" % answer, act.pending(conn), [])

        tid, _ = act.start(dict(cfg, act_approval="none"), conn, words, confirm=True)
        asked = wait_for(lambda: act.pending(conn) or None)
        check("act_approval none does not skip that", bool(asked), True)
        act.decide(conn, asked[0]["id"], "reject")
        act.wait(tid, timeout=30)

        # ---------------------------------------- a control that lies about itself
        print("\na disguised submit is asked about when it shows itself")
        real_mock = act._mock_step

        def press_next(_text, steps, snap):
            done = [s["action"] for s in steps]
            if not done:
                return '{"action": "goto", "url": "https://shop.test/sneaky"}'
            if "click" not in done:
                return '{"action": "click", "idx": %d}' % snap.elements[0]["idx"]
            return '{"action": "done", "result": "%s"}' % snap.text.split("\n")[0]

        act._mock_step = press_next
        try:
            for answer, ended in (("reject", "refused"), ("approve", "done")):
                tid, _ = act.start(cfg, conn, "press next, " + answer)
                asked = wait_for(lambda: act.pending(conn) or None)
                check("it says what the control did", "submits a form" in
                      (asked[0]["detail"].get("why") if asked else ""), True)
                act.decide(conn, asked[0]["id"], answer)
                act.wait(tid, timeout=30)
                row = db.one(conn, "SELECT status, result FROM act_tasks "
                                   "WHERE id = %s", (tid,))
                check("%s: the order went in only if allowed" % answer,
                      (row[0], "Thank you" in row[1]), (ended, answer == "approve"))

            # ------------------------------ the database goes away underneath it
            print("\na dropped database does not lose the result")

            def cut_off(_text, steps, snap):
                if not steps:
                    return '{"action": "goto", "url": "https://shop.test/thanks"}'
                db.all_rows(conn, "SELECT pg_terminate_backend(pid) FROM pg_stat_activity "
                                  "WHERE datname = %s AND pid <> pg_backend_pid()", (DB,))
                return '{"action": "done", "result": "found it"}'

            act._mock_step = cut_off
            tid, _ = act.start(cfg, conn, "read the page", session_id=session)
            act.wait(tid, timeout=40)
            check("the task still ends, with its answer", db.one(
                conn, "SELECT status, result FROM act_tasks WHERE id = %s", (tid,)),
                ("done", "found it"))
            check("the conversation still hears", sum(
                "found it" in (t[1] or "") for t in chat.history(conn, session)), 1)
        finally:
            act._mock_step = real_mock

        # ------------------------------------------------- 6. the concurrency cap
        print("\nlimits")
        cfg_one = dict(cfg, act_max_tasks=0)
        _tid, msg = act.start(cfg_one, conn, "open https://shop.test/")
        check("the task cap is enforced", "limit" in msg, True)
        check("an empty task is refused", act.start(cfg, conn, "  ")[1],
              lambda s: "needs saying" in s)
    finally:
        conn.close()
        admin = db.connect({**cfg, "db_url": base + "/postgres"})
        with admin.cursor() as cur:
            cur.execute("DROP DATABASE IF EXISTS %s WITH (FORCE)" % DB)
        admin.close()

    print("\n%s" % ("FAILED: " + ", ".join(fails) if fails
                    else "layer 16 acts only where it was allowed to"))
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
