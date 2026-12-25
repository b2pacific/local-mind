"""The agent itself: the thing the scheduler and the chat both run on top of.

Starting the agent starts both. The scheduler keeps the memory current on its own
clocks; the chat is how you talk to it. Neither owns the other — closing the browser
does not stop the agent, and the scheduler running does not depend on a page being
open. One process, one ctrl-c.

Threads, and why each is where it is:

  main        the HTTP server. It is also where signal handlers have to live, which is
              the reason `daemon.loop` had to stop installing its own.
  scheduler   `daemon.loop`, on its own database connection, because a pass can run for
              minutes and must not share a connection with a request.
  reminders   `remind.loop`, apart from the scheduler for the same reason: something due
              at ten should not wait for a pass to end.
  passes      one at a time, started from the page, on a connection of their own.

Each thread opens its own connection: psycopg connections are not safe to share, and a
pass holding one for ten minutes would otherwise block every question asked meanwhile.
"""
import signal
import threading
from http.server import ThreadingHTTPServer

from . import act, chat, daemon, db, remind
from .config import die, log


class Agent:
    """One running agent: a scheduler, a page, and the stop signal they share."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.stop = threading.Event()
        self.passes = chat.Passes(cfg)
        self.scheduler = None
        self.reminders = None
        self.httpd = None

    # ---------------------------------------------------------------- scheduler

    def start_scheduler(self, only=None):
        def run():
            try:
                daemon.loop(self.cfg, None, self.stop, only)
            except Exception as e:                          # noqa: BLE001
                # A scheduler that dies must say so and must not take the chat with it.
                log(self.cfg, "scheduler crashed: %s" % e)

        self.scheduler = threading.Thread(target=run, name="scheduler", daemon=True)
        self.scheduler.start()

    def start_reminders(self):
        self.reminders = threading.Thread(target=remind.loop, args=(self.cfg, self.stop),
                                          name="reminders", daemon=True)
        self.reminders.start()

    def scheduler_state(self):
        return {
            "running": bool(self.scheduler and self.scheduler.is_alive()),
            "enabled": self.scheduler is not None,
        }

    # --------------------------------------------------------------------- page

    def start_chat(self, host, port, expose):
        chat.assert_loopback(host, expose)
        if not chat.PAGE.exists():
            die("%s is missing; the chat page ships beside chat.py" % chat.PAGE)
        handler = chat.handler(self.cfg, self.passes, agent=self)
        try:
            self.httpd = ThreadingHTTPServer((host, port), handler)
        except OSError as e:
            die("cannot listen on %s:%d (%s). Another agent may already be running."
                % (host, port, e))
        return self.httpd.server_address[1]

    # ------------------------------------------------------------------ control

    def shutdown(self):
        self.stop.set()
        # A task waiting on an approval that is never coming would hold the process
        # open past ctrl-c, so every task is told to stop before the server does.
        act.cancel_all()
        if self.httpd:
            # From this thread, so serve_forever returns instead of being killed.
            threading.Thread(target=self.httpd.shutdown, daemon=True).start()


def start(cfg, host=None, port=None, expose=False, scheduler=True, open_browser=None,
          only=None):
    """Boot the agent: scheduler, then page, then wait. Returns when both are down."""
    host = host or cfg["chat_host"]
    port = int(port if port is not None else cfg["chat_port"])
    agent = Agent(cfg)
    bound = agent.start_chat(host, port, expose)

    def shutdown(_signum, _frame):
        print("")
        log(cfg, "stopping the agent")
        agent.shutdown()

    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, shutdown)

    url = "http://" + host + ":" + str(bound) + "/"
    conn = db.connect(cfg)
    try:
        # Holding the port means no other agent is running these.
        left = act.recover(conn)
        if left:
            log(cfg, "%d browser task(s) were cut off when the agent last stopped" % left)
        messages = db.scalar(conn, "SELECT count(*) FROM events") or 0
        session = chat.latest_session(conn) or chat.new_session(conn)
    finally:
        conn.close()

    if scheduler:
        agent.start_scheduler(only)
    else:
        log(cfg, "scheduler off; nothing will update itself")
    agent.start_reminders()
    print("\nagent running")
    print("  chat       %s" % url)
    print("  scheduler  %s" % ("on" if scheduler else "off"))
    print("  archive    %d message(s), session %d" % (messages, session))
    print("  ctrl-c to stop\n")

    want_browser = cfg["chat_open_browser"] if open_browser is None else open_browser
    if want_browser:
        import time
        import webbrowser
        threading.Thread(
            target=lambda: (time.sleep(0.4), webbrowser.open(url)),
            daemon=True).start()

    try:
        agent.httpd.serve_forever()
    finally:
        agent.stop.set()
        agent.httpd.server_close()
        if agent.reminders:
            agent.reminders.join(timeout=12)
        if agent.scheduler:
            # It may be mid-pass; a pass is checkpointed, so waiting briefly is enough.
            agent.scheduler.join(timeout=float(cfg["agent_stop_grace_s"]))
            if agent.scheduler.is_alive():
                log(cfg, "a pass is still finishing; leaving it to be redone next time")
    log(cfg, "agent stopped")
