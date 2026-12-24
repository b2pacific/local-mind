"""The autonomous loop: keep memory current, then keep thinking about it.

Ten passes on their own clocks. A pass that fails is logged and left for its next
turn: the daemon never exits because Gmail was unreachable or the model was busy.
Every run is checkpointed in sync_state, so a restart does not replay the day.
"""
import signal
import threading
from datetime import datetime, timezone

from . import attention, audiences, brief, db, episodes, extract, gate
from . import identity, index
from . import ingest, persona, prefs
from .config import log

STATE_KEY = "schedule"
ORDER = ["sync", "signals", "extract", "episodes", "audiences", "persona",
         "attention", "prefs", "gate", "brief"]      # prefs weighs by what attention fits


def _sync(cfg, conn):
    """Ingest, resolve, index. One pass, in the only order that works."""
    ingest.gmail_sync(cfg, conn)
    identity.run(cfg, conn)
    index.run(cfg, conn)


def _extract(cfg, conn):
    """Read what is new, then see whether any of it settles something still open."""
    extract.run(cfg, conn)
    extract.check_open(cfg, conn)


PASSES = {
    "sync": _sync,
    "signals": lambda cfg, conn: ingest.gmail_signals(cfg, conn),
    "extract": _extract,
    "episodes": lambda cfg, conn: episodes.run(cfg, conn),
    "audiences": lambda cfg, conn: audiences.build(cfg, conn),
    "persona": lambda cfg, conn: persona.build(cfg, conn),
    "prefs": lambda cfg, conn: prefs.build(cfg, conn),
    "attention": lambda cfg, conn: attention.build(cfg, conn),
    "gate": lambda cfg, conn: gate.run_fit(cfg, conn),
    "brief": lambda cfg, conn: brief.run(cfg, conn),
}


def _last_runs(conn):
    return db.get_state(conn, STATE_KEY, {}) or {}


def _mark(conn, task, ok):
    state = _last_runs(conn)
    state[task] = {"at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                   "ok": bool(ok)}
    db.set_state(conn, STATE_KEY, state)


def _age_s(state, task, now):
    entry = state.get(task)
    if not entry:
        return None                      # never run: due now
    try:
        when = datetime.fromisoformat(entry["at"])
    except (KeyError, TypeError, ValueError):
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=timezone.utc)
    return (now - when).total_seconds()


def due(cfg, conn, now=None):
    now = now or datetime.now(timezone.utc)
    state = _last_runs(conn)
    out = []
    for task in ORDER:
        every = int(cfg["schedule"].get(task, 0))
        if every <= 0:                   # 0 disables a pass
            continue
        age = _age_s(state, task, now)
        if age is None or age >= every:
            out.append(task)
    return out


def run_pass(cfg, conn, task):
    log(cfg, "pass %s: start" % task)
    try:
        PASSES[task](cfg, conn)
        _mark(conn, task, True)
        log(cfg, "pass %s: done" % task)
        return True
    except (Exception, SystemExit) as e:                    # noqa: BLE001
        # config.die raises SystemExit; in the daemon that is a failed pass, not the end.
        _mark(conn, task, False)
        log(cfg, "pass %s: FAILED: %s" % (task, e or e.__class__.__name__))
        return False


def loop(cfg, conn, stop, tasks=None):
    """Run due passes until `stop` is set. Installs nothing, so it runs in a thread.

    `runtime.py` calls this on a thread of its own while the chat holds the main one;
    `serve` calls it directly after installing signal handlers. Both share this body so
    the schedule behaves the same whoever is hosting it.

    `conn` may be None, and may die: Postgres restarts, a laptop sleeps. The loop then
    opens one of its own and carries on, because nothing else would restart it.
    """
    mine, trouble = None, None
    tasks = tasks or ORDER
    log(cfg, "scheduler: %s" % ", ".join(
        "%s every %ds" % (t, cfg["schedule"].get(t, 0)) for t in tasks
        if int(cfg["schedule"].get(t, 0)) > 0))
    tick = max(5, int(cfg["serve_tick_s"]))
    while not stop.is_set():
        try:
            if conn is None or conn.closed:
                conn = mine = db.connect(cfg)
            for task in [t for t in due(cfg, conn) if t in tasks]:
                if stop.is_set():
                    break
                run_pass(cfg, conn, task)
            if trouble:
                log(cfg, "scheduler: back to normal")
            trouble = None
        except (Exception, SystemExit) as e:                # noqa: BLE001
            # Said once, not every tick for as long as it lasts.
            if str(e) != trouble:
                log(cfg, "scheduler: %s; will keep trying" % e)
            trouble = str(e)
        stop.wait(tick)
    if mine is not None:
        mine.close()
    log(cfg, "scheduler stopped")


def run_now(cfg, conn, tasks=None, force=False):
    """One sweep: everything, or only what is due. Used by --once and by hand."""
    tasks = tasks or ORDER
    if force:
        for task in tasks:
            if task in PASSES:
                run_pass(cfg, conn, task)
        return
    pending = [t for t in due(cfg, conn) if t in tasks]
    if not pending:
        log(cfg, "nothing due")
    for task in pending:
        run_pass(cfg, conn, task)


def serve(cfg, conn, once=False, force=False, only=None):
    tasks = only or ORDER
    if force or once:
        run_now(cfg, conn, tasks, force=force)
        if once:
            return

    stop = threading.Event()

    def shutdown(_signum, _frame):
        log(cfg, "shutting down after the current pass")
        stop.set()

    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, shutdown)
    loop(cfg, conn, stop, tasks)


def status_lines(cfg, conn):
    now = datetime.now(timezone.utc)
    state = _last_runs(conn)
    out = []
    for task in ORDER:
        every = int(cfg["schedule"].get(task, 0))
        if every <= 0:
            out.append((task, "disabled"))
            continue
        age = _age_s(state, task, now)
        entry = state.get(task) or {}
        if age is None:
            out.append((task, "never run, due now"))
        else:
            out.append((task, "%s %.0f min ago, next in %.0f min"
                        % ("ok" if entry.get("ok", True) else "FAILED",
                           age / 60.0, max(0.0, (every - age) / 60.0))))
    return out
