"""Command line for the agent. Run as: python -m agent <command>

This is deliberately small. The agent is one process — `python -m agent start` runs the
scheduler and the chat together — and the chat is where questions get asked, verdicts
get given and people get merged. What is left here is only what a chat cannot sensibly
be asked to do:

  db-init        nothing can run before the schema exists, including the chat
  gmail-auth     an OAuth handshake that needs a browser and writes a token
  sync           backfilling mail, where --limit and --days matter and runs are long
  ingest-chats   backfilling WhatsApp exports from exports/
  segment        cutting conversations for the persona
  persona        persona extraction, inspectable step by step
  start          the agent: scheduler and chat
  reset          deleting things, which a sentence should never be able to trigger

Everything the old commands did is in the chat: `ask` and `search` are the conversation,
`inbox` is the queue beside it, `review` is the decisions panel, `audience` is the groups
panel, and every pass is a button. The passes also run on their own clocks the moment
the agent starts.
"""
import argparse

from . import db, identity, index, ingest, persona, runtime, segment as segment_mod
from .config import Unavailable, die, load, save


def cmd_db_init(cfg, conn, _a):
    db.init_schema(cfg, conn)
    ingest.fix_chat_times(conn)
    print("schema applied to %s" % cfg["db_url"])


def cmd_gmail_auth(cfg, _conn, _a):
    from .sources import gmail
    svc = gmail.service(cfg, interactive=True)
    addr = gmail.my_address(svc)
    mine = sorted(set((cfg.get("my_emails") or []) + [addr]))
    cfg["my_emails"] = mine
    save(cfg)
    print("authorized as %s\ntoken: %s\nmy_emails in config.json: %s"
          % (addr, cfg["gmail_token"], ", ".join(mine)))


def _absorb(cfg, conn, skip_index=False):
    """Resolve and index whatever was just ingested, so a backfill is usable at once."""
    identity.run(cfg, conn)
    if not skip_index:
        index.run(cfg, conn)


def cmd_sync(cfg, conn, a):
    added = ingest.gmail_sync(cfg, conn, full=a.full, limit=a.limit, days=a.days)
    if added or a.absorb:
        _absorb(cfg, conn, skip_index=a.no_index)
    print("\nthe rest happens on its own: python -m agent start")


def cmd_ingest_chats(cfg, conn, a):
    added = ingest.chat_backfill(cfg, conn)
    if added or a.absorb:
        _absorb(cfg, conn, skip_index=a.no_index)
    print("\nthe rest happens on its own: python -m agent start")


def cmd_segment(cfg, conn, a):
    segment_mod.run(cfg, conn, limit=a.limit, rebuild=a.rebuild)


def cmd_persona(cfg, conn, a):
    step = a.step
    if step == "build":
        persona.build(cfg, conn, limit=a.limit)
    elif step == "map":
        persona.run_map(cfg, conn, limit=a.limit)
    elif step == "reduce":
        persona.run_reduce(cfg, conn)
    elif step == "synthesize":
        persona.run_synthesize(cfg, conn)
    elif step == "patterns":
        persona.patterns(cfg, conn, a.category)
    else:
        persona.show(cfg, conn, a.audience)


def cmd_start(cfg, conn, a):
    conn.close()          # the agent opens its own, one per thread
    runtime.start(cfg, host=a.host, port=a.port, expose=a.expose,
                  scheduler=not a.no_scheduler,
                  open_browser=False if a.no_browser else None,
                  only=a.only)


# Every table schema.sql creates, child tables first so the order reads safely.
ALL_TABLES = [
    "chunk_entities", "chunks", "episode_events", "episodes", "segment_events",
    "persona_observations", "persona_patterns", "persona_modules", "segments",
    "entity_style", "audience_clusters",
    "preference_observations", "preference_items", "preference_kinds",
    "preference_clusters",
    "chat_turns", "chat_sessions",
    "escalations", "attention_features", "attention_weights", "attention_profile",
    "event_signals",
    "facts", "commitments", "identity_review", "event_entities", "identifiers",
    "entities", "agent_actions", "act_tasks", "reminders", "sync_state", "events",
]
# What `--derived` keeps: what was observed (the event log, and what I did with each
# message, some of which Gmail reports only once), who people are, and everything I said
# myself. The rest is rebuildable from those.
KEEP_ON_DERIVED = {"events", "event_signals", "entities", "identifiers",
                   "event_entities", "identity_review", "chat_sessions", "chat_turns",
                   "act_tasks", "agent_actions", "reminders", "sync_state"}
# How far each source has been read is not derived. Every other key says how far a
# layer got through events it is about to be given again.
KEEP_STATE = ["gmail", "gmail_signals", "chat_times_fixed"]
# Rows of a rebuilt table that are my own say-so, and stay.
KEEP_ROWS = {"escalations": "status IN ('right', 'wrong')",
             "commitments": "status <> 'open'"}


def cmd_reset(cfg, conn, a):
    tables = [t for t in ALL_TABLES if not (a.derived and t in KEEP_ON_DERIVED)]
    some = {t: where for t, where in KEEP_ROWS.items() if a.derived}
    what = "derived memory" if a.derived else "every row this agent has stored"
    if not a.yes:
        print("this would permanently delete %s from %s:" % (what, cfg["db_url"]))
        for table in sorted(tables):
            print("  %-26s %s row(s)"
                  % (table, db.scalar(conn, "SELECT count(*) FROM " + table
                                      + (" WHERE NOT (%s)" % some[table]
                                         if table in some else ""))))
        if a.derived:
            print("\nkept: " + ", ".join(sorted(KEEP_ON_DERIVED))
                  + ", and the escalations and commitments you ruled on")
        print("\nnothing was deleted. Re-run with --yes to go ahead.")
        return
    with conn.transaction(), conn.cursor() as cur:
        cur.execute("TRUNCATE %s RESTART IDENTITY CASCADE"
                    % ", ".join(t for t in tables if t not in some))
        for table, where in some.items():
            cur.execute("DELETE FROM %s WHERE NOT (%s)" % (table, where))
        if a.derived:
            # Put the event log back in the queue so the passes rebuild from it, and
            # forget how far they had got, or they would skip what they already read.
            cur.execute("UPDATE events SET status = 'new', extract_done = FALSE")
            cur.execute("DELETE FROM sync_state WHERE NOT (key = ANY(%s))", (KEEP_STATE,))
            # The old model's vectors mean nothing to a new one. gate.py redoes them.
            cur.execute("UPDATE chat_turns SET embedding = NULL")
    print("deleted %s (%d table(s) emptied, id sequences reset)" % (what, len(tables)))
    if a.derived:
        print("the event log, your conversations and verdicts, and %d entity row(s) "
              "were kept."
              % db.scalar(conn, "SELECT count(*) FROM entities"))
    print("the schema is intact, so no db-init is needed. "
          "Start again with: python -m agent start")


def build_parser():
    p = argparse.ArgumentParser(
        prog="python -m agent",
        description="A local memory of your own mail and messages. "
                    "`start` runs the agent; the rest is backfilling and repair.")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("start", help="run the agent: the scheduler and the chat")
    s.add_argument("--host", help="default: chat_host (127.0.0.1)")
    s.add_argument("--port", type=int, help="default: chat_port (8765)")
    s.add_argument("--expose", action="store_true",
                   help="allow a non-loopback host; serves your archive to the network")
    s.add_argument("--no-scheduler", action="store_true",
                   help="chat only; nothing updates itself")
    s.add_argument("--no-browser", action="store_true",
                   help="do not open a browser window")
    s.add_argument("--only", nargs="+", metavar="PASS",
                   help="limit the scheduler to these passes")

    sub.add_parser("db-init", help="create or update the schema")
    sub.add_parser("gmail-auth", help="run the Gmail OAuth flow once")

    s = sub.add_parser("sync", help="backfill mail into the event log")
    s.add_argument("--full", action="store_true", help="ignore the sync checkpoint")
    s.add_argument("--limit", type=int, help="stop after N new messages (resumable)")
    s.add_argument("--days", type=int, metavar="N",
                   help="only mail from the last N days (first sync only)")
    s.add_argument("--no-index", action="store_true",
                   help="skip embedding; the agent will do it on its next pass")
    s.add_argument("--absorb", action="store_true",
                   help="resolve and index even when nothing new arrived")

    s = sub.add_parser("ingest-chats",
                       help="backfill WhatsApp exports from exports/")
    s.add_argument("--no-index", action="store_true",
                   help="skip embedding; the agent will do it on its next pass")
    s.add_argument("--absorb", action="store_true",
                   help="resolve and index even when nothing new arrived")

    s = sub.add_parser("segment", help="cut conversations into segments for the persona")
    s.add_argument("--limit", type=int, help="only the N most recent conversations")
    s.add_argument("--rebuild", action="store_true",
                   help="discard every segment and its observations, then re-cut")

    s = sub.add_parser("persona", help="learn how you write, from your own messages")
    s.add_argument("step", nargs="?", default="show",
                   choices=["build", "map", "reduce", "synthesize", "patterns", "show"],
                   help="default: show")
    s.add_argument("--limit", type=int, help="segments to map in this pass")
    s.add_argument("--audience", help="show only one module")
    s.add_argument("--category", help="patterns: only one category")

    s = sub.add_parser("reset", help="delete stored data; the schema stays")
    s.add_argument("--derived", action="store_true",
                   help="keep the event log, entities, conversations and "
                        "your manual work")
    s.add_argument("--yes", action="store_true",
                   help="required; without it this only reports what would go")
    return p


HANDLERS = {
    "start": cmd_start, "db-init": cmd_db_init, "gmail-auth": cmd_gmail_auth,
    "sync": cmd_sync, "ingest-chats": cmd_ingest_chats, "segment": cmd_segment,
    "persona": cmd_persona, "reset": cmd_reset,
}


def main(argv=None):
    args = build_parser().parse_args(argv)
    cfg = load()
    handler = HANDLERS[args.cmd]
    if args.cmd == "gmail-auth":
        return handler(cfg, None, args)
    try:
        conn = db.connect(cfg)
        try:
            return handler(cfg, conn, args)
        finally:
            if not conn.closed:
                conn.close()
    except Unavailable as e:
        die(str(e))
