"""Layer 6: one summary per conversation, and one per day.

Episodes are derived and disposable: drop the table and the next pass rebuilds it from
the event log. Both kinds are re-summarized once their period gains a message, so a
live thread and today's rollup both stay current.

Threads only make sense where the source has real threads, which is mail. A chat export
is one endless "thread", so chat is covered by the day rollups instead; `episode_sources`
decides which sources get thread episodes.
"""
from datetime import timedelta

from . import db, llm
from .config import progress

SYSTEM = "You summarize conversations factually and briefly. No preamble, no advice."

THREAD_PROMPT = """A conversation from {ME}'s archive, oldest message first.

{BODY}

In 3-5 sentences: what this conversation is about, what was decided, and what is still
open. Name the people and the dates that appear. Write nothing that is not above."""

DAY_PROMPT = """Everything that reached {ME} on {DATE}, oldest first.

{BODY}

In 2-4 sentences: what mattered that day, who it involved, and anything left hanging.
Write nothing that is not above."""

MSG_CHARS = 1200            # per message, before the body budget bites
MAX_MESSAGES = 30           # the newest N of a long thread or a busy day
BODY_CHARS = 14000


def _body(rows, me_name):
    out, used = [], 0
    for ts, sender, from_me, text in rows:
        who = me_name if from_me else (sender or "unknown")
        block = "%s | %s: %s" % (ts.strftime("%Y-%m-%d %H:%M"), who,
                                 " ".join(text.split())[:MSG_CHARS])
        if used + len(block) > BODY_CHARS:
            break
        out.append(block)
        used += len(block)
    return "\n".join(out)


def _newest(conn, where, params):
    """The last MAX_MESSAGES of a period, back in reading order.

    Taking the oldest ones instead would summarize a long thread by its opening
    pleasantries and miss everything that has happened since.
    """
    rows = db.all_rows(
        conn, "SELECT ts, sender, from_me, text FROM events WHERE " + where +
              " ORDER BY ts DESC LIMIT %s", tuple(params) + (MAX_MESSAGES,))
    return list(reversed(rows))


def _event_ids(conn, where, params):
    return [r[0] for r in db.all_rows(
        conn, "SELECT id FROM events WHERE " + where, tuple(params))]


def _existing(conn, kind, thread_id, start):
    """A thread has one episode; a day has one per date."""
    if thread_id is not None:
        return db.one(conn, "SELECT id FROM episodes WHERE kind = %s AND thread_id = %s",
                      (kind, thread_id))
    return db.one(conn, "SELECT id FROM episodes WHERE kind = %s AND thread_id IS NULL "
                        "AND period_start::date = %s::date ORDER BY id LIMIT 1",
                  (kind, start))


def _upsert(conn, kind, thread_id, start, end, summary, event_ids):
    row = _existing(conn, kind, thread_id, start)
    with conn.cursor() as cur:
        if row:
            episode_id = row[0]
            cur.execute("UPDATE episodes SET summary = %s, period_start = %s, "
                        "period_end = %s, created_at = now(), embedding = NULL "
                        "WHERE id = %s",
                        (summary, start, end, episode_id))
        else:
            cur.execute("INSERT INTO episodes (kind, period_start, period_end, "
                        "thread_id, summary) VALUES (%s, %s, %s, %s, %s) RETURNING id",
                        (kind, start, end, thread_id, summary))
            episode_id = cur.fetchone()[0]
        cur.executemany("INSERT INTO episode_events (episode_id, event_id) "
                        "VALUES (%s, %s) ON CONFLICT DO NOTHING",
                        [(episode_id, eid) for eid in event_ids])
    return episode_id


def _summarize(cfg, prompt, label):
    return llm.strip_think(llm.chat(
        cfg, SYSTEM, prompt, num_ctx=int(cfg["ask_num_ctx"]),
        mock=lambda: "mock summary of %s" % label)).strip()


def stale_threads(conn, sources, limit):
    """Threads with messages newer than their episode, or with no episode at all."""
    return db.all_rows(
        conn,
        "SELECT ev.source, ev.thread_id, min(ev.ts), max(ev.ts), count(*) "
        "FROM events ev "
        "LEFT JOIN episodes ep ON ep.kind = 'thread' AND ep.thread_id = ev.thread_id "
        "WHERE ev.thread_id IS NOT NULL AND ev.kind = 'human' "
        "  AND ev.source = ANY(%s) "
        "GROUP BY ev.source, ev.thread_id, ep.period_end "
        "HAVING count(*) >= 2 AND (ep.period_end IS NULL OR max(ev.ts) > ep.period_end) "
        "ORDER BY max(ev.ts) DESC LIMIT %s", (list(sources), limit))


def stale_days(conn, limit):
    """Dates whose rollup is missing or older than the day's last message."""
    return db.all_rows(
        conn,
        "SELECT d.day, d.first_ts, d.last_ts, d.messages FROM ("
        "  SELECT ts::date AS day, min(ts) AS first_ts, max(ts) AS last_ts, "
        "         count(*) AS messages "
        "  FROM events WHERE kind = 'human' GROUP BY 1) d "
        "LEFT JOIN episodes ep ON ep.kind = 'day' AND ep.thread_id IS NULL "
        "  AND ep.period_start::date = d.day "
        "WHERE ep.period_end IS NULL OR d.last_ts > ep.period_end "
        "ORDER BY d.day DESC LIMIT %s", (limit,))


def threads(cfg, conn, limit=None):
    limit = int(limit if limit is not None else cfg["episode_limit"])
    sources = cfg.get("episode_sources") or ["gmail"]
    todo = stale_threads(conn, sources, limit)
    if not todo:
        print("episodes: every thread is already summarized")
        return 0
    me_name = cfg.get("my_name") or "Me"
    written = 0
    for source, thread_id, start, end, count in todo:
        where, params = "source = %s AND thread_id = %s", (source, thread_id)
        summary = _summarize(
            cfg,
            THREAD_PROMPT.replace("{ME}", me_name)
                         .replace("{BODY}", _body(_newest(conn, where, params),
                                                  me_name)),
            "%d message(s)" % count)
        if not summary:
            continue
        _upsert(conn, "thread", thread_id, start, end, summary,
                _event_ids(conn, where, params))
        written += 1
        progress("  summarized %d/%d thread(s)" % (written, len(todo)))
    print("\nepisodes: %d thread summary(ies) written" % written)
    return written


def days(cfg, conn, limit=None):
    """Roll up whole days, newest first. This is what covers chat."""
    limit = int(limit if limit is not None else cfg["episode_limit"])
    todo = stale_days(conn, limit)
    if not todo:
        print("episodes: every day is already summarized")
        return 0
    me_name = cfg.get("my_name") or "Me"
    written = 0
    for day, first_ts, last_ts, count in todo:
        where, params = "kind = 'human' AND ts::date = %s", (day,)
        summary = _summarize(
            cfg,
            DAY_PROMPT.replace("{ME}", me_name)
                      .replace("{DATE}", str(day))
                      .replace("{BODY}", _body(_newest(conn, where, params), me_name)),
            "%s (%d message(s))" % (day, count))
        if not summary:
            continue
        start = first_ts.replace(hour=0, minute=0, second=0, microsecond=0)
        _upsert(conn, "day", None, start, last_ts, summary,
                _event_ids(conn, where, params))
        written += 1
        progress("  summarized %d/%d day(s)" % (written, len(todo)))
    print("\nepisodes: %d day summary(ies) written" % written)
    return written


def run(cfg, conn, limit=None):
    return threads(cfg, conn, limit) + days(cfg, conn, limit)
