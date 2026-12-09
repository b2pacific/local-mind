"""The agent's own output: a brief of what changed and what is waiting.

Everything here is a query over the derived layers, so the brief is reproducible.
The model only writes the opening sentences, from the sections already built.
"""
import json
from datetime import datetime, timedelta, timezone

from . import db, llm
from .config import work_path

SYSTEM = "You write a short, plain, factual morning note. No greetings, no advice."

LEDE_PROMPT = """These are today's notes from {ME}'s own archive:

{SECTIONS}

Write 2-3 sentences saying what actually needs {ME}'s attention today. Mention only
what is above. No greeting, no sign-off, no invented detail."""


def _since(conn):
    last = db.scalar(conn, "SELECT max(ts) FROM agent_actions WHERE kind = 'brief'")
    return last or datetime.now(timezone.utc) - timedelta(days=1)


def sections(cfg, conn, since):
    """(title, [lines]) blocks, skipping anything empty."""
    out = []

    new_events = db.all_rows(
        conn, "SELECT kind, count(*) FROM events WHERE ingested_at >= %s "
              "GROUP BY kind ORDER BY count(*) DESC", (since,))
    if new_events:
        out.append(("New since the last brief",
                    ["%d %s message(s)" % (n, kind) for kind, n in new_events]))

    waiting = db.all_rows(
        conn, "SELECT subject, last_sender, last_ts, messages "
              "FROM v_threads_awaiting_reply ORDER BY last_ts DESC LIMIT 8")
    if waiting:
        out.append(("Waiting on a reply from you",
                    ["%s — %s, last message %s (%d in thread)"
                     % (subject or "(no subject)", sender or "unknown",
                        ts.strftime("%Y-%m-%d"), count)
                     for subject, sender, ts, count in waiting]))

    now = datetime.now(timezone.utc)
    due = db.all_rows(
        conn, "SELECT direction, description, due_at, counterparty "
              "FROM v_open_commitments "
              "WHERE due_at IS NULL OR due_at <= %s ORDER BY due_at NULLS LAST LIMIT 10",
        (now + timedelta(days=7),))
    if due:
        lines = []
        for direction, desc, due_at, who in due:
            when = "no date"
            if due_at:
                days = (due_at - now).days
                when = ("overdue by %d day(s)" % -days if days < 0
                        else "due in %d day(s)" % days)
            lines.append("%s %s — %s (%s)"
                         % ("you owe" if direction == "i_owe" else "owed to you",
                            who or "someone", desc, when))
        out.append(("Commitments", lines))

    facts = db.all_rows(
        conn, "SELECT e.display_name, f.predicate, f.value FROM facts f "
              "JOIN entities e ON e.id = f.subject_entity_id "
              "WHERE f.created_at >= %s AND f.status = 'active' "
              "ORDER BY f.created_at DESC LIMIT 12", (since,))
    if facts:
        out.append(("Learned since the last brief",
                    ["%s — %s: %s" % (name, predicate, value)
                     for name, predicate, value in facts]))

    latest_day = db.one(
        conn, "SELECT period_start, summary FROM episodes WHERE kind = 'day' "
              "ORDER BY period_start DESC LIMIT 1")
    if latest_day:
        out.append(("Last full day (%s)" % latest_day[0].date(), [latest_day[1]]))

    return out


def render(cfg, conn, lede, blocks, since):
    lines = ["# Brief — %s" % datetime.now().strftime("%Y-%m-%d %H:%M"),
             "",
             "_covering everything since %s_" % since.strftime("%Y-%m-%d %H:%M"),
             ""]
    if lede:
        lines += [lede.strip(), ""]
    for title, body in blocks:
        lines.append("## " + title)
        lines += ["- " + line for line in body]
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def run(cfg, conn, write_file=True):
    since = _since(conn)
    blocks = sections(cfg, conn, since)
    if not blocks:
        print("brief: nothing has changed since %s" % since.strftime("%Y-%m-%d %H:%M"))
        return None

    flat = "\n\n".join("%s:\n%s" % (title, "\n".join("- " + b for b in body))
                       for title, body in blocks)
    lede = llm.strip_think(llm.chat(
        cfg, SYSTEM,
        LEDE_PROMPT.replace("{ME}", cfg.get("my_name") or "the user")
                   .replace("{SECTIONS}", flat),
        num_ctx=int(cfg["ask_num_ctx"]),
        mock=lambda: "mock lede"))
    text = render(cfg, conn, lede, blocks, since)

    path = None
    if write_file:
        path = work_path(cfg, "briefs", datetime.now().strftime("%Y-%m-%d") + ".md")
        path.write_text(text, encoding="utf-8")
    with conn.cursor() as cur:
        cur.execute("INSERT INTO agent_actions (kind, question, payload) "
                    "VALUES ('brief', NULL, %s)",
                    (json.dumps({"text": text,
                                 "sections": [t for t, _ in blocks],
                                 "since": since.isoformat(),
                                 "file": str(path) if path else None}),))
    print(text)
    if path:
        print("saved to %s" % path)
    return text
