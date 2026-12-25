"""The tools the reasoning loop may call.

All but one of these read memory and change nothing. The exception is `browse`, which
hands a task to layer 16 and acts on the open web; it is marked so below, and what it
may do without asking is decided in `act.py`, not here.

A tool returns plain text — what the model sees as the observation. Anything that
quotes an event calls `cite(event_id)` first and labels the quote with the number it
gets back, so the final answer can point at real rows in the event log.
"""
import json
import textwrap
from datetime import datetime, timedelta, timezone

from . import db, index, retrieve
from .config import Unavailable

MAX_CHARS = 4000            # one observation's budget, so a tool cannot flood the ctx


def _date(value, end=False):
    """A date as asked for, left without a zone so Postgres reads it as local time.

    `end` makes a bare date mean the whole of that day, which is what "until" means.
    """
    if not value:
        return None
    text = str(value)[:19]
    try:
        when = datetime.fromisoformat(text)
    except ValueError:
        return None
    return when + timedelta(days=1, microseconds=-1) if end and len(text) == 10 else when


def _person(conn, name):
    return retrieve.one_entity(conn, name) if name else None


def _clip(text):
    return text if len(text) <= MAX_CHARS else text[:MAX_CHARS] + "\n... (truncated)"


def search_archive(cfg, conn, args, cite):
    """Hybrid search over every indexed message, and the summaries written of them."""
    query = (args.get("query") or "").strip()
    if not query:
        return "search_archive needs a query."
    entity_id, who = None, None
    if args.get("person"):
        match = _person(conn, args["person"])
        if not match:
            return "No person matches %r. Try find_person first." % args["person"]
        entity_id, who = match[0], match[1]
    since, until = _date(args.get("since")), _date(args.get("until"), end=True)
    vec = retrieve.embed_query(cfg, query)
    hits = retrieve.retrieve(cfg, conn, query, entity_id, since, until,
                             top_k=int(cfg["agent_tool_top_k"]),
                             out=args.get("_out"), vec=vec)
    told = retrieve.summaries(conn, query, vec, entity_id, since, until,
                              top_k=int(cfg["agent_tool_summaries"]))
    if not hits and not told:
        return "No indexed message matches %r%s." % (query,
                                                     " for " + who if who else "")
    lines = ["%d excerpt(s) for %r%s:" % (len(hits), query, " with " + who if who else "")]
    for _cid, event_id, text, ts, sender, subject, source, thread in hits:
        n = cite(event_id)
        # A chat excerpt is several people talking, and says who inside.
        by = "chat with %s" % thread if source in index.CHATS \
            else "from %s" % (sender or "unknown")
        head = "[%d] %s | %s | %s%s" % (
            n, ts.strftime("%Y-%m-%d"), source, by,
            " | subject: " + subject if subject else "")
        body = textwrap.shorten(" ".join(text.split()), 700, placeholder=" ...")
        lines.append(head + "\n" + body)
    # First, because the budget is cut from the end and these are the short ones.
    for kind, start, end, summary, last in reversed(told):
        first, final = start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d")
        lines.insert(1, "[%s] summary of a %s, %s%s (written by the agent, not a quote)\n%s"
                     % (cite(last) if last else "-",
                        "conversation" if kind == "thread" else "day", first,
                        " to " + final if final != first else "",
                        textwrap.shorten(" ".join(summary.split()), 500,
                                         placeholder=" ...")))
    return _clip("\n\n".join(lines))


def read_thread(cfg, conn, args, cite):
    """Every message in the thread an excerpt came from, oldest first."""
    try:
        event_id = int(args.get("event_id"))
    except (TypeError, ValueError):
        return ("read_thread needs the number of an excerpt you were already shown, "
                "such as 3 for [3].")
    row = db.one(conn, "SELECT source, thread_id, subject FROM events WHERE id = %s",
                 (event_id,))
    if not row:
        return "No event %s in the log." % event_id
    source, thread_id, subject = row
    if not thread_id:
        rows = db.all_rows(conn, "SELECT id, ts, sender, from_me, text FROM events "
                                 "WHERE id = %s", (event_id,))
    else:
        # Around the excerpt: a chat is one thread for ever, and its first forty
        # messages are from years ago.
        rows = db.all_rows(
            conn,
            "WITH at AS (SELECT ts, id FROM events WHERE id = %(id)s), "
            "t AS (SELECT id, ts, sender, from_me, text FROM events "
            "      WHERE source = %(source)s AND thread_id = %(thread)s) "
            "SELECT * FROM ("
            "  (SELECT * FROM t WHERE (ts, id) < (SELECT ts, id FROM at) "
            "   ORDER BY ts DESC, id DESC LIMIT 15) UNION ALL "
            "  (SELECT * FROM t WHERE (ts, id) >= (SELECT ts, id FROM at) "
            "   ORDER BY ts, id LIMIT 25)) w ORDER BY ts, id",
            {"id": event_id, "source": source, "thread": thread_id})
    out = ["thread %r (%s), %d message(s):" % (subject or thread_id, source, len(rows))]
    for eid, ts, sender, from_me, text in rows:
        n = cite(eid)
        who = "me" if from_me else (sender or "unknown")
        out.append("[%d] %s | %s\n%s" % (n, ts.strftime("%Y-%m-%d %H:%M"), who,
                                         textwrap.shorten(" ".join(text.split()), 900,
                                                          placeholder=" ...")))
    return _clip("\n\n".join(out))


def find_person(cfg, conn, args, _cite):
    """Who the archive knows by this name, with their handles and volume."""
    name = (args.get("name") or "").strip()
    if not name:
        return "find_person needs a name."
    rows = retrieve.find_entity(conn, name)
    if not rows:
        return "Nobody in the archive matches %r." % name
    out = []
    for eid, display, score in rows[:5]:
        ids = db.all_rows(conn, "SELECT kind, value FROM identifiers "
                                "WHERE entity_id = %s LIMIT 6", (eid,))
        stats = db.one(conn, "SELECT count(*), min(ev.ts), max(ev.ts) "
                             "FROM event_entities ee JOIN events ev ON ev.id = ee.event_id "
                             "WHERE ee.entity_id = %s", (eid,))
        span = ""
        if stats and stats[0]:
            span = "%d message(s), %s .. %s" % (stats[0], stats[1].date(),
                                                stats[2].date())
        out.append("entity %d: %s (match %.2f)\n  handles: %s\n  %s"
                   % (eid, display, score or 0,
                      ", ".join("%s:%s" % kv for kv in ids) or "none", span))
    return _clip("\n".join(out))


def recent_messages(cfg, conn, args, cite):
    """A plain timeline, for questions about what happened when."""
    limit = min(int(args.get("limit") or 15), 40)
    params, where = [], ["kind = ANY(%s)"]
    params.append(["human", "transactional"])
    match = _person(conn, args.get("person")) if args.get("person") else None
    if args.get("person") and not match:
        return "No person matches %r." % args["person"]
    if match:
        where.append("EXISTS (SELECT 1 FROM event_entities ee "
                     "WHERE ee.event_id = events.id AND ee.entity_id = %s)")
        params.append(match[0])
    for key, op in (("since", ">="), ("until", "<=")):
        when = _date(args.get(key), end=key == "until")
        if when:
            where.append("ts %s %%s" % op)
            params.append(when)
    if args.get("days"):
        try:
            where.append("ts >= %s")
            params.append(datetime.now(timezone.utc)
                          - timedelta(days=int(args["days"])))
        except ValueError:
            pass
    rows = db.all_rows(
        conn, "SELECT id, ts, source, sender, from_me, subject, text FROM events "
              "WHERE " + " AND ".join(where) + " ORDER BY ts DESC LIMIT %s",
        tuple(params) + (limit,))
    if not rows:
        return "No messages match those filters."
    out = ["%d most recent message(s)%s:"
           % (len(rows), " with " + match[1] if match else "")]
    for eid, ts, source, sender, from_me, subject, text in rows:
        n = cite(eid)
        who = "me" if from_me else (sender or "unknown")
        out.append("[%d] %s | %s | %s%s\n%s"
                   % (n, ts.strftime("%Y-%m-%d %H:%M"), source, who,
                      " | " + subject if subject else "",
                      textwrap.shorten(" ".join(text.split()), 300,
                                       placeholder=" ...")))
    return _clip("\n".join(out))


def open_commitments(cfg, conn, args, cite):
    """Layer 4: what is outstanding, in either direction."""
    sql = ("SELECT c.id, c.direction, c.description, c.due_at, p.display_name, "
           "       c.source_event_id, c.suggested_quote, c.suggested_event_id "
           "FROM commitments c LEFT JOIN entities p "
           "  ON p.id = c.counterparty_entity_id "
           "WHERE c.status = 'open' ")
    params = []
    if args.get("person"):
        match = _person(conn, args["person"])
        if not match:
            return "No person matches %r." % args["person"]
        sql += "AND c.counterparty_entity_id = %s "
        params.append(match[0])
    rows = db.all_rows(conn, sql + "ORDER BY c.due_at NULLS LAST LIMIT 40",
                       tuple(params))
    if not rows:
        return "No open commitments recorded."
    # Under two headings: side by side, a debt owed to them was read out as theirs.
    me = cfg.get("my_name") or "they"
    out = ["%d open commitment(s)." % len(rows)]
    for way, heading in (("i_owe", "What %s still has to do for others:" % me),
                         ("owed_to_me", "What others still have to do for %s:" % me)):
        these = [r for r in rows if r[1] == way]
        out.append("%s%s" % (heading, "" if these else " nothing"))
        for _cid, _way, desc, due, who, src, quote, later in these:
            n = cite(src) if src else None
            does, gets = (me, who or "someone") if way == "i_owe" \
                else (who or "someone", me)
            out.append("- %s must do this for %s: %s%s%s"
                       % (does, gets, desc,
                          " (due %s)" % due.strftime("%Y-%m-%d") if due else "",
                          " [%d]" % n if n else ""))
            if quote:
                out.append('    maybe done already, not confirmed: "%s"%s'
                           % (quote, " [%d]" % cite(later) if later else ""))
    return _clip("\n".join(out))


def known_facts(cfg, conn, args, cite):
    """Layer 3: the current value of what the archive has learned about someone."""
    who = (args.get("person") or "").strip()
    if who.lower() in ("", "me", "myself", "i"):
        row = db.one(conn, "SELECT id, display_name FROM entities WHERE is_me LIMIT 1")
        if not row:
            return "No entity is marked as me yet; run identity."
        entity_id, name = row
    else:
        match = _person(conn, who)
        if not match:
            return "No person matches %r." % who
        entity_id, name = match
    rows = db.all_rows(
        conn, "SELECT predicate, value, valid_from, confidence, source_event_id "
              "FROM facts WHERE subject_entity_id = %s AND status = 'active' "
              "  AND valid_to IS NULL ORDER BY predicate, confidence DESC LIMIT 60",
        (entity_id,))
    if not rows:
        return "Nothing recorded about %s yet." % name
    out = ["facts about %s:" % name]
    for predicate, value, since, conf, src in rows:
        n = cite(src) if src else None
        out.append("- %s: %s%s (confidence %.2f)%s"
                   % (predicate, value,
                      " since " + since.strftime("%Y-%m-%d") if since else "",
                      conf or 0, " [%d]" % n if n else ""))
    return _clip("\n".join(out))


def awaiting_reply(cfg, conn, args, _cite):
    """Layer 7: threads where the last word was not mine."""
    limit = min(int(args.get("limit") or 10), 30)
    rows = db.all_rows(
        conn, "SELECT source, subject, last_sender, last_ts, messages "
              "FROM v_threads_awaiting_reply ORDER BY last_ts DESC LIMIT %s", (limit,))
    if not rows:
        return "No thread is waiting on me."
    out = ["%d thread(s) waiting on a reply:" % len(rows)]
    for source, subject, sender, last_ts, count in rows:
        out.append("- %s | %s | last from %s on %s | %d message(s)"
                   % (source, subject or "(no subject)", sender or "unknown",
                      last_ts.strftime("%Y-%m-%d"), count))
    return _clip("\n".join(out))


# ---- what the later layers worked out. These read fitted output, never raw mail, so
# they carry no excerpt numbers: there is nothing to cite but the fit itself.

def needs_me(cfg, conn, args, _cite):
    """The escalation queue: what the fit decided is worth surfacing, and why."""
    from . import attention
    limit = min(int(args.get("limit") or 10), 40)
    rows = db.all_rows(
        conn,
        "SELECT e.id, ev.ts, ev.source, ev.sender, ev.subject, e.score, e.cutoff, "
        "       e.reason FROM escalations e JOIN events ev ON ev.id = e.event_id "
        "WHERE e.status = 'open' ORDER BY e.score DESC, ev.ts DESC LIMIT %s", (limit,))
    if not rows:
        if attention.learned_cutoff(conn) is None:
            return ("Nothing has been fitted yet, so nothing can be escalated. "
                    "The attention pass has not run.")
        return "The queue is empty: nothing recent cleared the fitted cut-off."
    out = []
    for eid, ts, source, sender, subject, score, cutoff, reason in rows:
        out.append("#%d  score %.3f (cut-off %.3f)  %s  %s  %s%s"
                   % (eid, score or 0, cutoff or 0, ts.strftime("%Y-%m-%d %H:%M"),
                      sender or source, subject or "(no subject)",
                      "\n     why: " + reason if reason else ""))
    return "\n".join(out)


def my_preferences(cfg, conn, args, _cite):
    """What the archive says this person likes, with the fitted weight behind each."""
    from . import attention
    cutoff = attention.learned_cutoff(conn)
    kind = (args.get("kind") or "").strip().lower() or None
    limit = min(int(args.get("limit") or 25), 60)
    rows = db.all_rows(
        conn,
        "SELECT facet, topic, detail, weight, messages FROM preference_items "
        "WHERE (%s IS NULL OR facet = %s) AND (%s IS NULL OR weight >= %s) "
        "ORDER BY weight DESC NULLS LAST, messages DESC LIMIT %s",
        (kind, kind, cutoff, cutoff, limit))
    if not rows:
        return "Nothing has been worked out about preferences yet."
    out = []
    for facet, topic, detail, weight, messages in rows:
        out.append("%-18s %s%s  (weight %.2f, %d message(s))"
                   % (facet, topic, (" — " + detail) if detail else "",
                      weight or 0, messages))
    return ("These are fitted from behaviour, not stated by anyone:\n"
            + "\n".join(out))


def audience_groups(cfg, conn, args, _cite):
    """The clustered groups of correspondents, and who is in them."""
    rows = db.all_rows(
        conn, "SELECT id, name, key, members FROM audience_clusters "
              "ORDER BY members DESC")
    if not rows:
        return "Correspondents have not been clustered yet."
    want = (args.get("name") or "").strip().lower() or None
    out = []
    for cluster_id, name, key, members in rows:
        label = name or key
        if want and want not in label:
            continue
        who = db.all_rows(
            conn, "SELECT e.display_name FROM entity_style st "
                  "JOIN entities e ON e.id = st.entity_id "
                  "WHERE st.cluster_id = %s ORDER BY st.my_messages DESC LIMIT 8",
            (cluster_id,))
        out.append("%s — %d correspondent(s): %s"
                   % (label, members, ", ".join(n or "?" for (n,) in who)))
    return "\n".join(out) or "No group matches that."


def my_persona(cfg, conn, args, _cite):
    """A persona module: how this person writes, or what they like, as written up."""
    which = (args.get("audience") or "core").strip().lower()
    row = db.one(conn, "SELECT audience, content FROM persona_modules "
                       "WHERE audience = %s", (which,))
    if not row:
        have = [a for (a,) in db.all_rows(
            conn, "SELECT audience FROM persona_modules ORDER BY 1")]
        if not have:
            return "No persona has been written yet."
        return "There is no %r module. There is: %s" % (which, ", ".join(have))
    return _clip(row[1])


def browse(cfg, conn, args, _cite):
    """Layer 16: hand a task to a browser. The only tool here that acts.

    It waits for the answer. The first version returned as soon as the task was
    running, on the reasoning that a page takes minutes and a request should not be
    held open for one — but a receipt is not evidence. The loop could not answer from
    "task #1 started", so it called browse again, and again, to the step limit: one
    question opened four browser tabs and was then answered out of the mail archive,
    which had nothing to do with it.

    So it blocks, up to act_wait_s, and returns what the task actually found. Only a
    task too slow for that budget goes back to announcing itself.
    """
    from . import act
    task_id, message = act.start(cfg, conn, args.get("task") or args.get("query"),
                                 session_id=act.SESSION.get(),
                                 # Set by the loop. Asking is the answer when unsaid.
                                 confirm=args.get("_confirm", True))
    if task_id is None:
        return message
    return act.join(cfg, conn, task_id)


# name -> (function, one-line description, argument help)
TOOLS = {
    "search_archive": (
        search_archive,
        "Search every indexed email and message by meaning and keyword. The main tool "
        "for anything in their own past. It holds their mail, their chats and summaries "
        "of both, so it "
        "cannot tell you a price, a timetable or what a website says today.",
        '{"query": "text to search for", "person": "optional name", '
        '"since": "YYYY-MM-DD optional", "until": "YYYY-MM-DD optional"}'),
    "read_thread": (
        read_thread,
        "Read the whole thread an excerpt came from, when you need the full exchange. "
        "excerpt is the number in brackets, 3 for [3].",
        '{"excerpt": 3}'),
    "find_person": (
        find_person,
        "Who somebody is and how to reach them: their addresses and numbers, and how "
        "much they write. For who is X.",
        '{"name": "rahul"}'),
    "recent_messages": (
        recent_messages,
        "The newest messages, whatever they are about: what came in, any new mail, or "
        "what one person has written lately.",
        '{"person": "optional name", "days": 30, "limit": 15}'),
    "open_commitments": (
        open_commitments,
        "The list of what they promised, agreed or still have to do for someone, and "
        "what others owe or promised them. For what did I promise, what do I owe, who "
        "owes me, my to-do list.",
        '{"person": "optional name"}'),
    "known_facts": (
        known_facts,
        "The facts already learned about a person, or about me.",
        '{"person": "rahul, or me"}'),
    "awaiting_reply": (
        awaiting_reply,
        "Conversations they have not replied to: who is waiting to hear back.",
        '{"limit": 10}'),
    "needs_me": (
        needs_me,
        "What the agent decided is worth my attention, with its score and reason. "
        "Use this for anything like what should I look at, what needs me, what is "
        "waiting.",
        '{"limit": 10}'),
    "my_preferences": (
        my_preferences,
        "What my own behaviour says I like, use or go to, each with a fitted weight.",
        '{"kind": "optional derived kind", "limit": 25}'),
    "audience_groups": (
        audience_groups,
        "The groups my correspondents were clustered into by how I write to them.",
        '{"name": "optional group name"}'),
    "my_persona": (
        my_persona,
        "How I write, as written up. Pass an audience name, or core, or preferences.",
        '{"audience": "core"}'),
    "browse": (
        browse,
        "Use a real browser on the open web. This is the tool for the world as it is "
        "now, which their mail cannot tell you: flights, trains, prices, availability, "
        "timetables, opening hours, stock, booking something, filling a form in, or "
        "anything a website would answer today. Say the task in a sentence and it "
        "works the site out itself. It acts, so it asks before it commits anything.",
        '{"task": "what to do, in a sentence, with a url if you know one"}'),
}


def run_tool(cfg, conn, name, args, cite):
    entry = TOOLS.get(name)
    if not entry:
        return "No tool called %r. Available: %s" % (name, ", ".join(sorted(TOOLS)))
    if not isinstance(args, dict):
        args = {"query": str(args)}
    try:
        return entry[0](cfg, conn, args, cite)
    except Unavailable:
        raise                       # no other way to try: nothing can answer
    except Exception as e:                                  # noqa: BLE001
        # A tool error is an observation, not a crash: the model can try another way.
        return "%s failed: %s" % (name, e)


def functions():
    """The same tools, as functions a model can call by name.

    Built from the argument help above, so there is one description of each tool.
    """
    out = []
    for name in sorted(TOOLS):
        _fn, what, example = TOOLS[name]
        args = json.loads(example)
        out.append({"type": "function", "function": {
            "name": name, "description": what,
            "parameters": {
                "type": "object",
                "properties": {k: {"type": "integer" if isinstance(v, int) else "string",
                                   "description": "for example %s" % v
                                   if isinstance(v, int) else v}
                               for k, v in args.items()},
                "required": [k for k, v in args.items()
                             if k == "excerpt" or isinstance(v, str)
                             and "optional" not in v]}}})
    return out


def catalogue():
    return "\n".join("- %s %s\n    %s" % (name, TOOLS[name][2], TOOLS[name][1])
                     for name in sorted(TOOLS))
