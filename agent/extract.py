"""Layers 3 and 4: read each message once and write down facts and commitments.

A fact is never overwritten. A new value for the same predicate closes the old row's
valid_to, so the history of "where did they work" survives the next job change.

A commitment is closed by me and nobody else. `check_open` reads what was said after it
was made and, where a message shows it was done, puts that message in front of me.
"""
import json
import re

from . import db
from . import llm
from .config import progress

SYSTEM = ("You read one message from a personal archive and write down only what it "
          "states plainly. You output JSON. You never guess.")

PROMPT = """Message from {ME}'s archive.

Date: {DATE}
Direction: {DIRECTION}
Other person: {OTHER}
{SUBJECT}
---
{TEXT}
---

Extract two things, and nothing more.

1. facts — durable, checkable statements about a person: where they live or work, their
   role, a relationship, a phone number, a preference, a birthday, an ownership. Use
   "me" for facts about {ME} and "them" for facts about {OTHER}. Skip anything that is
   true only today ("is at the airport"), anything hypothetical, and pleasantries.
   Use a short snake_case predicate: lives_in, works_at, role, phone, birthday,
   prefers, owns, family_relation, project.

2. commitments — something someone said they would do. "i_owe" when {ME} owes it,
   "owed_to_me" when {OTHER} owes it. Use a due date only if the message gives one;
   write it as YYYY-MM-DD.

Return nothing in a list rather than inventing an entry. Most messages yield nothing.

JSON shape:
{"facts": [{"about": "me|them", "predicate": "snake_case", "value": "short text",
             "confidence": 0.0}],
  "commitments": [{"direction": "i_owe|owed_to_me", "description": "short text",
                   "due": "YYYY-MM-DD or empty"}]}"""

SCHEMA = {
    "type": "object",
    "properties": {
        "facts": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "about": {"type": "string", "enum": ["me", "them"]},
                    "predicate": {"type": "string"},
                    "value": {"type": "string"},
                    "confidence": {"type": "number"},
                },
                "required": ["about", "predicate", "value"],
            },
        },
        "commitments": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "direction": {"type": "string",
                                  "enum": ["i_owe", "owed_to_me"]},
                    "description": {"type": "string"},
                    "due": {"type": "string"},
                },
                "required": ["direction", "description"],
            },
        },
    },
    "required": ["facts", "commitments"],
}

MAX_TEXT = 6000

CLOSE_PROMPT = """{WHO} said they would do this, on {DATE}:

  {WHAT}

These messages came later:

{MESSAGES}

Does one of them show that it has now been done? It counts if someone says it is done,
sent, paid or finished, or if someone confirms receiving it. It does not count if it is
promised again, asked about, planned, delayed, or about something else.

If one does, copy the words that show it, exactly as written, into "quote". If none
does, set "done" to false and leave "quote" empty. When unsure, it is not done.

JSON shape:
{"done": false, "quote": ""}"""

CLOSE_SCHEMA = {
    "type": "object",
    "properties": {"done": {"type": "boolean"}, "quote": {"type": "string"}},
    "required": ["done", "quote"],
}
CLOSE_MESSAGES = 8          # later messages shown at once; the rest wait their turn
CLOSE_CHARS = 700           # of each


def _mock(text):
    """backend=mock: enough shape to exercise both writers, with no model."""
    head = " ".join(text.split())[:60]
    return json.dumps({
        "facts": [{"about": "them", "predicate": "mentioned", "value": head,
                   "confidence": 0.9}],
        "commitments": [{"direction": "i_owe", "description": head, "due": ""}],
    })


def pending(conn, cfg, limit):
    """Human messages long enough to carry a fact, newest first."""
    return db.all_rows(
        conn,
        "SELECT id, ts, source, subject, text, from_me FROM events "
        "WHERE NOT extract_done AND kind = 'human' AND length(text) >= %s "
        "ORDER BY ts DESC LIMIT %s",
        (int(cfg["extract_min_chars"]), limit))


def _me_id(conn):
    return db.scalar(conn, "SELECT id FROM entities WHERE is_me ORDER BY id LIMIT 1")


def other_party(conn, event_id, me_id):
    """The one person on the far side of this message, if there is exactly one."""
    rows = db.all_rows(
        conn,
        "SELECT e.id, e.display_name FROM event_entities ee "
        "JOIN entities e ON e.id = ee.entity_id "
        "WHERE ee.event_id = %s AND e.id <> %s AND NOT e.is_me "
        "ORDER BY CASE ee.role WHEN 'sender' THEN 0 ELSE 1 END, e.id",
        (event_id, me_id or -1))
    return (rows[0][0], rows[0][1]) if rows else (None, None)


def _date(value):
    value = str(value or "").strip()
    if len(value) != 10:
        return None
    try:
        from datetime import datetime
        return datetime.strptime(value, "%Y-%m-%d")
    except ValueError:
        return None


def settle(conn, subject_id, predicate=None):
    """Make each fact last until the next one about the same thing begins.

    Read off the dates rather than the order things were learned in: mail is read
    newest first, and merging two people interleaves two histories.
    """
    with conn.cursor() as cur:
        cur.execute(
            "UPDATE facts f SET valid_to = t.ends FROM ("
            "  SELECT id, lead(valid_from) OVER ("
            "      PARTITION BY predicate ORDER BY valid_from, id) AS ends "
            "  FROM facts WHERE subject_entity_id = %s AND status = 'active' "
            "    AND valid_from IS NOT NULL "
            "    AND (%s::text IS NULL OR predicate = %s)) t "
            "WHERE t.id = f.id AND f.valid_to IS DISTINCT FROM t.ends",
            (subject_id, predicate, predicate))


def _confidence(value):
    try:
        return float(value or 0.5)
    except (TypeError, ValueError):
        return 0.5                          # "high" is not a reason to stop the pass


def save_fact(conn, subject_id, predicate, value, confidence, ts, event_id):
    predicate = str(predicate or "").strip().lower().replace(" ", "_")[:60]
    value = str(value or "").strip()[:400]
    if not predicate or not value or not subject_id:
        return False
    around = "SELECT id, value FROM facts WHERE subject_entity_id = %s " \
             "AND predicate = %s AND status = 'active' AND valid_from "
    before = db.one(conn, around + "<= %s ORDER BY valid_from DESC, id DESC LIMIT 1",
                    (subject_id, predicate, ts))
    if before and before[1] == value:
        return False                       # already known, and still true then
    if db.one(conn, "SELECT id FROM facts WHERE source_event_id = %s "
                    "AND subject_entity_id = %s AND predicate = %s AND value = %s",
              (event_id, subject_id, predicate, value)):
        return False                       # this message already said so
    after = db.one(conn, around + "> %s ORDER BY valid_from, id LIMIT 1",
                   (subject_id, predicate, ts))
    # Superseded, not wrong: the old row stays and its window closes.
    with conn.transaction(), conn.cursor() as cur:
        if after and after[1] == value:
            # The same thing, said earlier than we knew.
            cur.execute("UPDATE facts SET valid_from = %s WHERE id = %s",
                        (ts, after[0]))
        else:
            cur.execute(
                "INSERT INTO facts (subject_entity_id, predicate, value, valid_from, "
                "                   confidence, source_event_id) "
                "VALUES (%s, %s, %s, %s, %s, %s)",
                (subject_id, predicate, value, ts, _confidence(confidence), event_id))
        settle(conn, subject_id, predicate)
    return True


def _words(text):
    return set(re.findall(r"\w+", (text or "").lower()))


def _already_closed(conn, direction, description, event_id):
    """Did I close this one, perhaps when it was worded differently?

    After `reset --derived` every message is read again, and the model does not phrase a
    thing the same way twice. Matching the wording alone would bring it back.
    """
    new = _words(description)
    for (old,) in db.all_rows(
            conn, "SELECT description FROM commitments WHERE source_event_id = %s "
                  "AND direction = %s AND status <> 'open'", (event_id, direction)):
        both = _words(old)
        if new and len(new & both) * 2 >= len(new | both):
            return True
    return False


def save_commitment(conn, me_id, other_id, direction, description, due, ts, event_id):
    description = str(description or "").strip()[:500]
    if not description or _already_closed(conn, direction, description, event_id):
        return False
    with conn.cursor() as cur:
        cur.execute(
            "INSERT INTO commitments (owner_entity_id, counterparty_entity_id, "
            "    direction, description, due_at, source_event_id, last_activity_at) "
            "VALUES (%s, %s, %s, %s, %s, %s, %s) ON CONFLICT DO NOTHING",
            (me_id, other_id, direction, description, due, event_id, ts))
        return cur.rowcount > 0


def run(cfg, conn, limit=None):
    limit = int(limit if limit is not None else cfg["extract_limit"])
    rows = pending(conn, cfg, limit)
    if not rows:
        print("extract: nothing new to read")
        return 0
    me_id = _me_id(conn)
    if not me_id:
        print("extract: no entity is marked as me yet; run identity first")
        return 0
    me_name = cfg.get("my_name") or "Me"
    min_conf = float(cfg["fact_min_confidence"])
    facts = commits = done = 0

    for event_id, ts, source, subject, text, from_me in rows:
        other_id, other_name = other_party(conn, event_id, me_id)
        prompt = (PROMPT
                  .replace("{ME}", me_name)
                  .replace("{DATE}", ts.strftime("%Y-%m-%d"))
                  .replace("{DIRECTION}", "sent by %s" % me_name if from_me
                           else "received by %s" % me_name)
                  .replace("{OTHER}", other_name or "unknown")
                  .replace("{SUBJECT}", "Subject: %s" % subject if subject else "")
                  .replace("{TEXT}", text[:MAX_TEXT]))
        data = llm.json_object(cfg, prompt, SCHEMA, tag="extract_%d" % event_id,
                               system=SYSTEM, mock=lambda t=text: _mock(t))
        if data is None:
            print("  event %d: no usable JSON; leaving it for the next pass" % event_id)
            continue

        for item in (data.get("facts") or [])[:12]:
            if not isinstance(item, dict):
                continue
            conf = _confidence(item.get("confidence"))
            if conf < min_conf:
                continue
            subject_id = me_id if item.get("about") == "me" else other_id
            if save_fact(conn, subject_id, item.get("predicate", ""),
                         item.get("value", ""), conf, ts, event_id):
                facts += 1

        for item in (data.get("commitments") or [])[:8]:
            if not isinstance(item, dict):
                continue
            if save_commitment(conn, me_id, other_id,
                               item.get("direction") or "i_owe",
                               item.get("description", ""), _date(item.get("due")),
                               ts, event_id):
                commits += 1

        with conn.cursor() as cur:
            cur.execute("UPDATE events SET extract_done = TRUE WHERE id = %s",
                        (event_id,))
        done += 1
        progress("  read %d/%d event(s)" % (done, len(rows)))

    left = db.scalar(conn, "SELECT count(*) FROM events WHERE NOT extract_done "
                           "AND kind = 'human' AND length(text) >= %s",
                     (int(cfg["extract_min_chars"]),))
    print("\nextract: %d event(s) read -> %d new fact(s), %d commitment(s); "
          "%d still queued" % (done, facts, commits, left or 0))
    return done


# What was said after a commitment was made, in its conversation or with its person, and
# has not been read for this before.
LATER = ("e.kind = 'human' AND e.text <> '' AND e.id > c.checked_event_id "
         "AND (e.ts, e.id) > (s.ts, s.id) "
         "AND ((e.source = s.source AND e.thread_id = s.thread_id) OR EXISTS ("
         "  SELECT 1 FROM event_entities ee WHERE ee.event_id = e.id "
         "    AND ee.entity_id = c.counterparty_entity_id))")


def _flat(text):
    return " ".join((text or "").split()).lower()


def check_open(cfg, conn, limit=None):
    """Look for messages that show an open commitment was kept. Returns how many.

    It closes nothing. What it finds is stored as a quote for me to say yes or no to,
    and a quote that is not in the message, word for word, is not stored at all.
    """
    limit = int(limit if limit is not None else cfg["commitment_check_limit"])
    rows = db.all_rows(
        conn,
        "SELECT c.id, c.direction, c.description, s.ts, p.display_name "
        "FROM commitments c JOIN events s ON s.id = c.source_event_id "
        "LEFT JOIN entities p ON p.id = c.counterparty_entity_id "
        "WHERE c.status = 'open' AND c.suggested_quote IS NULL "
        "  AND EXISTS (SELECT 1 FROM events e WHERE " + LATER + ") "
        "ORDER BY c.checked_event_id, c.id LIMIT %s", (limit,))
    me = cfg.get("my_name") or "Me"
    found = 0
    for cid, direction, what, made, other in rows:
        later = db.all_rows(
            conn, "SELECT e.id, e.ts, e.from_me, e.sender, left(e.text, %s) "
                  "FROM events e, commitments c JOIN events s ON s.id = c.source_event_id "
                  "WHERE c.id = %s AND " + LATER + " ORDER BY e.id LIMIT %s",
            (CLOSE_CHARS, cid, CLOSE_MESSAGES))
        messages = "\n\n".join(
            "[%s] %s: %s" % (ts.strftime("%Y-%m-%d"), me if mine else (sender or other),
                             text)
            for _id, ts, mine, sender, text in sorted(later, key=lambda r: (r[1], r[0])))
        data = llm.json_object(
            cfg, CLOSE_PROMPT.replace("{WHO}", me if direction == "i_owe"
                                      else other or "Someone")
                             .replace("{DATE}", made.strftime("%Y-%m-%d"))
                             .replace("{WHAT}", what)
                             .replace("{MESSAGES}", messages),
            CLOSE_SCHEMA, tag="close_%d" % cid, system=SYSTEM,
            mock=lambda: json.dumps({"done": False, "quote": ""}))
        if data is None:
            continue                        # unread, so it is tried again next pass
        quote = " ".join(str(data.get("quote") or "").split()).strip("\"' ")
        shown = [r[0] for r in later if len(quote) > 3 and _flat(quote) in _flat(r[4])]
        said = data.get("done") is True and shown
        with conn.cursor() as cur:
            cur.execute(
                "UPDATE commitments SET checked_event_id = %s, suggested_quote = %s, "
                "    suggested_event_id = %s WHERE id = %s AND status = 'open'",
                (max(r[0] for r in later), quote[:300] if said else None,
                 shown[0] if said else None, cid))
        found += 1 if said else 0
    if rows:
        print("commitments: %d checked against newer messages, %d look done"
              % (len(rows), found))
    return found


HEARD_PROMPT = """{NAME} wrote this just now:

  {MESSAGE}

Things that were promised earlier:

{LIST}

Fill in three things, in this order.
"event": what the message says happened, in a few words, or "nothing" if it reports
  nothing that has already happened (a question, a plan, a request, small talk).
"when": "past" if the message says it has already happened, "not yet" if it is still to
  come or has not been done, "none" if there is no event.
"number": the promise that this event completes. The same thing, for the same person:
  sending someone a different thing does not complete it. 0 if there is no such promise,
  which is the usual case.

JSON shape:
{"event": "", "when": "none", "number": 0}"""

HEARD_SCHEMA = {
    "type": "object",
    "properties": {"event": {"type": "string"},
                   "when": {"type": "string", "enum": ["past", "not yet", "none"]},
                   "number": {"type": "integer"}},
    "required": ["event", "when", "number"],
}

# The first question finds the nearest promise, and "Nina got a new job" has a nearest
# one too. Asked for a bare true or false here, a 4B model turned down most of the real
# ones; naming the ways it could be something else is what made it tell them apart.
TICK_PROMPT = """{NAME} is waiting to tick this off a list:

  {WHAT}

{NAME} now writes: "{MESSAGE}"

Which is it?
- "ticks it off": {NAME} is saying it has happened. Short or loose wording is fine, and
  details may be left out.
- "still to do": it has not happened yet, or {NAME} asks for something about it.
- "another matter": the message is about a different act or a different thing, even if
  the same person is in it.

JSON shape:
{"which": "another matter"}"""

TICK_SCHEMA = {
    "type": "object",
    "properties": {"which": {"type": "string",
                             "enum": ["ticks it off", "still to do", "another matter"]}},
    "required": ["which"],
}


def heard(cfg, conn, message):
    """The open commitment I just said is done, or None: (id, what, source event).

    It closes nothing. My words are stored as the reason to ask, the way a quote from a
    message is, because picking the wrong one would hide something still owed.
    """
    if message.rstrip().endswith("?"):
        return None                         # asking, and it saves a model call
    rows = db.all_rows(
        conn, "SELECT c.id, c.direction, c.description, p.display_name, "
              "       c.source_event_id FROM commitments c "
              "LEFT JOIN entities p ON p.id = c.counterparty_entity_id "
              "WHERE c.status = 'open' ORDER BY c.id DESC LIMIT 40")
    if not rows:
        return None
    me = cfg.get("my_name") or "Me"
    listed = ["%s promised %s: %s" % ((me, who or "someone", what) if way == "i_owe"
                                      else (who or "Someone", me, what))
              for _id, way, what, who, _src in rows]

    def ask(prompt, schema, tag, **parts):
        for key, value in dict(parts, NAME=me, MESSAGE=message[:1000]).items():
            prompt = prompt.replace("{%s}" % key, value)
        return llm.json_object(cfg, prompt, schema, tag=tag, system=SYSTEM,
                               mock=lambda: "{}") or {}

    found = ask(HEARD_PROMPT, HEARD_SCHEMA, "heard", LIST="\n".join(
        "%d. %s" % (n, line) for n, line in enumerate(listed, 1)))
    number = found.get("number")
    if found.get("when") != "past" or not isinstance(number, int) \
            or not 1 <= number <= len(rows):
        return None
    if ask(TICK_PROMPT, TICK_SCHEMA, "tick",
           WHAT=listed[number - 1]).get("which") != "ticks it off":
        return None
    cid, _way, what, _who, source = rows[number - 1]
    with conn.cursor() as cur:
        cur.execute("UPDATE commitments SET suggested_quote = %s, "
                    "    suggested_event_id = NULL WHERE id = %s AND status = 'open'",
                    (" ".join(message.split())[:300], cid))
    return cid, what, source


# What I can say about one. "keep" turns down a suggestion and leaves it open.
ANSWERS = {"done": "done", "dropped": "dropped", "open": "open", "keep": "open"}


def answer(conn, commitment_id, said):
    """My word on a commitment: the only thing that closes one, or opens it again."""
    status = ANSWERS.get(said)
    if not status:
        return None
    return db.scalar(
        conn, "UPDATE commitments SET status = %s, suggested_quote = NULL, "
              "    suggested_event_id = NULL, "
              "    closed_at = CASE WHEN %s THEN NULL ELSE now() END "
              "WHERE id = %s RETURNING status",
        (status, status == "open", commitment_id))
