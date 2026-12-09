"""Layers 3 and 4: read each message once and write down facts and commitments.

A fact is never overwritten. A new value for the same predicate closes the old row's
valid_to, so the history of "where did they work" survives the next job change.
"""
import json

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
    value = (value or "").strip()
    if len(value) != 10:
        return None
    try:
        from datetime import datetime
        return datetime.strptime(value, "%Y-%m-%d")
    except ValueError:
        return None


def save_fact(conn, subject_id, predicate, value, confidence, ts, event_id):
    predicate = predicate.strip().lower().replace(" ", "_")[:60]
    value = (value or "").strip()[:400]
    if not predicate or not value or not subject_id:
        return False
    current = db.one(
        conn, "SELECT id, value FROM facts WHERE subject_entity_id = %s "
              "AND predicate = %s AND valid_to IS NULL AND status = 'active' "
              "ORDER BY valid_from DESC NULLS LAST LIMIT 1",
        (subject_id, predicate))
    if current and current[1] == value:
        return False                       # already known, and still true
    with conn.cursor() as cur:
        if current:
            # Superseded, not wrong: keep the old row and close its window.
            cur.execute("UPDATE facts SET valid_to = %s WHERE id = %s",
                        (ts, current[0]))
        cur.execute(
            "INSERT INTO facts (subject_entity_id, predicate, value, valid_from, "
            "                   confidence, source_event_id) "
            "VALUES (%s, %s, %s, %s, %s, %s) ON CONFLICT DO NOTHING",
            (subject_id, predicate, value, ts, float(confidence or 0.5), event_id))
    return True


def save_commitment(conn, me_id, other_id, direction, description, due, ts, event_id):
    description = (description or "").strip()[:500]
    if not description:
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
            conf = float(item.get("confidence") or 0.5)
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
