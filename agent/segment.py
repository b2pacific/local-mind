"""Conversation segments: the unit the persona is learned from.

A segment is one stretch of one conversation with no silence longer than
`segment_gap_hours`, holding at least `segment_min_me_messages` of my own messages.
A mail thread and a chat export both reduce to exactly this shape, so everything
downstream — mapping, reducing, writing the persona — never has to know which source
a conversation came from.

Two rules shape what a segment looks like:

- **Only closed conversations.** A stretch whose last message is newer than the gap is
  still going, so it is left alone until it settles. That keeps every segment key
  stable once written, which is what makes mapping resumable and counts honest.
- **Anonymized.** I am `ME`; everyone else is `Person A`, `Person B`, ...; phone
  numbers and email addresses are replaced. The persona should be learned from how I
  write, not from who I happened to be writing to.

The audience a segment carries comes from `audiences.py`, which clusters correspondents
by how I write to them. Nothing here decides what audiences exist.
"""
import hashlib
import re
from datetime import datetime, timedelta, timezone

from . import db
from .config import progress

PHONE_RE = re.compile(r"\+?\d[\d\s\-]{8,}\d")
EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
URL_RE = re.compile(r"https?://\S+")

LABELS = ["Person %s" % c for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"]
# There is no list of audiences any more. A label is whatever audiences.py clustered
# this person into, or whatever I set by hand. Two reserved values remain, and neither
# names a kind of relationship: `unlabeled` means not yet clustered, and `skip` is my
# own instruction to leave someone out.
UNLABELED = "unlabeled"
SKIP = "skip"
NOT_FOR_PERSONA = {UNLABELED, SKIP}


def _norm(text):
    return re.sub(r"\s+", " ", (text or "")).strip()


def scrub(text, names):
    """Replace known names, then anything that still looks like a contact detail."""
    for name, label in names:
        if len(name) < 3:
            continue
        text = re.sub(re.escape(name), label, text, flags=re.I)
    text = EMAIL_RE.sub("[email]", text)
    text = URL_RE.sub("[link]", text)
    text = PHONE_RE.sub("[phone]", text)
    return text


def thread_rows(conn, source, thread_id):
    """Every human message in one conversation, oldest first, with its sender entity."""
    return db.all_rows(
        conn,
        "SELECT ev.id, ev.ts, ev.from_me, ev.sender, ev.text, "
        "       (SELECT ee.entity_id FROM event_entities ee "
        "        WHERE ee.event_id = ev.id AND ee.role = 'sender' LIMIT 1) "
        "FROM events ev WHERE ev.source = %s AND ev.thread_id = %s "
        "  AND ev.kind = 'human' AND ev.text <> '' ORDER BY ev.ts, ev.id",
        (source, thread_id))


def _names_for(conn, entity_ids, my_name):
    """(name, label) pairs for scrubbing, longest first so partial names don't win."""
    pairs = []
    for entity_id, label in entity_ids.items():
        row = db.one(conn, "SELECT display_name FROM entities WHERE id = %s",
                     (entity_id,))
        if row and row[0]:
            pairs.append((row[0], label))
        for (value,) in db.all_rows(
                conn, "SELECT value FROM identifiers WHERE entity_id = %s", (entity_id,)):
            if value and "@" not in value:
                pairs.append((value, label))
    if my_name:
        pairs.append((my_name, "ME"))
    return sorted(pairs, key=lambda p: -len(p[0]))


def render(conn, rows, my_name):
    """One transcript, anonymized. My lines start with `ME:` so quotes can be checked."""
    labels, next_label = {}, 0
    for _eid, _ts, from_me, _sender, _text, entity_id in rows:
        if from_me or entity_id is None:
            continue
        if entity_id not in labels:
            labels[entity_id] = LABELS[min(next_label, len(LABELS) - 1)]
            next_label += 1
    names = _names_for(conn, labels, my_name)
    lines = []
    for _eid, ts, from_me, sender, text, entity_id in rows:
        who = "ME" if from_me else labels.get(entity_id) or "Person ?"
        body = scrub(_norm(text), names)
        if body:
            lines.append("%s | %s: %s" % (ts.strftime("%Y-%m-%d %H:%M"), who, body))
    return "\n".join(lines), labels


def my_quotes(text):
    """Everything I said in a segment, normalized, for verbatim-quote checking."""
    out = []
    for line in (text or "").splitlines():
        head, sep, body = line.partition(": ")
        if sep and head.endswith("| ME"):
            out.append(_norm(body).lower())
    return out


def split(rows, gap_hours, max_chars, min_me, closed_before):
    """Cut a conversation into closed segments. Returns [[row, ...], ...]."""
    gap = timedelta(hours=float(gap_hours))
    runs, cur, size = [], [], 0
    for row in rows:
        ts, text = row[1], row[4] or ""
        if cur and (ts - cur[-1][1] > gap or size + len(text) > max_chars):
            runs.append(cur)
            cur, size = [], 0
        cur.append(row)
        size += len(text)
    if cur:
        runs.append(cur)
    out = []
    for run in runs:
        if sum(1 for r in run if r[2]) < min_me:
            continue
        if run[-1][1] > closed_before:
            continue                       # still live; it will settle into a segment
        out.append(run)
    return out


def key_for(source, thread_id, rows):
    raw = "%s|%s|%s|%s|%d" % (source, thread_id, rows[0][0], rows[-1][0], len(rows))
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:20]


def audience_for(cfg, conn, source, thread_id, entity_labels):
    """Explicit thread label wins; otherwise the one other person's label; else group."""
    override = (cfg.get("audiences") or {}).get(thread_id)
    if override:
        return override.strip().lower()
    if len(entity_labels) == 1:
        row = db.one(conn, "SELECT audience FROM entities WHERE id = %s",
                     (list(entity_labels)[0],))
        if row and row[0]:
            return row[0].strip().lower()
        return UNLABELED
    if len(entity_labels) > 1:
        # Several people at once is a different shape of conversation, not a kind of
        # relationship, so it is the one label this file still derives on its own.
        return "group"
    return UNLABELED


def threads(conn, sources, limit):
    """Conversations with enough of my messages to be worth segmenting."""
    return db.all_rows(
        conn,
        "SELECT source, thread_id, count(*) FROM events "
        "WHERE source = ANY(%s) AND kind = 'human' AND thread_id IS NOT NULL "
        "  AND text <> '' "
        # A cheap pre-filter only: the real per-segment threshold is applied in split().
        "GROUP BY source, thread_id HAVING count(*) FILTER (WHERE from_me) >= 1 "
        "ORDER BY max(ts) DESC LIMIT %s", (list(sources), limit))


def run(cfg, conn, limit=None, rebuild=False):
    """Refresh segments from the event log. Mapped segments are never disturbed."""
    sources = cfg.get("segment_sources") or ["gmail", "whatsapp"]
    gap_hours = float(cfg["segment_gap_hours"])
    max_chars = int(cfg["segment_max_chars"])
    min_me = int(cfg["segment_min_me_messages"])
    my_name = cfg.get("my_name") or ""
    closed_before = datetime.now(timezone.utc) - timedelta(hours=gap_hours)

    if rebuild:
        with conn.cursor() as cur:
            cur.execute("TRUNCATE segments CASCADE")
        print("cleared every segment and the observations drawn from them")

    todo = threads(conn, sources, limit or 100000)
    added, done = 0, 0
    for source, thread_id, _n in todo:
        rows = thread_rows(conn, source, thread_id)
        runs = split(rows, gap_hours, max_chars, min_me, closed_before)
        # An unmapped segment is disposable; re-cutting the thread may well move its
        # boundaries. Anything already mapped stays, and its key makes it a no-op below.
        with conn.cursor() as cur:
            cur.execute("DELETE FROM segments WHERE source = %s AND thread_id = %s "
                        "AND NOT mapped", (source, thread_id))
        for run_rows in runs:
            text, labels = render(conn, run_rows, my_name)
            if not text.strip():
                continue
            audience = audience_for(cfg, conn, source, thread_id, labels)
            key = key_for(source, thread_id, run_rows)
            existing = db.one(conn, "SELECT id FROM segments WHERE key = %s", (key,))
            with conn.cursor() as cur:
                if existing:
                    # Already mapped, so leave its text alone; only the label can move.
                    segment_id = existing[0]
                    cur.execute("UPDATE segments SET audience = %s WHERE id = %s",
                                (audience, segment_id))
                else:
                    cur.execute(
                        "INSERT INTO segments (key, source, thread_id, audience, "
                        "    period_start, period_end, messages, me_messages, text) "
                        "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s) RETURNING id",
                        (key, source, thread_id, audience, run_rows[0][1],
                         run_rows[-1][1], len(run_rows),
                         sum(1 for r in run_rows if r[2]), text))
                    segment_id = cur.fetchone()[0]
                    added += 1
                cur.executemany(
                    "INSERT INTO segment_events (segment_id, event_id) VALUES (%s, %s) "
                    "ON CONFLICT DO NOTHING",
                    [(segment_id, r[0]) for r in run_rows])
        done += 1
        progress("  segmented %d/%d conversation(s)" % (done, len(todo)))

    total = db.scalar(conn, "SELECT count(*) FROM segments")
    unlabeled = db.scalar(conn, "SELECT count(*) FROM segments WHERE audience = %s",
                          (UNLABELED,))
    print("\nsegments: %d conversation(s) cut, %d new segment(s), %d in total"
          % (done, added, total))
    if unlabeled:
        print("  %d segment(s) have no audience yet and will be skipped.\n"
              "  the audiences pass labels them; it runs from the page" % unlabeled)
    return added
