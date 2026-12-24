"""Layer 1: append sources into the event log. Idempotent on (source, external_id)."""
import hashlib
import json
import re
from collections import Counter
from datetime import datetime

from . import db
from .config import die, progress
from .sources import gmail, whatsapp

INSERT = """
INSERT INTO events (source, external_id, ts, thread_id, sender, recipients,
                    subject, text, kind, from_me, raw)
VALUES (%(source)s, %(external_id)s, %(ts)s, %(thread_id)s, %(sender)s, %(recipients)s,
        %(subject)s, %(text)s, %(kind)s, %(from_me)s, %(raw)s)
ON CONFLICT (source, external_id) DO NOTHING
"""


def _storable(value):
    """Postgres text holds no NUL and no lone surrogate, and real mail has both."""
    if isinstance(value, str):
        return value.replace("\x00", "").encode("utf-8", "replace").decode("utf-8")
    if isinstance(value, dict):
        return {k: _storable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_storable(v) for v in value]
    return value


def insert_many(conn, rows):
    """Returns how many rows were new; the ON CONFLICT clause absorbs the rest."""
    from psycopg import DataError
    if not rows:
        return 0
    clean = []
    for row in rows:
        row = _storable(row)
        if row.get("raw"):
            row["raw"] = json.dumps(_storable(json.loads(row["raw"])))
        clean.append(row)
    try:
        with conn.transaction(), conn.cursor() as cur:
            cur.executemany(INSERT, clean)
            return cur.rowcount
    except DataError:
        pass
    # One row Postgres will not take must not cost the rest of the batch.
    added = 0
    for row in clean:
        try:
            with conn.cursor() as cur:
                cur.execute(INSERT, row)
                added += cur.rowcount
        except DataError as e:
            print("  could not store %s %s: %s"
                  % (row["source"], row["external_id"], str(e).split("\n")[0]))
    return added


def known_ids(conn, source, ids):
    if not ids:
        return set()
    rows = db.all_rows(
        conn, "SELECT external_id FROM events WHERE source = %s AND external_id = ANY(%s)",
        (source, list(ids)))
    return {r[0] for r in rows}


def gmail_sync(cfg, conn, full=False, limit=None, days=None):
    svc = gmail.service(cfg)
    me = set(a.lower() for a in cfg.get("my_emails") or [])
    me.add(gmail.my_address(svc))

    state = db.get_state(conn, "gmail", {}) or {}
    checkpoint = state.get("history_id") if not full else None
    ids, new_hid = None, None

    if checkpoint:
        ids, new_hid = gmail.history_since(svc, checkpoint)
        if ids is None:
            print("history checkpoint expired; doing a full list")
        else:
            last = state.get("last_sync")
            ids = gmail.matching(svc, ids, gmail.query(cfg, days),
                                 datetime.fromisoformat(last).timestamp() if last
                                 else None)
            print("incremental: %d message(s) added since last sync" % len(ids))
    if ids is None:
        # Read the history id *before* listing, so mail arriving mid-listing is not lost.
        new_hid = gmail.current_history_id(svc)
        q = gmail.query(cfg, days)
        print("listing messages%s ..." % (" matching %r" % q if q else ""))
        ids = gmail.list_ids(svc, q)
        print("found %d message(s) in the mailbox" % len(ids))

    seen = known_ids(conn, "gmail", ids)
    pending = [i for i in ids if i not in seen]          # newest first, as Gmail lists
    todo = pending[:limit] if limit else pending
    held_back = len(pending) - len(todo)
    print("%d new, %d already in the event log%s"
          % (len(todo), len(seen),
             ", %d deferred by --limit" % held_back if held_back else ""))

    added, skipped, unreadable, errors = 0, 0, 0, 0
    for got, failed in gmail.fetch(svc, todo, int(cfg["gmail_batch"])):
        errors += len(failed)
        rows = []
        for raw_msg in got:
            if "raw" not in raw_msg:
                skipped += 1
                continue
            if "DRAFT" in (raw_msg.get("labelIds") or []):
                skipped += 1            # not said to anyone yet
                continue
            try:
                rows.append(gmail.parse_message(raw_msg, me))
            except Exception as e:                          # noqa: BLE001
                # It will read no better next time, so it does not hold the checkpoint.
                print("  could not read %s: %s" % (raw_msg.get("id"), e))
                unreadable += 1
        added += insert_many(conn, rows)
        progress("  ingested %d/%d" % (added, len(todo)))

    print("\nevent log: +%d new%s%s%s"
          % (added,
             ", %d skipped" % skipped if skipped else "",
             ", %d unreadable" % unreadable if unreadable else "",
             ", %d errors" % errors if errors else ""))
    # The checkpoint means "everything up to here is in the log". Advancing it while
    # messages are still unfetched would strand them: later syncs only ask Gmail for
    # history *after* the checkpoint, so those messages would never be offered again.
    if errors:
        print("not advancing the sync checkpoint because some fetches failed; re-run")
    elif held_back:
        print("not advancing the sync checkpoint: %d message(s) still unfetched.\n"
              "  re-run to take the next %s." % (held_back, limit))
    elif new_hid:
        db.set_state(conn, "gmail",
                     {"history_id": int(new_hid),
                      "last_sync": datetime.now().isoformat(timespec="seconds")})
    return added


def record_signals(conn, source, pairs, observed=()):
    """Write observed signals for events we already have. pairs: [(external_id, signal)].

    Idempotent, and it also retracts: a message no longer in the trash loses the
    `trashed` row, so undoing something in the mailbox undoes it here too. `observed`
    names every signal that was looked for, so that finding none retracts them all.
    """
    by_signal = {signal: set() for signal in observed}
    for external_id, signal in pairs:
        by_signal.setdefault(signal, set()).add(external_id)
    added = removed = 0
    with conn.cursor() as cur:
        for signal, ids in by_signal.items():
            cur.execute(
                "INSERT INTO event_signals (event_id, signal, at) "
                "SELECT id, %s, now() FROM events "
                "WHERE source = %s AND external_id = ANY(%s) "
                "ON CONFLICT (event_id, signal) DO NOTHING",
                (signal, source, sorted(ids)))
            added += cur.rowcount
            cur.execute(
                "DELETE FROM event_signals s USING events ev "
                "WHERE s.event_id = ev.id AND s.signal = %s AND ev.source = %s "
                "  AND NOT (ev.external_id = ANY(%s))",
                (signal, source, sorted(ids)))
            removed += cur.rowcount
    return added, removed


def gmail_signals(cfg, conn):
    """Ask Gmail where every archived message sits now, and record what I did to it.

    This is the pass that notices deletion. It is a sensor: it reports that a message
    is in the trash and nothing more. What trashing implies is fitted in attention.py,
    from how it co-occurs with mail I answered.
    """
    svc = gmail.service(cfg)
    states = gmail.observe_states(svc, cfg)
    pairs = [(mid, signal) for signal, ids in states.items() for mid in ids]
    added, removed = record_signals(conn, "gmail", pairs, observed=states)

    # A message emptied from the trash is in no search at all; the history feed is the
    # only place it is still reported.
    # The place this pass has read up to is its own: sync moves its checkpoint every
    # minute, so reading from there would miss nearly every deletion.
    upto = gmail.current_history_id(svc)
    start = ((db.get_state(conn, "gmail_signals", {}) or {}).get("history_id")
             or (db.get_state(conn, "gmail", {}) or {}).get("history_id"))
    gone = []
    if start:
        gone = gmail.deletions_since(svc, start) or []
        if gone:
            with conn.cursor() as cur:
                cur.execute(
                    "INSERT INTO event_signals (event_id, signal, at) "
                    "SELECT id, 'deleted', now() FROM events "
                    "WHERE source = 'gmail' AND external_id = ANY(%s) "
                    "ON CONFLICT (event_id, signal) DO NOTHING", (list(gone),))
    db.set_state(conn, "gmail_signals", {"history_id": upto})

    counts = db.all_rows(
        conn,
        "SELECT s.signal, count(*) FROM event_signals s JOIN events ev "
        "  ON ev.id = s.event_id WHERE ev.source = 'gmail' GROUP BY 1 ORDER BY 2 DESC")
    print("signals: +%d new, %d retracted%s"
          % (added, removed, ", %d deleted outright" % len(gone) if gone else ""))
    for signal, n in counts:
        print("  %-10s %6d message(s)" % (signal, n))
    return added


def _chat_id(thread, ts, sender, text, nth=1):
    """A chat message's id: a hash of what the export says, in the export's own time.

    Android exports to the minute, so "ok" twice is told apart by its count. The first
    keeps the plain hash, which is what every row stored before the count has.
    """
    key = "|".join([thread, ts.isoformat(), sender, text]
                   + (["#%d" % nth] if nth > 1 else []))
    return hashlib.sha1(key.encode("utf-8", "replace")).hexdigest()[:16]


def _base(name):
    return re.sub(r"\s*\(\d{1,2}\)$", "", name)


def _shared(a, b):
    """Messages two exports have in common, if that is enough to be one chat, else 0.

    Compared only where their dates overlap, where two exports of one chat hold nearly
    the same messages. So the busier side is the one to match: a greeting sent to two
    people in the same minute can be all that the quieter one has.
    """
    lo = max(min(m[0] for m in a), min(m[0] for m in b))
    hi = min(max(m[0] for m in a), max(m[0] for m in b))
    most = max(sum(1 for m in side if lo <= m[0] <= hi) for side in (a, b))
    both = len(a & b)
    return both if both and both * 2 >= most else 0


def _thread_for(name, said, known):
    """The thread an export belongs to, judged by its messages and not its filename.

    `Rahul (1)` is what a browser calls a second download and also what it calls the
    second of two people named Rahul.
    """
    alike = sorted(t for t in known if _base(t) == _base(name))
    best = max(alike, key=lambda t: _shared(said, known[t]), default=None)
    if best is not None and _shared(said, known[best]):
        return best
    if name not in known:
        return name
    span = [m[0] for m in known[name]]
    if min(m[0] for m in said) > max(span) or max(m[0] for m in said) < min(span):
        return name                     # the same file name, carrying on
    n = 2
    while "%s (%d)" % (_base(name), n) in known:
        n += 1
    return "%s (%d)" % (_base(name), n)


def fix_chat_times(conn):
    """Move chat messages that were stored as if this machine kept UTC. Runs once.

    An export's times are local, and used to be handed over without saying so. The id
    was hashed from the time as exported, so it says which rows are wrong.
    """
    if db.get_state(conn, "chat_times_fixed"):
        return 0
    wrong = []
    for eid, ext, local, utc, thread, sender, text in db.all_rows(
            conn, "SELECT id, external_id, ts::timestamp, ts AT TIME ZONE 'UTC', "
                  "       thread_id, sender, text FROM events "
                  "WHERE source = 'whatsapp'"):
        if local != utc and ext == _chat_id(thread, utc, sender, text) \
                and ext != _chat_id(thread, local, sender, text):
            wrong.append((utc, eid))
    with conn.transaction(), conn.cursor() as cur:
        if wrong:
            cur.executemany("UPDATE events SET ts = %s WHERE id = %s", wrong)
            cur.executemany("UPDATE chunks SET ts = %s WHERE event_id = %s", wrong)
        db.set_state(conn, "chat_times_fixed", True)
    if wrong:
        print("moved %d chat message(s) from UTC to the time they were sent" % len(wrong))
    return len(wrong)


def chat_backfill(cfg, conn):
    """Read every WhatsApp export in exports_dir into the same event log.

    Chat exports carry no message ids, so the external_id is a content hash.
    Re-exporting the same chat dedupes correctly; an edited message looks new.
    """
    chats = whatsapp.read_all(cfg)
    if not chats:
        die("no .txt or .zip exports found in %s/" % cfg["exports_dir"])
    fix_chat_times(conn)
    known = {}
    for thread, ts, sender, text in db.all_rows(
            conn, "SELECT thread_id, ts::timestamp, sender, text FROM events "
                  "WHERE source = 'whatsapp'"):
        known.setdefault(thread, set()).add((ts, sender, text))
    rows, total = [], 0
    for name, msgs in chats:
        mine = sum(1 for m in msgs if m["me"])
        print("  %s: %d message(s), %d from you" % (name, len(msgs), mine))
        if msgs and not mine:
            print("    none recognized as yours; add the name WhatsApp uses for you "
                  "to my_sender_names")
        total += len(msgs)
        if not msgs:
            continue
        said = {(m["ts"], m["sender"], m["text"]) for m in msgs}
        thread = _thread_for(name, said, known)
        if thread != name:
            print("    filed under %r" % thread)
        known.setdefault(thread, set()).update(said)
        times = Counter()
        for m in msgs:
            what = (m["ts"], m["sender"], m["text"])
            times[what] += 1
            rows.append({
                "source": "whatsapp",
                "external_id": _chat_id(thread, *what, nth=times[what]),
                "ts": m["ts"],
                "thread_id": thread,
                "sender": m["sender"],
                "recipients": [],
                "subject": None,
                "text": m["text"],
                "kind": "human",
                "from_me": bool(m["me"]),
                "raw": json.dumps({"chat": thread, "sender_name": m["sender"]}),
            })
    added = insert_many(conn, rows)
    print("event log: +%d new chat message(s) (%d in %d export(s))"
          % (added, total, len(chats)))
    return added
