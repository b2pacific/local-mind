"""Layer 1: append sources into the event log. Idempotent on (source, external_id)."""
import hashlib
import json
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


def insert_many(conn, rows):
    """Returns how many rows were new; the ON CONFLICT clause absorbs the rest."""
    if not rows:
        return 0
    with conn.cursor() as cur:
        cur.executemany(INSERT, rows)
        return cur.rowcount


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

    added, skipped, errors = 0, 0, 0
    for got, failed in gmail.fetch(svc, todo, int(cfg["gmail_batch"])):
        errors += len(failed)
        rows = []
        for raw_msg in got:
            if "raw" not in raw_msg:
                skipped += 1
                continue
            try:
                rows.append(gmail.parse_message(raw_msg, me))
            except Exception as e:                          # noqa: BLE001
                print("  skipped %s: %s" % (raw_msg.get("id"), e))
                errors += 1
        added += insert_many(conn, rows)
        progress("  ingested %d/%d" % (added, len(todo)))

    print("\nevent log: +%d new%s%s"
          % (added,
             ", %d skipped" % skipped if skipped else "",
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


def record_signals(conn, source, pairs):
    """Write observed signals for events we already have. pairs: [(external_id, signal)].

    Idempotent, and it also retracts: a message no longer in the trash loses the
    `trashed` row, so undoing something in the mailbox undoes it here too.
    """
    if not pairs:
        return 0, 0
    by_signal = {}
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
    added, removed = record_signals(conn, "gmail", pairs)

    # A message emptied from the trash is in no search at all; the history feed is the
    # only place it is still reported.
    state = db.get_state(conn, "gmail", {}) or {}
    gone = []
    if state.get("history_id"):
        gone = gmail.deletions_since(svc, state["history_id"]) or []
        if gone:
            with conn.cursor() as cur:
                cur.execute(
                    "INSERT INTO event_signals (event_id, signal, at) "
                    "SELECT id, 'deleted', now() FROM events "
                    "WHERE source = 'gmail' AND external_id = ANY(%s) "
                    "ON CONFLICT (event_id, signal) DO NOTHING", (list(gone),))

    counts = db.all_rows(
        conn,
        "SELECT s.signal, count(*) FROM event_signals s JOIN events ev "
        "  ON ev.id = s.event_id WHERE ev.source = 'gmail' GROUP BY 1 ORDER BY 2 DESC")
    print("signals: +%d new, %d retracted%s"
          % (added, removed, ", %d deleted outright" % len(gone) if gone else ""))
    for signal, n in counts:
        print("  %-10s %6d message(s)" % (signal, n))
    return added


def chat_backfill(cfg, conn):
    """Read every WhatsApp export in exports_dir into the same event log.

    Chat exports carry no message ids, so the external_id is a content hash.
    Re-exporting the same chat dedupes correctly; an edited message looks new.
    """
    chats = whatsapp.read_all(cfg)
    if not chats:
        die("no .txt or .zip exports found in %s/" % cfg["exports_dir"])
    rows, total = [], 0
    for name, msgs in chats:
        mine = sum(1 for m in msgs if m["me"])
        print("  %s: %d message(s), %d from you" % (name, len(msgs), mine))
        if msgs and not mine:
            print("    none recognized as yours; add the name WhatsApp uses for you "
                  "to my_sender_names")
        total += len(msgs)
        for m in msgs:
            key = "|".join([name, m["ts"].isoformat(), m["sender"], m["text"]])
            rows.append({
                "source": "whatsapp",
                "external_id": hashlib.sha1(key.encode("utf-8")).hexdigest()[:16],
                "ts": m["ts"],
                "thread_id": name,
                "sender": m["sender"],
                "recipients": [],
                "subject": None,
                "text": m["text"],
                "kind": "human",
                "from_me": bool(m["me"]),
                "raw": json.dumps({"chat": name, "sender_name": m["sender"]}),
            })
    added = insert_many(conn, rows)
    print("event log: +%d new chat message(s) (%d in %d export(s))"
          % (added, total, len(chats)))
    return added
