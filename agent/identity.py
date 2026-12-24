"""Layer 2: resolve handles to entities. Ambiguity goes to review, never to a guess."""
import re

from . import db, extract
from .config import progress

BATCH = 500
NAME_CLEAN = re.compile(r"[\"'<>]")
SIM_THRESHOLD = 0.75          # pg_trgm similarity for a "might be the same person" flag


def norm_name(name):
    name = NAME_CLEAN.sub("", (name or "")).strip()
    name = re.sub(r"\s+", " ", name)
    if "@" in name or not name:
        return ""
    return name


def resolve(conn, kind, value, display_name, event_id, me_vals, my_name):
    """Return the entity id for one handle, creating it if this is the first sighting."""
    value = (value or "").strip().lower()
    if not value:
        return None
    existing = db.one(
        conn, "SELECT entity_id FROM identifiers WHERE kind = %s AND value = %s",
        (kind, value))
    if existing:
        entity_id = existing[0]
        if value in me_vals:
            db.one(conn, "UPDATE entities SET is_me = TRUE, display_name = %s "
                         "WHERE id = %s AND NOT is_me RETURNING id", (my_name, entity_id))
        name = norm_name(display_name)
        if name:
            # Upgrade a placeholder display name once a real one shows up.
            db.one(conn,
                   "UPDATE entities SET display_name = %s "
                   "WHERE id = %s AND display_name = %s RETURNING id",
                   (name, entity_id, value))
        return entity_id

    is_me = value in me_vals
    name = my_name if is_me else (norm_name(display_name) or value)

    candidate = None
    if not is_me and norm_name(display_name):
        candidate = db.one(
            conn,
            "SELECT id, display_name FROM entities "
            "WHERE NOT is_me AND similarity(display_name, %s) > %s "
            "ORDER BY similarity(display_name, %s) DESC LIMIT 1",
            (name, SIM_THRESHOLD, name))

    if is_me:
        row = db.one(conn, "SELECT id FROM entities WHERE is_me LIMIT 1")
        if row:
            entity_id = row[0]
        else:
            entity_id = db.scalar(
                conn,
                "INSERT INTO entities (kind, display_name, is_me) "
                "VALUES ('person', %s, TRUE) RETURNING id", (name,))
    else:
        entity_id = db.scalar(
            conn,
            "INSERT INTO entities (kind, display_name) VALUES ('person', %s) RETURNING id",
            (name,))

    with conn.cursor() as cur:
        cur.execute(
            "INSERT INTO identifiers (entity_id, kind, value, source_event_id) "
            "VALUES (%s, %s, %s, %s) ON CONFLICT (kind, value) DO NOTHING",
            (entity_id, kind, value, event_id))

    if candidate:
        # A new handle whose name looks like someone we already know. Flag, don't merge.
        with conn.cursor() as cur:
            cur.execute(
                "INSERT INTO identity_review "
                "(kind, value, display_name, entity_id, candidate_entity_id, reason) "
                "VALUES (%s, %s, %s, %s, %s, %s) "
                "ON CONFLICT (kind, value, candidate_entity_id) DO NOTHING",
                (kind, value, name, entity_id, candidate[0],
                 "display name resembles existing entity %r" % candidate[1]))
    return entity_id


def merge_entities(conn, keep, drop):
    """Fold entity `drop` into `keep`, moving every reference across."""
    if keep == drop:
        return
    # All of it or none of it: a half-moved entity would orphan references.
    with conn.transaction(), conn.cursor() as cur:
        cur.execute("UPDATE identifiers SET entity_id = %s WHERE entity_id = %s",
                    (keep, drop))
        for table, key in (("event_entities", "event_id"), ("chunk_entities", "chunk_id")):
            # Move the links that would not collide, then drop the rest.
            cur.execute(
                "UPDATE {t} SET entity_id = %s WHERE entity_id = %s AND NOT EXISTS ("
                "  SELECT 1 FROM {t} x WHERE x.{k} = {t}.{k} AND x.entity_id = %s)"
                .format(t=table, k=key), (keep, drop, keep))
            cur.execute("DELETE FROM {t} WHERE entity_id = %s".format(t=table), (drop,))
        # A fact both of them hold from the same message stays behind and goes with drop.
        cur.execute(
            "UPDATE facts f SET subject_entity_id = %s WHERE subject_entity_id = %s "
            "AND NOT EXISTS (SELECT 1 FROM facts x WHERE x.subject_entity_id = %s "
            "  AND x.source_event_id = f.source_event_id "
            "  AND x.predicate = f.predicate AND x.value IS NOT DISTINCT FROM f.value)",
            (keep, drop, keep))
        for table, column in (("facts", "value_entity_id"),
                              ("commitments", "owner_entity_id"),
                              ("commitments", "counterparty_entity_id"),
                              ("identity_review", "entity_id")):
            cur.execute("UPDATE {t} SET {c} = %s WHERE {c} = %s"
                        .format(t=table, c=column), (keep, drop))
        # Other open questions about drop are now questions about keep.
        cur.execute(
            "UPDATE identity_review r SET candidate_entity_id = %s "
            "WHERE candidate_entity_id = %s AND NOT EXISTS ("
            "  SELECT 1 FROM identity_review x WHERE x.kind = r.kind "
            "    AND x.value = r.value AND x.candidate_entity_id = %s)",
            (keep, drop, keep))
        cur.execute("DELETE FROM identity_review WHERE entity_id = candidate_entity_id")
        # A label set by hand outlives the entity it was set on.
        cur.execute(
            "UPDATE entities k SET audience = d.audience, audience_locked = TRUE "
            "FROM entities d WHERE k.id = %s AND d.id = %s AND d.audience_locked "
            "  AND NOT k.audience_locked", (keep, drop))
        extract.settle(conn, keep)
        cur.execute("DELETE FROM entities WHERE id = %s", (drop,))


def ensure_me(conn, me_vals, my_name):
    """One entity represents me, and it owns every handle I am known by.

    Runs on every pass, so adding an address to my_emails or my_sender_names in
    config.json folds the handle in on the next `identity` run.
    """
    if not me_vals:
        return None
    vals = list(me_vals)
    row = db.one(conn, "SELECT id FROM entities WHERE is_me ORDER BY id LIMIT 1")
    if row:
        me_id = row[0]
    else:
        owner = db.one(conn, "SELECT entity_id FROM identifiers WHERE value = ANY(%s) "
                             "ORDER BY entity_id LIMIT 1", (vals,))
        if owner:
            me_id = owner[0]
            with conn.cursor() as cur:
                cur.execute("UPDATE entities SET is_me = TRUE, display_name = %s "
                            "WHERE id = %s", (my_name, me_id))
        else:
            me_id = db.scalar(
                conn, "INSERT INTO entities (kind, display_name, is_me) "
                      "VALUES ('person', %s, TRUE) RETURNING id", (my_name,))
    strays = db.all_rows(
        conn, "SELECT DISTINCT entity_id FROM identifiers "
              "WHERE value = ANY(%s) AND entity_id <> %s", (vals, me_id))
    for (other,) in strays:
        merge_entities(conn, me_id, other)
    if strays:
        print("identity: folded %d entity(ies) into %r as me"
              % (len(strays), my_name))
    return me_id


def handles(row):
    """(kind, value, display_name, role) tuples for one event row."""
    _id, source, sender, recipients, raw = row
    raw = raw or {}
    out = []
    if source == "gmail":
        if sender:
            out.append(("email", sender, raw.get("sender_name", ""), "sender"))
        by_addr = {t.get("addr"): t.get("name", "") for t in raw.get("to") or []}
        for addr in recipients or []:
            out.append(("email", addr, by_addr.get(addr, ""), "recipient"))
    else:
        if sender:
            out.append(("whatsapp", sender, sender, "sender"))
    return out


def run(cfg, conn, limit=None):
    my_name = cfg.get("my_name") or "Me"
    me_vals = set(a.strip().lower() for a in (cfg.get("my_emails") or []) if a.strip())
    me_vals |= set(n.strip().lower()
                   for n in (cfg.get("my_sender_names") or []) if n.strip())
    ensure_me(conn, me_vals, my_name)
    done = 0
    while True:
        take = BATCH if limit is None else min(BATCH, limit - done)
        if take <= 0:
            break
        rows = db.all_rows(
            conn,
            "SELECT id, source, sender, recipients, raw FROM events "
            "WHERE NOT identity_done ORDER BY id LIMIT %s", (take,))
        if not rows:
            break
        for row in rows:
            event_id = row[0]
            for kind, value, name, role in handles(row):
                entity_id = resolve(conn, kind, value, name, event_id, me_vals, my_name)
                if entity_id:
                    with conn.cursor() as cur:
                        cur.execute(
                            "INSERT INTO event_entities (event_id, entity_id, role) "
                            "VALUES (%s, %s, %s) ON CONFLICT DO NOTHING",
                            (event_id, entity_id, role))
            with conn.cursor() as cur:
                cur.execute("UPDATE events SET identity_done = TRUE WHERE id = %s",
                            (event_id,))
            done += 1
        progress("  resolved %d event(s)" % done)

    entities = db.scalar(conn, "SELECT count(*) FROM entities")
    ids = db.scalar(conn, "SELECT count(*) FROM identifiers")
    review = db.scalar(conn,
                       "SELECT count(*) FROM identity_review WHERE status = 'open'")
    print("\nidentity: %d event(s) resolved; %d entities, %d identifiers, %d in review"
          % (done, entities, ids, review))
    return done
