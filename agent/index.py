"""Layer 5: chunk event text, embed it, and keep the hybrid search index current.

A mail is a passage by itself. A chat message is not: "ok" matches everything and says
nothing. So chat is indexed as stretches of conversation, each one chunk that belongs to
its first message, with who said what written into the text.
"""
from datetime import timedelta

from . import db, llm
from .config import progress

BATCH = 200
CHATS = ("whatsapp",)       # sources whose messages only mean something together
MIN_STRETCH = 40            # characters; "hi" and "ok" are not worth finding


def split_text(text, size, overlap):
    """Paragraph-aware chunks of roughly `size` chars with `overlap` carried over."""
    text = text.strip()
    if not text:
        return []
    if len(text) <= size:
        return [text]
    paras = [p for p in text.split("\n\n") if p.strip()]
    chunks, cur = [], ""
    for p in paras:
        while len(p) > size:                 # a single giant paragraph
            if cur:
                chunks.append(cur.strip())
                cur = ""
            cut = p.rfind("\n", 0, size)
            if cut < size // 2:
                cut = p.rfind(" ", 0, size)
            if cut < size // 2:
                cut = size
            chunks.append(p[:cut].strip())
            p = p[max(0, cut - overlap):]
        if len(cur) + len(p) + 2 > size and cur:
            chunks.append(cur.strip())
            cur = cur[-overlap:] if overlap else ""
        cur = (cur + "\n\n" + p) if cur else p
    if cur.strip():
        chunks.append(cur.strip())
    return [c for c in chunks if c]


def _save(cur, event_id, ordi, text, ts, source, kind, vector, members):
    """One chunk, and everyone in the messages it was made from."""
    cur.execute(
        "INSERT INTO chunks (event_id, ord, text, ts, source, kind, embedding) "
        "VALUES (%s, %s, %s, %s, %s, %s, %s::vector) "
        "ON CONFLICT (event_id, ord) DO UPDATE "
        "SET text = EXCLUDED.text, embedding = EXCLUDED.embedding RETURNING id",
        (event_id, ordi, text, ts, source, kind, db.vec_literal(vector)))
    cur.execute(
        "INSERT INTO chunk_entities (chunk_id, entity_id) "
        "SELECT DISTINCT %s::bigint, entity_id FROM event_entities "
        "WHERE event_id = ANY(%s) ON CONFLICT DO NOTHING",
        (cur.fetchone()[0], members))


def stretches(rows, size, gap):
    """Cut a chat where it went quiet, or where a chunk is full.

    rows: (id, ts, who, kind, text), oldest first. Yields lists of rows. Greedy from the
    first row, so starting again at any stretch gives the same ones after it.
    """
    cur, used = [], 0
    for row in rows:
        cost = len(row[2]) + len(row[4]) + 3
        if cur and (used + cost > size or row[1] - cur[-1][1] > gap):
            yield cur
            cur, used = [], 0
        cur.append(row)
        used += cost
    if cur:
        yield cur


def _chat(cfg, conn, source, thread, kinds, check):
    """Index what is new in one chat. Returns (messages, chunks)."""
    # The last stretch before the new messages may still be growing, so it is redone.
    first = db.one(conn, "SELECT ts, id FROM events WHERE source = %s AND thread_id = %s "
                         "AND status = 'new' AND kind = ANY(%s) ORDER BY ts, id LIMIT 1",
                   (source, thread, kinds))
    since = db.one(conn, "SELECT e.ts, e.id FROM chunks c JOIN events e ON e.id = c.event_id "
                         "WHERE e.source = %s AND e.thread_id = %s "
                         "  AND (e.ts, e.id) <= (%s, %s) "
                         "ORDER BY e.ts DESC, e.id DESC LIMIT 1",
                   (source, thread) + first) or first
    check()
    after = "source = %s AND thread_id = %s AND (ts, id) >= (%s, %s)"
    params = (source, thread) + tuple(since)
    with conn.transaction(), conn.cursor() as cur:
        cur.execute("DELETE FROM chunks WHERE event_id IN (SELECT id FROM events WHERE "
                    + after + ")", params)
        # Until they are embedded again they are not indexed, even if this stops here.
        cur.execute("UPDATE events SET status = 'new' WHERE " + after
                    + " AND kind = ANY(%s)", params + (kinds,))
    me = cfg.get("my_name") or "Me"
    rows = db.all_rows(
        conn, "SELECT id, ts, CASE WHEN from_me THEN %s ELSE coalesce(sender, '?') END, "
              "       kind, text FROM events WHERE " + after
              + " AND kind = ANY(%s) AND text <> '' ORDER BY ts, id",
        (me,) + params + (kinds,))
    size, ebatch = int(cfg["chunk_chars"]), int(cfg["embed_batch"])
    cuts = list(stretches(rows, size, timedelta(hours=float(cfg["segment_gap_hours"]))))
    written = 0
    for start in range(0, len(cuts), ebatch):
        window = cuts[start:start + ebatch]
        parts = []
        for cut in window:
            if sum(len(r[4]) for r in cut) < MIN_STRETCH:
                continue
            text = "\n".join("%s: %s" % (r[2], r[4]) for r in cut)
            parts += [(cut, i, p) for i, p in enumerate(
                split_text(text, size, int(cfg["chunk_overlap"])))]
        vectors = []
        for at in range(0, len(parts), ebatch):
            vectors += llm.embed(cfg, [p for _c, _i, p in parts[at:at + ebatch]])
        with conn.transaction(), conn.cursor() as cur:
            for (cut, i, part), vector in zip(parts, vectors):
                _save(cur, cut[0][0], i, part, cut[0][1], source, cut[0][3], vector,
                      [r[0] for r in cut])
            cur.execute("UPDATE events SET status = 'indexed' WHERE id = ANY(%s)",
                        ([r[0] for cut in window for r in cut],))
        written += len(parts)
        progress("  %s: %d chunk(s)" % (thread, written))
    # Empty ones have nothing to embed, and would be looked at again every pass.
    with conn.cursor() as cur:
        cur.execute("UPDATE events SET status = 'indexed' WHERE " + after
                    + " AND kind = ANY(%s) AND text = ''", params + (kinds,))
    return len(rows), written


def _summaries(cfg, conn, check):
    """Embed the episodes written or rewritten since last time."""
    ebatch, done = int(cfg["embed_batch"]), 0
    while True:
        rows = db.all_rows(conn, "SELECT id, summary FROM episodes "
                                 "WHERE embedding IS NULL AND summary <> '' "
                                 "ORDER BY period_end DESC LIMIT %s", (ebatch,))
        if not rows:
            return done
        check()
        vectors = llm.embed(cfg, [s for _i, s in rows])
        with conn.cursor() as cur:
            for (eid, summary), vector in zip(rows, vectors):
                # Only if it still says what was embedded.
                cur.execute("UPDATE episodes SET embedding = %s::vector "
                            "WHERE id = %s AND summary = %s",
                            (db.vec_literal(vector), eid, summary))
        done += len(rows)


def run(cfg, conn, limit=None, reindex=False):
    if reindex:
        llm.check_embed_dim(cfg)        # before anything is thrown away
    checked = [reindex]

    def check():
        # Only once there is work, so an idle sync does not need the model at all.
        if not checked[0]:
            llm.check_embed_dim(cfg)
            checked[0] = True

    kinds = list(cfg["index_kinds"])
    sources = list(cfg["index_sources"])
    mail = [s for s in sources if s not in CHATS]
    size, overlap = int(cfg["chunk_chars"]), int(cfg["chunk_overlap"])
    ebatch = int(cfg["embed_batch"])

    if reindex:
        with conn.cursor() as cur:
            cur.execute("TRUNCATE chunks CASCADE")
            cur.execute("UPDATE events SET status = 'new'")
            cur.execute("UPDATE episodes SET embedding = NULL")
        print("cleared the search index")

    total_chunks, total_events = 0, 0
    while True:
        take = BATCH if limit is None else min(BATCH, limit - total_events)
        if take <= 0:
            break
        rows = db.all_rows(
            conn,
            "SELECT id, ts, source, kind, text FROM events "
            "WHERE status = 'new' AND source = ANY(%s) AND kind = ANY(%s) "
            "  AND text <> '' ORDER BY id LIMIT %s", (mail, kinds, take))
        if not rows:
            break
        check()

        pending = []            # (event_id, ord, text, ts, source, kind)
        for event_id, ts, source, kind, text in rows:
            for i, chunk in enumerate(split_text(text, size, overlap)):
                pending.append((event_id, i, chunk, ts, source, kind))

        for start in range(0, len(pending), ebatch):
            window = pending[start:start + ebatch]
            vectors = llm.embed(cfg, [w[2] for w in window])
            with conn.cursor() as cur:
                for (event_id, ordi, chunk, ts, source, kind), vec in zip(window, vectors):
                    _save(cur, event_id, ordi, chunk, ts, source, kind, vec, [event_id])
            total_chunks += len(window)
            progress("  embedded %d chunk(s)" % total_chunks)

        with conn.cursor() as cur:
            cur.execute("UPDATE events SET status = 'indexed' WHERE id = ANY(%s)",
                        ([r[0] for r in rows],))
        total_events += len(rows)

    if limit is None:
        for source, thread in db.all_rows(
                conn, "SELECT DISTINCT source, thread_id FROM events "
                      "WHERE status = 'new' AND source = ANY(%s) AND kind = ANY(%s) "
                      "  AND thread_id IS NOT NULL AND text <> '' ORDER BY 1, 2",
                ([s for s in sources if s in CHATS], kinds)):
            events, chunks = _chat(cfg, conn, source, thread, kinds, check)
            total_events += events
            total_chunks += chunks
        summed = _summaries(cfg, conn, check)
        if summed:
            print("index: %d summary(ies) made searchable" % summed)

    skipped = db.scalar(
        conn, "SELECT count(*) FROM events WHERE status = 'new' "
              "AND (NOT (kind = ANY(%s)) OR NOT (source = ANY(%s)))", (kinds, sources))
    print("\nindex: %d event(s) -> %d chunk(s); %d event(s) held back by the "
          "index_sources/index_kinds filters" % (total_events, total_chunks, skipped or 0))
    return total_chunks
