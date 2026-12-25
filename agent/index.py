"""Layer 5: chunk event text, embed it, and keep the hybrid search index current."""
from . import db, llm
from .config import progress

BATCH = 200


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


def run(cfg, conn, limit=None, reindex=False):
    if reindex:
        llm.check_embed_dim(cfg)        # before anything is thrown away
    checked = reindex
    kinds = list(cfg["index_kinds"])
    sources = list(cfg["index_sources"])
    size, overlap = int(cfg["chunk_chars"]), int(cfg["chunk_overlap"])
    ebatch = int(cfg["embed_batch"])

    if reindex:
        with conn.cursor() as cur:
            cur.execute("TRUNCATE chunks CASCADE")
            cur.execute("UPDATE events SET status = 'new'")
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
            "  AND text <> '' ORDER BY id LIMIT %s", (sources, kinds, take))
        if not rows:
            break
        if not checked:
            # Only once there is work, so an idle sync does not need the model at all.
            llm.check_embed_dim(cfg)
            checked = True

        pending = []            # (event_id, ord, text, ts, source, kind)
        for event_id, ts, source, kind, text in rows:
            for i, chunk in enumerate(split_text(text, size, overlap)):
                pending.append((event_id, i, chunk, ts, source, kind))

        for start in range(0, len(pending), ebatch):
            window = pending[start:start + ebatch]
            vectors = llm.embed(cfg, [w[2] for w in window])
            with conn.cursor() as cur:
                for (event_id, ordi, chunk, ts, source, kind), vec in zip(window, vectors):
                    cur.execute(
                        "INSERT INTO chunks (event_id, ord, text, ts, source, kind, embedding) "
                        "VALUES (%s, %s, %s, %s, %s, %s, %s::vector) "
                        "ON CONFLICT (event_id, ord) DO UPDATE "
                        "SET text = EXCLUDED.text, embedding = EXCLUDED.embedding "
                        "RETURNING id",
                        (event_id, ordi, chunk, ts, source, kind, db.vec_literal(vec)))
                    chunk_id = cur.fetchone()[0]
                    cur.execute(
                        "INSERT INTO chunk_entities (chunk_id, entity_id) "
                        "SELECT %s, entity_id FROM event_entities WHERE event_id = %s "
                        "ON CONFLICT DO NOTHING", (chunk_id, event_id))
            total_chunks += len(window)
            progress("  embedded %d chunk(s)" % total_chunks)

        with conn.cursor() as cur:
            cur.execute("UPDATE events SET status = 'indexed' WHERE id = ANY(%s)",
                        ([r[0] for r in rows],))
        total_events += len(rows)

    skipped = db.scalar(
        conn, "SELECT count(*) FROM events WHERE status = 'new' "
              "AND (NOT (kind = ANY(%s)) OR NOT (source = ANY(%s)))", (kinds, sources))
    print("\nindex: %d event(s) -> %d chunk(s); %d event(s) held back by the "
          "index_sources/index_kinds filters" % (total_events, total_chunks, skipped or 0))
    return total_chunks
