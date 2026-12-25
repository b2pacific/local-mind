"""Hybrid retrieval over the search index: vector + keyword, fused with RRF."""
import textwrap

import psycopg

from . import db, llm

RRF_K = 60          # reciprocal-rank-fusion damping; 60 is the usual default

COLUMNS = ("c.id, c.event_id, c.text, c.ts, e.sender, e.subject, e.source, "
           "e.thread_id")
FROM = " FROM chunks c JOIN events e ON e.id = c.event_id "
SELECT = "SELECT " + COLUMNS + FROM

# The vector arm also returns the cosine distance. Unlike the fused rank, it says how
# close the nearest thing in the archive actually is, and it means the same for every
# query — so gate.py can label on it. The column is stripped before fusion.
VEC_SQL = ("SELECT " + COLUMNS + ", c.embedding <=> %(vec)s::vector AS distance"
           + FROM + """
WHERE c.embedding IS NOT NULL {FILTERS}
ORDER BY c.embedding <=> %(vec)s::vector
LIMIT %(k)s
""")

FTS_SQL = SELECT + """
WHERE c.fts @@ websearch_to_tsquery('english', %(q)s) {FILTERS}
ORDER BY ts_rank_cd(c.fts, websearch_to_tsquery('english', %(q)s)) DESC
LIMIT %(k)s
"""


def _filters(entity_id, since, until, params):
    sql = ""
    if entity_id:
        sql += (" AND EXISTS (SELECT 1 FROM chunk_entities ce "
                "WHERE ce.chunk_id = c.id AND ce.entity_id = %(entity)s)")
        params["entity"] = entity_id
    if since:
        sql += " AND c.ts >= %(since)s"
        params["since"] = since
    if until:
        sql += " AND c.ts <= %(until)s"
        params["until"] = until
    return sql


def find_entity(conn, name):
    """Entities whose name or email matches `name`, best first."""
    return db.all_rows(
        conn,
        "SELECT DISTINCT e.id, e.display_name, "
        "       greatest(similarity(e.display_name, %(n)s), "
        "                CASE WHEN i.value ILIKE %(like)s THEN 0.9 ELSE 0 END) AS score "
        "FROM entities e LEFT JOIN identifiers i ON i.entity_id = e.id "
        "WHERE e.display_name ILIKE %(like)s OR i.value ILIKE %(like)s "
        "   OR similarity(e.display_name, %(n)s) > 0.4 "
        "ORDER BY score DESC LIMIT 10",
        {"n": name, "like": "%" + name + "%"})


def one_entity(conn, name):
    """The single best entity match, or None. Tools need a decision, not a list."""
    rows = find_entity(conn, name)
    return (rows[0][0], rows[0][1]) if rows else None


def embed_query(cfg, question):
    return db.vec_literal(llm.embed(cfg, [question])[0])


def summaries(conn, question, vec, entity_id=None, since=None, until=None, top_k=2):
    """Thread and day summaries, ranked the way messages are.

    Each comes with the last message it covers, because a summary is the agent's own
    wording and a citation has to land on something somebody wrote.
    """
    params = {"vec": vec, "q": question, "k": 20, "top": top_k}
    where = ""
    if entity_id:
        where += (" AND EXISTS (SELECT 1 FROM episode_events x JOIN event_entities ee "
                  "ON ee.event_id = x.event_id WHERE x.episode_id = p.id "
                  "AND ee.entity_id = %(entity)s)")
        params["entity"] = entity_id
    if since:
        where += " AND p.period_end >= %(since)s"
        params["since"] = since
    if until:
        where += " AND p.period_start <= %(until)s"
        params["until"] = until
    return db.all_rows(
        conn,
        "WITH near AS (SELECT p.id, row_number() OVER (ORDER BY p.embedding <=> "
        "    %(vec)s::vector) AS r FROM episodes p WHERE p.embedding IS NOT NULL" + where
        + " ORDER BY r LIMIT %(k)s), "
        "word AS (SELECT p.id, row_number() OVER (ORDER BY ts_rank_cd(p.fts, "
        "    websearch_to_tsquery('english', %(q)s)) DESC) AS r FROM episodes p "
        "  WHERE p.fts @@ websearch_to_tsquery('english', %(q)s)" + where
        + " ORDER BY r LIMIT %(k)s) "
        "SELECT p.kind, p.period_start, p.period_end, p.summary, "
        "  (SELECT ev.id FROM episode_events x JOIN events ev ON ev.id = x.event_id "
        "   WHERE x.episode_id = p.id ORDER BY ev.ts DESC, ev.id DESC LIMIT 1) "
        "FROM episodes p LEFT JOIN near ON near.id = p.id LEFT JOIN word ON word.id = p.id "
        "WHERE near.id IS NOT NULL OR word.id IS NOT NULL "
        "ORDER BY coalesce(1.0 / (%(rrf)s + near.r), 0) "
        "       + coalesce(1.0 / (%(rrf)s + word.r), 0) DESC, p.id LIMIT %(top)s",
        dict(params, rrf=RRF_K))


def retrieve(cfg, conn, question, entity_id=None, since=None, until=None, top_k=None,
             out=None, vec=None):
    """Both arms in parallel, filtered before ranking, fused with RRF.

    `out`, when given, collects what the caller cannot see from the rows: the cosine
    similarity of the closest chunk to the question. A question the archive has nothing
    to say about still returns rows — the fused rank always orders *something* first —
    so this is the only number that distinguishes a search worth making from one that
    was not. It is per-call rather than module state because the chat is threaded.
    """
    cand = int(cfg["ask_candidates"])
    top_k = int(top_k or cfg["ask_top_k"])

    vec_params = {"vec": vec or embed_query(cfg, question), "k": cand}
    vec_sql = VEC_SQL.replace("{FILTERS}", _filters(entity_id, since, until, vec_params))
    fts_params = {"q": question, "k": cand}
    fts_sql = FTS_SQL.replace("{FILTERS}", _filters(entity_id, since, until, fts_params))

    # An HNSW scan filters after ranking, so entity/date filters cost recall unless
    # the candidate list is widened first.
    with conn.cursor() as cur:
        cur.execute("SET hnsw.ef_search = %s" % int(cfg["hnsw_ef_search"]))
        try:
            # And kept going until enough survive the filter: someone I write to twice a
            # year is in none of the nearest hundred.
            cur.execute("SET hnsw.iterative_scan = strict_order")
        except psycopg.Error:
            pass                            # pgvector before 0.8 has no such thing

    vec_rows = db.all_rows(conn, vec_sql, vec_params)
    if out is not None:
        # pgvector's <=> is cosine distance, so similarity is 1 - it.
        out["best_similarity"] = (1.0 - float(vec_rows[0][-1])) if vec_rows else None
    arms = [[row[:-1] for row in vec_rows],
            db.all_rows(conn, fts_sql, fts_params)]

    fused, rows = {}, {}
    for arm in arms:
        for rank, row in enumerate(arm):
            fused[row[0]] = fused.get(row[0], 0.0) + 1.0 / (RRF_K + rank + 1)
            rows[row[0]] = row
    order = sorted(fused, key=lambda cid: -fused[cid])[:top_k]
    return [rows[cid] for cid in order]


def format_hits(hits, width=100, snippet=400):
    out = []
    for i, (_cid, event_id, text, ts, sender, subject, source, _thread) in \
            enumerate(hits, 1):
        head = "[%d] %s  %s  <%s>" % (i, ts.strftime("%Y-%m-%d %H:%M"), source,
                                      sender or "unknown")
        if subject:
            head += "\n    subject: " + subject
        body = textwrap.shorten(" ".join(text.split()), snippet, placeholder=" ...")
        out.append(head + "\n    event %d: %s" % (event_id, textwrap.fill(
            body, width, subsequent_indent="    ")))
    return "\n".join(out)


def build_context(hits, budget=9000, start=1):
    """Numbered excerpt blocks for a prompt, and the event id each number points at."""
    parts, cites, used = [], {}, 0
    for i, (_cid, event_id, text, ts, sender, subject, source, _thread) in \
            enumerate(hits, start):
        head = "[%d] %s | %s | from: %s%s" % (
            i, ts.strftime("%Y-%m-%d"), source, sender or "unknown",
            " | subject: " + subject if subject else "")
        block = head + "\n" + text.strip()
        if used + len(block) > budget:
            break
        parts.append(block)
        cites[i] = event_id
        used += len(block)
    return "\n\n".join(parts), cites
