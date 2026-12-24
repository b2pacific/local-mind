"""Layer 15: whether a message needs the archive at all, learned from whether it helped.

The loop used to search for everything, so "hi" came back as a report about an unrelated
email. The first fix was a prompt listing the kinds of message not to search for — a
greeting, a thanks, an acknowledgement — which is the same mistake in a politer form:
the list was mine, not the archive's.

So it is fitted, and the label is the one thing that is not a guess: what I said about
the turn afterwards. One click on an answer — *didn't need that* — is unambiguous, and
it outranks everything inferred.

Two automatic labels were tried first and both were measured and rejected:

  cited > 0          a search returns rows for any query at all, so "thanks" came back
                     cited and would have been learned as needing the archive.
  best similarity    measured on a real archive, "thanks" scored 0.554 against 0.492 for
                     "what did Priya say about the lease?". It does not separate them.

Neither survives even as a fallback. In the run that settled it the model searched for
"hi", cited four excerpts, and answered with a resignation email — so `cited > 0` would
have recorded "hi" as needing the archive, teaching the gate the exact mistake it exists
to stop. A label that is wrong in the case the layer was built for is worse than no
label, so the only labels here are the ones I gave.

That makes the gate silent until I have ruled on a few turns, which is the honest cost:
it learns slowly, from a signal that is never wrong, instead of quickly from one that
is wrong where it matters.

The decision is a vote among the nearest messages this person has actually sent, by
cosine distance over the same embedding model the archive is indexed with. `k`, how near
a precedent has to be to count, and where the line falls are all chosen together by
leave-one-out F1 over the labelled turns — so no number here was picked by hand.

A message unlike anything seen before gets no opinion, and the loop runs as it always
did. That is deliberate: it is what keeps novel messages being searched, which is what
keeps the labels coming.
"""
import json
import math

from . import db, llm
from .config import log

KEY = "gate"
# The grid the fit searches. A range to choose from is mechanism; the choice is fitted.
K_GRID = (1, 3, 5, 7, 9)
FLOOR_GRID = (0.50, 0.60, 0.70, 0.80, 0.88, 0.94)


def embed_message(cfg, text):
    vectors = llm.embed(cfg, [text or ""])
    return vectors[0] if vectors else None


def record(conn, turn_id, embedding, searched, cited, best_match=None):
    """Attach the outcome to the turn that produced it."""
    with conn.cursor() as cur:
        cur.execute(
            "UPDATE chat_turns SET searched = %s, cited = %s, embedding = %s, "
            "    best_match = %s WHERE id = %s",
            (bool(searched), int(cited or 0),
             db.vec_literal(embedding) if embedding else None, best_match, turn_id))


def rule(conn, turn_id, needed):
    """My verdict on a turn. Re-answerable, and it outranks what was inferred."""
    row = db.one(conn, "UPDATE chat_turns SET needed = %s WHERE id = %s "
                       "AND role = 'user' RETURNING id", (bool(needed), turn_id))
    if not row:
        return None
    return db.scalar(conn, "SELECT count(*) FROM chat_turns "
                           "WHERE needed IS NOT NULL") or 0


def labelled(conn, limit=4000):
    """Every turn I ruled on. The only labels there are, by measurement."""
    rows = db.all_rows(
        conn,
        "SELECT embedding, needed FROM chat_turns "
        "WHERE role = 'user' AND embedding IS NOT NULL AND needed IS NOT NULL "
        "ORDER BY id DESC LIMIT %s", (limit,))
    out = []
    for raw, needed in rows:
        vector = _parse(raw)
        if vector:
            out.append((vector, 1.0 if needed else 0.0))
    return out


def _parse(raw):
    if raw is None:
        return None
    if isinstance(raw, (list, tuple)):
        return [float(x) for x in raw]
    try:
        return [float(x) for x in str(raw).strip().strip("[]").split(",") if x != ""]
    except ValueError:
        return None


def _cosine(a, b):
    dot = na = nb = 0.0
    for x, y in zip(a, b):
        dot += x * y
        na += x * x
        nb += y * y
    if na <= 0 or nb <= 0:
        return -1.0
    return dot / (math.sqrt(na) * math.sqrt(nb))


def _vote(vector, pool, k, floor):
    """Weighted vote among the nearest precedents above `floor`. None if there are none."""
    near = sorted(((_cosine(vector, other), label) for other, label in pool),
                  key=lambda t: -t[0])[:k]
    near = [(sim, label) for sim, label in near if sim >= floor]
    if not near:
        return None
    weight = sum(sim for sim, _l in near)
    if weight <= 0:
        return None
    return sum(sim * label for sim, label in near) / weight


def _embed_missing(cfg, conn, limit=200):
    """A ruling whose turn has no embedding: made while the model was down, or before
    `reset --derived` dropped the old model's vectors. The text is enough to redo it."""
    rows = db.all_rows(
        conn, "SELECT id, text FROM chat_turns WHERE role = 'user' "
              "AND needed IS NOT NULL AND embedding IS NULL ORDER BY id DESC LIMIT %s",
        (limit,))
    if not rows:
        return
    vectors = llm.embed(cfg, [text for _i, text in rows])
    with conn.cursor() as cur:
        for (turn_id, _t), vector in zip(rows, vectors):
            cur.execute("UPDATE chat_turns SET embedding = %s WHERE id = %s",
                        (db.vec_literal(vector), turn_id))


def run_fit(cfg, conn):
    """Choose k, the similarity floor and the cut-off together, by leave-one-out F1."""
    _embed_missing(cfg, conn)
    pool = labelled(conn)
    need = int(cfg["gate_min_labels"])
    if len(pool) < need:
        print("gate: %d turn(s) ruled on, need %d. Until then it has no opinion and "
              "every message goes to the loop.\n"
              "  Rule on a turn with the yes/no under any answer that searched."
              % (len(pool), need))
        return None
    positives = sum(1 for _v, y in pool if y >= 0.5)
    if not positives or positives == len(pool):
        print("gate: every labelled turn came out the same way; nothing to separate yet")
        return None

    best = None
    for k in K_GRID:
        for floor in FLOOR_GRID:
            scored = []
            for i, (vector, label) in enumerate(pool):
                others = pool[:i] + pool[i + 1:]
                p = _vote(vector, others, k, floor)
                if p is not None:
                    scored.append((p, label))
            if len(scored) < need // 2:
                continue            # too few precedents at this floor to judge it
            for cutoff in sorted({round(p, 2) for p, _y in scored} | {0.5}):
                tp = sum(1 for p, y in scored if p >= cutoff and y >= 0.5)
                fp = sum(1 for p, y in scored if p >= cutoff and y < 0.5)
                fn = sum(1 for p, y in scored if p < cutoff and y >= 0.5)
                if not tp:
                    continue
                precision = tp / float(tp + fp)
                recall = tp / float(tp + fn)
                f1 = 2 * precision * recall / (precision + recall)
                if best is None or f1 > best[0]:
                    best = (f1, k, floor, cutoff, precision, recall, len(scored))
    if best is None:
        print("gate: no setting separated the labelled turns; leaving it undecided")
        return None

    f1, k, floor, cutoff, precision, recall, judged = best
    with conn.cursor() as cur:
        cur.execute(
            "INSERT INTO attention_weights (name, weights, bias, cutoff, trained_on, "
            "    metrics) VALUES (%s, %s, %s, %s, %s, %s) "
            "ON CONFLICT (name) DO UPDATE SET weights = EXCLUDED.weights, "
            "    bias = EXCLUDED.bias, cutoff = EXCLUDED.cutoff, "
            "    trained_on = EXCLUDED.trained_on, metrics = EXCLUDED.metrics, "
            "    updated_at = now()",
            (KEY, json.dumps({"k": k, "floor": floor}), 0.0, cutoff, len(pool),
             json.dumps({"f1": f1, "precision": precision, "recall": recall,
                         "judged": judged,
                         "base_rate": positives / float(len(pool))})))
    print("gate: fitted on %d labelled turn(s) — k=%d, precedent must be %.2f similar, "
          "cut-off %.2f (F1 %.2f, precision %.2f, recall %.2f)"
          % (len(pool), k, floor, cutoff, f1, precision, recall))
    return cutoff


def setting(conn):
    row = db.one(conn, "SELECT weights, cutoff FROM attention_weights WHERE name = %s",
                 (KEY,))
    if not row or row[1] is None:
        return None
    weights, cutoff = row
    return int(weights.get("k") or 5), float(weights.get("floor") or 0.8), cutoff


def _same_text(conn, text):
    """Did I already rule on this exact message? Then that ruling stands.

    No fit, no neighbours, no threshold: exact text is exact. It is what makes one
    ruling on a thing you say often take effect the very next time you say it, instead
    of waiting for enough data to fit a vote.
    """
    row = db.one(
        conn,
        "SELECT needed FROM chat_turns "
        "WHERE role = 'user' AND needed IS NOT NULL "
        "  AND lower(btrim(text)) = lower(btrim(%s)) "
        "ORDER BY id DESC LIMIT 1", (text or "",))
    return None if not row else bool(row[0])


def decide(cfg, conn, vector, text=None):
    """True, False, or None when nothing like this has been seen. None means: search."""
    if text:
        ruled = _same_text(conn, text)
        if ruled is not None:
            return ruled, "you ruled on this exact message before"
    if vector is None:
        return None, "no embedding"
    fitted = setting(conn)
    if not fitted:
        return None, "not fitted yet"
    k, floor, cutoff = fitted
    pool = labelled(conn)
    if not pool:
        return None, "nothing labelled"
    p = _vote(vector, pool, k, floor)
    if p is None:
        return None, "nothing similar enough to go on"
    return (p >= cutoff), "%.2f against a fitted cut-off of %.2f" % (p, cutoff)


def pass_for_daemon(cfg, conn):
    log(cfg, "gate: refitting when to search")
    run_fit(cfg, conn)


def status(cfg, conn):
    pool = labelled(conn)
    fitted = setting(conn)
    row = db.one(conn, "SELECT metrics FROM attention_weights WHERE name = %s", (KEY,))
    out = {
        "labels": len(pool),
        "min_labels": int(cfg["gate_min_labels"]),
        "needed": sum(1 for _v, y in pool if y >= 0.5),
        "ruled": db.scalar(conn, "SELECT count(*) FROM chat_turns "
                                 "WHERE needed IS NOT NULL") or 0,
        "k": fitted[0] if fitted else None,
        "floor": fitted[1] if fitted else None,
        "cutoff": fitted[2] if fitted else None,
        "metrics": (row[0] if row else {}) or {},
    }
    return out
