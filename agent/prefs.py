"""Layer 10: what I like, from everything that is archived.

`persona.py` learns how I write, and it can only learn from conversations I took part
in — every observation must quote a line I actually wrote. That rule is why it cannot
answer "what do I like": a receipt or a newsletter holds none of my words.

This layer answers it from what I *did* instead, and it owns no judgment of its own.
Earlier versions of this file decided for themselves that a subject line matching
`order|receipt|invoice` meant I had bought something, and sorted senders into tiers on
that basis. Both were opinions compiled into source. They are gone. What replaced them:

  a cluster is a sender          one row per correspondent, across every source: a
                                 registrable mail domain, or a chat by its name.
  its weight is fitted           the mean of attention.event_labels() over its
                                 messages, which is what my own behaviour says — did I
                                 write back, did I star it, did I archive it, did I
                                 delete it, and how much each of those turns out to
                                 mean. Deleting a sender's mail week after week pushes
                                 its weight down by exactly as much as deleting
                                 predicts, and by no more.
  the line is the fitted one     attention.learned_cutoff(). This file contains no
                                 threshold of its own.

So the model is asked only about senders my behaviour already singled out, and what it
is asked is narrow: name the thing this correspondent is about. Whether that thing is a
preference of mine was settled before the model was called, by what I did.

The verbatim-quote gate is unchanged: an entry that cannot quote its source exactly is
discarded, and a "topic" that is really a sentence is discarded with it.
"""
import json
import re
from datetime import datetime, timezone

from . import db, llm
from . import attention
from .config import log, progress, work_path

# No list of kinds. The model names the kind of thing it found in its own words, and
# run_vocabulary() folds those names into whatever vocabulary actually recurs in this
# archive. These two caps are shape, not meaning: a kind is a short noun phrase.
KIND_MAX_WORDS = 3
KIND_MAX_CHARS = 40

STATE_KEY = "prefs"
WATERMARK_KEY = "prefs_stated_watermark"
MAX_REDUCE_ROUNDS = 5

# Suffixes that need three labels to stay meaningful, so mail.zomato.co.in collapses
# to zomato.co.in rather than to co.in.
LONG_SUFFIX = {
    "co.in", "co.uk", "com.au", "co.jp", "co.nz", "com.br", "co.za", "com.mx",
    "com.sg", "org.uk", "ac.in", "ac.uk", "net.au", "com.tr", "gov.in", "co.kr",
    "com.cn", "com.hk", "co.id", "com.ph", "net.in", "org.in", "co.th",
}

SYSTEM_JSON = ("You are a careful analyst of one person's mailbox. You output only "
               "valid JSON, with no commentary.")
SYSTEM_WRITER = "You are a precise technical writer."

BEHAVIOUR_PROMPT = """Messages from a single correspondent in {ME}'s archive.
Everything below was written BY that correspondent and sent TO {ME}. None of it is
{ME}'s own words.

Correspondent: {LABEL}
Messages: {COUNT}, between {FIRST} and {LAST}

Subjects:
{SUBJECTS}

Excerpts:
---
{EXCERPTS}
---

Name what this correspondent is about, as things rather than as a description.

For each thing, also say what **kind** of thing it is, in your own words, as a short
noun phrase of one to three words. You are not given a list of kinds to choose from, and
you should not invent a general-purpose one: name the kind that actually fits what you
found, as plainly as you can, and use the same wording whenever the same kind recurs.

Rules that matter more than coverage:
- A topic is a thing, in 1-4 words: "filter coffee", "Spotify", "Indiranagar". Never a
  sentence, never a whole phrase lifted from a subject line.
- Every entry needs 1-3 quotes copied **exactly** from the subjects or excerpts above.
  An entry without an exact quote will be discarded.
- Name only what the messages are actually about. Do not judge whether {ME} cares about
  it, do not rank the entries, and do not guess at what {ME} would want. That question
  has already been answered elsewhere and is not yours.
- If the messages are about nothing nameable, return an empty list.
- Say nothing about {ME}'s income, health, politics, religion, sexuality or
  relationships, even if the messages hint at it.

JSON shape:
{"entries": [{"kind": "1-3 words, your own wording",
               "topic": "1-4 words",
               "detail": "one short clause, or empty",
               "evidence": ["exact quote from above"]}]}"""

STATED_PROMPT = """Messages {ME} wrote and sent, in their own words, oldest first.

---
{BODY}
---

Write down only {ME}'s own statements of preference: what they say they like, dislike,
want, avoid, always do, or keep caring about.

For each one, also say what kind of preference it is, in your own words, as a short
noun phrase of one to three words. No list is supplied; name what fits, and reuse your
own wording when the same kind recurs.

Rules:
- A topic is a thing, in 1-4 words. Never a sentence.
- Every entry needs 1-3 quotes copied **exactly** from the text above. An entry without
  an exact quote will be discarded.
- Only first-person preference. Not what {ME} reports about other people, not logistics,
  not pleasantries, not one-off plans. Most batches yield one or two entries, or none.
- Say nothing about {ME}'s income, health, politics, religion, sexuality or relationships.

JSON shape:
{"entries": [{"kind": "1-3 words, your own wording", "topic": "1-4 words",
               "detail": "one short clause, or empty",
               "evidence": ["exact quote from above"]}]}"""

MAP_SCHEMA = {
    "type": "object",
    "properties": {
        "entries": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "kind": {"type": "string"},
                    "topic": {"type": "string"},
                    "detail": {"type": "string"},
                    "evidence": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["kind", "topic", "evidence"],
            },
        },
    },
    "required": ["entries"],
}

REDUCE_PROMPT = """Below are things observed about one person (ME), all of the kind
"{KIND}", drawn from separate correspondents and messages in their archive. Each has
an id.

{ITEMS}

Group the ids that name the same underlying thing. Write each group's topic as the
plainest name for it, in 1-4 words.

- Every id goes in exactly one group.
- Group "Spotify" with "Spotify Premium", and "filter coffee" with "south indian filter
  coffee". Do NOT group two different things because they are the same kind of thing:
  "Spotify" and "Apple Music" stay apart, and so do two different restaurants.
- Keep the specific name over the general one.

JSON shape:
{"groups": [{"topic": "1-4 words", "ids": [1, 2, 3]}]}"""

REDUCE_SCHEMA = {
    "type": "object",
    "properties": {
        "groups": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "topic": {"type": "string"},
                    "ids": {"type": "array", "items": {"type": "integer"}},
                },
                "required": ["topic", "ids"],
            },
        },
    },
    "required": ["groups"],
}

SYNTH_PROMPT = """You are writing the preferences section of a persona file: the
system prompt for an agent that acts as {MY_NAME}.

Below is what {MY_NAME}'s archive is about, one line per thing. Each line carries a
number between 0 and 1: how strongly {MY_NAME}'s own behaviour — writing back, starring,
keeping, archiving, deleting — points toward the correspondents that thing came from.
The number was fitted from their archive. Treat it as the only measure of strength, and
do not substitute your own.

{ITEMS}

Write it in Markdown, addressed to the agent as "You".

- One section per facet that has material, using the facet's plain name as the heading.
- Under each, a bulleted list, strongest number first. Each bullet names the thing and
  then the number plainly, like `- Spotify (0.81, from 34 messages)`.
- Do not invent a reason, a feeling or a favourite, and do not explain the numbers. This
  is an inventory, not a character sketch.
- Where a number is close to the cut-off of {CUTOFF}, hedge the bullet rather than
  dropping it: say it is marginal.
- End with a one-line note saying the numbers are fitted from behaviour and that
  anything here can be wrong."""


def _norm(text):
    return re.sub(r"\s+", " ", (text or "")).strip()


def registrable(domain):
    """mail.email.zomato.co.in -> zomato.co.in. Good enough to name a brand."""
    labels = [p for p in (domain or "").lower().strip().split(".") if p]
    if len(labels) < 2:
        return ".".join(labels)
    if ".".join(labels[-2:]) in LONG_SUFFIX and len(labels) >= 3:
        return ".".join(labels[-3:])
    return ".".join(labels[-2:])


# ----------------------------------------------------------------- 1. clustering

def cluster_key(source, sender):
    """One correspondent, named the way its source names them.

    Mail collapses to a registrable domain so that orders@ and news@ the same shop are
    one correspondent. Anything without an address is keyed by whoever the source says
    sent it, which is what makes a chat cluster the same way a mailbox does.
    """
    sender = (sender or "").strip().lower()
    if not sender:
        return None, None
    if "@" in sender:
        key = registrable(sender.split("@", 1)[1])
        return ("domain:" + key, key) if key else (None, None)
    return "who:%s:%s" % (source, sender), sender


def _sender_rows(conn):
    """Per (source, sender) aggregates for everything inbound, every source."""
    return db.all_rows(
        conn,
        "SELECT ev.source, lower(ev.sender), count(*), min(ev.ts), max(ev.ts), "
        "       count(DISTINCT ev.thread_id) "
        "FROM events ev WHERE NOT ev.from_me AND ev.sender <> '' "
        "GROUP BY 1, 2 ORDER BY 3 DESC")


def _cluster_events(conn):
    """{(source, sender): [event_id]}, so a cluster's weight can be averaged."""
    out = {}
    for source, sender, eid in db.all_rows(
            conn, "SELECT source, lower(sender), id FROM events "
                  "WHERE NOT from_me AND sender <> ''"):
        out.setdefault((source, sender), []).append(eid)
    return out


def run_cluster(cfg, conn):
    """Fold inbound messages into one cluster per correspondent, and weigh each one.

    No model. The weight is the mean of what my own behaviour says about that
    correspondent's messages, taken from attention.event_labels(), which is the only
    place in the project that defines it.
    """
    min_messages = int(cfg["prefs_cluster_min_messages"])
    labels = attention.event_labels(conn)
    events = _cluster_events(conn)

    merged = {}
    for source, sender, messages, first, last, threads in _sender_rows(conn):
        key, label = cluster_key(source, sender)
        if not key:
            continue
        acc = merged.setdefault(key, {
            "label": label, "domains": set(), "sources": set(), "messages": 0,
            "threads": 0, "first": first, "last": last, "scores": []})
        acc["domains"].add(sender)
        acc["sources"].add(source)
        acc["messages"] += messages
        acc["threads"] += threads
        acc["first"] = min(acc["first"], first)
        acc["last"] = max(acc["last"], last)
        acc["scores"] += [labels[e] for e in events.get((source, sender), [])
                          if e in labels]

    written, unweighed = 0, 0
    for key, acc in merged.items():
        if acc["messages"] < min_messages:
            continue
        weight = (sum(acc["scores"]) / len(acc["scores"])) if acc["scores"] else None
        unweighed += 1 if weight is None else 0
        with conn.cursor() as cur:
            cur.execute(
                "INSERT INTO preference_clusters "
                "    (key, label, domains, sources, weight, judged_messages, "
                "     messages, replied, first_seen, last_seen) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s) "
                "ON CONFLICT (key) DO UPDATE SET "
                "    domains = EXCLUDED.domains, sources = EXCLUDED.sources, "
                "    weight = EXCLUDED.weight, "
                "    judged_messages = EXCLUDED.judged_messages, "
                "    messages = EXCLUDED.messages, replied = EXCLUDED.replied, "
                "    last_seen = EXCLUDED.last_seen, "
                # A cluster that has grown a lot is worth a second look.
                "    mapped = preference_clusters.mapped "
                "             AND EXCLUDED.messages < preference_clusters.mapped_count * %s, "
                "    updated_at = now()",
                (key, acc["label"], sorted(acc["domains"]), sorted(acc["sources"]),
                 weight, len(acc["scores"]), acc["messages"], acc["threads"],
                 acc["first"], acc["last"], float(cfg["prefs_remap_growth"])))
        written += 1

    cutoff = attention.learned_cutoff(conn)
    above = db.scalar(conn, "SELECT count(*) FROM preference_clusters "
                            "WHERE weight >= %s", (cutoff,)) if cutoff else None
    print("prefs cluster: %d correspondent(s) over the floor of %d message(s)"
          % (written, min_messages))
    if cutoff is None:
        print("  no cut-off has been fitted yet, so none can be read as mattering.\n"
              "  run:  python -m agent attention build")
    else:
        print("  %d clear the fitted cut-off of %.3f; %d have nothing measured yet"
              % (above or 0, cutoff, unweighed))
    return written


# ---------------------------------------------------------------------- 2. map

def normalize_kind(raw):
    """A kind is whatever the model called it, reduced to a comparable form."""
    kind = re.sub(r"[^a-z0-9 ]+", " ", _norm(raw).lower())
    words = [w for w in kind.split() if w][:KIND_MAX_WORDS]
    return "_".join(words)[:KIND_MAX_CHARS]


def validate(data, haystack, max_entries):
    """Keep only entries whose quotes appear verbatim in what the model was shown."""
    hay = _norm(haystack).lower()
    kept, dropped = [], []
    for item in (data.get("entries") or []):
        if not isinstance(item, dict):
            continue
        kind = normalize_kind(item.get("kind"))
        topic = _norm(item.get("topic"))
        if not kind or not 1 < len(topic) <= 60:
            dropped.append("kind or topic unusable")
            continue
        if len(topic.split()) > 6:
            dropped.append("topic is a sentence, not a thing")
            continue
        evidence = [q for q in (item.get("evidence") or [])
                    if isinstance(q, str) and _norm(q) and _norm(q).lower() in hay]
        if not evidence:
            dropped.append("no quote appears verbatim in the source")
            continue
        kept.append({"kind": kind, "topic": topic,
                     "detail": _norm(item.get("detail"))[:200],
                     "evidence": evidence[:3]})
        if len(kept) >= max_entries:
            break
    return kept, dropped


def _cluster_material(cfg, conn, domains):
    """Distinct subjects and a couple of bodies: enough to name a brand, no more."""
    n_subjects = int(cfg["prefs_subjects_per_cluster"])
    n_excerpts = int(cfg["prefs_excerpts_per_cluster"])
    chars = int(cfg["prefs_excerpt_chars"])
    senders = sorted(domains or [])
    subjects = [x for (x,) in db.all_rows(
        conn,
        "SELECT DISTINCT ON (lower(subject)) subject FROM events "
        "WHERE NOT from_me AND lower(sender) = ANY(%s) AND subject <> '' "
        "ORDER BY lower(subject), ts DESC LIMIT %s", (senders, n_subjects))]
    bodies = [t for (t,) in db.all_rows(
        conn,
        "SELECT text FROM events "
        "WHERE NOT from_me AND lower(sender) = ANY(%s) "
        "  AND length(text) >= 40 ORDER BY ts DESC LIMIT %s", (senders, n_excerpts))]
    return subjects, [_norm(b)[:chars] for b in bodies]


def _save_entries(conn, cluster_id, weight, kept):
    with conn.cursor() as cur:
        for item in kept:
            cur.execute(
                "INSERT INTO preference_observations "
                "    (cluster_id, facet, topic, detail, weight, evidence) "
                "VALUES (%s, %s, %s, %s, %s, %s) ON CONFLICT DO NOTHING",
                (cluster_id, item["kind"], item["topic"], item["detail"], weight,
                 json.dumps(item["evidence"])))


def _mock_map(material):
    """backend=mock: quote the first line back, so validation has something real."""
    first = _norm(next((ln for ln in (material or "").splitlines() if _norm(ln)), ""))
    return json.dumps({"entries": [
        {"kind": "mock kind",
         "topic": " ".join(first.split()[:3]) or "something",
         "detail": "", "evidence": [first]}]})


def run_map(cfg, conn, limit=None):
    """One model call per cluster, but only for clusters the fit already singled out."""
    limit = int(limit if limit is not None else cfg["prefs_map_limit"])
    cutoff = attention.learned_cutoff(conn)
    if cutoff is None:
        print("prefs map: no cut-off has been fitted, so there is nothing to spend "
              "model time on yet. Run: python -m agent attention build")
        return 0
    my_name = cfg.get("my_name") or "ME"
    max_entries = int(cfg["prefs_max_entries_per_cluster"])
    rows = db.all_rows(
        conn,
        "SELECT id, label, domains, weight, messages, first_seen, last_seen "
        "FROM preference_clusters "
        "WHERE NOT mapped AND weight >= %s "
        "ORDER BY weight DESC, messages DESC LIMIT %s", (cutoff, limit))
    if not rows:
        print("prefs map: no unmapped cluster clears the fitted cut-off of %.3f"
              % cutoff)
        return 0

    kept_total = dropped_total = done = 0
    for cid, label, domains, weight, messages, first, last in rows:
        subjects, excerpts = _cluster_material(cfg, conn, domains)
        if not subjects and not excerpts:
            with conn.cursor() as cur:
                cur.execute("UPDATE preference_clusters SET mapped = TRUE, "
                            "mapped_count = %s WHERE id = %s", (messages, cid))
            continue
        subject_block = "\n".join("- " + _norm(x)[:180] for x in subjects)
        excerpt_block = "\n\n".join(excerpts)
        material = subject_block + "\n\n" + excerpt_block

        prompt = (BEHAVIOUR_PROMPT
                  .replace("{ME}", my_name)
                  .replace("{LABEL}", label)
                  .replace("{COUNT}", str(messages))
                  .replace("{FIRST}", first.strftime("%Y-%m-%d"))
                  .replace("{LAST}", last.strftime("%Y-%m-%d"))
                  .replace("{SUBJECTS}", subject_block)
                  .replace("{EXCERPTS}", excerpt_block or "(none)"))
        data = llm.json_object(cfg, prompt, MAP_SCHEMA, tag="prefs_%d" % cid,
                               system=SYSTEM_JSON,
                               mock=lambda m=material: _mock_map(m))
        if data is None:
            print("  cluster %s: no usable JSON; leaving it unmapped" % label)
            continue

        kept, dropped = validate(data, material, max_entries)
        _save_entries(conn, cid, weight, kept)
        with conn.cursor() as cur:
            cur.execute("UPDATE preference_clusters SET mapped = TRUE, "
                        "mapped_count = %s WHERE id = %s", (messages, cid))
        kept_total += len(kept)
        dropped_total += len(dropped)
        done += 1
        progress("  mapped %d/%d cluster(s)" % (done, len(rows)))

    left = db.scalar(conn, "SELECT count(*) FROM preference_clusters "
                           "WHERE NOT mapped AND weight >= %s", (cutoff,)) or 0
    print("\nprefs map: %d cluster(s) -> %d entry(ies) kept, %d dropped for lacking a "
          "verbatim quote; %d above the cut-off still unmapped"
          % (done, kept_total, dropped_total, left))
    return done


def run_stated(cfg, conn, limit=None):
    """My own sent mail, in batches: the only place a preference is self-reported."""
    batch_size = int(cfg["prefs_stated_batch"])
    batches = int(limit if limit is not None else cfg["prefs_stated_batches"])
    min_chars = int(cfg["prefs_stated_min_chars"])
    chars = int(cfg["prefs_stated_chars"])
    my_name = cfg.get("my_name") or "ME"
    max_entries = int(cfg["prefs_max_entries_per_cluster"])
    watermark = int((db.get_state(conn, WATERMARK_KEY, {}) or {}).get("event_id", 0))

    kept_total = done = 0
    for _ in range(batches):
        rows = db.all_rows(
            conn,
            "SELECT id, ts, text FROM events "
            "WHERE from_me AND id > %s "
            "  AND length(text) >= %s ORDER BY id LIMIT %s",
            (watermark, min_chars, batch_size))
        if not rows:
            break
        body = "\n\n".join("[%s] %s" % (ts.strftime("%Y-%m-%d"), _norm(text)[:chars])
                           for _eid, ts, text in rows)
        prompt = (STATED_PROMPT.replace("{ME}", my_name).replace("{BODY}", body))
        last_id = rows[-1][0]
        data = llm.json_object(cfg, prompt, MAP_SCHEMA, tag="prefs_stated_%d" % last_id,
                               system=SYSTEM_JSON, mock=lambda b=body: _mock_map(b))
        if data is None:
            print("  sent batch ending at %d: no usable JSON; stopping here" % last_id)
            break

        kept, _dropped = validate(data, body, max_entries)
        key = "stated:%d" % last_id
        cid = db.scalar(
            conn,
            # My own words need no weighing: I wrote them, which is the whole claim.
            "INSERT INTO preference_clusters (key, label, domains, sources, weight, "
            "    messages, mapped, mapped_count, first_seen, last_seen) "
            "VALUES (%s, %s, '{}', '{}', 1.0, %s, TRUE, %s, %s, %s) "
            "ON CONFLICT (key) DO UPDATE SET messages = EXCLUDED.messages "
            "RETURNING id",
            (key, "my own words (to %s)" % rows[-1][1].strftime("%Y-%m-%d"),
             len(rows), len(rows), rows[0][1], rows[-1][1]))
        _save_entries(conn, cid, 1.0, kept)
        watermark = last_id
        db.set_state(conn, WATERMARK_KEY, {"event_id": watermark})
        kept_total += len(kept)
        done += 1
        progress("  read %d batch(es) of my own mail" % done)

    left = db.scalar(conn, "SELECT count(*) FROM events "
                           "WHERE from_me AND id > %s AND length(text) >= %s",
                     (watermark, min_chars)) or 0
    print("\nprefs stated: %d batch(es) of my own messages -> %d entry(ies); "
          "%d message(s) of mine still unread by this layer"
          % (done, kept_total, left))
    return done


# ------------------------------------------- 2a. the vocabulary this archive uses

VOCAB_PROMPT = """Below are the kinds of thing a model named while reading one person's
archive, each with an id and how often it was used. Many will be the same kind under
different words.

{ITEMS}

Group the ids that name the same kind of thing, and give each group the plainest name
for it, as a noun phrase of one to three words.

- Every id goes in exactly one group.
- Use wording that already appears below. Do not invent a kind nobody named, and do not
  reach for a tidy general scheme: the point is the vocabulary this archive actually
  uses, not a sensible one.
- Keep two kinds apart when merging them would send a reader to the wrong place.

JSON shape:
{"groups": [{"kind": "one to three words", "ids": [1, 2]}]}"""

VOCAB_SCHEMA = {
    "type": "object",
    "properties": {
        "groups": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "kind": {"type": "string"},
                    "ids": {"type": "array", "items": {"type": "integer"}},
                },
                "required": ["kind", "ids"],
            },
        },
    },
    "required": ["groups"],
}


def run_vocabulary(cfg, conn):
    """Fold the kinds the model invented into the vocabulary that recurs.

    This is what the hard-coded facet list used to be. The difference is that it is
    derived from what is in the archive and is rewritten when the archive changes, so
    the headings in the write-up are this person's, not mine.
    """
    rows = db.all_rows(
        conn, "SELECT facet, count(*) FROM preference_observations "
              "GROUP BY 1 ORDER BY 2 DESC, 1")
    if not rows:
        print("prefs vocabulary: nothing observed yet")
        return 0
    items = [(n + 1, kind, n_used) for n, (kind, n_used) in enumerate(rows)]
    listing = "\n".join("%d. %s  (used %d time(s))" % it for it in items)
    prompt = VOCAB_PROMPT.replace("{ITEMS}", listing)

    def mock():
        return json.dumps({"groups": [{"kind": k, "ids": [i]}
                                      for i, k, _n in items]})

    data = llm.json_object(cfg, prompt, VOCAB_SCHEMA, tag="prefs_vocab",
                           system=SYSTEM_JSON, mock=mock)
    by_id = {i: (kind, n) for i, kind, n in items}
    groups, claimed = [], set()
    if data:
        for group in (data.get("groups") or []):
            if not isinstance(group, dict):
                continue
            name = normalize_kind(group.get("kind"))
            ids = [i for i in (group.get("ids") or [])
                   if isinstance(i, int) and i in by_id and i not in claimed]
            if not name or not ids:
                continue
            claimed.update(ids)
            groups.append((name, ids))
    # A kind the model forgot stands on its own rather than disappearing.
    for i, kind, _n in items:
        if i not in claimed:
            groups.append((kind, [i]))

    with conn.cursor() as cur:
        cur.execute("TRUNCATE preference_kinds")
        for name, ids in groups:
            raw = sorted({by_id[i][0] for i in ids})
            cur.execute(
                "INSERT INTO preference_kinds (kind, raw, count) VALUES (%s, %s, %s) "
                "ON CONFLICT (kind) DO UPDATE SET "
                "    raw = (SELECT array_agg(DISTINCT x) FROM unnest("
                "              preference_kinds.raw || EXCLUDED.raw) x), "
                "    count = preference_kinds.count + EXCLUDED.count, "
                "    updated_at = now()",
                (name, raw, sum(by_id[i][1] for i in ids)))
    print("prefs vocabulary: %d name(s) the model used -> %d kind(s) this archive uses"
          % (len(items), len(groups)))
    for name, raw, n in db.all_rows(
            conn, "SELECT kind, raw, count FROM preference_kinds "
                  "ORDER BY count DESC LIMIT 12"):
        folded = [r for r in raw if r != name]
        print("  %-24s %4d  %s" % (name, n, ("< " + ", ".join(folded[:4]))
                                   if folded else ""))
    return len(groups)


def kinds(conn):
    """The derived vocabulary, as {raw kind: canonical kind}."""
    out = {}
    for name, raw in db.all_rows(conn, "SELECT kind, raw FROM preference_kinds"):
        for r in (raw or []):
            out[r] = name
        out[name] = name
    return out


# -------------------------------------------------------------------- 3. reduce

def _reduce_round(cfg, kind, items):
    """One merge pass. items: [(id, topic, detail, weights, evidence, clusters)]."""
    listing = "\n".join(
        "%d. %s%s" % (i, topic, (" — " + detail) if detail else "")
        for i, topic, detail, _w, _ev, _cl in items)
    prompt = REDUCE_PROMPT.replace("{KIND}", kind).replace("{ITEMS}", listing)

    def mock():
        return json.dumps({"groups": [{"topic": items[0][1],
                                       "ids": [i for i, *_ in items]}]})

    data = llm.json_object(cfg, prompt, REDUCE_SCHEMA, tag="prefs_reduce_%s" % kind,
                           system=SYSTEM_JSON, mock=mock)
    if not data:
        return None
    by_id = {i: (topic, detail, weights, ev, cl)
             for i, topic, detail, weights, ev, cl in items}
    out, claimed = [], set()
    for group in (data.get("groups") or []):
        if not isinstance(group, dict):
            continue
        topic = _norm(group.get("topic"))
        ids = [i for i in (group.get("ids") or [])
               if isinstance(i, int) and i in by_id and i not in claimed]
        if not topic or not ids:
            continue
        claimed.update(ids)
        detail, weights, evidence, clusters = "", [], [], set()
        for i in ids:
            detail = detail or by_id[i][1]
            weights += by_id[i][2]
            evidence += by_id[i][3]
            clusters |= by_id[i][4]
        out.append((topic, detail, weights, evidence, clusters))
    # An id the model forgot keeps its own topic rather than vanishing.
    for i, topic, detail, weights, ev, cl in items:
        if i not in claimed:
            out.append((topic, detail, weights, ev, cl))
    return out


def run_reduce(cfg, conn):
    """Merge observations into one row per thing, within each derived kind."""
    batch_size = int(cfg["prefs_reduce_batch"])
    vocabulary = kinds(conn)
    if not vocabulary:
        print("prefs reduce: no vocabulary yet; run vocabulary first")
        return 0
    canonical = sorted(set(vocabulary.values()))
    written = 0
    for kind in canonical:
        raw_names = sorted({r for r, c in vocabulary.items() if c == kind})
        rows = db.all_rows(
            conn,
            "SELECT o.id, o.topic, o.detail, o.weight, o.evidence, o.cluster_id, "
            "       c.messages FROM preference_observations o "
            "JOIN preference_clusters c ON c.id = o.cluster_id "
            "WHERE o.facet = ANY(%s) ORDER BY o.id", (raw_names,))
        if not rows:
            continue
        msgs, items = {}, []
        for n, (_oid, topic, detail, weight, evidence, cid, messages) in enumerate(rows):
            items.append((n + 1, topic, detail or "", [(weight, messages)],
                          list(evidence or []), {cid}))
            msgs[cid] = messages
        for _round in range(MAX_REDUCE_ROUNDS):
            merged_all = []
            for start in range(0, len(items), batch_size):
                batch = items[start:start + batch_size]
                merged = _reduce_round(cfg, kind, batch)
                if merged is None:
                    print("  %s: the model gave nothing usable; keeping this round"
                          % kind)
                    merged = [(t, d, wt, ev, cl) for _i, t, d, wt, ev, cl in batch]
                merged_all += merged
            nothing_merged = len(merged_all) == len(items)
            single_batch = len(items) <= batch_size
            items = [(n + 1, t, d, wt, ev, cl)
                     for n, (t, d, wt, ev, cl) in enumerate(merged_all)]
            if nothing_merged and single_batch:
                break

        with conn.cursor() as cur:
            cur.execute("DELETE FROM preference_items WHERE facet = %s", (kind,))
            for _i, topic, detail, weights, evidence, clusters in items:
                pairs = [(w, m) for w, m in weights if w is not None]
                # Weighted by how many messages stand behind each correspondent, so one
                # stray message cannot outvote a correspondence of two hundred.
                total = sum(m for _w, m in pairs) or 1
                weight = (sum(w * m for w, m in pairs) / total) if pairs else None
                cur.execute(
                    "INSERT INTO preference_items "
                    "    (facet, topic, detail, weight, count, messages, evidence) "
                    "VALUES (%s, %s, %s, %s, %s, %s, %s) "
                    "ON CONFLICT (facet, md5(topic)) DO UPDATE SET "
                    "    detail = EXCLUDED.detail, weight = EXCLUDED.weight, "
                    "    count = EXCLUDED.count, messages = EXCLUDED.messages, "
                    "    evidence = EXCLUDED.evidence, updated_at = now()",
                    (kind, topic, detail, weight, len(clusters),
                     sum(msgs.get(c, 0) for c in clusters),
                     json.dumps(evidence[:6])))
                written += 1
        print("  %-24s %d item(s)" % (kind, len(items)))
    print("prefs reduce: %d item(s) across %d derived kind(s)"
          % (written, len(canonical)))
    return written


# ---------------------------------------------------------------- 4. synthesize

def _item_block(cfg, conn, cutoff):
    """The items whose fitted weight clears the cut-off, strongest first."""
    top = int(cfg["prefs_top_items_per_facet"])
    blocks, strong = [], 0
    for (facet,) in db.all_rows(
            conn, "SELECT DISTINCT facet FROM preference_items "
                  "ORDER BY 1"):
        rows = db.all_rows(
            conn,
            "SELECT topic, detail, weight, count, messages FROM preference_items "
            "WHERE facet = %s AND weight >= %s "
            "ORDER BY weight DESC, messages DESC, id LIMIT %s",
            (facet, cutoff, top))
        if not rows:
            continue
        lines = ["## " + facet]
        for topic, detail, weight, count, messages in rows:
            lines.append("- %s%s (%.2f, from %d correspondent(s), %d message(s))"
                         % (topic, (" — " + detail) if detail else "", weight or 0,
                            count, messages))
            strong += 1
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks), strong


def run_synthesize(cfg, conn):
    """Write the preferences module, against the fitted cut-off and nothing else."""
    my_name = cfg.get("my_name") or "ME"
    cutoff = attention.learned_cutoff(conn)
    if cutoff is None:
        print("prefs synthesize: no cut-off has been fitted, so there is no line to "
              "draw. Run: python -m agent attention build")
        return None
    items, strong = _item_block(cfg, conn, cutoff)
    if not items:
        print("prefs synthesize: nothing clears the fitted cut-off of %.3f yet"
              % cutoff)
        return None

    prompt = (SYNTH_PROMPT.replace("{MY_NAME}", my_name)
                          .replace("{CUTOFF}", "%.2f" % cutoff)
                          .replace("{ITEMS}", items))
    content = llm.strip_think(llm.chat(
        cfg, SYSTEM_WRITER, prompt, num_ctx=int(cfg["ask_num_ctx"]),
        mock=lambda: "# Preferences\n\nmock preferences module.")).strip()
    if not content:
        print("prefs synthesize: the model returned nothing")
        return None

    with conn.cursor() as cur:
        cur.execute(
            "INSERT INTO persona_modules (audience, content) VALUES ('preferences', %s) "
            "ON CONFLICT (audience) DO UPDATE SET content = EXCLUDED.content, "
            "    updated_at = now()", (content,))

    path = work_path(cfg, "preferences.md")
    path.write_text(
        "# What %s likes — drawn from the archive\n\n_generated %s. %d item(s) clear "
        "the fitted cut-off of %.3f. Every number here was fitted from behaviour: "
        "writing back, starring, keeping, archiving, deleting. Edit by hand before "
        "trusting it._\n\n%s\n\n---\n\n## the evidence behind it\n\n%s\n"
        % (my_name, datetime.now().strftime("%Y-%m-%d %H:%M"), strong, cutoff,
           content, items),
        encoding="utf-8")

    db.set_state(conn, STATE_KEY, {
        "observations": db.scalar(conn, "SELECT count(*) FROM preference_observations"),
        "at": datetime.now(timezone.utc).isoformat(timespec="seconds")})
    print("\nprefs: wrote the preferences module (%d item(s) over %.3f) -> %s"
          % (strong, cutoff, path))
    return content


def build(cfg, conn, limit=None):
    """Cluster, map what is due, read my own mail, and rewrite once it has caught up."""
    run_cluster(cfg, conn)
    run_map(cfg, conn, limit)
    run_stated(cfg, conn)

    cutoff = attention.learned_cutoff(conn)
    backlog = db.scalar(conn, "SELECT count(*) FROM preference_clusters "
                              "WHERE NOT mapped AND weight >= %s",
                        (cutoff,)) or 0 if cutoff is not None else 0
    observations = db.scalar(
        conn, "SELECT count(*) FROM preference_observations") or 0
    state = db.get_state(conn, STATE_KEY, {}) or {}
    if not observations:
        print("prefs: nothing observed yet")
        return None
    if backlog:
        print("prefs: %d cluster(s) still to map; not rewriting the module yet"
              % backlog)
        return None
    if observations == state.get("observations"):
        print("prefs: no new observations since the last rewrite")
        return None
    run_vocabulary(cfg, conn)
    run_reduce(cfg, conn)
    return run_synthesize(cfg, conn)


def pass_for_daemon(cfg, conn):
    log(cfg, "prefs: clustering senders and reading my own mail")
    build(cfg, conn)


def items(cfg, conn, kind=None):
    """Every merged item with its fitted weight, including the ones below the line."""
    rows = db.all_rows(
        conn, "SELECT facet, weight, count, messages, topic FROM preference_items "
              "WHERE %s IS NULL OR facet = %s "
              "ORDER BY facet, weight DESC NULLS LAST, messages DESC",
        (kind, kind))
    if not rows:
        print("no preferences yet. Run: python -m agent prefs build")
        return
    cutoff = attention.learned_cutoff(conn)
    for f, weight, count, messages, topic in rows:
        mark = " " if cutoff is not None and (weight or 0) >= cutoff else "~"
        print("%-22s %5.2f %s %3d correspondent(s) %5d msg  %s"
              % (f[:22], weight or 0, mark, count, messages, topic[:46]))
    if cutoff is None:
        print("\nno cut-off fitted yet, so nothing is above the line.")
    else:
        print("\n~ = below the fitted cut-off of %.3f, so it is left out of the "
              "persona" % cutoff)


def clusters(cfg, conn, limit=40):
    """Who fills the archive, and what my behaviour says about each of them."""
    rows = db.all_rows(
        conn, "SELECT label, weight, judged_messages, messages, replied, sources, "
              "       mapped FROM preference_clusters WHERE key NOT LIKE 'stated:%%' "
              "ORDER BY weight DESC NULLS LAST, messages DESC LIMIT %s", (limit,))
    if not rows:
        print("no clusters yet. Run: python -m agent prefs cluster")
        return
    cutoff = attention.learned_cutoff(conn)
    print("%-32s %6s %7s %6s %7s %-14s %s"
          % ("correspondent", "weight", "judged", "msgs", "threads", "sources",
             "mapped"))
    for label, weight, judged, messages, replied, sources, mapped in rows:
        mark = "" if cutoff is None or (weight or 0) >= cutoff else " ~"
        print("%-32s %6s %7d %6d %7d %-14s %s%s"
              % (label[:32], "-" if weight is None else "%.2f" % weight,
                 judged or 0, messages, replied or 0,
                 ",".join(sources or [])[:14], "yes" if mapped else "-", mark))
    if cutoff is not None:
        print("\n~ = below the fitted cut-off of %.3f" % cutoff)
