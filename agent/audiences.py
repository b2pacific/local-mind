"""Layer 13: who someone is to me, clustered from how I write to them.

An audience label used to be one of seven words I had to pick by hand: family,
close_friend, work_colleague and so on. Two things were wrong with that. It was a
vocabulary someone chose rather than one my own behaviour produced, forcing distinctions
that may not exist in my writing and collapsing ones that do. And it was manual, so in
practice it went unfilled and the persona quietly learned from almost nothing.

An audience only ever means *people I write to the same way*. That is measurable, so it
is measured:

  style     one row per correspondent, from **my own** messages to them: how long I
            write, how fast I answer, what hour I write at, how much punctuation I use,
            how often I open the conversation. Sensors, taking no view.
  cluster   k-means over those rows. The number of groups is chosen by silhouette over
            a range, so even how many audiences I have is fitted rather than declared.
  name      the model reads a few exchanges from each cluster and names it. The name is
            a label on a group that already existed; it never decides membership.

The clusters are written back to `entities.audience`, so everything downstream — the
persona's per-audience modules, segment labelling — keeps working untouched. What
changed is where that column's values come from.

A correspondent I have labelled by hand is never overwritten: `entities.audience_locked`
marks my own say-so, which outranks the clustering the same way a verdict outranks
behaviour in attention.py.
"""
import json
import math
import random
import re
from datetime import datetime

from . import db, llm
from .config import log, progress, work_path

STATE_KEY = "audiences"

SYSTEM_JSON = ("You are a careful analyst of how one person writes. You output only "
               "valid JSON, with no commentary.")

NAME_PROMPT = """Below are groups of people, formed by measuring how {ME} writes to
them: message length, how quickly {ME} answers, what hour {ME} writes, how much
punctuation {ME} uses, and who opens the conversation. The grouping is already fixed.

For each group you are shown what measurably sets it apart, and a few real exchanges.

{GROUPS}

Give each group a short name for what these people are to {ME}: one or two words, lower
case, words joined by an underscore.

- Name the group from the evidence shown, not from a general scheme of relationships.
  If two groups both look like colleagues but differ in how {ME} writes to them, find
  what actually separates them and name that.
- A name describes {ME}'s side of the relationship, not the other person's job.
- Do not reuse a name across two groups.

JSON shape:
{"names": [{"group": <number>, "name": "one_or_two_words"}]}"""

NAME_SCHEMA = {
    "type": "object",
    "properties": {
        "names": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "group": {"type": "integer"},
                    "name": {"type": "string"},
                },
                "required": ["group", "name"],
            },
        },
    },
    "required": ["names"],
}


def _norm(text):
    return re.sub(r"\s+", " ", (text or "")).strip()


def slug(raw, fallback, max_words=2):
    """A label, reduced to a comparable form.

    Two words by default, which is what the model is asked for when naming a group. A
    label typed by hand gets more room: it is the person's own word for someone and
    should not come back silently shortened.
    """
    name = re.sub(r"[^a-z0-9 ]+", " ", _norm(raw).lower())
    words = [w for w in name.split() if w][:max_words]
    return "_".join(words)[:40] or fallback


# ------------------------------------------------------------------ 1. sensors

def _my_messages_by_entity(conn):
    """My own messages, grouped by who I was writing to.

    The other party is whoever the conversation's inbound messages came from, so this
    works the same for a mail thread and a chat.
    """
    return db.all_rows(
        conn,
        "SELECT other.entity_id, mine.id, mine.ts, length(mine.text), mine.text, "
        "       prev.ts, mine.thread_id "
        "FROM events mine "
        "JOIN LATERAL ("
        "  SELECT ee.entity_id FROM events inb "
        "  JOIN event_entities ee ON ee.event_id = inb.id AND ee.role = 'sender' "
        "  JOIN entities e ON e.id = ee.entity_id AND NOT e.is_me "
        "  WHERE inb.source = mine.source AND inb.thread_id = mine.thread_id "
        "    AND NOT inb.from_me "
        "  GROUP BY ee.entity_id ORDER BY count(*) DESC LIMIT 1"
        ") other ON TRUE "
        "LEFT JOIN LATERAL ("
        "  SELECT p.ts FROM events p WHERE p.source = mine.source "
        "    AND p.thread_id = mine.thread_id AND NOT p.from_me AND p.ts < mine.ts "
        "  ORDER BY p.ts DESC LIMIT 1"
        ") prev ON TRUE "
        "WHERE mine.from_me AND mine.text <> '' AND mine.thread_id IS NOT NULL "
        "ORDER BY other.entity_id, mine.ts")


def _style(rows):
    """Turn one correspondent's messages of mine into a feature row."""
    lengths, latencies, hours, weekend, opened = [], [], [], 0, 0
    questions = exclaims = chars = upper = non_ascii = 0
    threads = set()
    for _eid, _mid, ts, length, text, prev_ts, thread in rows:
        lengths.append(length or 0)
        hours.append(ts.hour)
        weekend += 1 if ts.weekday() >= 5 else 0
        threads.add(thread)
        if prev_ts is None:
            opened += 1                      # nothing of theirs came first
        else:
            latencies.append(max(0.0, (ts - prev_ts).total_seconds() / 3600.0))
        body = text or ""
        chars += len(body)
        questions += body.count("?")
        exclaims += body.count("!")
        upper += sum(1 for c in body if c.isupper())
        non_ascii += sum(1 for c in body if ord(c) > 127)
    n = len(rows) or 1
    lengths.sort()
    latencies.sort()
    per_100 = 100.0 / max(chars, 1)
    return {
        "my_len_median": math.log1p(lengths[len(lengths) // 2] if lengths else 0),
        "my_len_mean": math.log1p(sum(lengths) / float(n)),
        "reply_h_median": math.log1p(latencies[len(latencies) // 2]
                                     if latencies else 0.0),
        "reply_h_fast_share": (sum(1 for x in latencies if x <= 1.0)
                               / float(len(latencies)) if latencies else 0.0),
        "hour_sin": sum(math.sin(2 * math.pi * h / 24.0) for h in hours) / n,
        "hour_cos": sum(math.cos(2 * math.pi * h / 24.0) for h in hours) / n,
        "weekend_share": weekend / float(n),
        "i_open_share": opened / float(n),
        "msgs_per_thread": math.log1p(n / float(max(len(threads), 1))),
        "questions_per_100": questions * per_100,
        "exclaims_per_100": exclaims * per_100,
        "upper_share": upper * per_100 / 100.0,
        "non_ascii_share": non_ascii * per_100 / 100.0,
        "my_messages": math.log1p(n),
    }


def run_style(cfg, conn):
    """Measure how I write to each correspondent. No model, no opinion."""
    min_messages = int(cfg["audience_min_my_messages"])
    grouped = {}
    for row in _my_messages_by_entity(conn):
        grouped.setdefault(row[0], []).append(row)

    written = 0
    with conn.cursor() as cur:
        for entity_id, rows in grouped.items():
            if len(rows) < min_messages:
                continue
            cur.execute(
                "INSERT INTO entity_style (entity_id, features, my_messages) "
                "VALUES (%s, %s, %s) ON CONFLICT (entity_id) DO UPDATE SET "
                "    features = EXCLUDED.features, "
                "    my_messages = EXCLUDED.my_messages, updated_at = now()",
                (entity_id, json.dumps(_style(rows)), len(rows)))
            written += 1
            progress("  measured %d correspondent(s)" % written)
    total = len(grouped)
    print("\naudience style: %d of %d correspondent(s) have at least %d message(s) "
          "of mine" % (written, total, min_messages))
    return written


# ----------------------------------------------------------------- 2. the fit

def _matrix(conn):
    rows = db.all_rows(conn, "SELECT entity_id, features FROM entity_style "
                             "ORDER BY entity_id")
    if not rows:
        return [], [], []
    names = sorted({k for _e, f in rows for k in f})
    ids = [e for e, _f in rows]
    n = len(rows)
    mean = {k: sum((f.get(k) or 0.0) for _e, f in rows) / n for k in names}
    var = {k: sum(((f.get(k) or 0.0) - mean[k]) ** 2 for _e, f in rows) / n
           for k in names}
    std = {k: math.sqrt(v) if v > 1e-12 else 1.0 for k, v in var.items()}
    xs = [[((f.get(k) or 0.0) - mean[k]) / std[k] for k in names] for _e, f in rows]
    return ids, names, xs


def _dist2(a, b):
    return sum((x - y) ** 2 for x, y in zip(a, b))


def _kmeans(xs, k, seed, iterations):
    """k-means++ seeding, then Lloyd's algorithm. Deterministic for a given seed."""
    rng = random.Random(seed)
    centroids = [list(xs[rng.randrange(len(xs))])]
    while len(centroids) < k:
        weights = [min(_dist2(x, c) for c in centroids) for x in xs]
        total = sum(weights)
        if total <= 0:
            centroids.append(list(xs[rng.randrange(len(xs))]))
            continue
        target = rng.random() * total
        running = 0.0
        for x, w in zip(xs, weights):
            running += w
            if running >= target:
                centroids.append(list(x))
                break
    assign = [0] * len(xs)
    for _step in range(iterations):
        moved = False
        for i, x in enumerate(xs):
            best = min(range(k), key=lambda c: _dist2(x, centroids[c]))
            if best != assign[i]:
                assign[i], moved = best, True
        for c in range(k):
            members = [x for x, a in zip(xs, assign) if a == c]
            if members:
                centroids[c] = [sum(vals) / len(members) for vals in zip(*members)]
        if not moved:
            break
    return centroids, assign


def _silhouette(xs, assign, k):
    """Mean silhouette. Tells us how many groups the data actually supports."""
    if k < 2:
        return -1.0
    members = {c: [x for x, a in zip(xs, assign) if a == c] for c in range(k)}
    if any(len(m) < 2 for m in members.values()):
        return -1.0
    total = 0.0
    for x, a in zip(xs, assign):
        own = [m for m in members[a] if m is not x]
        if not own:
            continue
        cohesion = sum(math.sqrt(_dist2(x, m)) for m in own) / len(own)
        separation = min(
            sum(math.sqrt(_dist2(x, m)) for m in members[c]) / len(members[c])
            for c in range(k) if c != a)
        denominator = max(cohesion, separation)
        total += (separation - cohesion) / denominator if denominator else 0.0
    return total / len(xs)


def run_cluster(cfg, conn):
    """Group correspondents, with the number of groups chosen by the data."""
    ids, names, xs = _matrix(conn)
    min_members = int(cfg["audience_min_cluster_members"])
    if len(xs) < min_members * 2:
        print("audience cluster: only %d correspondent(s) measured; need at least %d"
              % (len(xs), min_members * 2))
        return None
    seed = int(cfg["audience_seed"])
    iterations = int(cfg["audience_iterations"])
    k_max = min(int(cfg["audience_max_groups"]), len(xs) // min_members)

    scored = []
    for k in range(2, max(k_max, 2) + 1):
        centroids, assign = _kmeans(xs, k, seed, iterations)
        sizes = [sum(1 for a in assign if a == c) for c in range(k)]
        if min(sizes) < min_members:
            continue
        scored.append((_silhouette(xs, assign, k), k, centroids, assign))
    if not scored:
        print("audience cluster: no grouping leaves every group at least %d member(s)"
              % min_members)
        return None
    scored.sort(key=lambda t: -t[0])
    silhouette, k, centroids, assign = scored[0]

    # Keep a group's identity across runs by matching to the nearest stored centroid,
    # so a name the model gave last week still belongs to the same people.
    stored = db.all_rows(conn, "SELECT id, key, name, centroid, features "
                               "FROM audience_clusters")
    radius = float(cfg["audience_match_radius"])
    pairs = sorted(
        (_dist2(centroids[c], [centroid.get(f, 0.0) for f in names]), c, cid, key, name)
        for cid, key, name, centroid, feats in stored if list(feats or []) == names
        for c in range(k))
    # Nearest pair first, so no group takes the name of one that fits it better.
    taken, mapping = set(), {}
    for d, c, cid, key, name in pairs:
        if d <= radius and c not in mapping and cid not in taken:
            taken.add(cid)
            mapping[c] = (key, name)
    # A new group needs a key nobody has. Numbered by position, it could land on a
    # surviving group's key and the two would become one.
    used, fresh = {key for _i, key, _n, _c, _f in stored}, 1
    for c in range(k):
        if c not in mapping:
            while "group_%d" % fresh in used:
                fresh += 1
            used.add("group_%d" % fresh)
            mapping[c] = ("group_%d" % fresh, None)

    with conn.cursor() as cur:
        cur.execute("UPDATE entity_style SET cluster_id = NULL")
        cur.execute("DELETE FROM audience_clusters WHERE id <> ALL(%s)",
                    (sorted(taken) or [-1],))
        for c in range(k):
            key, name = mapping[c]
            centroid = {f: v for f, v in zip(names, centroids[c])}
            members = [i for i, a in zip(ids, assign) if a == c]
            cur.execute(
                "INSERT INTO audience_clusters (key, name, centroid, features, "
                "    members, silhouette) VALUES (%s, %s, %s, %s, %s, %s) "
                "ON CONFLICT (key) DO UPDATE SET centroid = EXCLUDED.centroid, "
                "    features = EXCLUDED.features, members = EXCLUDED.members, "
                "    silhouette = EXCLUDED.silhouette, updated_at = now() "
                "RETURNING id",
                (key, name, json.dumps(centroid), names, len(members), silhouette))
            cluster_id = cur.fetchone()[0]
            cur.execute("UPDATE entity_style SET cluster_id = %s "
                        "WHERE entity_id = ANY(%s)", (cluster_id, members))
    print("audience cluster: %d group(s) chosen by silhouette %.3f, over %d "
          "correspondent(s) and %d sensor(s)" % (k, silhouette, len(xs), len(names)))
    for key, name, members in db.all_rows(
            conn, "SELECT key, name, members FROM audience_clusters ORDER BY key"):
        print("  %-14s %-18s %d member(s)" % (key, name or "(unnamed)", members))
    return k


# ------------------------------------------------------------------- 3. naming

def _distinguishing(conn, cluster_id, limit):
    """The sensors on which this group is furthest from everyone else."""
    row = db.one(conn, "SELECT centroid, features FROM audience_clusters WHERE id = %s",
                 (cluster_id,))
    if not row:
        return []
    centroid, names = row
    others = db.all_rows(conn, "SELECT centroid FROM audience_clusters WHERE id <> %s",
                         (cluster_id,))
    out = []
    for f in (names or []):
        mine = centroid.get(f, 0.0)
        rest = [c.get(f, 0.0) for c, in others] if others else []
        gap = mine - (sum(rest) / len(rest) if rest else 0.0)
        out.append((abs(gap), f, gap))
    out.sort(reverse=True)
    return [(f, gap) for _a, f, gap in out[:limit]]


def _exchanges(conn, cluster_id, limit, chars):
    """A few real segments involving this group's members, as evidence for a name."""
    rows = db.all_rows(
        conn,
        "SELECT sg.text FROM segments sg "
        "JOIN segment_events se ON se.segment_id = sg.id "
        "JOIN event_entities ee ON ee.event_id = se.event_id AND ee.role = 'sender' "
        "JOIN entity_style st ON st.entity_id = ee.entity_id "
        "WHERE st.cluster_id = %s GROUP BY sg.id, sg.text "
        "ORDER BY sg.period_end DESC LIMIT %s", (cluster_id, limit))
    return [_norm(t)[:chars] for (t,) in rows]


def run_name(cfg, conn):
    """Ask the model to name groups it did not form.

    Only the ones without a name. Asked again every day it would word the same group
    differently, and each wording is a new audience to everything downstream.
    """
    rows = db.all_rows(conn, "SELECT id, key, members FROM audience_clusters "
                             "WHERE name IS NULL ORDER BY key")
    if not rows:
        print("audience name: every group already has one")
        return 0
    my_name = cfg.get("my_name") or "ME"
    blocks = []
    for n, (cluster_id, key, members) in enumerate(rows, 1):
        gaps = _distinguishing(conn, cluster_id,
                               int(cfg["audience_name_sensors"]))
        lines = ["Group %d — %d people" % (n, members),
                 "  sets it apart: " + ", ".join(
                     "%s %s than the rest" % (f, "higher" if g > 0 else "lower")
                     for f, g in gaps)]
        for text in _exchanges(conn, cluster_id,
                               int(cfg["audience_name_exchanges"]),
                               int(cfg["audience_name_chars"])):
            lines.append("  exchange: " + text)
        blocks.append("\n".join(lines))

    prompt = (NAME_PROMPT.replace("{ME}", my_name)
                         .replace("{GROUPS}", "\n\n".join(blocks)))

    def mock():
        return json.dumps({"names": [{"group": i, "name": "group %d" % i}
                                     for i in range(1, len(rows) + 1)]})

    data = llm.json_object(cfg, prompt, NAME_SCHEMA, tag="audience_names",
                           system=SYSTEM_JSON, mock=mock)
    named, used = 0, {name for (name,) in db.all_rows(
        conn, "SELECT name FROM audience_clusters WHERE name IS NOT NULL")}
    if data:
        for item in (data.get("names") or []):
            if not isinstance(item, dict):
                continue
            try:
                index = int(item.get("group")) - 1
            except (TypeError, ValueError):
                continue
            if not 0 <= index < len(rows):
                continue
            cluster_id, key, _m = rows[index]
            wanted = name = slug(item.get("name"), key)
            n = 1
            while name in used:
                n += 1
                name = "%s_%d" % (wanted, n)
            used.add(name)
            with conn.cursor() as cur:
                cur.execute("UPDATE audience_clusters SET name = %s, updated_at = now() "
                            "WHERE id = %s", (name, cluster_id))
            named += 1
    print("audience name: named %d of %d group(s)" % (named, len(rows)))
    return named


# ------------------------------------------------------- 4. back onto the people

def run_apply(cfg, conn):
    """Write each group's name onto its members, leaving my own labels alone."""
    with conn.cursor() as cur:
        cur.execute(
            "UPDATE entities e SET audience = COALESCE(ac.name, ac.key) "
            "FROM entity_style st JOIN audience_clusters ac ON ac.id = st.cluster_id "
            "WHERE e.id = st.entity_id AND NOT e.audience_locked "
            "  AND e.audience IS DISTINCT FROM COALESCE(ac.name, ac.key)")
        moved = cur.rowcount
    locked = db.scalar(conn, "SELECT count(*) FROM entities WHERE audience_locked") or 0
    counts = db.all_rows(
        conn, "SELECT audience, count(*) FROM entities "
              "WHERE audience IS NOT NULL AND audience <> 'unlabeled' AND NOT is_me "
              "GROUP BY 1 ORDER BY 2 DESC")
    print("audience apply: %d correspondent(s) moved; %d you set by hand were left "
          "alone" % (moved, locked))
    for audience, n in counts:
        print("  %-20s %d" % (audience, n))

    path = work_path(cfg, "audiences.md")
    path.write_text(
        "# Audiences — clustered from how %s writes\n\n_generated %s. Nobody chose "
        "these groups or how many there are; they were fitted from message length, "
        "reply speed, hour of day, punctuation and who opens the conversation. Names "
        "were given to groups that already existed._\n\n%s\n"
        % (cfg.get("my_name") or "me", datetime.now().strftime("%Y-%m-%d %H:%M"),
           "\n".join("- **%s** — %d correspondent(s)" % (a, n) for a, n in counts)),
        encoding="utf-8")
    db.set_state(conn, STATE_KEY, {
        "at": datetime.now().isoformat(timespec="seconds"), "moved": moved})
    return moved


def build(cfg, conn):
    """Measure, group, name, apply."""
    if not run_style(cfg, conn):
        return None
    if run_cluster(cfg, conn) is None:
        return None
    run_name(cfg, conn)
    return run_apply(cfg, conn)


def pass_for_daemon(cfg, conn):
    log(cfg, "audiences: clustering correspondents by how I write to them")
    build(cfg, conn)


def show(cfg, conn):
    """The groups, what sets each apart, and who is in them."""
    rows = db.all_rows(
        conn, "SELECT id, key, name, members, silhouette FROM audience_clusters "
              "ORDER BY members DESC")
    if not rows:
        print("no groups yet. Run the audiences pass from the page")
        return
    for cluster_id, key, name, members, silhouette in rows:
        print("\n%s  (%s, %d member(s), silhouette %.3f)"
              % (name or "(unnamed)", key, members, silhouette or 0))
        for f, gap in _distinguishing(conn, cluster_id, 5):
            print("   %-22s %+.2f vs the rest" % (f, gap))
        who = db.all_rows(
            conn, "SELECT e.display_name, st.my_messages FROM entity_style st "
                  "JOIN entities e ON e.id = st.entity_id "
                  "WHERE st.cluster_id = %s ORDER BY st.my_messages DESC LIMIT 6",
            (cluster_id,))
        print("   e.g. " + ", ".join("%s (%d)" % (n or "?", m) for n, m in who))
