"""Layer 9: learn how I write, from my own conversations.

Three steps, all local, all resumable:

  map        one model call per segment -> observations about how I behave, each one
             carrying quotes. An observation whose quote is not **verbatim** in my own
             messages is thrown away: that single check is what keeps the persona from
             drifting into flattery or invention.
  reduce     merge observations that say the same thing, across conversations. The
             model only groups; the counts are computed from the groups, because a
             model cannot count.
  synthesize write one persona module per audience, plus a core one, from the patterns
             that appeared often enough to be real.

Segments come from `segment.py`, which treats a mail thread and a chat the same way,
so the persona is learned from both sources at once.
"""
import json
import random
import re
from datetime import datetime, timedelta, timezone

from . import db, llm, segment
from .config import log, progress, work_path

# The one hand-picked vocabulary left in the project, and it is deliberate. Everywhere
# else a list like this was removed: prefs derives its kinds in run_vocabulary, and
# audiences.py clusters people instead of sorting them into seven words. These six stay
# because they are not buckets for an answer, they are instructions about what to
# notice, and the enumeration in MAP_PROMPT is most of what makes a 4B model look at
# punctuation, then at timing, then at how I handle conflict, instead of returning
# "communicates clearly" once. Asked the open question, a small model gives one vague
# theme; asked these six, it gives six specific ones.
#
# If this is ever revisited, the move is not to delete the list but to derive it: one
# open-ended pass, cluster the category names that recur, then feed *that* vocabulary
# back as the steer. Measure the observations before and after on real conversations
# first, because the steering is the part that is easy to lose by accident.
CATEGORIES = ["communication_style", "decision_making", "opinions_values",
              "relationship_behavior", "interests", "habits"]

STATE_KEY = "persona"
MAX_REDUCE_ROUNDS = 5

SYSTEM_JSON = ("You are a careful analyst of how one person communicates. "
               "You output only valid JSON, with no commentary.")
SYSTEM_WRITER = "You are a precise technical writer."

MAP_PROMPT = """You are studying one conversation to learn how a specific person,
labeled ME, communicates, thinks and behaves. Everyone else is anonymized.

ME is {MY_NAME}. The other participants are {AUDIENCE}.

Conversation:
---
{TRANSCRIPT}
---

Write down what this conversation shows about ME, and nothing else. Up to {MAX}
observations, fewer is better.

Categories, use these names exactly:
- communication_style: tone, length, language mixing, punctuation, greetings, how ME
  opens, closes, interrupts, apologizes or jokes.
- decision_making: how ME decides, delays, delegates, commits, or changes their mind.
- opinions_values: what ME argues for or against, and what they treat as non-negotiable.
- relationship_behavior: how ME treats this person; warmth, deference, bluntness,
  chasing, conflict.
- interests: subjects ME returns to by choice.
- habits: recurring behaviour, timing, rituals, repeated phrases.

Rules that matter more than coverage:
- Every observation needs 1-3 quotes, copied **exactly** from lines starting with ME.
  Not paraphrased, not tidied, not translated. An observation without an exact quote
  will be discarded.
- Describe only what this conversation shows. No psychology, no praise, no advice.
- If the conversation shows nothing about ME, return an empty list.

JSON shape:
{"observations": [{"category": "<one of the names above>",
                    "pattern": "one specific sentence about ME",
                    "evidence": ["exact quote from a ME line"]}]}"""

MAP_SCHEMA = {
    "type": "object",
    "properties": {
        "observations": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "category": {"type": "string", "enum": CATEGORIES},
                    "pattern": {"type": "string"},
                    "evidence": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["category", "pattern", "evidence"],
            },
        },
    },
    "required": ["observations"],
}

REDUCE_PROMPT = """Below are observations about one person (ME) in the category
"{CATEGORY}", drawn from many separate conversations. Each has an id.

{ITEMS}

Group the ids that describe the same underlying pattern. Write each group's pattern as
one specific sentence about ME, in the plainest words that still carry the detail.

- Every id goes in exactly one group.
- Do not merge two patterns that differ in a way that would change how someone writes
  a message as ME.
- Keep the specifics (actual phrases, languages, habits). "Communicates clearly" is
  useless; "opens with 'bhai' and states the ask in the first line" is not.

JSON shape:
{"groups": [{"pattern": "one sentence about ME", "ids": [1, 2, 3]}]}"""

REDUCE_SCHEMA = {
    "type": "object",
    "properties": {
        "groups": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string"},
                    "ids": {"type": "array", "items": {"type": "integer"}},
                },
                "required": ["pattern", "ids"],
            },
        },
    },
    "required": ["groups"],
}

SYNTH_PROMPT = """You are writing a persona file: the system prompt for an agent that
drafts messages as {MY_NAME}{FOR}.

Below are patterns observed in their real conversations, with a count of how many
separate conversations showed each one, and real quotes.

{PATTERNS}

Write the persona in Markdown, addressed to the agent as "You".

- Start with a short paragraph: who this person is on the page, in their own register.
- Then one section per category that has material, using the category's plain name as
  the heading.
- Under each, state the behaviour, then give 2-4 of the real quotes as a bulleted list.
  Quotes must be copied exactly from the evidence above.
- Prefer the patterns with higher counts. Ignore anything you cannot support.
- No praise, no psychology, no advice about how to be better. This is a description.
- End with a short "Do not" list of things that would read as not-them, only where the
  patterns above justify it."""


def _norm(text):
    return re.sub(r"\s+", " ", (text or "")).strip().lower()


def validate(data, quotes, max_obs):
    """Keep only observations evidenced by a verbatim quote from my own messages."""
    kept, dropped = [], []
    for item in (data.get("observations") or []):
        if not isinstance(item, dict):
            continue
        category = (item.get("category") or "").strip()
        pattern = (item.get("pattern") or "").strip()
        if category not in CATEGORIES or len(pattern) < 10:
            dropped.append("category or pattern unusable")
            continue
        evidence = [q for q in (item.get("evidence") or [])
                    if isinstance(q, str) and _norm(q)
                    and any(_norm(q) in line for line in quotes)]
        if not evidence:
            dropped.append("no quote appears verbatim in my messages")
            continue
        kept.append({"category": category, "pattern": pattern,
                     "evidence": evidence[:3]})
        if len(kept) >= max_obs:
            break
    return kept, dropped


def _mock_map(text):
    quote = ""
    for line in (text or "").splitlines():
        head, sep, body = line.partition(": ")
        if sep and head.endswith("| ME") and body.strip():
            quote = body.strip()
            break
    return json.dumps({"observations": [
        {"category": "communication_style",
         "pattern": "ME writes short, direct lines and gets to the ask immediately.",
         "evidence": [quote]}]})


def sample(cfg, conn, limit):
    """Pick which unmapped segments to spend model time on.

    Balanced across audiences and biased toward recent conversations, because a
    persona built from one loud chat is a persona of that chat. Deterministic: the
    same database and seed pick the same segments.
    """
    per_audience = int(cfg["persona_per_audience"])
    recent_weight = float(cfg["persona_recent_weight"])
    cutoff = (datetime.now(timezone.utc)
              - timedelta(days=365 * int(cfg["persona_recent_years"])))
    rng = random.Random(int(cfg["persona_seed"]))

    audiences = [a for (a,) in db.all_rows(
        conn, "SELECT DISTINCT audience FROM segments WHERE NOT mapped "
              "ORDER BY audience") if a not in segment.NOT_FOR_PERSONA]
    picks = []
    for audience in audiences:
        already = db.scalar(conn, "SELECT count(*) FROM segments "
                                  "WHERE audience = %s AND mapped", (audience,)) or 0
        room = per_audience - already
        if room <= 0:
            continue
        rows = db.all_rows(
            conn, "SELECT id, period_end FROM segments "
                  "WHERE audience = %s AND NOT mapped ORDER BY id", (audience,))
        weighted = []
        for segment_id, period_end in rows:
            weight = recent_weight if period_end >= cutoff else 1.0
            weighted.append((rng.random() / weight, segment_id))
        weighted.sort()
        picks.append([segment_id for _w, segment_id in weighted[:room]])

    # Round-robin, so a small audience is not starved by a large one.
    out = []
    while picks and len(out) < limit:
        for bucket in list(picks):
            if not bucket:
                picks.remove(bucket)
                continue
            out.append(bucket.pop(0))
            if len(out) >= limit:
                break
    return out[:limit]


def run_map(cfg, conn, limit=None):
    limit = int(limit if limit is not None else cfg["persona_map_limit"])
    ids = sample(cfg, conn, limit)
    if not ids:
        print("persona map: no unmapped segments with an audience")
        return 0
    my_name = cfg.get("my_name") or "ME"
    max_obs = int(cfg["persona_max_observations_per_segment"])
    kept_total = dropped_total = done = 0

    for segment_id in ids:
        row = db.one(conn, "SELECT audience, text FROM segments WHERE id = %s",
                     (segment_id,))
        if not row:
            continue
        audience, text = row
        prompt = (MAP_PROMPT.replace("{MY_NAME}", my_name)
                            .replace("{AUDIENCE}", audience.replace("_", " "))
                            .replace("{MAX}", str(max_obs))
                            .replace("{TRANSCRIPT}", text))
        data = llm.json_object(cfg, prompt, MAP_SCHEMA,
                               tag="map_%d" % segment_id, system=SYSTEM_JSON,
                               mock=lambda t=text: _mock_map(t))
        if data is None:
            print("  segment %d: no usable JSON; leaving it unmapped" % segment_id)
            continue
        kept, dropped = validate(data, segment.my_quotes(text), max_obs)
        with conn.cursor() as cur:
            for item in kept:
                cur.execute(
                    "INSERT INTO persona_observations "
                    "    (segment_id, category, pattern, evidence, audience) "
                    "VALUES (%s, %s, %s, %s, %s) ON CONFLICT DO NOTHING",
                    (segment_id, item["category"], item["pattern"],
                     json.dumps(item["evidence"]), audience))
            cur.execute("UPDATE segments SET mapped = TRUE, dropped = %s WHERE id = %s",
                        (len(dropped), segment_id))
        kept_total += len(kept)
        dropped_total += len(dropped)
        done += 1
        progress("  mapped %d/%d segment(s)" % (done, len(ids)))

    left = db.scalar(conn, "SELECT count(*) FROM segments WHERE NOT mapped "
                           "AND NOT (audience = ANY(%s))",
                     (list(segment.NOT_FOR_PERSONA),))
    print("\npersona map: %d segment(s) -> %d observation(s) kept, %d dropped for "
          "lacking a verbatim quote; %d segment(s) still unmapped"
          % (done, kept_total, dropped_total, left or 0))
    return done


def _reduce_round(cfg, category, items):
    """One merge pass. items: [(id, pattern, audiences, evidence)] -> merged groups."""
    listing = "\n".join(
        "%d. %s\n   audiences: %s\n   evidence: %s"
        % (i, pattern, ", ".join(sorted(set(audiences))) or "-",
           " | ".join(evidence[:2]))
        for i, pattern, audiences, evidence in items)
    prompt = (REDUCE_PROMPT.replace("{CATEGORY}", category)
                           .replace("{ITEMS}", listing))

    def mock():
        return json.dumps({"groups": [{"pattern": items[0][1],
                                       "ids": [i for i, _p, _a, _e in items]}]})

    data = llm.json_object(cfg, prompt, REDUCE_SCHEMA,
                           tag="reduce_%s" % category, system=SYSTEM_JSON, mock=mock)
    if not data:
        return None
    by_id = {i: (pattern, audiences, evidence)
             for i, pattern, audiences, evidence in items}
    out, claimed = [], set()
    for group in (data.get("groups") or []):
        if not isinstance(group, dict):
            continue
        pattern = (group.get("pattern") or "").strip()
        ids = [i for i in (group.get("ids") or [])
               if isinstance(i, int) and i in by_id and i not in claimed]
        if not pattern or not ids:
            continue
        claimed.update(ids)
        audiences, evidence = [], []
        for i in ids:
            audiences += by_id[i][1]
            evidence += by_id[i][2]
        out.append((pattern, audiences, evidence, ids))
    # An id the model forgot keeps its own pattern rather than vanishing.
    for i, pattern, audiences, evidence in items:
        if i not in claimed:
            out.append((pattern, audiences, evidence, [i]))
    return out


def run_reduce(cfg, conn):
    """Merge observations into patterns, one category at a time."""
    batch_size = int(cfg["persona_reduce_batch"])
    written = 0
    for category in CATEGORIES:
        rows = db.all_rows(
            conn, "SELECT id, pattern, audience, evidence FROM persona_observations "
                  "WHERE category = %s ORDER BY id", (category,))
        if not rows:
            continue
        # (local id, pattern, audiences, evidence, source observation count)
        items = [(n + 1, pattern, [audience], list(evidence or []))
                 for n, (_oid, pattern, audience, evidence) in enumerate(rows)]
        counts = {n + 1: 1 for n in range(len(rows))}

        for _round in range(MAX_REDUCE_ROUNDS):
            merged_all, next_id = [], 1
            for start in range(0, len(items), batch_size):
                batch = items[start:start + batch_size]
                merged = _reduce_round(cfg, category, batch)
                if merged is None:
                    print("  %s: the model gave nothing usable; keeping this round"
                          % category)
                    merged = [(p, a, e, [i]) for i, p, a, e in batch]
                for pattern, audiences, evidence, ids in merged:
                    merged_all.append((next_id, pattern, audiences, evidence,
                                       sum(counts.get(i, 1) for i in ids)))
                    next_id += 1
            nothing_merged = len(merged_all) == len(items)
            single_batch = len(items) <= batch_size
            items = [(i, p, a, e) for i, p, a, e, _c in merged_all]
            counts = {i: c for i, _p, _a, _e, c in merged_all}
            # Converged only once a pass that saw everything at once merged nothing.
            if nothing_merged and single_batch:
                break

        with conn.cursor() as cur:
            cur.execute("DELETE FROM persona_patterns WHERE category = %s", (category,))
            for i, pattern, audiences, evidence in items:
                cur.execute(
                    "INSERT INTO persona_patterns "
                    "    (category, pattern, count, audiences, evidence) "
                    "VALUES (%s, %s, %s, %s, %s) "
                    "ON CONFLICT (category, md5(pattern)) DO UPDATE "
                    "SET count = EXCLUDED.count, audiences = EXCLUDED.audiences, "
                    "    evidence = EXCLUDED.evidence, updated_at = now()",
                    (category, pattern, counts.get(i, 1),
                     sorted(set(audiences)), json.dumps(evidence[:6])))
                written += 1
        print("  %s: %d pattern(s)" % (category, len(items)))
    print("persona reduce: %d pattern(s) across %d category(ies)"
          % (written, len(CATEGORIES)))
    return written


def _pattern_block(cfg, conn, audience=None):
    """The patterns worth writing about, strongest first, grouped by category."""
    top = int(cfg["persona_top_patterns_per_category"])
    min_count = int(cfg["persona_min_count"])
    blocks, strong = [], 0
    for category in CATEGORIES:
        if audience:
            rows = db.all_rows(
                conn, "SELECT pattern, count, evidence FROM persona_patterns "
                      "WHERE category = %s AND %s = ANY(audiences) "
                      "ORDER BY count DESC, id LIMIT %s", (category, audience, top))
        else:
            rows = db.all_rows(
                conn, "SELECT pattern, count, evidence FROM persona_patterns "
                      "WHERE category = %s AND count >= %s "
                      "ORDER BY count DESC, id LIMIT %s", (category, min_count, top))
        if not rows:
            continue
        lines = ["## " + category]
        for pattern, count, evidence in rows:
            quotes = " | ".join('"%s"' % q for q in (evidence or [])[:4])
            lines.append("- (%d conversation(s)) %s\n  quotes: %s"
                         % (count, pattern, quotes or "-"))
            strong += 1 if count >= min_count else 0
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks), strong


def run_synthesize(cfg, conn):
    """Write the core module and one per audience, into persona_modules and a file."""
    my_name = cfg.get("my_name") or "ME"
    core, strong = _pattern_block(cfg, conn)
    if not core:
        print("persona synthesize: no patterns yet; run map and reduce first")
        return None

    written = []
    audiences = [a for (a,) in db.all_rows(
        conn, "SELECT DISTINCT unnest(audiences) FROM persona_patterns ORDER BY 1")
        if a not in segment.NOT_FOR_PERSONA]

    for audience in [None] + audiences:
        patterns, _n = _pattern_block(cfg, conn, audience)
        if not patterns:
            continue
        prompt = (SYNTH_PROMPT
                  .replace("{MY_NAME}", my_name)
                  .replace("{FOR}", "" if audience is None
                           else " when writing to %s" % audience.replace("_", " "))
                  .replace("{PATTERNS}", patterns))
        name = audience or "core"
        content = llm.strip_think(llm.chat(
            cfg, SYSTEM_WRITER, prompt, num_ctx=int(cfg["ask_num_ctx"]),
            mock=lambda n=name: "# Persona (%s)\n\nmock persona module." % n)).strip()
        if not content:
            continue
        with conn.cursor() as cur:
            cur.execute(
                "INSERT INTO persona_modules (audience, content) VALUES (%s, %s) "
                "ON CONFLICT (audience) DO UPDATE "
                "SET content = EXCLUDED.content, updated_at = now()", (name, content))
        written.append(name)
        progress("  wrote the %s module" % name)

    path = work_path(cfg, "persona_draft.md")
    rows = db.all_rows(conn, "SELECT audience, content FROM persona_modules "
                             "ORDER BY (audience <> 'core'), audience")
    path.write_text(
        "# Persona — %s\n\n_generated %s from %d pattern(s). Edit by hand before "
        "trusting it._\n\n%s\n"
        % (my_name, datetime.now().strftime("%Y-%m-%d %H:%M"), strong,
           "\n\n---\n\n".join("## %s\n\n%s" % (a, c) for a, c in rows)),
        encoding="utf-8")

    db.set_state(conn, STATE_KEY, {
        "observations": db.scalar(conn, "SELECT count(*) FROM persona_observations"),
        "at": datetime.now(timezone.utc).isoformat(timespec="seconds")})
    print("\npersona: wrote %d module(s) (%s) -> %s"
          % (len(written), ", ".join(written), path))
    return written


def build(cfg, conn, limit=None):
    """Segment, map what is due, and re-synthesize once mapping has caught up."""
    segment.run(cfg, conn)
    mapped = run_map(cfg, conn, limit)

    # What is still due, not what is unmapped: past `persona_per_audience` a segment
    # is never read, and waiting for those meant the persona was never written. A pass
    # that got nowhere does not hold it up either.
    backlog = len(sample(cfg, conn, int(cfg["persona_map_limit"]))) if mapped else 0
    observations = db.scalar(conn, "SELECT count(*) FROM persona_observations") or 0
    state = db.get_state(conn, STATE_KEY, {}) or {}
    if not observations:
        print("persona: nothing observed yet")
        return None
    if backlog:
        print("persona: at least %d segment(s) still to map; not rewriting the persona yet"
              % backlog)
        return None
    if observations == state.get("observations"):
        print("persona: no new observations since the last rewrite")
        return None
    run_reduce(cfg, conn)
    return run_synthesize(cfg, conn)


def pass_for_daemon(cfg, conn):
    log(cfg, "persona: segmenting and mapping")
    build(cfg, conn)


def patterns(cfg, conn, category=None):
    """Every merged pattern with its count, including the weak ones."""
    rows = db.all_rows(
        conn, "SELECT category, count, array_to_string(audiences, ','), pattern "
              "FROM persona_patterns WHERE %s IS NULL OR category = %s "
              "ORDER BY category, count DESC, id", (category, category))
    if not rows:
        print("no patterns yet. Run: python -m agent persona build")
        return
    min_count = int(cfg["persona_min_count"])
    for cat, count, audiences, pattern in rows:
        print("%-22s %3d %-1s %-26s %s"
              % (cat, count, " " if count >= min_count else "~", audiences[:26],
                 pattern[:80]))
    print("\n~ = below persona_min_count (%d), so it is left out of the persona"
          % min_count)


def show(cfg, conn, audience=None):
    rows = db.all_rows(
        conn, "SELECT audience, content, updated_at FROM persona_modules "
              "WHERE %s IS NULL OR audience = %s "
              "ORDER BY (audience <> 'core'), audience", (audience, audience))
    if not rows:
        print("no persona module yet. Run: python -m agent persona build")
        return
    for name, content, updated in rows:
        print("=" * 72)
        print("# %s   (updated %s)" % (name, updated.strftime("%Y-%m-%d %H:%M")))
        print("=" * 72)
        print(content.strip() + "\n")
