"""Layer 11: what is worth telling me about, learned rather than declared.

Nothing in this file says what makes a message important. There is no keyword list, no
VIP sender, no score cut-off typed in by hand. What this layer contains is a pipeline
and a set of sensors; the judgment lives entirely in data that the agent derives from
my own archive and from what I do next.

The split is deliberate, and it is the whole design:

  platform (this file)     measuring things. How many times has this sender written
                           before, how deep is the thread, what hour did it arrive. A
                           sensor states a quantity and takes no view of it.
  intelligence (the data)  which of those quantities matter, how much each one weighs,
                           what separates mail I act on from mail I ignore, and where
                           the line falls. All of it fitted or written from my history,
                           stored in attention_weights and attention_profile, and
                           replaced as that history grows.

Five steps, in the only order that works:

  features   one row per message, measured from the state of the archive *before* it
             arrived, so nothing leaks from the outcome back into the prediction.
  profile    the model reads messages I acted on beside messages I ignored and writes
             what separates them, in its own words, with quotes. That text becomes the
             only standard anything downstream is allowed to apply.
  judge      one model call per candidate: how closely does this match the profile?
             The answer is stored as just another feature, so the fit decides how much
             my own model's opinion is worth next to the behavioural signals.
  train      a logistic fit over every label available: attention I paid in the past,
             and the verdicts I give in the queue, which outrank it. The cut-off is
             chosen by F1 on a held-out split, not by me.
  escalate   score what has not been seen, queue what clears the learned cut-off.

The label the fit learns from is my own act of attention — a reply, or a star. That is
a record of what I did, not an opinion about what deserves doing, and once I start
answering the queue my verdicts take over from it.
"""
import hashlib
import json
import math
import operator
import random
import re
from datetime import datetime, timedelta, timezone

from . import db, llm
from .config import log, progress, work_path

STATE_KEY = "attention"
PROFILE_KEY = "engagement"
WEIGHTS_KEY = "attention"

SYSTEM_JSON = ("You are a careful analyst of one person's mailbox. You output only "
               "valid JSON, with no commentary.")
SYSTEM_WRITER = "You are a precise technical writer."

# The model is given a standard derived from behaviour and asked to apply that standard
# and no other. It is never told what importance is.
PROFILE_PROMPT = """Two sets of messages from one person's mailbox. {ME} acted on the
first set: replied to them, or starred them. {ME} did not act on the second set.

Acted on:
---
{ENGAGED}
---

Did not act on:
---
{IGNORED}
---

Describe what separates the first set from the second: {ME}'s own revealed standard for
what gets their attention.

- Describe only what these examples show. Do not import any general notion of what is
  urgent or important. If these examples contradict such a notion, follow the examples.
- Be specific about senders, subjects, asks and shapes of message. Quote exactly from
  the material above.
- Where the two sets do not differ on something, say nothing about it.
- No advice, no praise, no psychology. This is a description of a pattern."""

JUDGE_PROMPT = """Below is a description of what {ME} has historically acted on, derived
from their own behaviour, followed by one new message.

What {ME} acts on:
---
{PROFILE}
---

Message:
Date: {DATE}
From: {FROM}
{SUBJECT}
---
{TEXT}
---

Judge one thing only: how closely does this message match the description above?

- The description is the only standard. Do not apply your own idea of what is urgent,
  important or deserving of attention.
- `match` is a number from 0 to 1.
- Quote exactly the lines from the message that decided it, copied verbatim. A judgment
  whose quotes are not in the message will be thrown away.
- If the message matches nothing in the description, return a low number and say so.

JSON shape:
{"match": 0.0, "because": "one sentence, referring only to the description above",
  "evidence": ["exact quote from the message"]}"""

JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "match": {"type": "number"},
        "because": {"type": "string"},
        "evidence": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["match", "because", "evidence"],
}


def _norm(text):
    return re.sub(r"\s+", " ", (text or "")).strip()


def sigmoid(z):
    if z < -60:
        return 0.0
    if z > 60:
        return 1.0
    return 1.0 / (1.0 + math.exp(-z))


# ------------------------------------------------------------------ 1. sensors

def _audience_labels(conn):
    """Whatever audience labels exist in the archive. Not a list I chose."""
    return [a for (a,) in db.all_rows(
        conn, "SELECT DISTINCT audience FROM entities "
              "WHERE audience IS NOT NULL AND audience <> '' ORDER BY 1")]


def _kinds(conn):
    return [k for (k,) in db.all_rows(
        conn, "SELECT DISTINCT kind FROM events ORDER BY 1")]


def _sources(conn):
    """Whatever sources are in the archive. Not a list I chose."""
    return [k for (k,) in db.all_rows(
        conn, "SELECT DISTINCT source FROM events ORDER BY 1")]


def _event_stream(conn):
    """Every event oldest first, every source, with what the sensors need.

    Source-agnostic on purpose: a chat message and a mail both arrive here, and the
    sensors below measure whatever each one happens to have. Which differences between
    sources matter is not stated anywhere — a source indicator goes into the feature
    vector and the fit works it out.
    """
    return db.all_rows(
        conn,
        "SELECT ev.id, ev.ts, ev.source, ev.thread_id, ev.sender, ev.recipients, "
        "       ev.subject, length(ev.text), ev.kind, ev.from_me, ev.raw, ev.text, "
        "       (SELECT e.audience FROM event_entities ee "
        "        JOIN entities e ON e.id = ee.entity_id "
        "        WHERE ee.event_id = ev.id AND ee.role = 'sender' "
        "          AND NOT e.is_me LIMIT 1) "
        "FROM events ev ORDER BY ev.ts, ev.id")


def _store(conn, batch):
    """Write the measurements that moved, which on most passes is almost none.

    batch: {event_id: (source, features, replied, starred, opened, engaged)}
    """
    had = {row[0]: row[1:] for row in db.all_rows(
        conn, "SELECT event_id, source, features, replied, starred, opened, engaged "
              "FROM attention_features WHERE event_id = ANY(%s)", (list(batch),))}
    moved = []
    for eid, new in batch.items():
        old = had.get(eid)
        # The judge keeps its own features in the same row; only these are compared.
        if old and (old[0],) + old[2:] == (new[0],) + new[2:] \
                and new[1].items() <= (old[1] or {}).items():
            continue
        moved.append((eid, new[0], json.dumps(new[1])) + new[2:])
    if moved:
        with conn.cursor() as cur:
            cur.executemany(
                "INSERT INTO attention_features "
                "    (event_id, source, features, replied, starred, opened, engaged) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s) "
                "ON CONFLICT (event_id) DO UPDATE SET "
                "    source = EXCLUDED.source, "
                "    features = attention_features.features || EXCLUDED.features, "
                "    replied = EXCLUDED.replied, starred = EXCLUDED.starred, "
                "    opened = EXCLUDED.opened, engaged = EXCLUDED.engaged", moved)
    return len(moved)


def run_features(cfg, conn):
    """Measure every message against the archive as it stood when it arrived.

    One streaming pass in timestamp order, carrying per-sender and per-thread state
    forward, so a sensor can never see its own outcome. Cheap, no model, and recomputed
    whole each pass so late labels and new audience labels are picked up. Only what
    came out different is written.
    """
    audiences = _audience_labels(conn)
    kinds = _kinds(conn)
    sources = _sources(conn)
    rows = _event_stream(conn)
    if not rows:
        print("attention features: nothing ingested yet")
        return 0

    # A reply is a message of mine that lands later in the same conversation. Collected
    # first because the stream reaches a message before it reaches the answer to it.
    my_replies = {}
    for eid, ts, _src, thread, _s, _r, _sub, _len, _k, from_me, _raw, _t, _aud in rows:
        if from_me and thread:
            my_replies.setdefault(thread, []).append(ts)

    senders, threads = {}, {}
    written, moved, names, batch = 0, 0, set(), {}
    for (eid, ts, source, thread, sender, recipients, subject, text_len, kind,
         from_me, raw, text, audience) in rows:
        raw = raw or {}
        labels = set(raw.get("labels") or [])
        sender = sender or ""
        thread = thread or ""
        state = senders.setdefault(sender, {
            "messages": 0, "replied": 0, "latencies": [], "last_ts": None})
        tstate = threads.setdefault(thread, {
            "messages": 0, "mine": 0, "waiting": None, "waiting_sender": None})

        if from_me:
            # Credit the answer to whoever I was answering, and to no one else.
            pending, who = tstate["waiting"], tstate["waiting_sender"]
            if pending is not None and who in senders:
                senders[who]["replied"] += 1
                senders[who]["latencies"].append(
                    max(0.0, (ts - pending).total_seconds() / 3600.0))
            tstate["waiting"] = None
            tstate["waiting_sender"] = None
            tstate["mine"] += 1
            tstate["messages"] += 1
            continue

        gap_days = ((ts - state["last_ts"]).total_seconds() / 86400.0
                    if state["last_ts"] else None)
        lat = sorted(state["latencies"])
        feats = {
            "sender_prior_messages": math.log1p(state["messages"]),
            "sender_prior_replies": math.log1p(state["replied"]),
            "sender_reply_rate": (state["replied"] / float(state["messages"])
                                  if state["messages"] else 0.0),
            "sender_first_contact": 1.0 if state["messages"] == 0 else 0.0,
            "sender_ever_replied": 1.0 if state["replied"] else 0.0,
            "sender_median_reply_h": (math.log1p(lat[len(lat) // 2])
                                      if lat else 0.0),
            "days_since_sender": math.log1p(gap_days) if gap_days else 0.0,
            "seen_sender_before": 0.0 if gap_days is None else 1.0,
            "thread_prior_messages": math.log1p(tstate["messages"]),
            "thread_prior_mine": math.log1p(tstate["mine"]),
            "i_started_thread": 1.0 if tstate["mine"] and not tstate["waiting"]
                                else 0.0,
            "awaiting_my_reply": 1.0 if tstate["waiting"] else 0.0,
            "recipients": math.log1p(len(recipients or [])),
            "text_len": math.log1p(text_len or 0),
            "subject_len": math.log1p(len(subject or "")),
            "question_marks": math.log1p((text or "").count("?")),
            "hour_sin": math.sin(2 * math.pi * ts.hour / 24.0),
            "hour_cos": math.cos(2 * math.pi * ts.hour / 24.0),
            "weekend": 1.0 if ts.weekday() >= 5 else 0.0,
            # Availability, not content: it lets the fit tell the shapes apart
            # without anyone writing down how sources differ.
            "has_subject": 1.0 if (subject or "").strip() else 0.0,
            "has_recipients": 1.0 if (recipients or []) else 0.0,
            "has_labels": 1.0 if labels else 0.0,
        }
        for k in kinds:
            feats["kind_" + k] = 1.0 if kind == k else 0.0
        for a in audiences:
            feats["aud_" + a] = 1.0 if audience == a else 0.0
        feats["aud_none"] = 0.0 if audience else 1.0
        for src in sources:
            feats["source_" + src] = 1.0 if source == src else 0.0
        names |= set(feats)

        replied = any(t > ts for t in my_replies.get(thread, []))
        # Starring and opening are recorded here only as a convenience for reading
        # the tables; the label uses event_signals, so every source reports in the
        # same way and no source is told what it ought to provide.
        starred = bool(labels & {"STARRED"})
        opened = None if not labels else ("UNREAD" not in labels)
        batch[eid] = (source, feats, replied, starred, opened, replied or starred)
        written += 1
        if len(batch) >= 500:
            moved += _store(conn, batch)
            batch = {}
            progress("  measured %d message(s)" % written)

        state["messages"] += 1
        state["last_ts"] = ts
        tstate["messages"] += 1
        if tstate["waiting"] is None:
            tstate["waiting"] = ts
            tstate["waiting_sender"] = sender
    if batch:
        moved += _store(conn, batch)

    engaged = db.scalar(conn, "SELECT count(*) FROM attention_features WHERE engaged")
    per_source = db.all_rows(
        conn, "SELECT source, count(*), count(*) FILTER (WHERE engaged) "
              "FROM attention_features GROUP BY 1 ORDER BY 1")
    print("\nattention features: %d message(s) measured with %d sensor(s), "
          "%d changed; %d show attention I paid"
          % (written, len(names), moved, engaged or 0))
    for src, total, eng in per_source:
        print("  %-10s %6d measured, %5d acted on (%.1f%%)"
              % (src, total, eng, 100.0 * eng / total if total else 0))
    return written


# ----------------------------------------------------------------- 2. profile

def _sample_examples(cfg, conn, engaged, n):
    """Recent-biased, seeded sample of messages on one side of the outcome."""
    rng = random.Random(int(cfg["attention_seed"]) + (1 if engaged else 0))
    rows = db.all_rows(
        conn,
        "SELECT ev.id, ev.ts, ev.sender, ev.subject, ev.text "
        "FROM attention_features af JOIN events ev ON ev.id = af.event_id "
        "WHERE af.engaged = %s AND length(ev.text) >= %s "
        "ORDER BY ev.ts DESC LIMIT %s",
        (engaged, int(cfg["attention_example_min_chars"]),
         n * int(cfg["attention_sample_pool"])))
    rng.shuffle(rows)
    return rows[:n]


def _render_examples(cfg, rows):
    chars = int(cfg["attention_example_chars"])
    out = []
    for _eid, ts, sender, subject, text in rows:
        out.append("[%s] from %s\nSubject: %s\n%s"
                   % (ts.strftime("%Y-%m-%d"), sender, subject or "(none)",
                      _norm(text)[:chars]))
    return "\n\n".join(out)


def run_profile(cfg, conn):
    """Let the model write the standard, from the two sides of my own behaviour."""
    n = int(cfg["attention_examples_per_side"])
    engaged = _sample_examples(cfg, conn, True, n)
    ignored = _sample_examples(cfg, conn, False, n)
    if len(engaged) < int(cfg["attention_min_examples"]) or \
            len(ignored) < int(cfg["attention_min_examples"]):
        print("attention profile: not enough of both outcomes yet "
              "(%d acted on, %d ignored); run features after more mail"
              % (len(engaged), len(ignored)))
        return None

    my_name = cfg.get("my_name") or "ME"
    prompt = (PROFILE_PROMPT
              .replace("{ME}", my_name)
              .replace("{ENGAGED}", _render_examples(cfg, engaged))
              .replace("{IGNORED}", _render_examples(cfg, ignored)))
    content = llm.strip_think(llm.chat(
        cfg, SYSTEM_WRITER, prompt, num_ctx=int(cfg["ask_num_ctx"]),
        mock=lambda: "Mail from people who have written before and ask a direct "
                     "question.")).strip()
    if not content:
        print("attention profile: the model returned nothing")
        return None

    with conn.cursor() as cur:
        cur.execute(
            "INSERT INTO attention_profile (kind, content, examples) "
            "VALUES (%s, %s, %s) ON CONFLICT (kind) DO UPDATE SET "
            "    content = EXCLUDED.content, examples = EXCLUDED.examples, "
            "    updated_at = now()",
            (PROFILE_KEY, content,
             json.dumps({"engaged": [r[0] for r in engaged],
                         "ignored": [r[0] for r in ignored]})))
    path = work_path(cfg, "attention_profile.md")
    path.write_text(
        "# What gets my attention — derived from %d acted on and %d ignored\n\n"
        "_generated %s. Nothing here was written by hand; it is what the model found "
        "separating the two sets._\n\n%s\n"
        % (len(engaged), len(ignored), datetime.now().strftime("%Y-%m-%d %H:%M"),
           content), encoding="utf-8")
    print("attention profile: written from %d/%d example(s) -> %s"
          % (len(engaged), len(ignored), path))
    return content


def profile_text(conn):
    row = db.one(conn, "SELECT content FROM attention_profile WHERE kind = %s",
                 (PROFILE_KEY,))
    return row[0] if row else None


# ------------------------------------------------------------------- 3. judge

def run_judge(cfg, conn, limit=None):
    """Score candidates against the derived profile. The result is another feature."""
    profile = profile_text(conn)
    if not profile:
        print("attention judge: no profile yet; run profile first")
        return 0
    limit = int(limit if limit is not None else cfg["attention_judge_limit"])
    my_name = cfg.get("my_name") or "ME"
    rows = db.all_rows(
        conn,
        "SELECT ev.id, ev.ts, ev.sender, ev.subject, ev.text "
        "FROM attention_features af JOIN events ev ON ev.id = af.event_id "
        "WHERE af.judged_at IS NULL AND length(ev.text) >= %s "
        # Labelled history first: the fit needs judgments on both outcomes to learn
        # what the judgment is worth. Then the newest unlabelled mail.
        "ORDER BY (af.engaged IS NULL), ev.ts DESC LIMIT %s",
        (int(cfg["attention_example_min_chars"]), limit))
    if not rows:
        print("attention judge: nothing new to judge")
        return 0

    chars = int(cfg["attention_judge_chars"])
    done = kept = 0
    for eid, ts, sender, subject, text in rows:
        prompt = (JUDGE_PROMPT
                  .replace("{ME}", my_name)
                  .replace("{PROFILE}", profile)
                  .replace("{DATE}", ts.strftime("%Y-%m-%d"))
                  .replace("{FROM}", sender or "unknown")
                  .replace("{SUBJECT}", "Subject: %s" % subject if subject else "")
                  .replace("{TEXT}", _norm(text)[:chars]))
        data = llm.json_object(cfg, prompt, JUDGE_SCHEMA, tag="judge_%d" % eid,
                               system=SYSTEM_JSON,
                               mock=lambda: json.dumps(
                                   {"match": 0.5, "because": "mock",
                                    "evidence": [_norm(text)[:60]]}))
        if data is None:
            continue
        hay = _norm(text).lower()
        evidence = [q for q in (data.get("evidence") or [])
                    if isinstance(q, str) and _norm(q) and _norm(q).lower() in hay]
        try:
            match = min(1.0, max(0.0, float(data.get("match"))))
        except (TypeError, ValueError):
            continue
        if not evidence:
            # Same gate as everywhere else: a judgment it cannot quote is not evidence.
            match, because = 0.0, "no quote from the message supported the judgment"
        else:
            because = _norm(data.get("because"))[:400]
            kept += 1
        with conn.cursor() as cur:
            cur.execute(
                "UPDATE attention_features SET "
                "    features = features || %s::jsonb, "
                "    judgment = %s, because = %s, judge_evidence = %s, "
                "    judged_at = now() WHERE event_id = %s",
                (json.dumps({"judgment": match, "has_judgment": 1.0}),
                 match, because, json.dumps(evidence[:3]), eid))
        done += 1
        progress("  judged %d/%d message(s)" % (done, len(rows)))

    left = db.scalar(conn, "SELECT count(*) FROM attention_features "
                           "WHERE judged_at IS NULL") or 0
    print("\nattention judge: %d message(s) judged, %d with a verbatim quote; "
          "%d left" % (done, kept, left))
    return done


# -------------------------------------------- 3a. what each signal turns out to mean

SIGNALS_KEY = "signals"


def run_signal_directions(cfg, conn):
    """Fit a direction for every signal a source has reported. Nothing is assumed.

    The anchor is the one act that is not an opinion: I wrote back. For each signal,
    this measures how the odds of my having written back shift when that signal is
    present, which is a number the archive produces. Trashing, archiving, starring and
    anything a future source invents are all treated identically; whether a signal
    points up or down is the archive's answer, not a rule in this file.
    """
    base_rows = db.one(
        conn, "SELECT count(*), count(*) FILTER (WHERE replied) "
              "FROM attention_features WHERE replied IS NOT NULL")
    total, replied = (base_rows or (0, 0))
    if not total or not replied or replied == total:
        print("attention signals: no anchor to fit against yet")
        return None
    base = replied / float(total)
    base_logit = math.log(base / (1.0 - base))

    rows = db.all_rows(
        conn,
        "SELECT s.signal, count(*), count(*) FILTER (WHERE af.replied) "
        "FROM event_signals s JOIN attention_features af ON af.event_id = s.event_id "
        "GROUP BY 1 ORDER BY 1")
    smoothing = float(cfg["attention_signal_smoothing"])
    directions, seen = {}, {}
    for signal, n, with_reply in rows:
        if n < int(cfg["attention_signal_min_messages"]):
            continue
        rate = (with_reply + smoothing) / (n + 2.0 * smoothing)
        directions[signal] = math.log(rate / (1.0 - rate)) - base_logit
        seen[signal] = n
    if not directions:
        print("attention signals: nothing observed often enough to fit yet")
        return None

    with conn.cursor() as cur:
        cur.execute(
            "INSERT INTO attention_weights (name, weights, bias, metrics, trained_on) "
            "VALUES (%s, %s, %s, %s, %s) ON CONFLICT (name) DO UPDATE SET "
            "    weights = EXCLUDED.weights, bias = EXCLUDED.bias, "
            "    metrics = EXCLUDED.metrics, trained_on = EXCLUDED.trained_on, "
            "    updated_at = now()",
            (SIGNALS_KEY, json.dumps(directions), base_logit, json.dumps(seen), total))
    print("attention signals: %d signal(s) fitted against %d message(s) "
          "(%.1f%% of which I answered)" % (len(directions), total, 100 * base))
    for signal, value in sorted(directions.items(), key=lambda kv: kv[1]):
        print("  %-10s %+6.2f  %s  (%d message(s))"
              % (signal, value, "points away from my attention" if value < 0
                 else "points toward my attention", seen[signal]))
    return directions


def signal_directions(conn):
    row = db.one(conn, "SELECT weights, bias FROM attention_weights WHERE name = %s",
                 (SIGNALS_KEY,))
    return (row[0] or {}, row[1]) if row else ({}, 0.0)


def _observed_label(signals, directions, base_logit):
    """What the signals alone say, before any feature is looked at."""
    return sigmoid(base_logit + sum(directions.get(s, 0.0) for s in signals))


# ------------------------------------------------------------------- 4. train

def event_labels(conn):
    """{event_id: probability} for every event there is any evidence about.

    The one place the label is defined, so every layer that needs to know what my
    behaviour says about something reads the same fitted answer instead of inventing
    its own. See _labels() for the order of precedence.
    """
    directions, base_logit = signal_directions(conn)
    rows = db.all_rows(
        conn,
        "SELECT af.event_id, af.replied, "
        "       CASE e.status WHEN 'right' THEN TRUE WHEN 'wrong' THEN FALSE END, "
        "       COALESCE(array_agg(s.signal) FILTER (WHERE s.signal IS NOT NULL), "
        "                '{}') "
        "FROM attention_features af "
        "LEFT JOIN escalations e ON e.event_id = af.event_id "
        "LEFT JOIN event_signals s ON s.event_id = af.event_id "
        "GROUP BY af.event_id, af.replied, e.status")
    out = {}
    for eid, replied, verdict, signals in rows:
        if verdict is not None:
            out[eid] = 1.0 if verdict else 0.0
        elif replied:
            out[eid] = 1.0
        elif signals:
            out[eid] = _observed_label(signals, directions, base_logit)
        elif replied is not None:
            out[eid] = 0.0
    return out


def _labels(conn):
    """Every label there is, paired with the features it has to be predicted from."""
    labels = event_labels(conn)
    if not labels:
        return []
    rows = db.all_rows(
        conn, "SELECT event_id, features FROM attention_features "
              "WHERE event_id = ANY(%s) ORDER BY event_id", (sorted(labels),))
    return [(feats or {}, labels[eid]) for eid, feats in rows if eid in labels]


def learned_cutoff(conn):
    """The fitted cut-off, or None. The only threshold any layer is allowed to use."""
    row = db.one(conn, "SELECT cutoff FROM attention_weights WHERE name = %s",
                 (WEIGHTS_KEY,))
    return row[0] if row and row[0] is not None else None


# In C from Python 3.12 on, which is most of what makes a large archive quick to fit.
_dot = getattr(math, "sumprod", None) or (lambda a, b: sum(map(operator.mul, a, b)))


def _fit(samples, names, l2, epochs, lr):
    """Plain logistic regression, standardized, L2, full-batch gradient descent.

    `y` is a probability, not a boolean: most labels here are what the fitted signal
    directions imply rather than something I stated outright.
    """
    n = len(samples)
    want = [float(y) for _x, y in samples]
    mean, std, cols = {}, {}, {}
    for k in names:
        col = [float(x.get(k, 0.0)) for x, _y in samples]
        mean[k] = sum(col) / n
        var = sum((v - mean[k]) ** 2 for v in col) / n
        std[k] = math.sqrt(var) if var > 1e-12 else 1.0
        if var > 1e-12:         # one that never varies can carry no weight
            cols[k] = [(v - mean[k]) / std[k] for v in col]
    live, columns = list(cols), list(cols.values())
    rows = list(zip(*columns)) if columns else [()] * n
    w, b = [0.0] * len(live), 0.0
    for _epoch in range(epochs):
        err = [sigmoid(b + _dot(w, row)) - y for row, y in zip(rows, want)]
        b -= lr * sum(err) / n
        w = [wk - lr * (_dot(err, col) / n + l2 * wk) for wk, col in zip(w, columns)]
    fitted = dict(zip(live, w))
    return {k: fitted.get(k, 0.0) for k in names}, b, mean, std


def _score_with(w, b, mean, std, x):
    return sigmoid(b + sum(w[k] * (x.get(k, 0.0) - mean[k]) / std[k] for k in w))


def _best_cutoff(scored):
    """The threshold that maximizes F1 on held-out data. Not a number I picked."""
    best = (0.0, 0.5, 0.0, 0.0)
    for candidate in sorted({round(s, 3) for s, _y in scored} | {0.5}):
        tp = sum(1 for s, y in scored if s >= candidate and y >= 0.5)
        fp = sum(1 for s, y in scored if s >= candidate and y < 0.5)
        fn = sum(1 for s, y in scored if s < candidate and y >= 0.5)
        if not tp:
            continue
        precision = tp / float(tp + fp)
        recall = tp / float(tp + fn)
        f1 = 2 * precision * recall / (precision + recall)
        if f1 > best[0]:
            best = (f1, candidate, precision, recall)
    return best


def run_train(cfg, conn):
    """Fit the weights and choose the cut-off, from labels only."""
    samples = _labels(conn)
    min_labels = int(cfg["attention_min_labels"])
    if len(samples) < min_labels:
        print("attention train: %d label(s), need %d. More mail, or answer the queue."
              % (len(samples), min_labels))
        return None
    positives = sum(1 for _x, y in samples if y >= 0.5)
    if not positives or positives == len(samples):
        print("attention train: every label is the same outcome; nothing to learn yet")
        return None

    settings = [cfg["attention_" + k] for k in ("seed", "holdout", "l2", "epochs", "lr")]
    seen = hashlib.sha256(repr((settings, samples)).encode("utf-8")).hexdigest()
    row = db.one(conn, "SELECT cutoff, metrics->>'seen' FROM attention_weights "
                       "WHERE name = %s", (WEIGHTS_KEY,))
    if row and row[0] is not None and row[1] == seen:
        print("attention train: nothing new since the last fit; cut-off stays %.3f"
              % row[0])
        return row[0]

    names = sorted({k for x, _y in samples for k in x})
    rng = random.Random(int(cfg["attention_seed"]))
    rng.shuffle(samples)
    split = max(1, int(len(samples) * float(cfg["attention_holdout"])))
    test, train = samples[:split], samples[split:]
    if not train:
        print("attention train: not enough labels to hold any out")
        return None

    w, b, mean, std = _fit(train, names, float(cfg["attention_l2"]),
                           int(cfg["attention_epochs"]), float(cfg["attention_lr"]))
    scored = [(_score_with(w, b, mean, std, x), y) for x, y in test]
    f1, cutoff, precision, recall = _best_cutoff(scored)
    base = positives / float(len(samples))

    with conn.cursor() as cur:
        cur.execute(
            "INSERT INTO attention_weights "
            "    (name, weights, bias, center, scale, cutoff, trained_on, metrics) "
            "VALUES (%s, %s, %s, %s, %s, %s, %s, %s) "
            "ON CONFLICT (name) DO UPDATE SET weights = EXCLUDED.weights, "
            "    bias = EXCLUDED.bias, center = EXCLUDED.center, "
            "    scale = EXCLUDED.scale, cutoff = EXCLUDED.cutoff, "
            "    trained_on = EXCLUDED.trained_on, metrics = EXCLUDED.metrics, "
            "    updated_at = now()",
            (WEIGHTS_KEY, json.dumps(w), b, json.dumps(mean), json.dumps(std), cutoff,
             len(train), json.dumps({"f1": f1, "precision": precision,
                                     "recall": recall, "holdout": len(test),
                                     "base_rate": base, "seen": seen})))
    strongest = sorted(w.items(), key=lambda kv: -abs(kv[1]))[:6]
    print("attention train: %d label(s) (%.0f%% positive), cut-off %.3f chosen by F1 "
          "on %d held out\n  F1 %.2f, precision %.2f, recall %.2f"
          % (len(samples), 100 * base, cutoff, len(test), f1, precision, recall))
    print("  the fit leans hardest on: %s"
          % ", ".join("%s %+.2f" % (k, v) for k, v in strongest))
    return cutoff


def weights(conn):
    row = db.one(conn, "SELECT weights, bias, center, scale, cutoff FROM "
                       "attention_weights WHERE name = %s", (WEIGHTS_KEY,))
    if not row:
        return None
    w, b, mean, std, cutoff = row
    return w, b, mean, std, cutoff


# ---------------------------------------------------------------- 5. escalate

def run_escalate(cfg, conn, limit=None):
    """Score what has not been seen and queue what clears the learned cut-off."""
    fitted = weights(conn)
    if not fitted:
        print("attention escalate: nothing trained yet; run train first")
        return 0
    w, b, mean, std, cutoff = fitted
    if cutoff is None:
        print("attention escalate: no cut-off was learned; run train again")
        return 0
    limit = int(limit if limit is not None else cfg["attention_escalate_limit"])
    directions, base_logit = signal_directions(conn)
    rows = db.all_rows(
        conn,
        "SELECT af.event_id, af.features, af.judgment, af.because, af.judge_evidence, "
        "       COALESCE(array_agg(s.signal) FILTER (WHERE s.signal IS NOT NULL), "
        "                '{}') "
        "FROM attention_features af "
        "LEFT JOIN escalations e ON e.event_id = af.event_id "
        "LEFT JOIN event_signals s ON s.event_id = af.event_id "
        "JOIN events ev ON ev.id = af.event_id "
        "WHERE e.id IS NULL AND af.replied IS NOT TRUE "
        "  AND ev.ts >= now() - (%s || ' days')::interval "
        "GROUP BY af.event_id, af.features, af.judgment, af.because, "
        "         af.judge_evidence, ev.ts "
        "ORDER BY ev.ts DESC LIMIT %s",
        (int(cfg["attention_escalate_days"]), limit))

    queued = settled = 0
    for event_id, feats, judgment, because, evidence, signals in rows:
        # What I already did with it is itself evidence, weighed by the same fitted
        # directions. Nothing here decides that deleting means anything in particular.
        if signals and _observed_label(signals, directions, base_logit) < cutoff:
            settled += 1
            continue
        score = _score_with(w, b, mean, std, feats or {})
        if score < cutoff:
            continue
        with conn.cursor() as cur:
            cur.execute(
                "INSERT INTO escalations (event_id, score, prior, judgment, reason, "
                "    evidence, cutoff) VALUES (%s, %s, %s, %s, %s, %s, %s) "
                "ON CONFLICT (event_id) DO NOTHING",
                (event_id, score, score, judgment, because or "",
                 json.dumps(evidence or []), cutoff))
            queued += cur.rowcount
    open_now = db.scalar(conn, "SELECT count(*) FROM escalations "
                               "WHERE status = 'open'") or 0
    print("attention escalate: %d new, %d waiting in the queue (cut-off %.3f)%s"
          % (queued, open_now, cutoff,
             "; %d already settled by what I did with them" % settled
             if settled else ""))
    return queued


def build(cfg, conn, limit=None):
    """One full pass: measure, derive the standard, judge, fit, queue."""
    run_features(cfg, conn)
    if profile_text(conn) is None or _profile_is_stale(cfg, conn):
        run_profile(cfg, conn)
    run_judge(cfg, conn, limit)
    run_signal_directions(cfg, conn)
    run_train(cfg, conn)
    return run_escalate(cfg, conn)


def _profile_is_stale(cfg, conn):
    """Rewrite the standard once enough new verdicts could change it."""
    row = db.one(conn, "SELECT updated_at FROM attention_profile WHERE kind = %s",
                 (PROFILE_KEY,))
    if not row:
        return True
    since = db.scalar(
        conn, "SELECT count(*) FROM escalations WHERE verdict_at > %s", (row[0],)) or 0
    return since >= int(cfg["attention_reprofile_verdicts"])


def pass_for_daemon(cfg, conn):
    log(cfg, "attention: measuring, judging and queueing what matters")
    build(cfg, conn)


# ------------------------------------------------------------------ the queue

def inbox(cfg, conn, limit=20):
    """What it decided to escalate, and why. The only thing it tells me unasked."""
    rows = db.all_rows(
        conn,
        "SELECT e.id, ev.ts, ev.sender, ev.subject, e.score, e.cutoff, e.reason, "
        "       e.evidence FROM escalations e JOIN events ev ON ev.id = e.event_id "
        "WHERE e.status = 'open' ORDER BY e.score DESC, ev.ts DESC LIMIT %s", (limit,))
    if not rows:
        fitted = weights(conn)
        if not fitted:
            print("nothing escalated. Nothing is trained yet: "
                  "run the attention pass from the page")
        else:
            print("nothing escalated. The queue is empty.")
        return
    for eid, ts, sender, subject, score, cutoff, reason, evidence in rows:
        print("\n[%d] %.3f (cut-off %.3f)  %s  %s"
              % (eid, score, cutoff or 0, ts.strftime("%Y-%m-%d %H:%M"), sender))
        print("     %s" % (subject or "(no subject)"))
        if reason:
            print("     why: %s" % reason)
        for quote in (evidence or [])[:2]:
            print("     > %s" % _norm(quote)[:120])
    print("\n%d waiting. Teach it from the queue on the page."
          % len(rows))


def verdict(cfg, conn, escalation_id, status):
    """My verdict. This is a label, and it outranks anything inferred from behaviour."""
    row = db.one(conn, "UPDATE escalations SET status = %s, verdict_at = now() "
                       "WHERE id = %s AND status = 'open' RETURNING event_id",
                 (status, escalation_id))
    if not row:
        print("no open escalation with id %d" % escalation_id)
        return False
    total = db.scalar(conn, "SELECT count(*) FROM escalations "
                            "WHERE status IN ('right', 'wrong')") or 0
    print("noted: %d is %s. %d verdict(s) now feed the fit; they outrank what was "
          "inferred from your replies." % (escalation_id, status, total))
    return True


def status(cfg, conn):
    """What has been learned so far, in numbers rather than prose."""
    fitted = db.one(conn, "SELECT trained_on, cutoff, metrics, updated_at "
                          "FROM attention_weights WHERE name = %s", (WEIGHTS_KEY,))
    measured = db.scalar(conn, "SELECT count(*) FROM attention_features") or 0
    engaged = db.scalar(conn, "SELECT count(*) FROM attention_features "
                              "WHERE engaged") or 0
    judged = db.scalar(conn, "SELECT count(*) FROM attention_features "
                             "WHERE judged_at IS NOT NULL") or 0
    verdicts = dict(db.all_rows(conn, "SELECT status, count(*) FROM escalations "
                                      "GROUP BY 1"))
    print("measured          %d message(s)" % measured)
    print("attention paid    %d (%.1f%%)"
          % (engaged, 100.0 * engaged / measured if measured else 0))
    print("judged            %d" % judged)
    print("profile           %s"
          % ("written" if profile_text(conn) else "not derived yet"))
    if fitted:
        trained_on, cutoff, metrics, updated = fitted
        print("fit               %d label(s), cut-off %.3f, F1 %.2f (%s)"
              % (trained_on, cutoff or 0, (metrics or {}).get("f1") or 0,
                 updated.strftime("%Y-%m-%d %H:%M")))
    else:
        print("fit               not trained yet")
    print("queue             %d open, %d right, %d wrong"
          % (verdicts.get("open", 0), verdicts.get("right", 0),
             verdicts.get("wrong", 0)))


def learned(cfg, conn, top=25):
    """The weights themselves: what the archive taught it to care about."""
    fitted = weights(conn)
    if not fitted:
        print("nothing trained yet. Run the attention pass from the page")
        return
    w, b, _mean, _std, cutoff = fitted
    print("# every number below was fitted, not written\n")
    for name, value in sorted(w.items(), key=lambda kv: -abs(kv[1]))[:top]:
        bar = "#" * min(28, int(abs(value) * 14))
        print("%-26s %+7.3f  %s" % (name, value, bar))
    print("\nbias %+.3f, cut-off %.3f" % (b, cutoff or 0))
