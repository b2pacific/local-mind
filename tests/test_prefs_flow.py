"""The preference pipeline, over a whole synthetic archive.

    python tests/test_prefs_flow.py

Synthetic data only, written here: a shop I buy from and read, a promo blast I delete
every time, a chat, and messages I sent myself. backend=mock, so no model is needed.
Needs Postgres. Throwaway database, dropped at the end.

The layer owns no judgment any more, so the checks are about that: a correspondent's
weight comes from attention.event_labels(), the line comes from the fitted cut-off, and
the sender I delete has to end up below the sender I answer without anything in the
source saying which is which.
"""
import base64
import re
import sys
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent import attention, db, identity, ingest, prefs        # noqa: E402
from agent.config import load                                   # noqa: E402
from agent.sources import gmail                                 # noqa: E402

ME = "me@example.com"
DB = "personal_agent_prefstest"
fails = []


def check(name, got, want):
    ok = want(got) if callable(want) else got == want
    print("  %-56s %s  (%r)" % (name, "ok " if ok else "FAIL", got))
    if not ok:
        fails.append(name)


# (sender, subject, body, labels, days_ago) — one mailbox, every kind in it.
MAIL = [
    # A shop I actually buy from: action-shaped subjects, and I opened them.
    ("orders@blueTokai.co.in", "Your order #4821 is confirmed",
     "Thanks for your order of Attikan Estate filter coffee, 500g.", ["INBOX"], 40),
    ("orders@email.blueTokai.co.in", "Your order #5190 has shipped",
     "Your Attikan Estate filter coffee is on its way.", ["INBOX"], 12),
    ("orders@blueTokai.co.in", "Your order #5402 is confirmed",
     "Attikan Estate filter coffee, 500g, subscription renewal.", ["INBOX"], 3),
    # A service I pay for.
    ("no-reply@spotify.com", "Your Premium payment receipt",
     "We received your payment for Spotify Premium Individual.", ["INBOX"], 30),
    ("no-reply@spotify.com", "Your subscription renewed",
     "Spotify Premium Individual renews monthly.", ["INBOX"], 1),
    # A newsletter I opted into and read.
    ("hello@thekenNewsletter.in", "The Ken: the quick commerce squeeze",
     "This week: how 10-minute delivery economics actually work.",
     ["INBOX", "CATEGORY_FORUMS"], 20),
    ("hello@thekenNewsletter.in", "The Ken: inside the lending boom",
     "This week: NBFC balance sheets, read end to end.",
     ["INBOX", "CATEGORY_FORUMS"], 6),
    # A promo blast I never asked for and never opened: must not become a preference.
    ("deals@megamart-offers.com", "70% OFF everything must go",
     "Biggest sale of the year on everything you never wanted.",
     ["INBOX", "CATEGORY_PROMOTIONS", "UNREAD"], 15),
    ("deals@megamart-offers.com", "FINAL HOURS mega sale",
     "Last chance for 70% off sitewide.",
     ["INBOX", "CATEGORY_PROMOTIONS", "UNREAD"], 9),
    ("deals@megamart-offers.com", "Reminder: sale ends tonight",
     "Everything must go.", ["INBOX", "CATEGORY_PROMOTIONS", "UNREAD"], 8),
]

# Threads I answer. Writing back is the anchor every fitted number rests on, so
# without some of this there is nothing for the signals to be measured against.
ANSWERED = [
    ("rahul.s@gmail.com", "The ride on Sunday",
     "Are we still on for the early ride, and from where do we start?"),
    ("rahul.s@gmail.com", "Deck review",
     "Can you look at slide four before tomorrow and tell me if it lands?"),
    ("priya@client.com", "Invoice question",
     "Quick question on the scope for next month, do you have ten minutes?"),
    ("priya@client.com", "Tuesday call",
     "Does Tuesday at four work for the review, or should we push it?"),
    ("arjun@startup.io", "Hiring",
     "Would you be open to meeting a candidate for the backend role?"),
    ("arjun@startup.io", "Term sheet",
     "Sending the revised terms, can you read them before Friday?"),
]

# Mail I sent: the only place a preference is in my own words.
SENT = [
    ("rahul.s@gmail.com", "Re: weekend plan",
     "I would rather do the Nandi Hills ride early than sit in a cafe all morning. "
     "You know I hate crowded brunch places, so let us start at 5am."),
    ("amma@example.com", "Re: Sunday",
     "Ma, I will come Sunday evening. Please make filter coffee, not instant. "
     "I drink it black these days."),
]


def _midnight():
    """A fixed hour however late the suite runs; hour-of-day is a real sensor."""
    return datetime.now(timezone.utc).replace(
        hour=0, minute=0, second=0, microsecond=0)


def mail_msg(mid, sender, subject, body, labels, days_ago, thread=None):
    when = _midnight() - timedelta(days=days_ago) + timedelta(hours=9)
    headers = {
        "From": "<%s>" % sender,
        "To": ME,
        "Subject": subject,
        "Date": when.strftime("%a, %d %b %Y %H:%M:%S +0000"),
        "Content-Type": "text/plain; charset=utf-8",
    }
    if "CATEGORY_PROMOTIONS" in labels or "CATEGORY_FORUMS" in labels:
        headers["List-Unsubscribe"] = "<mailto:unsub@%s>" % sender.split("@")[1]
    raw = "".join("%s: %s\n" % kv for kv in headers.items()) + "\n" + body + "\n"
    return {"id": mid, "threadId": thread or ("t-" + mid), "labelIds": labels,
            "snippet": body[:40], "sizeEstimate": len(raw),
            "internalDate": str(int(when.timestamp() * 1000)),
            "raw": base64.urlsafe_b64encode(raw.encode("utf-8")).decode("ascii")}


def msg_in_thread(mid, thread, sender, subject, body, when):
    headers = {
        "From": "<%s>" % sender, "To": ME, "Subject": subject,
        "Date": when.strftime("%a, %d %b %Y %H:%M:%S +0000"),
        "Content-Type": "text/plain; charset=utf-8",
    }
    raw = "".join("%s: %s\n" % kv for kv in headers.items()) + "\n" + body + "\n"
    return {"id": mid, "threadId": thread, "labelIds": ["INBOX"],
            "snippet": body[:40], "sizeEstimate": len(raw),
            "internalDate": str(int(when.timestamp() * 1000)),
            "raw": base64.urlsafe_b64encode(raw.encode("utf-8")).decode("ascii")}


def msg_reply(mid, thread, to, subject, body, when):
    headers = {
        "From": "Me <%s>" % ME, "To": "<%s>" % to, "Subject": "Re: " + subject,
        "Date": when.strftime("%a, %d %b %Y %H:%M:%S +0000"),
        "Content-Type": "text/plain; charset=utf-8",
    }
    raw = "".join("%s: %s\n" % kv for kv in headers.items()) + "\n" + body + "\n"
    return {"id": mid, "threadId": thread, "labelIds": ["SENT"],
            "snippet": body[:40], "sizeEstimate": len(raw),
            "internalDate": str(int(when.timestamp() * 1000)),
            "raw": base64.urlsafe_b64encode(raw.encode("utf-8")).decode("ascii")}


def sent_msg(mid, to, subject, body, days_ago):
    when = _midnight() - timedelta(days=days_ago) + timedelta(hours=11)
    headers = {
        "From": "Me <%s>" % ME,
        "To": "<%s>" % to,
        "Subject": subject,
        "Date": when.strftime("%a, %d %b %Y %H:%M:%S +0000"),
        "Content-Type": "text/plain; charset=utf-8",
    }
    raw = "".join("%s: %s\n" % kv for kv in headers.items()) + "\n" + body + "\n"
    return {"id": mid, "threadId": "t-" + mid, "labelIds": ["SENT"],
            "snippet": body[:40], "sizeEstimate": len(raw),
            "internalDate": str(int(when.timestamp() * 1000)),
            "raw": base64.urlsafe_b64encode(raw.encode("utf-8")).decode("ascii")}


def main():
    cfg = load()
    cfg["backend"] = "mock"
    cfg["my_name"] = "Me Myself"
    cfg["my_emails"] = [ME]
    cfg["prefs_cluster_min_messages"] = 2
    cfg["attention_min_labels"] = 10
    cfg["attention_signal_min_messages"] = 2
    cfg["work_dir"] = tempfile.mkdtemp(prefix="agent-prefs-work-")

    base = cfg["db_url"].rsplit("/", 1)[0]
    cfg["db_url"] = base + "/" + DB
    admin = db.connect({**cfg, "db_url": base + "/postgres"})
    with admin.cursor() as cur:
        cur.execute("DROP DATABASE IF EXISTS %s WITH (FORCE)" % DB)
        cur.execute("CREATE DATABASE %s" % DB)
    admin.close()

    conn = db.connect(cfg)
    try:
        db.init_schema(cfg, conn)
        rows = [gmail.parse_message(
            mail_msg("m%d" % i, s, subj, body, labels, days), {ME})
            for i, (s, subj, body, labels, days) in enumerate(MAIL)]
        rows += [gmail.parse_message(
            sent_msg("s%d" % i, to, subj, body, 4 + i), {ME})
            for i, (to, subj, body) in enumerate(SENT)]
        for i, (who, subj, body) in enumerate(ANSWERED):
            thread = "t-ans-%d" % i
            when = _midnight() - timedelta(days=30 + i * 3) + timedelta(hours=10)
            rows.append(gmail.parse_message(
                msg_in_thread("ans%d" % i, thread, who, subj, body, when), {ME}))
            rows.append(gmail.parse_message(
                msg_reply("rep%d" % i, thread, who, subj,
                          "Yes, that works. Will confirm by evening.",
                          when + timedelta(hours=3)), {ME}))
        ingest.insert_many(conn, rows)
        identity.run(cfg, conn)

        # The mailbox reports what I did with things. Deleting the promo sender's mail
        # every time is the only thing that marks it out; nothing in prefs.py knows
        # that deleting means anything.
        deleted = [r["external_id"] for r in rows
                   if "megamart" in (r["sender"] or "")]
        opened = [r["external_id"] for r in rows
                  if "megamart" not in (r["sender"] or "") and not r["from_me"]]
        check("the fixture contains threads I answered",
              sum(1 for r in rows if r["from_me"]), lambda n: n >= 6)
        ingest.record_signals(conn, "gmail",
                              [(i, "trashed") for i in deleted]
                              + [(i, "opened") for i in opened])
        check("deletions recorded as a signal",
              db.scalar(conn, "SELECT count(*) FROM event_signals "
                              "WHERE signal = 'trashed'"), len(deleted))

        # The fit has to exist before prefs can borrow it.
        attention.run_features(cfg, conn)
        directions = attention.run_signal_directions(cfg, conn)
        check("deleting was fitted as pointing away from attention",
              (directions or {}).get("trashed"),
              lambda v: v is not None and v < 0)
        attention.run_train(cfg, conn)
        cutoff = attention.learned_cutoff(conn)
        check("a cut-off exists for prefs to use",
              cutoff, lambda c: c is not None)

        # ------------------------------------------------ the classifier's own view
        kinds = dict(db.all_rows(
            conn, "SELECT kind, count(*) FROM events GROUP BY 1"))
        check("promo and newsletter classified bulk", kinds.get("bulk"), 5)
        check("receipts classified transactional",
              kinds.get("transactional"), lambda n: n and n >= 5)

        # --------------------------------------------------------- 1. clustering
        prefs.run_cluster(cfg, conn)
        clusters = dict(db.all_rows(
            conn, "SELECT label, messages FROM preference_clusters"))
        check("subdomains folded into one brand",
              clusters.get("bluetokai.co.in"), 3)
        check("spotify clustered", clusters.get("spotify.com"), 2)
        check("promo sender clustered", clusters.get("megamart-offers.com"), 3)

        check("registrable() keeps a two-part suffix",
              prefs.registrable("mail.email.zomato.co.in"), "zomato.co.in")
        check("registrable() collapses a plain domain",
              prefs.registrable("news.spotify.com"), "spotify.com")

        # ------------------------------------------ 2. the weight is borrowed, not made
        weights = dict(db.all_rows(
            conn, "SELECT label, weight FROM preference_clusters "
                  "WHERE key LIKE 'domain:%%'"))
        check("a correspondent I answer and open outweighs one I delete",
              (weights.get("bluetokai.co.in") or 0) > (weights.get("megamart-offers.com") or 1),
              True)
        check("the weight is a probability, not a label",
              all(isinstance(v, float) and 0.0 <= v <= 1.0
                  for v in weights.values() if v is not None), True)

        prefs.run_map(cfg, conn)
        check("only correspondents above the fitted cut-off were mapped",
              db.scalar(conn, "SELECT bool_and(weight >= %s) FROM preference_clusters "
                              "WHERE mapped AND key LIKE 'domain:%%'", (cutoff,)),
              lambda v: v is None or v is True)
        check("the sender I always delete was not mapped",
              db.scalar(conn, "SELECT mapped FROM preference_clusters "
                              "WHERE label = 'megamart-offers.com'"), False)

        # ------------------------------------------------ the quote guard holds
        bad = db.all_rows(
            conn, "SELECT o.topic, o.evidence FROM preference_observations o")
        check("every observation carries at least one quote",
              all(len(ev or []) >= 1 for _t, ev in bad), True)

        fabricated = prefs.validate(
            {"entries": [{"facet": "likes", "topic": "single malt whisky",
                          "detail": "", "evidence": ["I love single malt"]}]},
            "nothing in this haystack says that", 6)
        check("a quote that is not in the source is discarded",
              (len(fabricated[0]), len(fabricated[1])), (0, 1))

        sentence = prefs.validate(
            {"entries": [{"facet": "likes",
                          "topic": "this person really enjoys drinking coffee daily",
                          "detail": "", "evidence": ["coffee"]}]},
            "coffee", 6)
        check("a topic that is a sentence is discarded", len(sentence[0]), 0)

        check("any kind the model invents is accepted and normalized",
              prefs.validate(
                  {"entries": [{"kind": "Weekly Coffee Habit!", "topic": "filter coffee",
                                "detail": "", "evidence": ["coffee"]}]},
                  "coffee", 6)[0][0]["kind"], "weekly_coffee_habit")
        check("a kind is capped in shape, not in meaning",
              prefs.normalize_kind("one two three four five"), "one_two_three")

        # --------------------------------------------------- 3. reduce, 4. write
        prefs.run_vocabulary(cfg, conn)
        check("a vocabulary was derived from what the model called things",
              db.scalar(conn, "SELECT count(*) FROM preference_kinds"),
              lambda n: n and n >= 1)
        check("every observation's kind maps into the vocabulary",
              db.scalar(conn, "SELECT bool_and(o.facet = ANY(k.all_raw)) "
                              "FROM preference_observations o CROSS JOIN "
                              "  (SELECT array_agg(r) AS all_raw FROM preference_kinds, "
                              "   unnest(raw) r) k"), True)
        prefs.run_reduce(cfg, conn)
        check("items written", db.scalar(
            conn, "SELECT count(*) FROM preference_items"), lambda n: n >= 1)
        check("counts come from the groups, not the model",
              db.scalar(conn, "SELECT bool_and(count >= 1 AND messages >= 1) "
                              "FROM preference_items"), True)

        prefs.run_synthesize(cfg, conn)
        check("preferences module written",
              db.scalar(conn, "SELECT count(*) FROM persona_modules "
                              "WHERE audience = 'preferences'"), 1)
        out = Path(cfg["work_dir"]) / "preferences.md"
        check("preferences.md on disk", out.exists(), True)
        check("the write-up names the fitted cut-off, not a number of its own",
              ("%.3f" % cutoff) in out.read_text(encoding="utf-8"), True)

        # ------------------------------------------------------------ resumable
        while prefs.run_stated(cfg, conn):
            pass
        before = db.scalar(conn, "SELECT count(*) FROM preference_observations")
        prefs.run_map(cfg, conn)
        prefs.run_stated(cfg, conn)
        check("a second pass adds nothing",
              db.scalar(conn, "SELECT count(*) FROM preference_observations"), before)
        # -------------------------------------------- the principle, as a guard test
        src = Path("agent/prefs.py").read_text(encoding="utf-8")
        patterns = re.findall(
            r"re\.(?:compile|search|match|findall|sub)\(\s*r?[\"']([^\"']*)", src)
        # A normalizer is a character class; a criteria list is words. Only the second
        # would be this layer deciding what matters, so that is what is forbidden.
        worded = [pat for pat in patterns
                  if re.search(r"[A-Za-z]{3,}", re.sub(r"\\[A-Za-z]", "", pat))]
        check("no pattern in the layer enumerates words", worded, [])
        check("no tier taxonomy survives",
              [w for w in ("acted", "subscribed", "received") if w in src], [])
        check("no facet list survives",
              [w for w in ("brands_services", "FACETS = [") if w in src], [])
        check("the cut-off is borrowed, never stated",
              src.count("learned_cutoff") >= 3
              and not re.search(r"cfg\[.prefs_(tiers|min_messages)", src), True)
        # `prefs_cluster_min_messages` is a floor on forming a cluster at all, like
        # extract_min_chars — it says nothing about whether a correspondent matters.
        knobs = [k for k in cfg if k.startswith("prefs_")
                 and re.search(r"tier|threshold|cutoff|include_|weight", k)]
        check("no criterion is reachable as a prefs knob", knobs, [])
    finally:
        conn.close()
        admin = db.connect({**cfg, "db_url": base + "/postgres"})
        with admin.cursor() as cur:
            cur.execute("DROP DATABASE IF EXISTS %s WITH (FORCE)" % DB)
        admin.close()

    print("\n%d check(s) failed" % len(fails) if fails else "\nall checks passed")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
