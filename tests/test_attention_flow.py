"""The attention layer: learned importance, over mail and chat at once.

    python tests/test_attention_flow.py

Synthetic data only, written here: correspondents I answer, senders I never answer, and
a WhatsApp export, so the layer is exercised across two sources with different shapes.
backend=mock, so no model is needed. Needs Postgres. Throwaway database, dropped at the
end.

The checks at the bottom are the ones that matter: that nothing in the layer states what
importance is, and that the numbers it acts on were fitted rather than written.
"""
import base64
import re
import sys
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent import attention, db, identity, ingest                 # noqa: E402
from agent.config import load                                     # noqa: E402
from agent.sources import gmail                                   # noqa: E402

ME = "me@example.com"
DB = "personal_agent_attntest"
fails = []


def check(name, got, want):
    ok = want(got) if callable(want) else got == want
    print("  %-56s %s  (%r)" % (name, "ok " if ok else "FAIL", got))
    if not ok:
        fails.append(name)


def msg(mid, thread, sender, to, subject, body, labels, when):
    headers = {
        "From": "<%s>" % sender,
        "To": "<%s>" % to,
        "Subject": subject,
        "Date": when.strftime("%a, %d %b %Y %H:%M:%S +0000"),
        "Content-Type": "text/plain; charset=utf-8",
    }
    raw = "".join("%s: %s\n" % kv for kv in headers.items()) + "\n" + body + "\n"
    return {"id": mid, "threadId": thread, "labelIds": labels,
            "snippet": body[:40], "sizeEstimate": len(raw),
            "internalDate": str(int(when.timestamp() * 1000)),
            "raw": base64.urlsafe_b64encode(raw.encode("utf-8")).decode("ascii")}


def mailbox():
    """Three people I answer, six senders I never answer. The pattern is in the data.

    Correspondence runs up to roughly a week ago and the bulk senders keep arriving too,
    so recent unanswered mail of both shapes reaches the queue as a candidate. Which of
    them clears the cut-off is for the fit to decide; the fixture asserts nothing.
    """
    out = []
    now = datetime.now(timezone.utc)
    n = 0
    for p, who in enumerate(["rahul.s@gmail.com", "priya@client.com",
                             "arjun@startup.io"]):
        for i in range(8):
            when = (now - timedelta(days=7 + (7 - i) * 6 + p)).replace(hour=10)
            thread = "t-%s-%d" % (who.split("@")[0], i)
            n += 1
            out.append(msg("in%d" % n, thread, who, ME, "About the %d thing" % i,
                           "Can you take a look at this and tell me what you think?",
                           ["INBOX"], when))
            n += 1
            out.append(msg("my%d" % n, thread, ME, who, "Re: About the %d thing" % i,
                           "Yes, looking now. Will revert by evening.",
                           ["SENT"], when + timedelta(hours=2)))
    for q, who in enumerate(["deals@shopone.com", "promo@shoptwo.com",
                             "news@listthree.com", "offers@shopfour.com",
                             "blast@listfive.com", "sale@shopsix.com"]):
        for i in range(5):
            when = (now - timedelta(days=5 + (4 - i) * 11 + q)).replace(hour=3)
            n += 1
            out.append(msg("bulk%d" % n, "t-%s-%d" % (who.split("@")[0], i), who, ME,
                           "Big sale number %d" % i,
                           "Everything is discounted this week, come and see.",
                           ["INBOX", "CATEGORY_PROMOTIONS", "UNREAD"], when))
    # Unanswered and recent, one of each shape.
    for i, (who, subject, body, labels) in enumerate([
            ("rahul.s@gmail.com", "Quick one",
             "Had a thought on the thing we discussed, what do you reckon?",
             ["INBOX", "UNREAD"]),
            ("deals@shopone.com", "Another sale",
             "Everything is discounted again, come and see.",
             ["INBOX", "CATEGORY_PROMOTIONS", "UNREAD"])]):
        n += 1
        out.append(msg("new%d" % n, "t-new-%d" % i, who, ME, subject, body, labels,
                       (now - timedelta(days=2)).replace(hour=10 + i)))
    return out


def chat_export():
    day = (datetime.now() - timedelta(days=10)).replace(
        hour=9, minute=0, second=0, microsecond=0)
    lines = []
    for i, (who, text) in enumerate([
            ("Amma", "Did you eat?"),
            ("Me Myself", "Haan ma, khaya."),
            ("Amma", "Come home Sunday."),
            ("Me Myself", "Sunday pakka."),
            ("Amma", "Tell appa also."),
            ("Me Myself", "I will tell him tonight."),
    ]):
        stamp = day.replace(hour=9, minute=0, second=0) + timedelta(minutes=i * 30)
        lines.append("[%s] %s: %s"
                     % (stamp.strftime("%d/%m/%y, %-I:%M:%S %p"), who, text))
    return "\n".join(lines) + "\n"


def main():
    cfg = load()
    cfg["backend"] = "mock"
    cfg["my_name"] = "Me Myself"
    cfg["my_emails"] = [ME]
    cfg["my_sender_names"] = ["Me Myself"]
    cfg["attention_min_labels"] = 20
    tmp = tempfile.mkdtemp(prefix="agent-attn-")
    cfg["exports_dir"] = tmp
    cfg["work_dir"] = tempfile.mkdtemp(prefix="agent-attn-work-")
    (Path(tmp) / "WhatsApp Chat with Amma.txt").write_text(
        chat_export(), encoding="utf-8")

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
        ingest.insert_many(conn, [gmail.parse_message(m, {ME}) for m in mailbox()])
        ingest.chat_backfill(cfg, conn)
        identity.run(cfg, conn)

        # ------------------------------------------------- 1. sensors, every source
        attention.run_features(cfg, conn)
        by_source = dict(db.all_rows(
            conn, "SELECT source, count(*) FROM attention_features GROUP BY 1"))
        inbound = sum(1 for m in mailbox() if "SENT" not in m["labelIds"])
        check("every inbound mail measured", by_source.get("gmail"), inbound)
        check("chat measured too, same pipeline",
              by_source.get("whatsapp"), lambda n: n and n >= 3)

        feats = db.scalar(
            conn, "SELECT features FROM attention_features af "
                  "JOIN events ev ON ev.id = af.event_id "
                  "WHERE ev.sender = 'rahul.s@gmail.com' ORDER BY ev.ts DESC LIMIT 1")
        check("a source indicator is a feature, not a branch",
              sorted(k for k in feats if k.startswith("source_")),
              ["source_gmail", "source_whatsapp"])
        check("sender reply history is measured, not zero",
              feats.get("sender_reply_rate"), lambda v: v and v > 0.5)
        check("no outcome leaks into the features",
              [k for k in feats if k in ("engaged", "replied", "starred", "opened")],
              [])

        check("the label is attention actually paid",
              db.scalar(conn, "SELECT count(*) FROM attention_features WHERE engaged"),
              lambda n: 20 <= n <= 40)
        check("a sender I never answer is entirely on the negative side",
              db.scalar(conn, "SELECT bool_and(NOT af.engaged) "
                              "FROM attention_features af "
                              "JOIN events ev ON ev.id = af.event_id "
                              "WHERE ev.sender LIKE '%%shopone%%'"), True)

        def stamps():
            return dict(db.all_rows(conn, "SELECT event_id, xmin::text "
                                          "FROM attention_features"))

        was = stamps()
        attention.run_features(cfg, conn)
        check("measuring again writes nothing", stamps() == was, True)
        mine = db.scalar(
            conn, "SELECT ev.id FROM attention_features af JOIN events ev "
                  "ON ev.id = af.event_id WHERE NOT af.engaged AND ev.source = 'gmail' "
                  "ORDER BY ev.ts DESC LIMIT 1")
        with conn.cursor() as cur:
            cur.execute("INSERT INTO events (source, external_id, thread_id, ts, from_me, "
                        "kind, text) SELECT source, 'late', thread_id, ts + interval "
                        "'1 minute', TRUE, 'human', 'ok' FROM events WHERE id = %s",
                        (mine,))
        attention.run_features(cfg, conn)
        check("a late reply is still noticed", db.scalar(
            conn, "SELECT replied FROM attention_features WHERE event_id = %s", (mine,)),
            True)
        with conn.cursor() as cur:
            cur.execute("DELETE FROM events WHERE external_id = 'late'")
        attention.run_features(cfg, conn)
        check("and so is one that is gone", db.scalar(
            conn, "SELECT replied FROM attention_features WHERE event_id = %s", (mine,)),
            False)

        # ------------------------------------- 2. the standard is derived, not typed
        attention.run_profile(cfg, conn)
        check("a profile was derived from both sides",
              bool(attention.profile_text(conn)), True)
        derived_from = db.scalar(
            conn, "SELECT examples FROM attention_profile WHERE kind = 'engagement'")
        check("it records which events it was derived from",
              bool(derived_from.get("engaged")) and bool(derived_from.get("ignored")),
              True)

        # ----------------------------------------- 3. the judgment is just a feature
        attention.run_judge(cfg, conn, limit=30)
        judged = db.scalar(conn, "SELECT count(*) FROM attention_features "
                                 "WHERE judged_at IS NOT NULL")
        check("judgments recorded", judged, lambda n: n and n >= 20)
        jf = db.scalar(conn, "SELECT features FROM attention_features "
                             "WHERE judged_at IS NOT NULL LIMIT 1")
        check("the model's own opinion enters as a feature",
              ("judgment" in jf, "has_judgment" in jf), (True, True))

        # --------------------------------------------- 4. the fit, and the cut-off
        cutoff = attention.run_train(cfg, conn)
        check("a cut-off was learned", cutoff, lambda c: c is not None and 0 < c < 1)
        w, b, mean, std, stored_cutoff = attention.weights(conn)
        fitted_at = "SELECT updated_at FROM attention_weights WHERE name = 'attention'"
        when = db.scalar(conn, fitted_at)
        check("nothing new, nothing refitted",
              (attention.run_train(cfg, conn), db.scalar(conn, fitted_at) == when),
              (cutoff, True))
        attention.run_train(dict(cfg, attention_l2=0.02), conn)
        check("other settings are", db.scalar(conn, fitted_at) > when, True)
        attention.run_train(cfg, conn)
        check("and it lands in the same place", attention.weights(conn)[4], cutoff)
        check("weights were fitted for every sensor", len(w), lambda n: n >= 25)
        check("the fit found the behavioural signal on its own",
              max(abs(w.get(k, 0)) for k in
                  ("sender_reply_rate", "sender_ever_replied", "sender_prior_replies")),
              lambda v: v > 0.05)
        metrics = db.scalar(conn, "SELECT metrics FROM attention_weights "
                                  "WHERE name = 'attention'")
        check("the cut-off came with held-out metrics",
              set(metrics) >= {"f1", "precision", "recall", "holdout"}, True)

        # ------------------------------------------------- 5. the queue and the loop
        attention.run_escalate(cfg, conn)
        before = db.scalar(conn, "SELECT count(*) FROM escalations")
        check("escalations are scored against the learned cut-off",
              db.scalar(conn, "SELECT bool_and(score >= cutoff) FROM escalations"),
              lambda v: v is None or v is True)

        labels_before = len(attention._labels(conn))
        row = db.one(conn, "SELECT id, event_id FROM escalations "
                           "WHERE status = 'open' ORDER BY id LIMIT 1")
        check("the queue fired", before, lambda n: n and n >= 1)
        if row:
            attention.verdict(cfg, conn, row[0], "wrong")
            got = db.scalar(
                conn,
                "SELECT COALESCE(CASE e.status WHEN 'right' THEN TRUE "
                "       WHEN 'wrong' THEN FALSE END, af.engaged) "
                "FROM attention_features af JOIN escalations e "
                "  ON e.event_id = af.event_id WHERE e.id = %s", (row[0],))
            check("my verdict outranks the behavioural label", got, False)
            check("the label set did not shrink",
                  len(attention._labels(conn)), lambda n: n >= labels_before)
        else:
            fails.append("the queue fired")

        attention.run_escalate(cfg, conn)
        check("a second escalate pass does not duplicate",
              db.scalar(conn, "SELECT count(*) FROM escalations"), before)

        # ----------------------------------------- 6. the principle, as a guard test
        # Prose may name the things the layer refuses to do, so these check what the
        # module actually executes: its patterns, its comparisons, and its knobs.
        src = Path("agent/attention.py").read_text(encoding="utf-8")
        patterns = re.findall(
            r"re\.(?:compile|search|match|findall|sub)\(\s*r?[\"']([^\"']*)", src)
        # A normalizer is a character class; a criteria list is words. Only the second
        # would be this layer deciding what matters, so that is what is forbidden.
        worded = [pat for pat in patterns
                  if re.search(r"[A-Za-z]{3,}", re.sub(r"\\[A-Za-z]", "", pat))]
        check("no pattern in the layer enumerates words", worded, [])
        thresholds = re.findall(
            r"(?:score|match|judgment|prior)\s*[<>]=?\s*0?\.\d+", src)
        check("no score is compared against a written-down number", thresholds, [])
        check("the cut-off is read from the database",
              'SELECT weights, bias, center, scale, cutoff FROM' in src, True)
        knobs = [k for k in cfg if k.startswith("attention_")
                 and re.search(r"keyword|threshold|cutoff|vip|priority|urgent|weight",
                               k, re.I)]
        check("no criterion is reachable as a config constant", knobs, [])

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
