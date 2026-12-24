"""Audiences, clustered from how I write rather than from a list of seven words.

    python tests/test_audiences_flow.py

Synthetic data only. I write to three sets of people in three measurably different ways:
long considered mail answered next day, short fast chat at night, and brisk daytime work
mail. Nothing tells the layer that those are three groups, how many groups there are, or
what to call them. backend=mock, so no model is needed. Needs Postgres. Throwaway
database, dropped at the end.
"""
import ast
import base64
import re
import sys
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent import audiences, db, identity, ingest, llm, segment # noqa: E402
from agent.config import load                                   # noqa: E402
from agent.sources import gmail                                  # noqa: E402

ME = "me@example.com"
DB = "personal_agent_audtest"
fails = []


def check(name, got, want):
    ok = want(got) if callable(want) else got == want
    print("  %-58s %s  (%r)" % (name, "ok " if ok else "FAIL", got))
    if not ok:
        fails.append(name)


# Three ways of writing, described only by the numbers that make them differ.
# (people, my message, hour, reply gap in hours, exchanges each)
STYLES = [
    (["ananya@family.net", "vikram@family.net", "lakshmi@family.net"],
     "Yes of course, I will come down on Sunday and stay the whole weekend with "
     "everyone. Tell them not to cook anything special for me, I will eat whatever "
     "is there. We can sit and talk properly for once instead of rushing.",
     21, 20.0, 7),
    (["rohan@mates.io", "kabir@mates.io", "ishaan@mates.io"],
     "haha no way!! coming",
     23, 0.3, 9),
    (["pm@acme.co", "lead@acme.co", "ops@acme.co"],
     "Confirmed. I will send the revised numbers before the call and flag the two "
     "open items in the agenda.",
     11, 2.0, 8),
]


def msg(mid, thread, sender, to, subject, body, labels, when):
    headers = {
        "From": "<%s>" % sender, "To": "<%s>" % to, "Subject": subject,
        "Date": when.strftime("%a, %d %b %Y %H:%M:%S +0000"),
        "Content-Type": "text/plain; charset=utf-8",
    }
    raw = "".join("%s: %s\n" % kv for kv in headers.items()) + "\n" + body + "\n"
    return {"id": mid, "threadId": thread, "labelIds": labels,
            "snippet": body[:40], "sizeEstimate": len(raw),
            "internalDate": str(int(when.timestamp() * 1000)),
            "raw": base64.urlsafe_b64encode(raw.encode("utf-8")).decode("ascii")}


def archive():
    out, n = [], 0
    # Already hour-anchored below, and pinned here too so the day boundary cannot move
    # mid-run.
    now = datetime.now(timezone.utc).replace(
        hour=0, minute=0, second=0, microsecond=0)
    for s, (people, mine, hour, gap, exchanges) in enumerate(STYLES):
        for p, who in enumerate(people):
            for i in range(exchanges):
                thread = "t-%d-%d-%d" % (s, p, i)
                theirs = (now - timedelta(days=60 - i * 5 + p)).replace(
                    hour=max(0, hour - int(gap) - 1) % 24)
                n += 1
                out.append(msg("in%d" % n, thread, who, ME, "Thread %d" % i,
                               "Letting you know about the thing, what do you think?",
                               ["INBOX"], theirs))
                n += 1
                out.append(msg("my%d" % n, thread, ME, who, "Re: Thread %d" % i,
                               mine, ["SENT"], theirs + timedelta(hours=gap)))
    return out


def main():
    cfg = load()
    cfg["backend"] = "mock"
    cfg["my_name"] = "Me Myself"
    cfg["my_emails"] = [ME]
    cfg["audience_min_my_messages"] = 5
    cfg["audience_min_cluster_members"] = 2
    cfg["segment_min_me_messages"] = 1   # testing labels, not segmenting
    cfg["segment_gap_hours"] = 48
    cfg["work_dir"] = tempfile.mkdtemp(prefix="agent-aud-work-")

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
        ingest.insert_many(conn, [gmail.parse_message(m, {ME}) for m in archive()])
        identity.run(cfg, conn)

        # ------------------------------------------------------------- 1. sensors
        audiences.run_style(cfg, conn)
        measured = db.scalar(conn, "SELECT count(*) FROM entity_style")
        check("every correspondent I write to enough was measured", measured, 9)
        feats = db.scalar(
            conn, "SELECT st.features FROM entity_style st JOIN entities e "
                  "ON e.id = st.entity_id WHERE e.display_name LIKE '%%mates.io%%' "
                  "OR st.entity_id IN (SELECT entity_id FROM identifiers "
                  "                    WHERE value LIKE '%%mates.io%%') LIMIT 1")
        check("the sensors measure my side, not theirs",
              feats.get("my_len_median"), lambda v: v is not None and v < 4.0)
        check("no sensor names a kind of relationship",
              [k for k in feats if re.search(r"family|friend|work|colleague", k)], [])

        # --------------------------------- 2. the number of groups is chosen, not set
        k = audiences.run_cluster(cfg, conn)
        check("it found groups without being told how many",
              k, lambda n: n is not None and 2 <= n <= 8)
        check("every group has real members",
              db.scalar(conn, "SELECT min(members) FROM audience_clusters"),
              lambda n: n >= 2)
        check("the grouping is separable, not arbitrary",
              db.scalar(conn, "SELECT max(silhouette) FROM audience_clusters"),
              lambda v: v is not None and v > 0.25)

        # The three writing styles should not end up mixed together.
        groups = {}
        for domain, cluster_id in db.all_rows(
                conn,
                "SELECT split_part(i.value, '@', 2), st.cluster_id "
                "FROM entity_style st JOIN identifiers i ON i.entity_id = st.entity_id "
                "WHERE i.value LIKE '%%@%%'"):
            groups.setdefault(domain, set()).add(cluster_id)
        check("each way of writing landed in one group",
              {d: len(c) for d, c in groups.items()},
              lambda m: all(v == 1 for v in m.values()))
        check("the three ways of writing were kept apart",
              len({tuple(c) for c in groups.values()}), 3)

        # ------------------------------------------------- 3. naming, then applying
        audiences.run_name(cfg, conn)
        check("each group was given a name",
              db.scalar(conn, "SELECT count(*) FROM audience_clusters "
                              "WHERE name IS NOT NULL"), lambda n: n == k)
        audiences.run_apply(cfg, conn)
        labelled = db.scalar(
            conn, "SELECT count(*) FROM entities WHERE NOT is_me "
                  "AND audience IS NOT NULL AND audience <> 'unlabeled'")
        check("the groups were written onto the people", labelled, 9)
        check("no label comes from a fixed vocabulary",
              db.scalar(conn, "SELECT bool_or(audience IN ('family', 'close_friend', "
                              "'friend', 'work_colleague', 'startup_professional')) "
                              "FROM entities WHERE NOT is_me"),
              lambda v: v is not True)

        # ------------------------------- a group keeps its name, and its own identity
        def named():
            return dict(db.all_rows(conn, "SELECT key, name FROM audience_clusters"))

        before, asked, real = named(), [], llm.json_object
        llm.json_object = lambda *a, **kw: asked.append(1) or real(*a, **kw)
        try:
            audiences.run_cluster(cfg, conn)
            audiences.run_name(cfg, conn)
            check("a second run keeps every name, and asks for none",
                  (named(), asked), (before, []))
            # Every way of having lost one group and kept the rest under any key.
            kept = []
            for lost in sorted(before):
                for taken in range(1, k + 1):
                    with conn.cursor() as cur:
                        cur.execute("DELETE FROM audience_clusters WHERE key = %s",
                                    (lost,))
                        cur.execute("UPDATE audience_clusters SET key = 'moving' "
                                    "WHERE id = (SELECT max(id) FROM audience_clusters)")
                        cur.execute("UPDATE audience_clusters SET key = 'spare_' || id "
                                    "WHERE key = %s", ("group_%d" % taken,))
                        cur.execute("UPDATE audience_clusters SET key = %s "
                                    "WHERE key = 'moving'", ("group_%d" % taken,))
                    audiences.run_cluster(cfg, conn)
                    kept.append(len(named()))
                    with conn.cursor() as cur:
                        cur.execute("DELETE FROM audience_clusters")
                    audiences.run_cluster(cfg, conn)
            check("a new group never takes over an existing one",
                  set(kept), {k})
            audiences.run_name(cfg, conn)
            check("names are never shared", len(set(named().values())), k)
        finally:
            llm.json_object = real

        # ----------------------------------------------- 4. my own say-so outranks it
        victim = db.one(conn, "SELECT id, audience FROM entities "
                              "WHERE NOT is_me AND audience IS NOT NULL LIMIT 1")
        with conn.cursor() as cur:
            cur.execute("UPDATE entities SET audience = 'whatever_i_say', "
                        "audience_locked = TRUE WHERE id = %s", (victim[0],))
        audiences.run_apply(cfg, conn)
        check("a label I set by hand survives re-clustering",
              db.scalar(conn, "SELECT audience FROM entities WHERE id = %s",
                        (victim[0],)), "whatever_i_say")
        check("and any word is accepted as one",
              audiences.slug("My Cofounder!", ""), "my_cofounder")

        # ------------------------------------- 5. segments pick the groups up unchanged
        segment.run(cfg, conn)
        check("segments carry the derived labels",
              db.scalar(conn, "SELECT count(DISTINCT audience) FROM segments "
                              "WHERE audience <> 'unlabeled'"), lambda n: n >= 2)
        check("nothing is left unlabelled now that clustering fills it",
              db.scalar(conn, "SELECT count(*) FROM segments "
                              "WHERE audience = 'unlabeled'"), 0)

        # --------------------------------------------- the principle, as a guard test
        src = Path("agent/audiences.py").read_text(encoding="utf-8")
        # The module docstring explains which vocabulary was removed and why, so it
        # names those words. Scan what the module executes instead.
        tree = ast.parse(src)
        doc = ast.get_docstring(tree) or ""
        code = src.replace(doc, "", 1)
        check("no relationship vocabulary survives in the layer",
              [w for w in ("close_friend", "work_colleague", "startup_professional",
                           "AUDIENCES = [") if w in code], [])
        seg = Path("agent/segment.py").read_text(encoding="utf-8")
        check("nor in segment.py", "AUDIENCES = [" in seg, False)
        patterns = re.findall(
            r"re\.(?:compile|search|match|findall|sub)\(\s*r?[\"']([^\"']*)", code)
        worded = [pat for pat in patterns
                  if re.search(r"[A-Za-z]{3,}", re.sub(r"\\[A-Za-z]", "", pat))]
        check("no pattern in the layer enumerates words", worded, [])
        knobs = [key for key in cfg if key.startswith("audience_")
                 and re.search(r"group_names|labels|vocab", key)]
        check("no vocabulary is reachable as a knob", knobs, [])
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
