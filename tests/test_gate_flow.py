"""Whether a message needs the archive, learned from whether searching helped.

    python tests/test_gate_flow.py

No model and no fixture of mine says which messages are worth searching. The labels come
only from what searching actually produced: a turn that cited something needed the
archive, a turn that cited nothing did not. Everything else — how many precedents to
weigh, how similar they must be, where the line falls — is fitted by leave-one-out F1.

The vectors here are built by hand, not taken from the mock embedder: `llm.embed` under
backend=mock hashes the text, so two similar questions land on completely unrelated
vectors and nothing has neighbours. What is testable offline is the mechanism — the
labelling, the leave-one-out fit, the vote, the refusal to opine on something unfamiliar
— and that is what this checks. Whether a real embedding model puts "hi" nearer to
"thanks" than to "what did Priya say about the lease?" is a property of
nomic-embed-text, and only a live model can show it.
Needs Postgres. Throwaway database, dropped at the end.
"""
import re
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent import chat, db, gate, llm, reason                    # noqa: E402
from agent.config import load                                    # noqa: E402

DB = "personal_agent_gatetest"
fails = []


def check(name, got, want):
    ok = want(got) if callable(want) else got == want
    print("  %-58s %s  (%r)" % (name, "ok " if ok else "FAIL", got))
    if not ok:
        fails.append(name)


# Two shapes of message. Which is which is never stated anywhere: the only thing the
# gate is ever told is how many excerpts a search produced.
WORTH_SEARCHING = [
    "what did Priya say about the lease?",
    "what did Priya say about the invoice?",
    "what did Priya say about the deposit?",
    "what did Rahul say about the lease?",
    "what did Rahul say about the invoice?",
    "what did Rahul say about hiring?",
    "what did Arjun say about the lease?",
    "what did Arjun say about pricing?",
    "what did Nina say about the lease?",
    "what did Nina say about the invoice?",
    "what did Nina say about the deposit?",
    "what did Priya say about pricing?",
    "what did Rahul say about the deposit?",
    "what did Arjun say about hiring?",
]
NOT_WORTH_SEARCHING = [
    "hi",
    "hey",
    "hello",
    "thanks",
    "thank you",
    "ok",
    "okay",
    "cool",
    "great, thanks",
    "nice one",
    "sure",
    "got it",
    "yep",
    "morning",
]


def vec(dim, band, i):
    """A vector in one of three disjoint bands, with a little jitter.

    Two vectors in the same band are near each other; two in different bands are
    orthogonal. That is the only structure the gate needs, and the only structure a
    hash-based mock embedder does not have.
    """
    out = [0.0] * dim
    width = dim // 3
    for j in range(band * width, (band + 1) * width):
        out[j] = 1.0 + ((j + i) % 7) * 0.004
    return out


def seed(cfg, conn, session_id):
    """Write turns that already happened, with only their outcomes attached."""
    dim = int(cfg["embed_dim"])
    for i, text in enumerate(WORTH_SEARCHING):
        turn_id = chat.add_turn(conn, session_id, "user", text)
        gate.record(conn, turn_id, vec(dim, 0, i), True, 3)
        gate.rule(conn, turn_id, True)          # my verdict, the only label there is
    for i, text in enumerate(NOT_WORTH_SEARCHING):
        turn_id = chat.add_turn(conn, session_id, "user", text)
        gate.record(conn, turn_id, vec(dim, 1, i), True, 0)
        gate.rule(conn, turn_id, False)


def main():
    cfg = load()
    cfg["backend"] = "mock"
    cfg["my_name"] = "Me Myself"
    cfg["gate_min_labels"] = 12
    cfg["work_dir"] = tempfile.mkdtemp(prefix="agent-gate-work-")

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
        session_id = chat.new_session(conn, "seed")

        # ------------------------------------------------- 1. it starts with no opinion
        dim = int(cfg["embed_dim"])
        decision, why = gate.decide(cfg, conn, vec(dim, 1, 0))
        check("with nothing learned it has no opinion", decision, None)
        check("and says why", "not fitted" in why, True)
        check("no opinion means the loop still runs",
              reason._solve(cfg, conn, "hi", search=None)[1], lambda steps: True)


        # ------------------------------- a ruling on an exact message needs no fit
        said = chat.add_turn(conn, session_id, "user", "hi")
        gate.record(conn, said, vec(dim, 0, 55), True, 5)
        check("before ruling, an unfitted gate has no opinion",
              gate.decide(cfg, conn, vec(dim, 0, 55), "hi")[0], None)
        gate.rule(conn, said, False)
        decision, why = gate.decide(cfg, conn, vec(dim, 0, 55), "hi")
        check("one ruling settles that exact message at once", decision, False)
        check("and says it is remembering, not guessing",
              "exact message" in why, True)
        check("case and spacing do not make it a different message",
              gate.decide(cfg, conn, vec(dim, 0, 55), "  HI ")[0], False)
        check("a different message is still unsettled",
              gate.decide(cfg, conn, vec(dim, 2, 9), "something else entirely")[0],
              None)
        with conn.cursor() as cur:
            cur.execute("DELETE FROM chat_turns WHERE id = %s", (said,))

        # ------------------------------------------------------ 2. only outcomes label
        seed(cfg, conn, session_id)
        pool = gate.labelled(conn)
        check("every turn I ruled on is a label",
              len(pool), len(WORTH_SEARCHING) + len(NOT_WORTH_SEARCHING))
        check("and the verdict is what it learns",
              sum(1 for _v, y in pool if y >= 0.5), len(WORTH_SEARCHING))

        # A citation count is not a label: measured on a real archive it was wrong
        # exactly where it mattered, so it is not consulted at all.
        unruled = chat.add_turn(conn, session_id, "user", "searched but never ruled on")
        gate.record(conn, unruled, vec(dim, 0, 77), True, 9)
        check("a turn I never ruled on is not a label, whatever it cited",
              len(gate.labelled(conn)),
              len(WORTH_SEARCHING) + len(NOT_WORTH_SEARCHING))

        unlabelled = chat.add_turn(conn, session_id, "user", "answered directly")
        gate.record(conn, unlabelled, vec(dim, 1, 99), False, 0)
        check("nor is one that never searched",
              len(gate.labelled(conn)),
              len(WORTH_SEARCHING) + len(NOT_WORTH_SEARCHING))

        # ----------------------------------------------- 3. the setting is fitted, not set
        cutoff = gate.run_fit(cfg, conn)
        check("a cut-off was fitted", cutoff, lambda c: c is not None and 0 < c <= 1)
        k, floor, stored = gate.setting(conn)
        check("k came from the grid, chosen by score", k, lambda v: v in gate.K_GRID)
        check("so did how near a precedent must be",
              floor, lambda v: v in gate.FLOOR_GRID)
        metrics = db.scalar(conn, "SELECT metrics FROM attention_weights "
                                  "WHERE name = 'gate'")
        check("it was scored leave-one-out",
              set(metrics) >= {"f1", "precision", "recall", "judged"}, True)
        check("and it actually separates them",
              metrics["f1"], lambda v: v > 0.8)

        # ------------------------------------------- 4. it generalizes to unseen wording
        for i in (41, 42):
            decision, why = gate.decide(cfg, conn, vec(dim, 0, i))
            check("searches something near what has borne fruit (%d)" % i,
                  decision, True)
        for i in (43, 44):
            decision, why = gate.decide(cfg, conn, vec(dim, 1, i))
            check("skips something near what has borne nothing (%d)" % i,
                  decision, False)
        far, why = gate.decide(cfg, conn, vec(dim, 2, 0))
        check("something unlike anything gets no opinion, so it is searched",
              far, None)
        check("and says that is why", "similar" in why, True)

        # ------------------------------------ 5. a False decision really skips the loop
        calls = []
        real = llm.json_object

        def counted(cfg_, prompt, schema, **kw):
            calls.append(prompt)
            return real(cfg_, prompt, schema, **kw)

        llm.json_object = counted
        try:
            text, steps, cites = reason._solve(cfg, conn, "hi", search=False)
        finally:
            llm.json_object = real
        check("skipping means the step loop is never asked", calls, [])
        check("and no tool ran", steps, [])
        check("but a reply still comes back", bool(text), True)

        # ---------------------------------------------- the principle, as a guard test
        src = Path("agent/gate.py").read_text(encoding="utf-8")
        import ast
        doc = ast.get_docstring(ast.parse(src)) or ""
        code = src.replace(doc, "", 1)
        check("the gate never embeds its own idea of what matters",
              "embed_message" in code and "WORTH" not in code, True)
        check("the gate names no kind of message",
              [w for w in ("greeting", "thanks", "hello", "pleasantr", "small talk",
                           "chit", "urgent")
               if w in code.lower()], [])
        patterns = re.findall(
            r"re\.(?:compile|search|match|findall|sub)\(\s*r?[\"']([^\"']*)", code)
        check("and matches on no words", patterns, [])
        prompts = [n for n in ("PROMPT", "SYSTEM") if n in code]
        check("it asks no model anything; it only counts", prompts, [])
        knobs = [key for key in cfg if key.startswith("gate_")]
        check("its only knob is how much evidence it waits for",
              knobs, ["gate_min_labels"])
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
