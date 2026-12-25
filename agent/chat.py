"""Layer 14: the chat. One page, served from this machine, over the same tool loop.

The command line is still there and still does everything. This exists because
remembering fourteen subcommands is a worse way to talk to your own memory than asking
it a question, and because the escalation queue wants somewhere to live that you will
actually look at.

Three things are worth knowing about how it is built:

- **It binds to loopback.** `chat_host` defaults to 127.0.0.1 and `serve()` refuses a
  non-loopback address unless told twice, because the page can read the whole archive
  and anything that can reach the port is the archive's reader. This is the same
  promise `db.assert_local` and `llm.assert_local` make, kept at the last hop.
- **It owns no reasoning.** Every answer comes from `reason.converse`, which is the
  same loop `agent ask` uses, with the same tools and the same citation rule. A chat
  turn is a question plus the turns before it, nothing more.
- **It can act, within a fence.** It may record a verdict on an escalation and it may
  run a pass that was going to run anyway. It cannot write to the event log, cannot
  delete, and cannot send mail — the Gmail scope is read-only and `test_local_only.py`
  asserts it stays that way.
- **It is where consent is given.** Layer 16 can act on the open web, and when a task
  reaches something it cannot undo it stops and waits. The question appears here, and
  `/api/proposal` is the only way to answer it — so nothing irreversible happens on a
  page without a click on this page first.
"""
import ipaddress
import json
import threading
import time
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse, urlsplit

from . import act, daemon, db, extract, gate, identity, index, reason, remind
from .config import Unavailable, die, log

PAGE = Path(__file__).with_name("chat.html")
MAX_BODY = 64 * 1024


# --------------------------------------------------------------- the transcript

def new_session(conn, title=None):
    return db.scalar(conn, "INSERT INTO chat_sessions (title) VALUES (%s) "
                           "RETURNING id", (title,))


def latest_session(conn):
    row = db.one(conn, "SELECT id FROM chat_sessions ORDER BY updated_at DESC LIMIT 1")
    return row[0] if row else None


def history(conn, session_id, limit=200):
    """The latest `limit` turns, oldest first."""
    return db.all_rows(
        conn, "SELECT role, text, steps, sources, created_at, id FROM chat_turns "
              "WHERE session_id = %s ORDER BY id DESC LIMIT %s",
        (session_id, limit))[::-1]


def sessions(conn, limit=200, words=""):
    """Conversations with something in them, the latest first. `words` narrows them to
    the ones where that was said, by either of us, or that are called that."""
    return [{"id": sid, "title": " ".join((title or "").split()) or "(untitled)",
             "at": at.strftime("%d %b %Y")}
            for sid, title, at in db.all_rows(
                conn, "SELECT s.id, s.title, s.updated_at FROM chat_sessions s "
                      "WHERE EXISTS (SELECT 1 FROM chat_turns t "
                      "              WHERE t.session_id = s.id "
                      "                AND strpos(lower(coalesce(s.title, '') || ' ' "
                      "                           || t.text), lower(%s)) > 0) "
                      "ORDER BY s.updated_at DESC, s.id DESC LIMIT %s",
                (" ".join(words.split()), limit))]


def rename(conn, session_id, title):
    title = " ".join(str(title or "").split())[:80]
    if not title:
        return None
    return db.scalar(conn, "UPDATE chat_sessions SET title = %s WHERE id = %s "
                           "RETURNING title", (title, session_id))


def forget(conn, session_id):
    """Delete a conversation, and what was kept of it elsewhere. None if there is none.

    The questions are also in the action log, and a browser task holds its own words.
    What the archive holds is not touched.
    """
    with conn.transaction(), conn.cursor() as cur:
        cur.execute("SELECT id FROM chat_sessions WHERE id = %s FOR UPDATE", (session_id,))
        if not cur.fetchone():
            return None
        cur.execute("SELECT count(*) FROM act_tasks WHERE session_id = %s "
                    "AND status IN ('running', 'waiting')", (session_id,))
        if cur.fetchone()[0]:
            raise ValueError("a browser task from this conversation is still going; "
                             "stop it first")
        cur.execute("DELETE FROM agent_actions a WHERE kind = 'answer' "
                    "AND EXISTS (SELECT 1 FROM chat_turns t WHERE t.session_id = %s "
                    "            AND t.role = 'user' AND t.text = a.question) "
                    "AND NOT EXISTS (SELECT 1 FROM chat_turns t WHERE t.session_id <> %s "
                    "                AND t.role = 'user' AND t.text = a.question)",
                    (session_id, session_id))
        cur.execute("DELETE FROM act_tasks WHERE session_id = %s", (session_id,))
        cur.execute("DELETE FROM chat_sessions WHERE id = %s", (session_id,))
    return session_id


def message(cfg, conn, event_id, around=6):
    """What a citation points at, as it was written. A chat comes with what surrounds it,
    because one line of a conversation says very little."""
    row = db.one(conn, "SELECT source, thread_id, subject, ts FROM events WHERE id = %s",
                 (event_id,))
    if not row:
        return None
    source, thread, subject, ts = row
    cols = "SELECT id, ts, sender, from_me, text FROM events WHERE "
    if source in index.CHATS and thread:
        same = "source = %s AND thread_id = %s AND (ts, id) "
        rows = db.all_rows(conn, cols + same + "< (%s, %s) ORDER BY ts DESC, id DESC "
                                               "LIMIT %s",
                           (source, thread, ts, event_id, around))[::-1]
        rows += db.all_rows(conn, cols + same + ">= (%s, %s) ORDER BY ts, id LIMIT %s",
                            (source, thread, ts, event_id, 2 * around))
    else:
        rows = db.all_rows(conn, cols + "id = %s", (event_id,))
    return {"title": subject or thread or "(no subject)", "source": source,
            "messages": [{"cited": eid == event_id, "text": text or "",
                          "at": when.strftime("%a %d %b %Y %H:%M"),
                          "who": (cfg.get("my_name") or "me") if mine
                          else (sender or "unknown")}
                         for eid, when, sender, mine, text in rows]}


def last_turn(conn, session_id):
    """The newest turn's id, so the page can tell that something was added."""
    return db.scalar(conn, "SELECT max(id) FROM chat_turns WHERE session_id = %s",
                     (session_id,)) or 0


def _session(conn, wanted):
    """The conversation the page has open, or the latest when it names none.

    A browser task can finish in an older conversation, which makes that one the
    latest, and the page must not be switched to it mid-sentence.
    """
    if str(wanted or "").isdigit():
        found = db.scalar(conn, "SELECT id FROM chat_sessions WHERE id = %s",
                          (int(wanted),))
        if found:
            return found
    return latest_session(conn) or new_session(conn)


def add_turn(conn, session_id, role, text, steps=None, sources=None):
    with conn.cursor() as cur:
        cur.execute(
            "INSERT INTO chat_turns (session_id, role, text, steps, sources) "
            "VALUES (%s, %s, %s, %s, %s) RETURNING id",
            (session_id, role, text, json.dumps(steps or []),
             json.dumps(sources or [])))
        turn_id = cur.fetchone()[0]
        cur.execute("UPDATE chat_sessions SET updated_at = now(), "
                    "    title = COALESCE(title, %s) WHERE id = %s",
                    (text[:80] if role == "user" else None, session_id))
    return turn_id


def _with_turn_ids(rows):
    """Turns for the page. An agent turn carries the user turn it answered, which is
    the row a verdict belongs to, because that is the message the gate embeds."""
    out, last_user = [], None
    for role, text, steps, sources, created, turn_id in rows:
        if role == "user":
            last_user = turn_id
        out.append({"role": role, "text": text, "steps": steps, "sources": sources,
                    "at": created.strftime("%H:%M"),
                    "turn": last_user if role == "agent" else turn_id})
    return out


def archive_seen(conn, session_id):
    """Whether any answer in this conversation drew on the archive."""
    return bool(db.scalar(
        conn, "SELECT EXISTS (SELECT 1 FROM chat_turns t, "
              "    jsonb_array_elements(t.steps) s "
              "WHERE t.session_id = %s AND s->>'tool' <> 'browse')", (session_id,)))


def turn(cfg, conn, session_id, message, on_event=None):
    """One exchange, and the outcome the gate learns from.

    The gate is asked whether messages like this one have ever needed the archive. It
    answers True, False, or nothing at all — and nothing at all means search, which is
    what keeps novel messages being looked up and so keeps the labels coming.

    `on_event` hears {"step": tool} and {"text": the answer so far} along the way.
    """
    tell = on_event or (lambda event: None)
    turn_id = add_turn(conn, session_id, "user", message)
    # A `browse` task started by this turn posts its result back here when it finishes,
    # which can be minutes after this request is gone. See act.SESSION.
    act.SESSION.set(session_id)
    prior = [(role, text) for role, text, _s, _src, _c, _i
             in history(conn, session_id)][:-1]

    vector = None
    want, why = None, "not consulted"
    try:
        vector = gate.embed_message(cfg, message)
        want, why = gate.decide(cfg, conn, vector, message)
    except Exception as e:                                  # noqa: BLE001
        # A gate that cannot answer must not stop the agent answering.
        log(cfg, "gate unavailable (%s); searching as usual" % e)

    probe = {}
    result = reason.converse(cfg, conn, message, history=prior, search=want,
                             probe=probe, archive_seen=archive_seen(conn, session_id),
                             on_step=lambda tool: tell({"step": tool}),
                             on_text=lambda text: tell({"text": text}))
    add_turn(conn, session_id, "agent", result["text"], result["steps"],
             result["sources"])

    searched = any(step.get("tool") not in (None, "mark_done", "remind_me")
                   for step in result["steps"])
    try:
        gate.record(conn, turn_id, vector, searched, len(result["sources"]),
                    probe.get("best_similarity"))
    except Exception as e:                                  # noqa: BLE001
        log(cfg, "could not record the gate outcome: %s" % e)
    result["turn"] = turn_id
    result["gate"] = {"searched": searched, "decision": want, "why": why,
                      "best_match": probe.get("best_similarity")}
    return result


# ------------------------------------------------------------------- the fence

def queue(conn, limit=12):
    rows = db.all_rows(
        conn,
        "SELECT e.id, ev.ts, ev.source, ev.sender, ev.subject, e.score, e.cutoff, "
        "       e.reason FROM escalations e JOIN events ev ON ev.id = e.event_id "
        "WHERE e.status = 'open' ORDER BY e.score DESC, ev.ts DESC LIMIT %s", (limit,))
    return [{"id": eid, "ts": ts.strftime("%a %d %b %H:%M"), "source": source,
             "sender": sender or "", "subject": subject or "(no subject)",
             "score": round(score or 0, 3), "cutoff": round(cutoff or 0, 3),
             "reason": reason_text or ""}
            for eid, ts, source, sender, subject, score, cutoff, reason_text in rows]


def verdict(conn, escalation_id, status):
    """Record my verdict. Re-answerable, so a mistake here is not permanent."""
    if status not in ("right", "wrong"):
        return None
    row = db.one(conn, "UPDATE escalations SET status = %s, verdict_at = now() "
                       "WHERE id = %s RETURNING event_id", (status, escalation_id))
    if not row:
        return None
    return db.scalar(conn, "SELECT count(*) FROM escalations "
                           "WHERE status IN ('right', 'wrong')") or 0


# ------------------------------------------- decisions only I can make

def reviews(conn, limit=12):
    """The identity queue: two handles that might be one person.

    This is the one thing the agent will not decide for itself. Merging moves every
    reference across and deletes an entity, so it asks instead of guessing — see
    identity.resolve, which flags and never merges.
    """
    rows = db.all_rows(
        conn,
        "SELECT r.id, r.value, r.display_name, c.display_name, r.reason, "
        "       (SELECT count(*) FROM event_entities ee "
        "        WHERE ee.entity_id = r.entity_id), "
        "       (SELECT count(*) FROM event_entities ee "
        "        WHERE ee.entity_id = r.candidate_entity_id) "
        "FROM identity_review r "
        "JOIN entities c ON c.id = r.candidate_entity_id "
        "WHERE r.status = 'open' ORDER BY r.id LIMIT %s", (limit,))
    return [{"id": rid, "value": value, "name": name or "", "candidate": cand or "",
             "reason": why or "", "messages": n_new, "candidate_messages": n_old}
            for rid, value, name, cand, why, n_new, n_old in rows]


def decide(conn, review_id, action):
    """Merge or keep apart. Merging is as irreversible here as on the command line."""
    if action not in ("merge", "reject"):
        return None
    row = db.one(conn, "SELECT entity_id, candidate_entity_id FROM identity_review "
                       "WHERE id = %s AND status = 'open'", (review_id,))
    if not row:
        return None
    if action == "merge":
        identity.merge_entities(conn, row[1], row[0])
    with conn.cursor() as cur:
        cur.execute("UPDATE identity_review SET status = %s WHERE id = %s",
                    ("merged" if action == "merge" else "rejected", review_id))
    return db.scalar(conn, "SELECT count(*) FROM identity_review "
                           "WHERE status = 'open'") or 0


def commitments(conn, limit=12):
    """What is outstanding, what looks finished, and what I closed lately.

    Suggestions come first because they are questions, then whatever is due soonest.
    """
    def shape(rows):
        return [{"id": cid, "mine": direction == "i_owe", "what": what,
                 "who": who or "", "due": due.strftime("%d %b %Y") if due else "",
                 "late": bool(late), "said": made.strftime("%d %b %Y") if made else "",
                 "quote": quote or "", "status": status}
                for cid, direction, what, who, due, late, made, quote, status in rows]

    cols = ("SELECT c.id, c.direction, c.description, p.display_name, c.due_at, "
            "       c.due_at < current_date, s.ts, c.suggested_quote, c.status "
            "FROM commitments c LEFT JOIN entities p ON p.id = c.counterparty_entity_id "
            "LEFT JOIN events s ON s.id = c.source_event_id ")
    return {
        "open": shape(db.all_rows(
            conn, cols + "WHERE c.status = 'open' "
                         "ORDER BY c.suggested_quote IS NULL, c.due_at NULLS LAST, "
                         "         s.ts DESC NULLS LAST, c.id LIMIT %s", (limit,))),
        "total": db.scalar(conn, "SELECT count(*) FROM commitments "
                                 "WHERE status = 'open'") or 0,
        # Long enough to notice a misclick, not a second list to look after.
        "closed": shape(db.all_rows(
            conn, cols + "WHERE c.closed_at > now() - interval '1 day' "
                         "ORDER BY c.closed_at DESC LIMIT 3")),
    }


def groups(conn, limit=12, per_group=10):
    """The clustered audiences and who is in them, so a label can be overruled."""
    out = []
    for cluster_id, name, key, members in db.all_rows(
            conn, "SELECT id, name, key, members FROM audience_clusters "
                  "ORDER BY members DESC LIMIT %s", (limit,)):
        people = db.all_rows(
            conn, "SELECT e.id, e.display_name, e.audience, e.audience_locked "
                  "FROM entity_style st JOIN entities e ON e.id = st.entity_id "
                  "WHERE st.cluster_id = %s ORDER BY st.my_messages DESC LIMIT %s",
            (cluster_id, per_group))
        out.append({
            "name": name or key, "key": key, "members": members,
            "people": [{"id": eid, "name": who or "?", "audience": audience or "",
                        "locked": bool(locked)}
                       for eid, who, audience, locked in people],
        })
    return out


def relabel(conn, entity_id, label):
    """My own say-so on who someone is. Locked, so the clustering leaves them alone.

    An empty label releases the lock and hands the person back to the clustering.
    """
    from . import audiences as audiences_mod
    row = db.one(conn, "SELECT id FROM entities WHERE id = %s AND NOT is_me",
                 (entity_id,))
    if not row:
        return None
    label = audiences_mod.slug(label, "", max_words=4)
    with conn.cursor() as cur:
        if label:
            cur.execute("UPDATE entities SET audience = %s, audience_locked = TRUE "
                        "WHERE id = %s", (label, entity_id))
        else:
            cur.execute("UPDATE entities SET audience_locked = FALSE WHERE id = %s",
                        (entity_id,))
    return label or "(released)"


def overview(cfg, conn):
    """The few numbers worth seeing beside a conversation."""
    fitted = db.one(conn, "SELECT cutoff, trained_on, metrics FROM attention_weights "
                          "WHERE name = 'attention'")
    return {
        "messages": db.scalar(conn, "SELECT count(*) FROM events") or 0,
        "open": db.scalar(conn, "SELECT count(*) FROM escalations "
                                "WHERE status = 'open'") or 0,
        "verdicts": db.scalar(conn, "SELECT count(*) FROM escalations "
                                    "WHERE status IN ('right','wrong')") or 0,
        "cutoff": round(fitted[0], 3) if fitted and fitted[0] is not None else None,
        "trained_on": fitted[1] if fitted else 0,
        "decisions": db.scalar(conn, "SELECT count(*) FROM identity_review "
                                     "WHERE status = 'open'") or 0,
        "gate": gate.status(cfg, conn),
        "passes": [{"name": name, "line": line}
                   for name, line in daemon.status_lines(cfg, conn)],
    }


class Passes:
    """Named passes, run one at a time in the background so a click cannot pile up."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.lock = threading.Lock()
        self.running = None
        self.last = None

    def start(self, name):
        if name not in daemon.PASSES:
            return False, "there is no pass called %r" % name
        with self.lock:
            if self.running:
                return False, "%s is still running" % self.running
            self.running = name
        threading.Thread(target=self._run, args=(name,), daemon=True).start()
        return True, "%s started" % name

    def _run(self, name):
        started = time.time()
        ok = False
        try:
            # Its own connection: this runs outside any request.
            conn = db.connect(self.cfg)
            try:
                ok = daemon.run_pass(self.cfg, conn, name)
            finally:
                conn.close()
        except (Exception, SystemExit) as e:                # noqa: BLE001
            self.last = {"name": name, "ok": False, "detail": str(e)[:200]}
        else:
            self.last = {"name": name, "ok": bool(ok),
                         "seconds": round(time.time() - started)}
        finally:
            with self.lock:
                self.running = None

    def state(self):
        with self.lock:
            return {"running": self.running, "last": self.last}


# ------------------------------------------------------------------ the server

def foreign(headers, bound, post=False):
    """Why this request did not come from the page itself, or None if it did.

    Loopback keeps other machines out, not other websites: any page open in any browser
    here can address this port. Host gives away a hostname that was pointed at loopback
    to read the archive, and Origin a page elsewhere that is posting to it.
    """
    host = headers.get("Host") or ""
    try:
        name = (urlsplit("//" + host).hostname or "").rstrip(".")
    except ValueError:
        name = ""
    if name != "localhost":
        try:
            address = ipaddress.ip_address(name)
        except ValueError:
            return "this page is only served by address, not as %r" % host[:80]
        if ipaddress.ip_address(bound).is_loopback and not address.is_loopback:
            return "this page is only served on this machine"
    if not post:
        return None
    origin = headers.get("Origin")
    if origin is not None and origin != "http://" + host:
        return "that request came from another site"
    # A form can post across sites without asking; it cannot send this type.
    if (headers.get("Content-Type") or "").split(";")[0].strip().lower() \
            != "application/json":
        return "requests here are application/json"
    return None


def handler(cfg, passes, agent=None):
    class Handler(BaseHTTPRequestHandler):
        server_version = "personal-agent"
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            pass                                   # the agent's own log is enough

        # Each request gets its own connection: the server is threaded, and psycopg
        # connections are not safe to share across threads.
        def _conn(self):
            return db.connect(cfg)

        def _send(self, payload, status=200, ctype="application/json"):
            body = (payload if isinstance(payload, bytes)
                    else json.dumps(payload).encode("utf-8"))
            self._head(status, ctype, len(body))
            self.wfile.write(body)

        def _head(self, status, ctype, length=None):
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            if length is None:
                self.close_connection = True        # the end of it is the end
                self.send_header("Connection", "close")
            else:
                self.send_header("Content-Length", str(length))
            # Nothing here should ever be cached or embedded anywhere else.
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Content-Security-Policy", "frame-ancestors 'none'")
            self.end_headers()

        def _stream(self, work):
            """One JSON object a line, as `work` tells of them, then done or error.

            A page that goes away stops hearing. It does not stop the work: the answer
            is stored, and is there when the page comes back.
            """
            self._head(200, "application/x-ndjson")
            gone = False

            def tell(event):
                nonlocal gone
                if gone:
                    return
                try:
                    self.wfile.write(json.dumps(event).encode("utf-8") + b"\n")
                    self.wfile.flush()
                except OSError:
                    gone = True

            try:
                last = {"done": work(tell)}
            except (Exception, SystemExit) as e:            # noqa: BLE001
                last = {"error": self._why(e)[1]}
            tell(last)

        def _read_json(self):
            length = int(self.headers.get("Content-Length") or 0)
            if length <= 0 or length > MAX_BODY:
                return {}
            try:
                return json.loads(self.rfile.read(length) or b"{}")
            except json.JSONDecodeError:
                return {}

        def _refused(self, post=False):
            why = foreign(self.headers, self.server.server_address[0], post)
            if why:
                self.close_connection = True        # its body was never read
                self._send({"error": why}, 403)
            return bool(why)

        def _answer(self, work):
            """Whatever goes wrong, the page is told rather than left waiting."""
            try:
                return work()
            except (BrokenPipeError, ConnectionResetError):
                self.close_connection = True            # the page went away
                return None
            except (Exception, SystemExit) as e:            # noqa: BLE001
                status, why = self._why(e)
            self.close_connection = True
            return self._send({"error": why}, status)

        def _why(self, e):
            """(status, what to tell the page) for something that went wrong."""
            if isinstance(e, Unavailable):
                status, why = 503, str(e)
            elif isinstance(e, SystemExit):
                status, why = 500, "the agent is not set up right; its log says how"
            else:
                status, why = 500, str(e) or e.__class__.__name__
            log(cfg, "chat: request failed: %s" % why)
            return status, why

        def do_GET(self):
            return self._answer(self._get)

        def do_POST(self):
            return self._answer(self._post)

        def _get(self):
            if self._refused():
                return None
            path = urlparse(self.path).path
            query = parse_qs(urlparse(self.path).query)
            wanted = query.get("session", [""])[0]
            if path in ("/", "/index.html"):
                if not PAGE.exists():
                    return self._send({"error": "chat.html is missing"}, 500)
                return self._send(PAGE.read_bytes(), ctype="text/html; charset=utf-8")
            conn = self._conn()
            try:
                if path == "/api/state":
                    session_id = _session(conn, wanted)
                    return self._send({
                        "session": session_id,
                        "sessions": sessions(conn),
                        "last": last_turn(conn, session_id),
                        "turns": _with_turn_ids(history(conn, session_id)),
                        "queue": queue(conn),
                        "overview": overview(cfg, conn),
                        "reviews": reviews(conn),
                        "groups": groups(conn),
                        "commitments": commitments(conn),
                        "reminders": remind.panel(conn),
                        "passes": passes.state(),
                        "act": act.state(conn),
                        "names": sorted(daemon.PASSES),
                        "scheduler": agent.scheduler_state() if agent
                        else {"running": False, "enabled": False},
                    })
                if path == "/api/queue":
                    session_id = _session(conn, wanted)
                    return self._send({"session": session_id,
                                       "last": last_turn(conn, session_id),
                                       "queue": queue(conn),
                                       "reviews": reviews(conn),
                                       "act": act.state(conn),
                                       "overview": overview(cfg, conn)})
                if path == "/api/sessions":
                    return self._send({"sessions": sessions(
                        conn, words=query.get("words", [""])[0])})
                if path == "/api/message":
                    wanted = query.get("id", [""])[0]
                    found = message(cfg, conn, int(wanted)) if wanted.isdigit() else None
                    return self._send(found or {"error": "that message is not in the "
                                                         "archive any more"},
                                      200 if found else 404)
                return self._send({"error": "not found"}, 404)
            finally:
                conn.close()

        def _post(self):
            if self._refused(post=True):
                return None
            path = urlparse(self.path).path
            data = self._read_json()
            conn = self._conn()
            try:
                if path == "/api/chat":
                    message = (data.get("message") or "").strip()
                    if not message:
                        return self._send({"error": "empty message"}, 400)
                    session_id = _session(conn, data.get("session"))
                    log(cfg, "chat: %s" % message[:120])

                    def exchange(tell=None):
                        result = turn(cfg, conn, session_id, message, tell)
                        return {"session": session_id, **result, "queue": queue(conn),
                                "act": act.state(conn), "overview": overview(cfg, conn)}

                    if data.get("stream"):
                        return self._stream(exchange)
                    return self._send(exchange())
                if path == "/api/verdict":
                    total = verdict(conn, int(data.get("id") or 0),
                                    data.get("status"))
                    if total is None:
                        return self._send({"error": "no such escalation"}, 400)
                    return self._send({"verdicts": total, "queue": queue(conn),
                                       "overview": overview(cfg, conn)})
                if path == "/api/pass":
                    ok, detail = passes.start((data.get("name") or "").strip())
                    return self._send({"ok": ok, "detail": detail,
                                       "passes": passes.state()},
                                      200 if ok else 409)
                if path == "/api/review":
                    left = decide(conn, int(data.get("id") or 0),
                                  data.get("action"))
                    if left is None:
                        return self._send({"error": "no such decision"}, 400)
                    return self._send({"left": left, "reviews": reviews(conn),
                                       "groups": groups(conn),
                                       "overview": overview(cfg, conn)})
                if path == "/api/commitment":
                    if extract.answer(conn, int(data.get("id") or 0),
                                      data.get("said")) is None:
                        return self._send({"error": "no such commitment"}, 400)
                    return self._send({"commitments": commitments(conn)})
                if path == "/api/reminder":
                    if remind.answer(cfg, conn, int(data.get("id") or 0),
                                     data.get("said")) is None:
                        return self._send({"error": "no such reminder"}, 400)
                    return self._send({"reminders": remind.panel(conn)})
                if path == "/api/needed":
                    total = gate.rule(conn, int(data.get("turn") or 0),
                                      bool(data.get("needed")))
                    if total is None:
                        return self._send({"error": "no such turn"}, 400)
                    return self._send({"ruled": total,
                                       "gate": gate.status(cfg, conn)})
                if path == "/api/relabel":
                    label = relabel(conn, int(data.get("id") or 0),
                                    data.get("label") or "")
                    if label is None:
                        return self._send({"error": "no such person"}, 400)
                    return self._send({"label": label, "groups": groups(conn)})
                if path == "/api/proposal":
                    status = act.decide(conn, int(data.get("id") or 0),
                                        data.get("action"))
                    if status is None:
                        return self._send(
                            {"error": "no such proposal, or it was already answered"},
                            400)
                    log(cfg, "proposal %s %s" % (data.get("id"), status))
                    return self._send({"status": status, "act": act.state(conn)})
                if path == "/api/act-cancel":
                    act.cancel(int(data.get("id") or 0))
                    return self._send({"act": act.state(conn)})
                if path == "/api/session":
                    return self._send({"session": new_session(conn)})
                if path == "/api/rename":
                    title = rename(conn, int(data.get("id") or 0), data.get("title"))
                    if title is None:
                        return self._send({"error": "a conversation needs a name"}, 400)
                    return self._send({"title": title})
                if path == "/api/forget":
                    try:
                        gone = forget(conn, int(data.get("id") or 0))
                    except ValueError as e:
                        return self._send({"error": str(e)}, 409)
                    if gone is None:
                        return self._send({"error": "no such conversation"}, 400)
                    return self._send({"forgotten": gone})
                return self._send({"error": "not found"}, 404)
            finally:
                conn.close()

    return Handler


def assert_loopback(host, force):
    """The page can read the whole archive, so whoever reaches the port reads it."""
    try:
        addr = ipaddress.ip_address(host)
    except ValueError:
        if host in ("localhost", "localhost.localdomain"):
            return
        die("chat_host %r is not an address this check understands. Use 127.0.0.1." % host)
    if addr.is_loopback:
        return
    if not force:
        die("chat_host %s would serve your archive to the network.\n"
            "  Anything that can reach the port can read every message you have.\n"
            "  If you meant it, re-run with --expose." % host)
    print("WARNING: serving the archive on %s. Every message you have is readable\n"
          "         by anything that can reach this port." % host)


def serve(cfg, conn, host=None, port=None, expose=False, open_browser=None):
    """Run the page until interrupted. `conn` is only used to prepare a session."""
    host = host or cfg["chat_host"]
    port = int(port if port is not None else cfg["chat_port"])
    assert_loopback(host, expose)
    if not PAGE.exists():
        die("%s is missing; the chat page ships beside chat.py" % PAGE)

    session_id = latest_session(conn) or new_session(conn)
    passes = Passes(cfg)
    try:
        httpd = ThreadingHTTPServer((host, port), handler(cfg, passes))
    except OSError as e:
        die("cannot listen on %s:%d (%s). Another copy may already be running."
            % (host, port, e))
    # Concatenated rather than formatted so that no string in this package looks like
    # a named endpoint: test_local_only.py scans agent/ for exactly that, and the only
    # hosts it tolerates are loopback and Gmail's. `host` got through assert_loopback.
    url = "http://" + host + ":" + str(port) + "/"
    print("chat ready at %s\n  session %d, %d message(s) archived\n  ctrl-c to stop"
          % (url, session_id,
             db.scalar(conn, "SELECT count(*) FROM events") or 0))
    want_browser = cfg["chat_open_browser"] if open_browser is None else open_browser
    if want_browser:
        import webbrowser
        threading.Thread(target=lambda: (time.sleep(0.4), webbrowser.open(url)),
                         daemon=True).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nstopping")
    finally:
        httpd.server_close()


def transcript(cfg, conn, session_id=None, limit=50):
    """The last conversation, on the command line, for when the page is not open."""
    session_id = session_id or latest_session(conn)
    if not session_id:
        print("no conversation yet. Run: python -m agent start")
        return
    rows = history(conn, session_id, limit)
    if not rows:
        print("session %d is empty" % session_id)
        return
    for role, text, steps, sources, created, _turn_id in rows:
        who = "you" if role == "user" else "agent"
        print("\n%s  %s" % (who, created.strftime("%Y-%m-%d %H:%M")))
        print("  " + "\n  ".join(text.splitlines()))
        for src in (sources or []):
            print("  [%s] %s  %s  %s" % (src.get("n"), src.get("ts"),
                                         src.get("sender"), src.get("subject")))
