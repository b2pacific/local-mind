"""The reasoning loop: pick a tool, read the observation, repeat, then answer.

The line this file draws is not "may it think" but "what kind of claim is it making".

  about this person's life   their mail, messages, people, plans, dates, amounts. These
                             must come from a tool and carry the number of an excerpt,
                             which maps back to a row in the event log. Never guessed,
                             never remembered, never inferred from a name.
  anything else              general knowledge, reasoning, explaining, drafting,
                             arithmetic. Answered like any assistant would, from what
                             the model knows, and never dressed up as evidence.

The first version of this file forbade the second kind along with the first, which made
an agent that could not answer what the capital of France is. That was over-reach: a
model's general knowledge is not a risk to an archive, and refusing it does not make the
grounded answers any more grounded.
"""
import json
import re

from . import db, extract, llm, remind, retrieve, tools

SYSTEM = ("You are one person's assistant. You hold the memory of their own email and "
          "messages, and you can also use a real web browser to look things up and do "
          "things on the open web. You answer like any capable assistant: general "
          "questions from what you know, directly and without ceremony. But anything "
          "about THEIR life — their mail, their messages, the people in them, their "
          "plans, dates or amounts — you state only from what a tool returned. You "
          "never guess at it, never recall it, and never infer it from a name.")

STEP_PROMPT = """{HISTORY}It is {NOW}. Question from {NAME}: {QUESTION}

{TOOLS}{TRANSCRIPT}
Decide the single next step.

First decide which world the question is about, because it picks the tool:
- NEITHER of the two below — it asks for no information at all, or a capable stranger
  could reply just as well: explaining how something is done, writing something new.
  Nothing needs looking up, so call no tool: answer.
- THEIR OWN life — what someone wrote, what they agreed, what arrived, who someone is,
  what they owe, and what is waiting on them. "What should I look at", "what needs me",
  "what is waiting", "anything today?" are all about their own queue, never the web.
  When a tool keeps exactly the list they ask about, use that one: promises and debts,
  the newest messages, unanswered threads, who somebody is. Use search_archive to find
  one particular thing that was said.
- SOMETHING OUT IN THE WORLD — a price, a timetable, a flight, a train, a hotel, stock
  in a shop, a company's opening hours, what some website says, or filling a form in on
  one. None of that is in their mail however hard you search. Use browse.
  "Check for flights", "how much is X", "is Y open", "book Z" are all browse.
  The test is whether a website would have to be read to answer it. If the answer is
  somewhere in their own mail instead, it is not browse.
A question can need both: find the date in the archive, then browse for what is
available on it.

- Call a tool when you still need evidence. Searching twice with different words is
  normal and useful.
- If a search came back with nothing that bears on the question, and the question was
  about the world as it is now, do not answer that you could not find it. Call browse
  instead: looking it up is the answer they wanted.
- browse runs a whole browser task and comes back with what it found. Call it ONCE for
  a given task and then answer from what it returned. Calling it again does the whole
  thing over in another window and tells you nothing new.
- Set "tool" to "answer" once the observations above are enough, or when another
  search would plainly add nothing.
- Set "tool" to "answer" with no tool call at all when nothing in the archive would
  bear on this message. Put your reply in "answer" and leave "args" empty. Searching
  anyway returns an unrelated message and an answer about it.
- You have {LEFT} tool call(s) left.

{HOW}"""

# Offered as functions, the tools are called by name. Asked instead for a JSON object
# naming one, this model called the tool all the same, the name was lost on the way
# back, and nearly every question ended in the one search that is the last resort.
AS_FUNCTION = """Call the one function that is the next step."""

AS_JSON = """Reply with JSON only:
{"thought": "one sentence", "tool": "<tool name or answer>", "args": {...},
 "answer": "only when tool is answer"}"""

ANSWER = {"type": "function", "function": {
    "name": "answer",
    "description": "Stop looking and reply: enough was gathered, or nothing in the "
                   "archive or on the web bears on this message.",
    "parameters": {"type": "object",
                   "properties": {"answer": {"type": "string",
                                             "description": "the reply itself"}},
                   "required": ["answer"]}}}

FINAL_PROMPT = """{HISTORY}It is {NOW}. Question from {NAME}: {QUESTION}

Everything gathered from the archive:

{TRANSCRIPT}

Write the answer.
Rules:
- Use only the observations that actually bear on what they said. A tool returns its
  closest rows for any input at all, so some or all of the observations above may have
  nothing to do with this message. Ignore those, and do not report them.
- Every claim about their mail, messages, people, plans, dates or amounts must come
  from an observation, cited inline as [1], [2]. Those numbers are stable.
- An observation from browse is what a website said just now, not something out of
  their archive. Report what it found, directly, with no citation number. Never answer
  a browse observation by saying you could not find it in their mail: their mail was
  never where the answer was, and saying so reads as a failure when the looking
  succeeded. If browse came back empty-handed, say what the browser ran into.
- If the observations hold nothing that bears on the question, say so plainly and say
  what you would need to find it.
- General knowledge is yours to use — explaining something, drafting something, working
  something out. Keep it clearly separate from what the archive says, and never cite it.
- Be specific about dates, names and amounts when the observations give them.
- Keep it under 200 words unless the question needs a list.
- If the exchange above shows what the question refers to, use it. Do not restate it.

Answer:"""

REPLY_PROMPT = """{HISTORY}It is {NOW}. They said: {QUESTION}

Answer it, the way a capable assistant would: directly, in as few sentences as it takes,
no preamble.

- Use what you know. Explaining, working something out, or simply replying to what was
  said are all fine.
- If they ask you to write or draft something, write it. Not knowing the particulars of
  their situation is not a reason to refuse: write the general version, and leave a
  plain gap where a detail would go rather than inventing one.
- One thing is not yours to answer from memory: anything about THEIR mail, their
  messages, the people in them, their plans, dates or amounts. You have not looked. If
  that is what they want, say you will need to look it up, and nothing more.
- Do not mention tools, archives, records, searching, or what you have or have not done.
- If they ask what you are: their assistant, with a memory of their own mail and
  messages, which they can ask you about.

Answer:"""

STEP_SCHEMA = {
    "type": "object",
    "properties": {
        "thought": {"type": "string"},
        "tool": {"type": "string",
                 "enum": sorted(tools.TOOLS) + ["answer"]},
        "args": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "person": {"type": "string"},
                "name": {"type": "string"},
                "since": {"type": "string"},
                "until": {"type": "string"},
                "excerpt": {"type": "integer"},
                "days": {"type": "integer"},
                "limit": {"type": "integer"},
                "audience": {"type": "string"},
                "kind": {"type": "string"},
                "task": {"type": "string"},
            },
        },
        "answer": {"type": "string"},
    },
    "required": ["tool"],
}


class Citations:
    """Stable excerpt numbers across every tool call in one answer."""

    def __init__(self):
        self.by_event = {}
        self.order = []

    def cite(self, event_id):
        if event_id not in self.by_event:
            self.by_event[event_id] = len(self.order) + 1
            self.order.append(event_id)
        return self.by_event[event_id]

    def event(self, n):
        """The event behind excerpt [n], or None."""
        try:
            n = int(n)
        except (TypeError, ValueError):
            return None
        return self.order[n - 1] if 1 <= n <= len(self.order) else None

    def sources(self, conn):
        if not self.order:
            return []
        rows = db.all_rows(
            conn, "SELECT id, ts, source, sender, subject FROM events "
                  "WHERE id = ANY(%s)", (self.order,))
        by_id = {r[0]: r for r in rows}
        out = []
        for event_id in self.order:
            row = by_id.get(event_id)
            if row:
                out.append((self.by_event[event_id], row))
        return out


def _transcript(steps):
    if not steps:
        return "No tool has been called yet.\n"
    out = []
    for i, (name, args, observation) in enumerate(steps, 1):
        out.append("Step %d: %s(%s)\n%s"
                   % (i, name, json.dumps(args, ensure_ascii=False), observation))
    return "\n\n".join(out) + "\n"


def _now(conn):
    """Today, or nothing can be recent, late or tomorrow."""
    return db.scalar(conn, "SELECT now()").strftime("%A %Y-%m-%d, %H:%M")


def _same_call(tool, args):
    """What a call asks for. How many rows, or how far back, is not a new question."""
    return tool, json.dumps({k: str(v).strip().lower() for k, v in args.items()
                             if k not in ("limit", "days") and v not in (None, "")},
                            sort_keys=True)


def _next_step(cfg, prompt, steps, question):
    """{"tool", "args", "answer"} for the next step, or None."""
    if llm.TOOLS_OK:
        got = llm.decide(cfg, SYSTEM,
                         prompt.replace("{TOOLS}", "").replace("{HOW}", AS_FUNCTION),
                         tools.functions() + [ANSWER], num_ctx=int(cfg["ask_num_ctx"]))
        if got:
            tool = got.pop("action")
            return {"tool": tool, "args": {} if tool == "answer" else got,
                    "answer": str(got.get("answer") or "") if tool == "answer" else ""}
    return llm.json_object(
        cfg, prompt.replace("{HOW}", AS_JSON)
                   .replace("{TOOLS}", "Tools you can call:\n%s\n\n" % tools.catalogue()),
        STEP_SCHEMA, tag="step%d" % len(steps), system=SYSTEM,
        num_ctx=int(cfg["ask_num_ctx"]),
        mock=lambda s=tuple(steps): _mock_step(question, s))


def _mock_step(question, steps):
    """backend=mock: one search, then answer. Drives the real loop, with no model."""
    if any(name == "search_archive" for name, _a, _o in steps):
        return json.dumps({"thought": "enough", "tool": "answer",
                           "answer": "mock answer [1]"})
    return json.dumps({"thought": "search first", "tool": "search_archive",
                       "args": {"query": question}})


def _fallback(cfg, conn, question, cites):
    """One search, one answer. Used when the model cannot drive the loop itself."""
    observation = tools.run_tool(cfg, conn, "search_archive", {"query": question},
                                 cites.cite)
    return [("search_archive", {"query": question}, observation)]


def _history_block(history, limit, chars):
    """Earlier turns, oldest first, so a follow-up question resolves.

    Only the words exchanged: the evidence behind an earlier answer is not replayed,
    because every claim in this answer has to stand on a tool call made for it.
    """
    if not history:
        return ""
    out = []
    for role, text in list(history)[-limit:]:
        label = "Them" if role == "user" else "You"
        out.append("%s: %s" % (label, re.sub(r"\s+", " ", text or "").strip()[:chars]))
    return "Earlier in this conversation:\n" + "\n".join(out) + "\n\n"


def _reply(cfg, now, question, history_block, fallback="", on_text=None):
    """Reply when nothing was gathered, without narrating that fact.

    The first version of this prompt opened by announcing that nothing had been looked
    up and forbade stating facts about {NAME}. A 4B model reads that as the subject and
    recites it: "I have no information about Alex 1 because I have not looked."
    What works is to say what to do rather than what not to be, and to keep the person's
    name out of the prohibitions entirely.
    """
    text = llm.strip_think(llm.chat(
        cfg, SYSTEM,
        REPLY_PROMPT.replace("{HISTORY}", history_block).replace("{NOW}", now)
                    .replace("{QUESTION}", question),
        num_ctx=int(cfg["ask_num_ctx"]),
        mock=lambda: fallback or "mock reply", on_text=on_text))
    return (text or "").strip() or fallback


def _solve(cfg, conn, question, entity_id=None, since=None, until=None,
           max_steps=None, history=None, on_step=None, search=None,
           probe=None, archive_seen=False, on_text=None):
    """Drive the tool loop and write the answer. Returns (text, steps, citations).

    Prints nothing: `answer` wraps this for the command line and `chat.py` wraps it for
    the browser, so neither has its own copy of the loop.
    """
    name = cfg.get("my_name") or "the user"
    now = _now(conn)
    max_steps = int(max_steps if max_steps is not None else cfg["agent_max_steps"])
    history_block = _history_block(history, int(cfg["chat_history_turns"]),
                                   int(cfg["chat_history_chars"]))
    cites = Citations()
    steps = []

    # A reminder is set by code and confirmed by code, so what it says is what is stored.
    asked = None if (entity_id or since or until) else remind.ask(cfg, conn, question)
    if asked:
        if on_step:
            on_step("remind_me", {})
        return asked[0], [("remind_me", {}, asked[0])], cites

    # Before anything is looked up: nothing in the archive can know what they did today.
    # Asked on its own because a small model choosing among a dozen tools never picks it.
    heard = None if (entity_id or since or until) else extract.heard(cfg, conn, question)
    if heard:
        commitment_id, what, source = heard
        args = {"commitment": commitment_id}
        if on_step:
            on_step("mark_done", args)
        steps.append(("mark_done", args,
                      "They are telling you this is done: %s%s. It stays open until they "
                      "press the done button the chat page now shows for it. Reply in one "
                      "or two sentences: acknowledge it and ask them to press done."
                      % (what, " [%d]" % cites.cite(source) if source else "")))
        max_steps = 0

    # The gate in gate.py has seen whether searching helped on messages like this one
    # before. When it is confident it would not, there is nothing to drive the loop
    # with, so the loop is not run at all. `None` means it has no opinion yet.
    if search is False and not heard and not (entity_id or since or until):
        return _reply(cfg, now, question, history_block, on_text=on_text), [], cites

    # A pre-filter from the caller is an instruction, not a suggestion: seed the
    # transcript with that narrowed search so the model starts from inside the window.
    seeded = entity_id or since or until
    if seeded:
        who = db.scalar(conn, "SELECT display_name FROM entities WHERE id = %s",
                        (entity_id,)) if entity_id else None
        args = {"query": question}
        if who:
            args["person"] = who
        if since:
            args["since"] = since.strftime("%Y-%m-%d")
        if until:
            args["until"] = until.strftime("%Y-%m-%d")
        if on_step:
            on_step("search_archive", args)
        steps.append(("search_archive", args,
                      tools.run_tool(cfg, conn, "search_archive", args, cites.cite)))

    while len(steps) < max_steps:
        prompt = (STEP_PROMPT
                  .replace("{NOW}", now)
                  .replace("{HISTORY}", history_block)
                  .replace("{NAME}", name)
                  .replace("{QUESTION}", question)
                  .replace("{TRANSCRIPT}", _transcript(steps))
                  .replace("{LEFT}", str(max_steps - len(steps))))
        step = _next_step(cfg, prompt, steps, question)
        if not step:
            if not steps:
                steps = _fallback(cfg, conn, question, cites)
            break
        tool = (step.get("tool") or "").strip()
        if tool in ("answer", "", "final"):
            direct = (step.get("answer") or "").strip()
            if direct and steps:
                break                   # answered after seeing evidence
            if direct and not steps:
                # It chose not to look. That is a real answer for a message with
                # nothing to look up, and forcing a search here is what used to make
                # a greeting come back as a report about an unrelated email. The reply
                # prompt forbids claiming anything about the archive, so the worst case
                # is an unhelpful reply rather than an invented one.
                return _reply(cfg, now, question, history_block, direct,
                              on_text), [], cites
            # No answer text and nothing gathered: the loop did not work. A single
            # search is a better last resort than silence.
            if not steps:
                steps = _fallback(cfg, conn, question, cites)
            break
        args = step.get("args") or {}
        # Asked again word for word, a tool says the same thing again, and each round is
        # ten seconds of someone waiting. It has what it is going to get.
        if tool != "browse" and _same_call(tool, args) in [
                _same_call(done, before) for done, before, _o in steps]:
            break
        # One browser task per answer. A browse call is minutes of real work in a real
        # window, and the loop cannot tell a task that failed from one worth retrying:
        # in the run that settled this it called browse four times with four rewordings
        # of one question, opened a window for each, and took twenty-six minutes to say
        # it could not do it. Rewording is not a second opinion. If the first attempt
        # did not get there, that is the finding, and saying so is the answer.
        if tool == "browse" and any(name == "browse" for name, _a, _o in steps):
            steps.append((tool, args,
                          "The browser has already run for this question and what it "
                          "came back with is above. Answer from that. Asking it again "
                          "in different words repeats the same minutes of work and "
                          "arrives at the same place. If it did not manage it, say so "
                          "and say what stopped it."))
            continue
        # Announced here rather than above, so the trace shows the tools that actually
        # ran. Reporting the suppressed browse calls made one browser task read as
        # four in the page, which is the bug it was meant to fix looking unfixed.
        if on_step:
            on_step(tool, args)
        if probe is not None and tool == "search_archive":
            args = dict(args, _out=probe)
        call = args
        if tool == "browse":
            # What the archive says can choose the words of a task, and those words go
            # to a website. Once any of it has been read here, a person sees them first.
            read = archive_seen or any(done != "browse" for done, _a, _o in steps)
            call = dict(args, _confirm=read)
        elif tool == "read_thread":
            # The model only ever sees excerpt numbers, so whatever it calls the
            # argument, that is what the number is.
            call = dict(args, event_id=cites.event(
                args.get("excerpt", args.get("event_id"))))
        steps.append((tool, args,
                      tools.run_tool(cfg, conn, tool, call, cites.cite)))

    if not steps:
        steps = _fallback(cfg, conn, question, cites)

    text = llm.strip_think(llm.chat(
        cfg, SYSTEM,
        FINAL_PROMPT.replace("{HISTORY}", history_block)
                    .replace("{NOW}", now)
                    .replace("{NAME}", name)
                    .replace("{QUESTION}", question)
                    .replace("{TRANSCRIPT}", _transcript(steps)),
        num_ctx=int(cfg["ask_num_ctx"]),
        mock=lambda n=len(steps): "mock answer from %d observation(s) [1]" % n,
        on_text=on_text))
    text = (text or "").strip() or "The archive did not give me enough to answer that."
    return text, steps, cites


def _log(conn, question, text, cites, steps):
    sources = cites.sources(conn)
    with conn.cursor() as cur:
        cur.execute(
            "INSERT INTO agent_actions (kind, question, payload) "
            "VALUES ('answer', %s, %s)",
            (question, json.dumps({
                "answer": text,
                "tools": [name for name, _a, _o in steps],
                "citations": {str(n): eid for eid, n in cites.by_event.items()},
                "event_ids": cites.order,
            })))
    return sources


def converse(cfg, conn, question, history=None, max_steps=None, search=None,
             probe=None, archive_seen=False, on_step=None, on_text=None):
    """One turn of a chat. Same loop, structured result, nothing printed.

    `archive_seen` says an earlier turn in `history` already drew on the archive.
    `on_step` hears of each tool as it starts, `on_text` the answer as it is written.
    """
    trace = []

    def step(tool, args):
        trace.append({"tool": tool, "args": {k: v for k, v in args.items()
                                             if not k.startswith("_")}})
        if on_step:
            on_step(tool)

    text, steps, cites = _solve(
        cfg, conn, question, max_steps=max_steps, history=history, search=search,
        probe=probe, archive_seen=archive_seen, on_step=step, on_text=on_text)
    sources = _log(conn, question, text, cites, steps)
    return {
        "text": text,
        "steps": trace or [{"tool": name, "args": args} for name, args, _o in steps],
        "sources": [
            {"n": n, "event_id": event_id,
             "ts": ts.strftime("%Y-%m-%d %H:%M"), "source": source,
             "sender": sender or "", "subject": subject or ""}
            for n, (event_id, ts, source, sender, subject) in sources],
    }


def answer(cfg, conn, question, entity_id=None, since=None, until=None, show=False,
           max_steps=None):
    """Answer `question` on the command line, logging it and its sources."""
    def trace(tool, args):
        if show:
            print("  %s(%s)" % (tool, json.dumps(args, ensure_ascii=False)))

    text, steps, cites = _solve(cfg, conn, question, entity_id=entity_id, since=since,
                                until=until, max_steps=max_steps, on_step=trace)
    if show:
        print("-" * 72)
        print(_transcript(steps))
        print("-" * 72)
    print(text)

    sources = _log(conn, question, text, cites, steps)
    if sources and show:
        print("\nsources:")
        for n, (event_id, ts, source, sender, subject) in sources:
            print("  [%d] event %d  %s  %s  %s" % (n, event_id, ts.strftime("%Y-%m-%d"),
                                                   source, subject or sender or ""))
    return text


def search(cfg, conn, question, entity_id=None, since=None, until=None, top_k=None):
    """Retrieval only: no model call, no logging."""
    hits = retrieve.retrieve(cfg, conn, question, entity_id, since, until, top_k)
    return retrieve.format_hits(hits) if hits else "no matches"
