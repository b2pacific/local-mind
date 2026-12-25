"""Pure-function checks for the parts that need no Postgres and no model."""
import base64, email, email.policy, sys
sys.path.insert(0, ".")
from agent import index
from agent.sources import gmail, whatsapp

fails = []
def check(name, got, want):
    if got != want:
        fails.append("%s\n  got : %r\n  want: %r" % (name, got, want))

# --- html_to_text ---
check("html_to_text",
      " ".join(gmail.html_to_text(
          "<html><head><style>b{}</style></head><body><p>Hi Rahul</p>"
          "<div>Invoice is &pound;40</div><script>x()</script></body></html>").split()),
      "Hi Rahul Invoice is £40")

# --- clean_body: quoted reply + signature dropped ---
body = ("Yes, Thursday works for me.\n\n"
        "On Mon, 3 Mar 2025 at 10:02, Rahul <r@x.com> wrote:\n"
        "> Can we meet Thursday?\n> Rahul\n")
check("clean_body/quote", gmail.clean_body(body), "Yes, Thursday works for me.")
check("clean_body/sig", gmail.clean_body("Thanks!\n\n-- \nAlex\nFounder"), "Thanks!")

# --- classify ---
def msg(headers, labels):
    raw = "".join("%s: %s\n" % kv for kv in headers.items()) + "\nbody\n"
    return gmail.classify(
        email.message_from_string(raw, policy=email.policy.default), labels)

check("classify/human", msg({"From": "Rahul <rahul.s@gmail.com>"}, ["INBOX"]), "human")
check("classify/promo", msg({"From": "a@b.com"}, ["CATEGORY_PROMOTIONS"]), "bulk")
check("classify/unsub",
      msg({"From": "a@b.com", "List-Unsubscribe": "<http://x>"}, ["INBOX"]), "bulk")
check("classify/noreply",
      msg({"From": "no-reply@stripe.com"}, ["INBOX"]), "transactional")
check("classify/updates", msg({"From": "x@y.com"}, ["CATEGORY_UPDATES"]), "transactional")

# --- parse_message end to end ---
raw = ("From: Rahul Sharma <rahul.s@gmail.com>\n"
       "To: me@example.com, Nina <nina@northwind.io>\n"
       "Subject: Pricing for Q3\n"
       "Date: Mon, 3 Mar 2025 10:02:11 +0530\n"
       "Message-ID: <abc@mail>\n"
       "Content-Type: text/plain; charset=utf-8\n\n"
       "We should hold at 40k.\n\n"
       "On Sun, 2 Mar 2025, Nina wrote:\n> what price?\n")
row = gmail.parse_message(
    {"id": "m1", "threadId": "t1", "labelIds": ["INBOX"], "snippet": "s",
     "internalDate": "1741000331000", "sizeEstimate": 900,
     "raw": base64.urlsafe_b64encode(raw.encode()).decode()},
    {"me@example.com"})
check("parse/sender", row["sender"], "rahul.s@gmail.com")
check("parse/recipients", row["recipients"], ["me@example.com", "nina@northwind.io"])
check("parse/subject", row["subject"], "Pricing for Q3")
check("parse/text", row["text"], "Pricing for Q3\n\nWe should hold at 40k.")
check("parse/kind", row["kind"], "human")
check("parse/from_me", row["from_me"], False)
check("parse/ts", row["ts"].isoformat(), "2025-03-03T10:02:11+05:30")
check("parse/to-names", row["raw"].count("Nina"), 1)

# from_me via the SENT label
row2 = gmail.parse_message(
    {"id": "m2", "threadId": "t1", "labelIds": ["SENT"], "internalDate": "1741000331000",
     "raw": base64.urlsafe_b64encode(raw.encode()).decode()}, set())
check("parse/from_me-sent", row2["from_me"], True)

# --- chunking ---
check("split/short", index.split_text("hello", 100, 10), ["hello"])
check("split/empty", index.split_text("   ", 100, 10), [])
paras = "\n\n".join("para %d %s" % (i, "x" * 60) for i in range(10))
cs = index.split_text(paras, 200, 40)
check("split/sizes-under-limit", max(len(c) for c in cs) <= 200, True)
check("split/covers-all", all(("para %d" % i) in " ".join(cs) for i in range(10)), True)
big = index.split_text("y" * 1000, 200, 40)
check("split/giant-para", max(len(c) for c in big) <= 200, True)

# --- whatsapp exports ---
IOS = [
    "[20/10/26, 9:14:02 PM] Alex 1: Funding first",
    "[20/10/26, 9:15:00 PM] Rahul: <Media omitted>",
    "[20/10/26, 9:16:00 PM] Rahul: Deck is ready,",
    "and the numbers are in",
    "[20/10/26, 9:17:00 PM] Rahul: This message was deleted.",
]
ANDROID = ["20/10/26, 21:14 - Rahul: Android format works"]
msgs = whatsapp.parse_chat(IOS, "DMY", {"alex 1"})
check("whatsapp/kept", [m["text"] for m in msgs],
      ["Funding first", "Deck is ready,\nand the numbers are in"])
check("whatsapp/me", [m["me"] for m in msgs], [True, False])
check("whatsapp/ts", msgs[0]["ts"].isoformat(), "2026-10-20T21:14:02")
check("whatsapp/android", len(whatsapp.parse_chat(ANDROID, "DMY", set())), 1)
check("whatsapp/order-dmy", whatsapp.detect_order(IOS, "auto"), "DMY")
check("whatsapp/order-mdy",
      whatsapp.detect_order(["[7/26/26, 6:52:38 PM] A: hi"], "auto"), "MDY")
check("whatsapp/order-forced",
      whatsapp.detect_order(IOS, "mdy"), "MDY")

# --- identity name normalization ---
from agent import identity
check("norm_name/quotes", identity.norm_name('"Rahul  Sharma"'), "Rahul Sharma")
check("norm_name/email-only", identity.norm_name("rahul@x.com"), "")

# --- the shape of a decision: tool calling, and what happens when it is missing ---
#
# Both bugs this covers were silent. The server refused `format` with HTTP 501 and the
# project carried on asking for JSON in a prompt that showed the model `{{` to copy,
# so the failures looked like a weak model rather than two things to fix.
import io as _io, json as _json, pathlib as _pathlib, urllib.error as _urlerr
from agent import act, llm, reason, tools

FAKE = dict(backend="ollama", base_url="http://localhost:11434", model="m",
            temperature=0.3, num_ctx=8192, max_output_tokens=2048,
            request_timeout_s=60, keep_alive="30m", ollama_think=False)

def _with_post(reply):
    """Run decide() against a canned server reply, or a raised error."""
    real, llm.LAST_STATS = llm._post, {}
    def fake(url, body, timeout):
        if isinstance(reply, Exception):
            raise reply
        return reply
    llm._post = fake
    try:
        return llm.decide(FAKE, "sys", "user", act.ACT_TOOLS)
    finally:
        llm._post = real

def _ollama(tool_calls, **extra):
    return dict({"message": {"role": "assistant", "content": "",
                             "tool_calls": tool_calls}}, **extra)

check("decide/ollama-args",
      _with_post(_ollama([{"function": {"name": "click",
                                        "arguments": {"thought": "banner", "idx": 10}}}])),
      {"thought": "banner", "idx": 10, "action": "click"})
check("decide/arguments-as-string",
      _with_post(_ollama([{"function": {"name": "goto",
                                        "arguments": '{"thought": "go", "url": "https://x.test"}'}}])),
      {"thought": "go", "url": "https://x.test", "action": "goto"})
check("decide/action-name-wins",
      _with_post(_ollama([{"function": {"name": "done",
                                        "arguments": {"action": "click", "result": "r"}}}])
                 )["action"], "done")
check("decide/stats-recorded",
      (_with_post(_ollama([{"function": {"name": "back", "arguments": {}}}],
                          eval_count=12, prompt_eval_count=900)) is not None
       and llm.LAST_STATS["out_tok"] == 12 and llm.LAST_STATS["prompt_tok"] == 900),
      True)

# Narration instead of a call is the model's mistake, not the server's: the caller
# falls back for this one step, and the next step still tries tool calling.
check("decide/no-call", _with_post({"message": {"content": "I think I should click 10"}}),
      None)
check("decide/narration-keeps-tools-on", llm.TOOLS_OK, True)
check("decide/ollama-error-body",
      _with_post({"error": "registry does not support tools"}), None)
check("decide/error-body-clears-tools", llm.TOOLS_OK, False)

llm.TOOLS_OK = True
check("decide/501-returns-none",
      _with_post(_urlerr.HTTPError("u", 501, "no", {},
                                   _io.BytesIO(b"structured output is unavailable"))),
      None)
check("decide/501-clears-tools", llm.TOOLS_OK, False)
llm.TOOLS_OK = True

# --- every action has a tool, and every prompt has single braces ---
check("tools/cover-actions",
      tuple(t["function"]["name"] for t in act.ACT_TOOLS), act.ACTIONS)
check("tools/click-requires-idx",
      act.ACT_TOOLS[2]["function"]["parameters"]["required"], ["thought", "idx"])

# ACT_PROMPT and friends are built with .replace(), never .format(), so a doubled brace
# is two braces the model is being shown and will copy back.
_doubled = sorted(f.name for f in _pathlib.Path("agent").glob("*.py")
                  if "{{" in f.read_text(encoding="utf-8"))
check("prompts/no-doubled-braces", _doubled, [])
check("prompts/reply-slot-filled", "{REPLY}" in act.ACT_PROMPT, True)

# --- json_object: the same lever, for every layer that passes a schema ---
_sent = {}

def _json_object_through_tools(schema, reply):
    real, llm.TOOLS_OK = llm._post, True
    def fake(url, body, timeout):
        _sent.update(url=url, prompt=body["messages"][-1]["content"],
                     tool=body["tools"][0]["function"]["name"])
        return reply
    llm._post = fake
    try:
        return llm.json_object(FAKE, "prompt body", schema)
    finally:
        llm._post = real

_got = _json_object_through_tools(
    {"type": "object", "properties": {"facts": {"type": "array"}}},
    _ollama([{"function": {"name": llm.JSON_TOOL,
                           "arguments": {"facts": ["one"]}}}]))
# The arguments are the answer: nothing of the plumbing is left in them, so a layer
# that asked for a schema gets back what it asked for and not a tool call.
check("json_object/tool-path", _got, {"facts": ["one"]})
check("json_object/one-tool-named-answer", _sent["tool"], llm.JSON_TOOL)
# Without being told to call it, this model answers in fenced prose and the tool is
# ignored - measured, not guessed. The line is the fix, so the line is pinned.
check("json_object/says-to-call-it", llm.TOOL_NUDGE in _sent["prompt"], True)

# A prompt that names other functions can get one of those called. Its arguments are not
# the object that was asked for, and were once taken for it.
_real_chat, llm.chat = llm.chat, lambda *_a, **_k: '{"facts": ["asked again"]}'
check("json_object/another-function-is-not-an-answer", _json_object_through_tools(
    {"type": "object", "properties": {"facts": {"type": "array"}}, "required": ["facts"]},
    _ollama([{"function": {"name": "recent_messages", "arguments": {"days": 1}}}])),
    {"facts": ["asked again"]})
llm.chat = _real_chat


# --- the chat's own tools, called by name ---
def _next(name, arguments):
    real, llm.TOOLS_OK = llm._post, True

    def fake(url, body, timeout):
        _sent.update(prompt=body["messages"][-1]["content"],
                     names=[t["function"]["name"] for t in body["tools"]])
        return _ollama([{"function": {"name": name, "arguments": arguments}}])
    llm._post = fake
    try:
        return reason._next_step(dict(FAKE, ask_num_ctx=100), reason.STEP_PROMPT, [], "q")
    finally:
        llm._post = real


check("step/the-tool-called-is-the-tool-used", _next("recent_messages", {"days": 1}),
      {"tool": "recent_messages", "args": {"days": 1}, "answer": ""})
check("step/answering-is-one-of-them", _next("answer", {"answer": "Hello."}),
      {"tool": "answer", "args": {}, "answer": "Hello."})
check("step/every-tool-is-offered", _sent["names"], sorted(tools.TOOLS) + ["answer"])
check("step/no-slot-left-open", [x for x in ("{TOOLS}", "{HOW}") if x in _sent["prompt"]],
      [])
check("step/what-each-one-needs", {f["function"]["name"]: f["function"]["parameters"][
    "required"] for f in tools.functions() if f["function"]["name"] in (
        "search_archive", "open_commitments", "read_thread", "browse")},
      {"search_archive": ["query"], "open_commitments": [], "read_thread": ["excerpt"],
       "browse": ["task"]})

# A schema that is not an object cannot be a tool's arguments; that caller keeps the
# prompt-only path instead of losing its answer.
check("json_object/non-object-schema", llm._as_tool({"type": "array"}), None)

# backend=mock must not reach the network at all: every flow test depends on it.
_MOCK = dict(FAKE, backend="mock")
check("json_object/mock-untouched",
      llm.json_object(_MOCK, "p", {"type": "object"}, mock=lambda: '{"a": 1}'),
      {"a": 1})
check("decide/mock-defers-to-json", llm.decide(_MOCK, "s", "u", act.ACT_TOOLS), None)

print("FAILED %d check(s)\n%s" % (len(fails), "\n".join(fails)) if fails
      else "all checks passed")
sys.exit(1 if fails else 0)
