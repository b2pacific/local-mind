"""Local model calls: chat, JSON in a shape the server enforces, and embeddings.

One client for every caller, so the daemon and the CLI behave identically.

A reply whose shape matters gets it imposed by the model server rather than asked for
in a prompt, and there are two ways to impose it. `format`, the JSON-schema constraint,
is the direct one and is not always there: the Ollama build on this machine answers it
with HTTP 501. Tool calling is the other, and works here, so `json_object` tries that
first and falls back to prompt-and-validate. SCHEMA_OK and TOOLS_OK below record what
this server turned out to support.
Backends: `ollama` (default), `openai` for any OpenAI-compatible local server
(mlx_lm.server, LM Studio, llama.cpp), and `mock`, which needs no server at all.
"""
import hashlib
import http.client
import ipaddress
import json
import re
import socket
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urlparse

from .config import Unavailable, die

# Cleared if the model server turns out not to support constrained decoding.
# Homebrew's Ollama build runs models through MLX, which has no grammar support.
SCHEMA_OK = True

# Cleared if the server turns out not to support tool calling either. These two are
# separate because they fail separately: the Homebrew build on this machine refuses
# `format` with HTTP 501 and does tool calling perfectly well, so the shape of a reply
# can still be enforced by the server rather than hoped for in a prompt.
TOOLS_OK = True
LAST_STATS = {}

THINK_RE = re.compile(r"<think>.*?</think>", re.S)

_LOCAL_OK = set()

# urllib takes a proxy from the environment or the system settings, and would hand it
# every prompt addressed to localhost. assert_local vouches for the address, so the
# request has to go to that address.
_DIRECT = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def assert_local(base_url):
    """Refuse to hand the archive to a model that is not on this machine.

    Every call below sends message bodies to base_url, so a host that resolves
    off-box would be an export of the whole archive. That is checked here, once per
    URL, rather than left to whatever is in config.json.
    """
    if base_url in _LOCAL_OK:
        return
    host = urlparse(base_url).hostname
    if not host:
        die("base_url %r has no host in it" % base_url)
    try:
        addrs = sorted({info[4][0] for info in socket.getaddrinfo(host, None)})
    except socket.gaierror as e:
        die("cannot resolve the model host %r: %s" % (host, e))
    remote = [a for a in addrs
              if not ipaddress.ip_address(a.split("%")[0]).is_loopback]
    if remote or not addrs:
        die("base_url %r resolves to %s, which is not this machine.\n"
            "  This agent only ever sends your mail and chats to a model running on\n"
            "  localhost. Point base_url at a local server (ollama, mlx_lm.server,\n"
            "  LM Studio, llama.cpp) and nothing else."
            % (base_url, ", ".join(remote) or "nothing"))
    _LOCAL_OK.add(base_url)


def strip_think(text):
    return THINK_RE.sub("", text or "").strip()


def _gone(base, why):
    """No answer, or one that stopped half-way: a server restarting looks like both."""
    return Unavailable("cannot reach the model server at %s: %s. Is it running?"
                       % (base, str(why) or why.__class__.__name__))


def _quiet():
    """Progress chatter is for a human at a terminal, not for the daemon's log."""
    return not sys.stdout.isatty()


def _post(url, body, timeout):
    req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"),
                                 headers={"Content-Type": "application/json"})
    with _DIRECT.open(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def _stats(final, thinking=0, total_s=0.0):
    """Ollama's own timings, in seconds and tokens, from a final chunk or reply."""
    return {
        "load_s": final.get("load_duration", 0) / 1e9,
        "prompt_tok": final.get("prompt_eval_count", 0),
        "prompt_s": final.get("prompt_eval_duration", 0) / 1e9,
        "out_tok": final.get("eval_count", 0),
        "out_s": final.get("eval_duration", 0) / 1e9,
        "thinking": thinking,
        "done_reason": final.get("done_reason", ""),
        "total_s": total_s,
    }


def _fmt_stats(s):
    def rate(n, sec):
        return "%.1f" % (n / sec) if sec else "?"
    line = ("      prompt %d tok in %.0fs (%s tok/s) | output %d tok in %.0fs (%s tok/s)"
            % (s["prompt_tok"], s["prompt_s"], rate(s["prompt_tok"], s["prompt_s"]),
               s["out_tok"], s["out_s"], rate(s["out_tok"], s["out_s"])))
    if s["load_s"] > 2:
        line += " | model load %.0fs" % s["load_s"]
    if s["thinking"]:
        line += ("\n      WARNING: model spent %d tokens thinking. "
                 "Set \"ollama_think\": false." % s["thinking"])
    if s["done_reason"] == "length":
        line += "\n      WARNING: hit max_output_tokens, so the output was cut off."
    return line


def _visible(text):
    """What can be shown of a reply still being written: no thinking, open or closed."""
    text = strip_think(text)
    start = text.find("<think>")
    if start != -1:
        return text[:start].rstrip()
    for n in range(len("<think>") - 1, 0, -1):
        if text.endswith("<think>"[:n]):
            return text[:-n].rstrip()
    return text


def _ollama_stream(cfg, body, on_text=None):
    """Stream from Ollama so progress is visible while the model works.

    on_text is given everything written so far, a few times a second.
    """
    global LAST_STATS
    req = urllib.request.Request(
        cfg["base_url"].rstrip("/") + "/api/chat",
        data=json.dumps(dict(body, stream=True)).encode("utf-8"),
        headers={"Content-Type": "application/json"})
    start = time.time()
    st = {"content": 0, "thinking": 0, "first": None}
    stop = threading.Event()

    def heartbeat():
        while not stop.wait(cfg.get("heartbeat_s", 15)):
            el = time.time() - start
            if st["first"] is None:
                print("      ... reading the prompt (%.0fs, no output yet)" % el)
            else:
                th = ", %d thinking" % st["thinking"] if st["thinking"] else ""
                print("      ... generating: %d output tokens%s (%.0fs)"
                      % (st["content"], th, el))

    if not _quiet():
        threading.Thread(target=heartbeat, daemon=True).start()
    parts, final, due = [], {}, 0
    try:
        with _DIRECT.open(req, timeout=cfg["request_timeout_s"]) as r:
            for line in r:
                if not line.strip():
                    continue
                ch = json.loads(line)
                if ch.get("error"):
                    raise Unavailable("Ollama error: %s" % ch["error"])
                msg = ch.get("message") or {}
                if msg.get("thinking"):
                    st["thinking"] += 1
                if msg.get("content"):
                    st["content"] += 1
                    parts.append(msg["content"])
                    if on_text and time.time() >= due:
                        on_text(_visible("".join(parts)))
                        due = time.time() + 0.1
                if st["first"] is None and (msg.get("thinking") or msg.get("content")):
                    st["first"] = time.time() - start
                if ch.get("done"):
                    final = ch
                    break
    finally:
        stop.set()
    LAST_STATS = _stats(final, st["thinking"], time.time() - start)
    if not _quiet():
        print(_fmt_stats(LAST_STATS))
    return "".join(parts)


def chat(cfg, system, user, schema=None, num_ctx=None, temperature=None, mock=None,
         on_text=None):
    """One turn. `schema` asks the server to constrain the reply to that JSON shape.

    `on_text` sees the reply as it is written, on Ollama. Elsewhere it arrives whole.
    """
    global SCHEMA_OK
    backend = cfg["backend"]
    if backend == "mock":
        out = mock() if mock else ""
        if on_text:
            on_text(out)
        return out
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    base = cfg["base_url"].rstrip("/")
    assert_local(base)
    temp = cfg["temperature"] if temperature is None else temperature
    try:
        if backend == "ollama":
            body = {"model": cfg["model"], "messages": msgs,
                    "keep_alive": cfg.get("keep_alive", "30m"),
                    "options": {"temperature": temp,
                                "num_ctx": num_ctx or cfg["num_ctx"],
                                "num_predict": cfg["max_output_tokens"]}}
            if schema and SCHEMA_OK:
                body["format"] = schema
            if cfg.get("ollama_think") is not None:
                body["think"] = cfg["ollama_think"]
            return _ollama_stream(cfg, body, on_text)
        if backend == "openai":
            t0 = time.time()
            body = {"model": cfg["model"], "messages": msgs, "temperature": temp,
                    "max_tokens": cfg["max_output_tokens"]}
            out = _post(base + "/v1/chat/completions", body,
                        cfg["request_timeout_s"])["choices"][0]["message"]["content"]
            if not _quiet():
                print("      model replied in %.0fs" % (time.time() - t0))
            return out
        die("unknown backend %r (use ollama, openai or mock)" % backend)
    except (TimeoutError, socket.timeout):
        print("      request timed out after %ss" % cfg["request_timeout_s"])
        return ""
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", "replace")[:400]
        if e.code == 501 and "structured output" in detail and schema and SCHEMA_OK:
            # Degrade to prompt-only JSON: json_object validates and retries, so
            # correctness is unchanged.
            SCHEMA_OK = False
            print("      this server cannot constrain output to a schema; relying on "
                  "the prompt for JSON instead (replies are still validated)")
            return chat(cfg, system, user, schema=schema, num_ctx=num_ctx,
                        temperature=temperature, mock=mock, on_text=on_text)
        raise Unavailable("model server returned %s: %s" % (e.code, detail))
    except urllib.error.URLError as e:
        if isinstance(e.reason, (TimeoutError, socket.timeout)):
            print("      request timed out after %ss" % cfg["request_timeout_s"])
            return ""
        raise _gone(base, e.reason)
    except (OSError, http.client.HTTPException) as e:
        raise _gone(base, e)


def _tool_fail(why):
    """Stop asking for tool calls, for the rest of the process."""
    global TOOLS_OK
    TOOLS_OK = False
    print("      this server cannot constrain a reply to a tool call (%s); asking for "
          "JSON in the prompt instead" % why)
    return None


JSON_TOOL = "answer"

# Without this the model answers in prose, because every prompt in the project ends by
# describing a JSON shape and none of them says who to hand it to. Measured on
# extract's prompt: with the line, a tool call every time at ~70 output tokens; without
# it, fenced JSON in the content every time at ~102.
TOOL_NUDGE = ("\n\nCall the `%s` function with that object, and nothing else. Anything "
              "you write outside the call is not read." % JSON_TOOL)


def _as_tool(schema):
    """A JSON schema, as the one function a model is allowed to call.

    This is how a caller that only wants a JSON object of a known shape gets the
    server to enforce it, on a build where `format` is refused.
    """
    if not isinstance(schema, dict) or schema.get("type") != "object":
        return None          # a tool's arguments are always an object
    return [{"type": "function",
             "function": {"name": JSON_TOOL,
                          "description": "Give the answer in this shape.",
                          "parameters": schema}}]


def decide(cfg, system, user, tools, num_ctx=None, temperature=None):
    """One turn whose shape the server enforces, through its own tool calling.

    `tools` is a list of function definitions. What comes back is the chosen call's
    arguments with "action" set to the function's name -- the same dict `json_object`
    would have built out of a well-formed answer, so a caller can take either and not
    care which it got.

    Returns None when the reply named no tool, and clears TOOLS_OK when the server
    cannot do tool calling at all; either way the caller falls back to asking for JSON
    in the prompt.
    """
    got = _tool_call(cfg, system, user, tools, num_ctx=num_ctx, temperature=temperature)
    return None if got is None else dict(got[1], action=got[0])


def _tool_call(cfg, system, user, tools, num_ctx=None, temperature=None):
    """The call itself. Returns (function name, arguments) or None.

    None means the caller should fall back to asking for JSON in the prompt, and that
    fallback is not hypothetical: the Ollama build on this machine refuses `format`
    outright with HTTP 501, which leaves a 4B model copying the braces out of the
    prompt, so this path is how a reply gets a guaranteed shape at all.
    """
    global LAST_STATS
    if cfg["backend"] == "mock":
        # The mock answers in prompt-JSON, which is json_object's business, not this
        # function's. Returning None keeps one mock for both paths.
        return None
    base = cfg["base_url"].rstrip("/")
    assert_local(base)
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    temp = cfg["temperature"] if temperature is None else temperature
    t0 = time.time()
    try:
        if cfg["backend"] == "ollama":
            body = {"model": cfg["model"], "messages": msgs, "tools": tools,
                    "stream": False, "keep_alive": cfg.get("keep_alive", "30m"),
                    "options": {"temperature": temp,
                                "num_ctx": num_ctx or cfg["num_ctx"],
                                "num_predict": cfg["max_output_tokens"]}}
            if cfg.get("ollama_think") is not None:
                body["think"] = cfg["ollama_think"]
            data = _post(base + "/api/chat", body, cfg["request_timeout_s"])
            if data.get("error"):
                return _tool_fail(data["error"])
            message = data.get("message") or {}
            LAST_STATS = _stats(data, 0, time.time() - t0)
            if not _quiet():
                print(_fmt_stats(LAST_STATS))
        elif cfg["backend"] == "openai":
            body = {"model": cfg["model"], "messages": msgs, "tools": tools,
                    "temperature": temp, "max_tokens": cfg["max_output_tokens"]}
            data = _post(base + "/v1/chat/completions", body,
                         cfg["request_timeout_s"])
            message = (data.get("choices") or [{}])[0].get("message") or {}
            if not _quiet():
                print("      model replied in %.0fs" % (time.time() - t0))
        else:
            die("unknown backend %r (use ollama, openai or mock)" % cfg["backend"])
    except (TimeoutError, socket.timeout):
        print("      request timed out after %ss" % cfg["request_timeout_s"])
        return None
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", "replace")[:400]
        if e.code in (400, 404, 405, 422, 501):
            # A server that does not know what `tools` is, or a model with no tool
            # template: not an error worth dying over, because the prompt-only path
            # still works.
            return _tool_fail("HTTP %s: %s" % (e.code, detail))
        raise Unavailable("model server returned %s: %s" % (e.code, detail))
    except urllib.error.URLError as e:
        if isinstance(e.reason, (TimeoutError, socket.timeout)):
            print("      request timed out after %ss" % cfg["request_timeout_s"])
            return None
        raise _gone(base, e.reason)
    except (OSError, http.client.HTTPException) as e:
        raise _gone(base, e)

    calls = message.get("tool_calls") or []
    if not calls:
        # Some models narrate instead of calling. The words are no use here, but they
        # are not a server fault either, so TOOLS_OK stays set and the caller retries
        # through the prompt.
        return None
    fn = (calls[0] or {}).get("function") or {}
    args = fn.get("arguments")
    if isinstance(args, str):
        try:
            args = json.loads(args or "{}")
        except json.JSONDecodeError:
            return None
    if not isinstance(args, dict):
        return None
    name = fn.get("name")
    if not isinstance(name, str) or not name:
        return None
    return name, args


SYSTEM_JSON = ("You are a careful analyst. You output only valid JSON, "
               "with no commentary.")


def json_object(cfg, prompt, schema, tag="call", mock=None, num_ctx=None, system=None):
    """Chat, then insist on a parseable JSON object. Returns None if every try fails."""
    # Same reason as act.py: a shape the server enforces beats a shape described in a
    # prompt and hoped for. Every layer that passes a schema gets this, because every
    # one of them was already paying for `format` being refused here.
    if TOOLS_OK and cfg["backend"] != "mock":
        tools = _as_tool(schema)
        if tools:
            got = _tool_call(cfg, system or SYSTEM_JSON, prompt + TOOL_NUDGE, tools,
                             num_ctx=num_ctx)
            # A prompt that names other functions can get one of those called instead,
            # and its arguments are not this object.
            if got is not None and got[1] and all(k in got[1] for k in
                                                  schema.get("required") or []):
                return got[1]
    tries = cfg.get("json_retries", 2)
    for attempt in range(1, tries + 1):
        raw = chat(cfg, system or SYSTEM_JSON, prompt, schema=schema, mock=mock,
                   num_ctx=num_ctx,
                   temperature=cfg["temperature"] + 0.2 * (attempt - 1))
        txt = strip_think(raw)
        s, e = txt.find("{"), txt.rfind("}")
        if s != -1 and e > s:
            try:
                return json.loads(txt[s:e + 1])
            except json.JSONDecodeError:
                why = "malformed JSON (often cut off at max_output_tokens)"
        elif not txt:
            why = "empty response (thinking may have used the whole output budget)"
        elif s != -1:
            why = "JSON started but was cut off (raise max_output_tokens)"
        else:
            why = "no JSON object in the output"
        fdir = Path(cfg["work_dir"]) / "failures"
        fdir.mkdir(parents=True, exist_ok=True)
        path = fdir / ("%s_try%d.txt" % (tag, attempt))
        path.write_text(raw or "(empty response)", encoding="utf-8")
        print("      attempt %d/%d failed: %s; raw output saved to %s"
              % (attempt, tries, why, path))
    return None


def embed(cfg, texts):
    """Embed a list of strings. Returns a list of float lists, same order."""
    if not texts:
        return []
    base = cfg["base_url"].rstrip("/")
    model = cfg["embed_model"]
    timeout = cfg["request_timeout_s"]
    if cfg["backend"] != "mock":
        assert_local(base)

    if cfg["backend"] == "mock":
        # Deterministic junk vectors, enough to exercise the plumbing.
        dim = int(cfg["embed_dim"])
        out = []
        for t in texts:
            h = hashlib.sha256(t.encode("utf-8")).digest()
            out.append([((h[i % len(h)] / 255.0) - 0.5) for i in range(dim)])
        return out

    try:
        if cfg["backend"] == "openai":
            data = _post(base + "/v1/embeddings", {"model": model, "input": texts},
                         timeout)
            return [d["embedding"] for d in data["data"]]
        # Ollama: /api/embed is batched and current, /api/embeddings is the old form.
        try:
            data = _post(base + "/api/embed", {"model": model, "input": texts}, timeout)
            if "embeddings" in data:
                return data["embeddings"]
        except urllib.error.HTTPError as e:
            if e.code != 404:
                raise
        return [_post(base + "/api/embeddings", {"model": model, "prompt": t},
                      timeout)["embedding"] for t in texts]
    except urllib.error.HTTPError as e:
        raise Unavailable(
            "embedding call failed: HTTP %s: %s\n  Is %r pulled?  ollama pull %s"
            % (e.code, e.read().decode("utf-8", "replace")[:300], model, model))
    except urllib.error.URLError as e:
        raise _gone(base, e.reason)
    except (OSError, http.client.HTTPException) as e:
        raise _gone(base, e)


def check_embed_dim(cfg):
    """Fail early and loudly on a model/column dimension mismatch."""
    got = len(embed(cfg, ["dimension probe"])[0])
    want = int(cfg["embed_dim"])
    if got != want:
        die("embed_model %r returns %d dims but embed_dim is %d.\n"
            "  Set \"embed_dim\": %d in config.json, then re-run `db-init` "
            "(drop the chunks table first if it already has rows)."
            % (cfg["embed_model"], got, want, got))
    return got
