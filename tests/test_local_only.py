"""The privacy invariant, as a test. It is in two halves, and layer 16 is why.

    python tests/test_local_only.py

Until the agent could use a browser this file could say one thing: nothing leaves the
machine but a Gmail read. A browser reaches hosts nobody vetted, so that sentence is
not true any more, and the honest version is directional rather than absolute:

  what comes IN     a web page may be read, and whatever it says is then read by a
                    model running here. That costs the archive nothing.
  what goes OUT     the archive still never leaves. The model that reads it is local,
                    the database that holds it is local, and the browser is refused
                    every address on this machine — so it cannot open the chat page,
                    which would serve it the whole mailbox with no password.

Needs no Postgres, no model and no network. It pins six things:

  1. every model call goes to a loopback address, or it does not happen;
  2. the database the archive lives in is on this machine too;
  3. the only non-local endpoint named in agent/ outside the browser is Gmail's API;
  4. the Gmail scope is read-only, so the agent can never send or delete mail;
  5. the browser cannot reach this machine, or anything that is not public http(s);
  6. the loop that drives the browser cannot read the archive, so a hostile page has
     nothing to ask it for, and it cannot commit an action without being approved.
"""
import http.server
import json
import os
import re
import subprocess
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agent import db, llm                                   # noqa: E402
from agent.config import DEFAULTS                           # noqa: E402
from agent.sources import gmail                             # noqa: E402

fails = []

# Hosts that may legitimately appear in the source. Gmail is where the mail comes
# from; everything else has to be this machine.
ALLOWED_HOSTS = {"localhost", "127.0.0.1", "[::1]", "::1", "www.googleapis.com"}
# The browser needs somewhere to start when it does not know the site, and that is a
# second non-local host named in the source. It is read from the setting rather than
# written here, so changing `act_search_url` moves this test with it, and so that the
# exception covers exactly one declared address and not a free pass for the file.
from agent.config import DEFAULTS as _D                      # noqa: E402
ALLOWED_HOSTS.add(_D["act_search_url"].split("//", 1)[-1].split("/")[0])
URL_RE = re.compile(r"https?://([^/\"' )\]]+)")


def check(name, got, want):
    ok = want(got) if callable(want) else got == want
    print("  %-52s %s  (%r)" % (name, "ok " if ok else "FAIL", got))
    if not ok:
        fails.append(name)


def refuses(url):
    try:
        llm.assert_local(url)
    except SystemExit:
        return True
    return False


def accepts(url):
    try:
        llm.assert_local(url)
        return True
    except SystemExit:
        return False


def seen_by_proxy():
    """What a proxy named in the environment is handed when a local model is called.

    In a process of its own, because urllib reads its proxies once.
    """
    seen = []

    class Proxy(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            seen.append(self.requestline)
            self.send_response(500)
            self.end_headers()

        def log_message(self, *_a):
            pass

    proxy = http.server.HTTPServer(("127.0.0.1", 0), Proxy)
    threading.Thread(target=proxy.serve_forever, daemon=True).start()
    env = {k: v for k, v in os.environ.items() if k.lower() != "no_proxy"}
    env["http_proxy"] = "http://127.0.0.1:%d" % proxy.server_address[1]
    code = ("from agent import llm; from agent.config import DEFAULTS; "
            "llm.embed(dict(DEFAULTS, base_url='http://localhost:9'), ['private'])")
    try:
        subprocess.run([sys.executable, "-c", code], cwd=str(ROOT), env=env,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=30)
    finally:
        proxy.shutdown()
        proxy.server_close()
    return seen


def main():
    # 1. the loopback gate
    for url in ("http://localhost:11434", "http://127.0.0.1:8080", "http://[::1]:11434"):
        check("local model host accepted: %s" % url, accepts(url), True)
    # IP literals, so this test needs no DNS and passes offline.
    for url in ("http://8.8.8.8:11434", "http://10.0.0.5:11434",
                "http://203.0.113.9:1234", "https://192.168.1.50:8080",
                "http://[2606:4700::1111]:11434"):
        check("off-machine model host refused: %s" % url, refuses(url), True)
    check("a url with no host is refused", refuses("not-a-url"), True)

    # The gate is wired into both calls, not just available to them.
    remote = dict(DEFAULTS, backend="ollama", base_url="http://8.8.8.8:11434")
    for name, call in (("chat", lambda: llm.chat(remote, "s", "u")),
                       ("embed", lambda: llm.embed(remote, ["text"]))):
        try:
            call()
            check("%s refuses a remote base_url" % name, False, True)
        except SystemExit:
            check("%s refuses a remote base_url" % name, True, True)

    check("the default base_url is local", accepts(DEFAULTS["base_url"]), True)
    check("a proxy in the environment never sees a prompt", seen_by_proxy(), [])

    # 2. the database gate
    def db_refuses(url):
        try:
            db.assert_local(url)
        except SystemExit:
            return True
        return False

    for url in ("postgresql://agent:agent@localhost:5433/personal_agent",
                "postgresql://agent@127.0.0.1/personal_agent",
                "postgresql:///personal_agent"):
        check("local db_url accepted: %s" % url, db_refuses(url), False)
    for url in ("postgresql://agent:agent@10.0.0.5:5432/personal_agent",
                "postgresql://agent@198.51.100.7/personal_agent",
                "postgresql://u@host/db?hostaddr=8.8.8.8"):
        check("off-machine db_url refused: %s" % url, db_refuses(url), True)
    check("the default db_url is local", db_refuses(DEFAULTS["db_url"]), False)
    ports = re.findall(r'^\s*- "([^"]+:5432)"',
                       (ROOT / "docker-compose.yml").read_text(encoding="utf-8"), re.M)
    check("docker publishes postgres on loopback only", ports,
          lambda p: p and all(x.startswith("127.0.0.1:") for x in p))

    # 3. no other endpoint is named anywhere in the package
    hosts = {}
    for path in sorted((ROOT / "agent").rglob("*.py")):
        for host in URL_RE.findall(path.read_text(encoding="utf-8")):
            hosts.setdefault(host.split(":")[0] if "]" not in host else host, []) \
                 .append(path.name)
    check("every url in agent/ is local or Gmail",
          sorted(h for h in hosts if h not in ALLOWED_HOSTS), [])
    # The browser takes its addresses from the task it was given, so it hard-codes
    # none. If one ever appears here it is a destination somebody put in the source.
    check("the browser driver names no host of its own",
          sorted(h for h, files in hosts.items() if "web.py" in files), [])

    # 4. read-only Gmail, and the Google client lives in exactly one module
    check("gmail scope is read-only", gmail.SCOPES,
          ["https://www.googleapis.com/auth/gmail.readonly"])
    check("no scope can send or delete mail",
          any(w in s for s in gmail.SCOPES
              for w in ("send", "compose", "modify", "settings")), False)
    importers = [p.name for p in (ROOT / "agent").rglob("*.py")
                 if "googleapiclient" in p.read_text(encoding="utf-8")]
    check("only sources/gmail.py talks to Google", importers, ["gmail.py"])

    # 5. the browser is refused everything on this machine
    from agent.drivers import web                            # noqa: PLC0415

    def browser_refuses(url):
        try:
            web.check_url(url)
        except web.Blocked:
            return True
        return False

    for url in ("http://127.0.0.1:8765/", "http://localhost:8765/",
                "http://[::1]:8765/", "http://0.0.0.0/", "http://10.0.0.5/",
                "http://192.168.1.10/", "http://172.16.0.1/",
                "http://169.254.169.254/latest/meta-data/",
                "file:///etc/passwd", "ftp://example.com/x",
                "postgresql://agent@localhost/personal_agent",
                "http://foo.localhost/", "http://localhost./", "http://2130706433/",
                "http://0x7f000001/", "http://127.1/", "http://[::ffff:127.0.0.1]/",
                "http://[::ffff:7f00:1]/", "http://[fd00::1]/", "http://[fe80::1]/",
                "http://[64:ff9b::7f00:1]/", "http://100.64.0.1/"):
        check("the browser is refused: %s" % url, browser_refuses(url), True)
    check("the browser may still reach the public web",
          browser_refuses("https://example.com/"), False)
    check("a public address is still public",
          browser_refuses("http://8.8.8.8/") or browser_refuses("http://[2606:4700::1]/"),
          False)
    check("loopback is named in the block list", "127.0.0.1" in web.BLOCKED_HOSTS, True)
    check("only http(s) may be opened", sorted(web.ALLOWED_SCHEMES),
          ["http", "https"])

    # 6. the loop that acts cannot read what the archive holds
    act_src = (ROOT / "agent" / "act.py").read_text(encoding="utf-8")
    act_imports = [ln.strip() for ln in act_src.splitlines()
                   if ln.strip().startswith(("import ", "from "))]
    check("the acting loop imports no archive module",
          [i for i in act_imports if any(m in i for m in
                                         ("retrieve", "tools", "extract", "episodes",
                                          "persona", "prefs"))], [])
    from agent import act                                     # noqa: PLC0415
    check("no archive action exists in the acting loop",
          [a for a in act.ACTIONS if "archive" in a or "thread" in a], [])
    check("approval is on by default", DEFAULTS["act_approval"],
          lambda v: v in ("all", "commits"))
    example = json.loads((ROOT / "config.example.json").read_text(encoding="utf-8"))
    check("and in the config people start from", example.get("act_approval", "commits"),
          lambda v: v in ("all", "commits"))
    check("a submit control always needs approval",
          act.needs_approval(DEFAULTS, "click",
                             {"tag": "button", "type": "submit", "name": "Go"})[0],
          True)
    check("a password field always needs approval",
          act.needs_approval(DEFAULTS, "type",
                             {"tag": "input", "type": "password", "name": "pw"})[0],
          True)
    check("the browser profile is under work_dir, not the real one",
          DEFAULTS["act_profile_dir"], lambda v: "/" not in v and v)

    print("\n%s" % ("FAILED: " + ", ".join(fails) if fails
                    else "the archive stays on this machine"))
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
