"""The browser, as something a 4B model can steer. Layer 16's hands for the web.

A screenshot is the obvious way to show a model a page and the wrong one here, though
not for the reason it first looks: the local model does read images, and a 1280x800
frame costs about 1,000 prompt tokens, which is what a crowded DOM snapshot costs
anyway. What a screenshot cannot give is a handle. Acting on a picture means naming a
point on it, and a pixel from a 4B model is a guess the driver then has to click;
acting on structure means naming [12], which is an element this process is already
holding. So this driver never renders anything. It walks the DOM for the elements that
can actually be acted on, numbers them, and prints that list with the page's text --
including the text below the fold, which a frame of the viewport would have cut off.
The model picks a number.

Two budgets decide whether this works at all, and both are in config:

  act_max_elements    a page like a mail client exposes hundreds of controls. Past a
                      point the list costs more context than the model has to spend,
                      and the tail is nav furniture it will never pick.
  act_snapshot_chars  the page's text, clipped. The whole snapshot has to leave room
                      for the prompt, the transcript and the model's answer inside
                      ask_num_ctx, which is 16k.

The numbers die with the page. Any action may re-render it, so every action here
returns a fresh snapshot and the old numbers are void — `act.py` relies on that rather
than remembering an element between steps.

Nothing here decides whether an action is safe to take. That judgement reads the
element metadata this file produces, and it lives in `act.py` beside the approval it
asks for.
"""
import re
from contextlib import contextmanager
from urllib.parse import urlparse

from . import fence

# The browser is the one part of this agent that reaches hosts nobody vetted, so the
# places it may NOT go are listed here rather than inferred. Loopback is the sharp one:
# the chat page serves this entire archive on 127.0.0.1 with no authentication, so a
# page that could open it could read the mailbox and post it anywhere. file:// is the
# same hole pointed at the disk. This list gives a task a clear refusal; what holds for
# links, redirects and scripts as well is the proxy in fence.py.
BLOCKED_HOSTS = {"localhost", "127.0.0.1", "0.0.0.0", "::1", "[::1]",
                 "169.254.169.254"}          # the last one is the cloud metadata ip
ALLOWED_SCHEMES = {"http", "https"}

# One element, as the approval in act.py needs to see it. Read when the page is listed
# and again just before acting, because a page can change what a control does in between.
DESCRIBE_JS = r"""
  const CONTROL = 'a[href], button, input, select, textarea, summary, ' +
                  '[role=button], [role=link]';
  const nameOf = (el) => {
    let name = (el.getAttribute('aria-label') || '').trim();
    if (!name && el.getAttribute('aria-labelledby')) {
      const by = document.getElementById(el.getAttribute('aria-labelledby'));
      if (by) name = (by.innerText || '').trim();
    }
    if (!name) name = (el.innerText || '').trim();
    if (!name) name = (el.getAttribute('alt') || '').trim();
    if (!name) name = (el.getAttribute('placeholder') || '').trim();
    if (!name) name = (el.getAttribute('title') || '').trim();
    if (!name && el.tagName === 'INPUT' && el.type === 'submit') {
      name = (el.value || '').trim();
    }
    if (!name) name = (el.getAttribute('name') || '').trim();
    return name.replace(/\s+/g, ' ').slice(0, 120);
  };
  const isSubmit = (el) => !!(el && el.form && (
      (el.tagName === 'BUTTON' && el.type === 'submit') ||
      (el.tagName === 'INPUT' && (el.type === 'submit' || el.type === 'image'))));
  const describe = (el) => {
    const owner = el.closest(CONTROL), label = el.closest('label');
    return {
      tag: el.tagName.toLowerCase(),
      role: el.getAttribute('role') || '',
      type: (el.getAttribute('type') || '').toLowerCase(),
      name: nameOf(el),
      value: el.tagName === 'INPUT' || el.tagName === 'TEXTAREA'
             ? String(el.value || '').slice(0, 80) : '',
      checked: !!el.checked,
      in_form: !!el.closest('form'),
      href: el.tagName === 'A' ? (el.getAttribute('href') || '').slice(0, 200) : '',
      // A click lands on whatever is around or inside the element, so what it would
      // submit is asked of all of them and not of the element's own tag.
      within: owner && owner !== el ? nameOf(owner) : '',
      submits: isSubmit(el.closest('button, input')) || isSubmit(label && label.control)
               || Array.from(el.querySelectorAll('button, input')).some(isSubmit),
    };
  };
"""

# What counts as something you can act on. Anything not in here is text to read.
INTERACTIVE_JS = r"""
(limit) => {
""" + DESCRIBE_JS + r"""
  const SEM = 'a[href], button, input, select, textarea, summary, ' +
              '[role=button], [role=link], [role=checkbox], [role=radio], ' +
              '[role=tab], [role=menuitem], [role=combobox], [role=switch], ' +
              '[role=option], [role=searchbox], [role=textbox], [role=gridcell], ' +
              '[contenteditable=""], [contenteditable=true]';
  const cands = new Set(document.querySelectorAll(SEM));

  // Semantic HTML is not how most of the web builds a widget. A day cell in a date
  // picker is a <div> with a click handler, no role and no label, and it was invisible
  // here — which is why the agent could not pick a date on a travel site. Listeners
  // cannot be enumerated from script, but cursor:pointer is how such a thing tells a
  // person it is clickable, so it is the honest proxy for one.
  for (const el of document.querySelectorAll(
         'div, span, li, td, th, label, i, p, img, svg, [tabindex]')) {
    if (cands.has(el)) continue;
    // The icon or label inside a button is that button. Offering the inside instead
    // hid that it was a submit control.
    if (el.parentElement && el.parentElement.closest(CONTROL)) continue;
    if (window.getComputedStyle(el).cursor === 'pointer') cands.add(el);
  }

  const visible = [];
  for (const el of cands) {
    const style = window.getComputedStyle(el);
    if (style.display === 'none' || style.visibility === 'hidden') continue;
    if (parseFloat(style.opacity || '1') < 0.05) continue;
    const r = el.getBoundingClientRect();
    if (r.width < 2 || r.height < 2) continue;
    if (el.disabled || el.getAttribute('aria-disabled') === 'true') continue;
    if (el.type === 'hidden') continue;
    visible.push(el);
  }

  // cursor:pointer is inherited, so a clickable row brings its wrapper and every span
  // inside it. Keep the innermost: the thing a person would actually aim at.
  const inner = visible.filter(el => !visible.some(o => o !== el && el.contains(o)));

  // A page with a dialog open has two sets of controls and only one of them can be
  // used. Saying which is which stops the model clicking at the page behind the modal.
  const open = Array.from(document.querySelectorAll(
      '[role=dialog], [role=alertdialog], [aria-modal="true"], dialog[open]'))
    .find(d => {
      const cs = window.getComputedStyle(d), r = d.getBoundingClientRect();
      return cs.display !== 'none' && cs.visibility !== 'hidden'
             && r.width > 40 && r.height > 40;
    }) || null;

  // Order decides what survives the cap, and document order is the wrong answer: the
  // first sixty things on a travel site are the header, and the date field is in the
  // form below it. Measured on one, a cap of 60 in document order produced sixty nav
  // links and not one date control. So: the dialog first, then the things you fill in
  // and press, then everything else. A nav link is what a page has most of and what a
  // task needs least.
  const rank = (el) => {
    if (open && open.contains(el)) return 0;
    const tag = el.tagName;
    if (tag === 'INPUT' || tag === 'SELECT' || tag === 'TEXTAREA') return 1;
    const role = el.getAttribute('role') || '';
    if (tag === 'BUTTON' || role === 'button' || role === 'combobox'
        || role === 'searchbox' || role === 'textbox' || role === 'gridcell'
        || el.isContentEditable) return 2;
    if (tag === 'A') return 4;
    return 3;
  };
  // Stable, so document order is kept inside each rank.
  inner.sort((a, b) => rank(a) - rank(b));

  const out = [], nodes = [];
  for (const el of inner) {
    nodes.push(el);
    out.push(Object.assign({idx: nodes.length, in_dialog: !!(open && open.contains(el))},
                           describe(el)));
    if (out.length >= limit) break;
  }
  return {dialog: !!open, elements: out, nodes: nodes};
}
"""

CURRENT_JS = r"""
(nodes, idx) => {
""" + DESCRIBE_JS + r"""
  const el = nodes[idx - 1];
  return el && el.isConnected ? describe(el) : null;
}
"""

TEXT_JS = r"""
() => {
  // innerText, not textContent: it respects display rules, so it skips the hidden
  // menus and the script tags that make textContent useless.
  const body = document.body;
  return body ? (body.innerText || '') : '';
}
"""


# Runs in every page before its own scripts. While armed, no form is submitted by any
# route a click can take: a submit event, or a script calling submit() itself.
HOLD_JS = r"""
(() => {
  let armed = false, held = false;
  const real = HTMLFormElement.prototype.submit;
  HTMLFormElement.prototype.submit = function () {
    if (armed) { held = true; return; }
    return real.call(this);
  };
  window.addEventListener('submit', (ev) => {
    if (!armed) return;
    held = true;
    ev.preventDefault();
    ev.stopImmediatePropagation();
  }, true);
  // How many new tabs were asked for, because one can take a while to turn up.
  let tabs = 0;
  const open = window.open;
  window.open = function () { tabs++; return open.apply(this, arguments); };
  window.addEventListener('click', (ev) => {
    const a = ev.target.closest && ev.target.closest('a[target="_blank"]');
    if (a && !ev.defaultPrevented) tabs++;
  });
  Object.defineProperty(window, '__agentTabs', {value: () => tabs});
  Object.defineProperty(window, '__agentHold', {value: (on) => {
    const was = held;
    armed = on; held = false;
    return was;
  }});
})();
"""


class Held(Exception):
    """An action nobody approved tried to submit a form. The form was not sent."""


class Blocked(Exception):
    """A navigation the fence refused. Not an error in the loop: a refusal to report."""


def check_url(url):
    """Raise unless this is a public http(s) address. The fence, in one place."""
    try:
        parts = urlparse(url if "://" in url else "https://" + url)
    except ValueError as e:
        raise Blocked("%r is not a url (%s)" % (url, e))
    if parts.scheme not in ALLOWED_SCHEMES:
        raise Blocked("scheme %r is not allowed; the browser may only open http(s)"
                      % parts.scheme)
    host = (parts.hostname or "").lower()
    if not host:
        raise Blocked("%r has no host" % url)
    host = host.rstrip(".")
    if host in BLOCKED_HOSTS or host.endswith(".localhost"):
        raise Blocked("%s is on this machine. The browser is not allowed to open "
                      "local services: the chat page serves the whole archive there."
                      % host)
    # Anything that parses as a private address is this network, not the web.
    address = fence.literal(host)
    if address is not None and not fence.is_public(address):
        raise Blocked("%s is a private address; the browser may only reach the public "
                      "web." % host)
    return (parts.scheme + "://" + parts.netloc + parts.path
            + (("?" + parts.query) if parts.query else ""))


def _fmt_element(el):
    bits = [el["tag"] if not el["role"] else "%s/%s" % (el["tag"], el["role"])]
    if el["type"]:
        bits.append(el["type"])
    line = "[%d] %s" % (el["idx"], " ".join(bits))
    if el["name"]:
        line += ' "%s"' % el["name"]
    if el["value"]:
        line += " = %r" % el["value"]
    if el["checked"]:
        line += " (checked)"
    if el.get("in_dialog"):
        line += " (in the dialog)"
    return line


class Snapshot:
    """What is on the page right now, and the numbers that address it."""

    def __init__(self, url, title, elements, dialog, text):
        self.url = url
        self.title = title
        self.elements = elements
        self.dialog = dialog
        self.text = text

    def by_idx(self, idx):
        for el in self.elements:
            if el["idx"] == int(idx):
                return el
        return None

    def signature(self):
        """Enough of the page to tell whether an action changed anything.

        The labels rather than the numbers: a list that renumbers itself but says the
        same things is the same page. Text length rather than text, so a clock or a
        price ticker does not read as a change. Field values are in it because typing
        a city into a box that does not react is still something happening, and
        reporting it as nothing would be a lie.
        """
        return (self.url, self.title, self.dialog, len(self.text),
                tuple((el["tag"], (el["name"] or "")[:40], (el["value"] or "")[:40],
                       el["checked"]) for el in self.elements))

    def render(self):
        out = ["url: %s" % self.url, "title: %s" % (self.title or "")]
        if self.dialog:
            out.append("A dialog is open over the page. Its controls are listed first; "
                       "deal with it before anything behind it.")
        if self.elements:
            out.append("you can act on these:")
            out.extend("  " + _fmt_element(el) for el in self.elements)
        else:
            out.append("no element on this page can be acted on.")
        if self.text:
            out.append("page text:\n" + self.text)
        return "\n".join(out)


class Browser:
    """One Chromium, one tab at a time, one profile on disk.

    The profile is persistent and the window is visible on purpose. A site you have to
    log into is the normal case, and the way you log this agent in is to watch it open
    the page and type the password yourself. Having its own profile is what keeps that
    from touching the Chrome you use.

    Playwright's sync API is bound to the thread that creates it, so one of these
    belongs to one task thread and is never shared — the same rule the database
    connections in runtime.py follow.
    """

    def __init__(self, cfg):
        self.cfg = cfg
        self._pw = None
        self._ctx = None
        self._fence = None
        self._nodes = None      # the listed elements themselves, in the page
        self.page = None
        self._under = []        # the tabs this one was opened from, nearest last

    def start(self):
        from playwright.sync_api import sync_playwright
        from ..config import work_path
        profile = work_path(self.cfg, self.cfg["act_profile_dir"])
        profile.mkdir(parents=True, exist_ok=True)
        self._fence = fence.Fence()
        self._pw = sync_playwright().start()
        self._ctx = self._pw.chromium.launch_persistent_context(
            str(profile),
            headless=bool(self.cfg["act_headless"]),
            viewport={"width": 1280, "height": 900},
            proxy={"server": self._fence.url},
            args=["--disable-blink-features=AutomationControlled",
                  # A real site asks for notifications and geolocation before it shows
                  # you anything. A permission bubble is not in the DOM, so the model
                  # cannot see it or dismiss it — it would simply be stuck behind one.
                  "--deny-permission-prompts",
                  # Chromium skips a proxy for loopback unless told not to, and
                  # WebRTC skips it for everything.
                  "--proxy-bypass-list=<-loopback>",
                  "--force-webrtc-ip-handling-policy=disable_non_proxied_udp",
                  "--disable-notifications",
                  "--no-default-browser-check",
                  "--no-first-run"])
        self._ctx.add_init_script(HOLD_JS)
        self._ctx.set_default_timeout(float(self.cfg["act_action_timeout_s"]) * 1000)
        self.page = self._ctx.pages[0] if self._ctx.pages else self._ctx.new_page()
        # A persistent profile reopens whatever it had open last time. One task works
        # in one tab, and leftovers from a previous run are only there to be confusing.
        for other in self._ctx.pages[1:]:
            try:
                other.close()
            except Exception:                               # noqa: BLE001
                pass
        return self

    def close(self):
        for shut in (lambda: self._ctx and self._ctx.close(),
                     lambda: self._pw and self._pw.stop(),
                     lambda: self._fence and self._fence.close()):
            try:
                shut()
            except Exception:                               # noqa: BLE001
                pass            # a tab that already died must not mask the real result
        self._pw = self._ctx = self._fence = self._nodes = self.page = None
        self._under = []

    # ------------------------------------------------------------------ reading

    def snapshot(self):
        limit = int(self.cfg["act_max_elements"])
        self._nodes = None
        self._follow()
        if urlparse(self.page.url).scheme in ("http", "https", "file"):
            try:
                check_url(self.page.url)
            except Blocked as e:
                return Snapshot(self.page.url, "", [], False,
                                "this page may not be read: %s" % e)
        try:
            page = self.page.evaluate_handle(INTERACTIVE_JS, limit)
            found = page.evaluate("r => ({dialog: r.dialog, elements: r.elements})")
            self._nodes = page.evaluate_handle("r => r.nodes")
            elements = found.get("elements") or []
            dialog = bool(found.get("dialog"))
            text = self.page.evaluate(TEXT_JS) or ""
        except Exception as e:                              # noqa: BLE001
            # A page mid-navigation cannot be read. Say so and let the loop retry.
            return Snapshot(self.page.url, "", [], False,
                            "the page could not be read (%s)" % e)
        text = re.sub(r"\n{3,}", "\n\n", text).strip()
        budget = int(self.cfg["act_snapshot_chars"])
        if len(text) > budget:
            text = text[:budget] + "\n... (page text truncated)"
        return Snapshot(self.page.url, self.page.title(), elements, dialog, text)

    def _follow(self):
        """Move to the tab a click opened, or back when the current one closed itself.

        A link that opens a new tab leaves the old page exactly as it was, which reads
        as a click that did nothing, and it gets clicked again.
        """
        for page in self._ctx.pages:
            if page is not self.page and page not in self._under:
                self._under.append(self.page)
                self.page = page
                self.settle()
        while self.page.is_closed() and self._under:
            self.page = self._under.pop()

    def settle(self):
        """Wait for the page to stop moving, but never fail because it did not.

        networkidle on a page with a websocket or a poll never fires. The timeout is
        the normal path there, not an error, so it is swallowed.
        """
        try:
            self.page.wait_for_load_state(
                "domcontentloaded",
                timeout=float(self.cfg["act_nav_timeout_s"]) * 1000)
        except Exception:                                   # noqa: BLE001
            pass

    # ------------------------------------------------------------------ actions

    @contextmanager
    def holding(self):
        """Do something that was not approved, and stop it if it submits a form.

        A control is judged by what it says it is, and a <div> saying "Next" can be
        wired to a form all the same. Raises Held when one was.
        """
        page = self.page

        def hold(on):
            try:
                return bool(page.evaluate("on => window.__agentHold(on)", on))
            except Exception:                               # noqa: BLE001
                return False            # it navigated or closed; nothing is held there
        hold(True)
        try:
            yield
        finally:
            held = hold(False)
        if held:
            raise Held("it submits a form, though nothing about it says so")

    def goto(self, url):
        target = check_url(url)
        self.page.goto(target, wait_until="domcontentloaded",
                       timeout=float(self.cfg["act_nav_timeout_s"]) * 1000)
        return "opened %s" % target

    def current(self, idx):
        """What element [idx] is at this moment, or None if it has gone."""
        try:
            return self._nodes.evaluate(CURRENT_JS, int(idx)) if self._nodes else None
        except Exception:                                   # noqa: BLE001
            return None                 # the page it was on has been replaced

    def _handle(self, idx):
        el = None
        if self.current(idx):
            el = self._nodes.evaluate_handle("(n, i) => n[i - 1]", int(idx)).as_element()
        if el is None:
            raise ValueError("there is no element [%s] on the page as it is now. "
                             "Read it again and use a number from that list." % idx)
        return el

    def click(self, idx):
        el = self._handle(idx)
        el.scroll_into_view_if_needed()
        open_now, asked = len(self._ctx.pages), self._tabs_asked()
        el.click()
        self.settle()
        if not self.page.is_closed():
            self.page.wait_for_timeout(200)     # a new tab is reported a moment later
        if self._tabs_asked() > asked:
            for _ in range(60):                 # or several, on a busy machine
                if len(self._ctx.pages) > open_now or self.page.is_closed():
                    break
                self.page.wait_for_timeout(50)
        return "clicked [%s]" % idx

    def _tabs_asked(self):
        try:
            return int(self.page.evaluate("() => window.__agentTabs()"))
        except Exception:                                   # noqa: BLE001
            return 0                # it navigated or closed, so it is not waiting on one

    def type(self, idx, text, submit=False):
        el = self._handle(idx)
        el.scroll_into_view_if_needed()
        # fill() insists the element is editable and blocks the whole timeout deciding
        # it is not — fifteen seconds to learn nothing, four times in one observed run.
        # A travel site's "From" box is often a readonly div that opens a real input on
        # click, so clicking first is not a workaround, it is what a person does.
        try:
            el.fill("", timeout=2000)
        except Exception:                   # noqa: BLE001
            # Short, because this is the second guess already. An element that will
            # not take a click in three seconds is usually covered by an overlay or
            # not really a control, and the loop learns more from being told that
            # quickly than from waiting the full timeout to be told the same thing.
            try:
                el.click(timeout=3000)
                self.settle()
            except Exception as e:          # noqa: BLE001
                raise RuntimeError(
                    "[%s] will not take typing and will not take a click either - it "
                    "is probably not the field it looks like. Try another element."
                    % idx) from e
        # Keystrokes, so a field that listens reacts. A newline is never one of them:
        # typed, it is the Enter key, which submits a form nobody approved. It is
        # inserted where the focused field can hold one and is a space anywhere else,
        # because a one-line input submits on an inserted newline too.
        for i, line in enumerate(re.split(r"\r\n|\r|\n", str(text).replace("\t", " "))):
            if i:
                fits = self.page.evaluate(
                    "() => { const e = document.activeElement;"
                    " return !!e && (e.tagName === 'TEXTAREA' || e.isContentEditable); }")
                self.page.keyboard.insert_text("\n" if fits else " ")
            el.type(line, delay=12)
        if submit:
            el.press("Enter")
            self.settle()
        return "typed into [%s]%s" % (idx, " and pressed Enter" if submit else "")

    def press(self, key):
        self.page.keyboard.press(str(key))
        self.settle()
        return "pressed %s" % key

    def scroll(self, amount=600):
        self.page.mouse.wheel(0, int(amount))
        return "scrolled %d" % int(amount)

    def back(self):
        was = self.page.url
        moved = self.page.go_back(wait_until="domcontentloaded")
        if moved is None and self.page.url == was and self._under:
            # Nothing before this in its own tab: it was opened from another one.
            self.page.close()
            self._follow()
        return "went back to %s" % self.page.url
