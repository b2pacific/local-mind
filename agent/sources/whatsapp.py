"""WhatsApp chat exports -> event rows.

Handles the iOS and Android export formats, multi-line messages, and both DMY and
MDY date orders (auto-detected). Media, deleted messages, system notices and
link-only messages are dropped: none of them are something anyone said.
"""
import re
import zipfile
from datetime import datetime
from pathlib import Path

INVISIBLE = {ord(c): None for c in
             "‎‏‪‫‬‭‮⁦⁧⁨⁩﻿"}
QUOTES = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"'})

DT = (r"(?P<a>\d{1,2})[/.\-](?P<b>\d{1,2})[/.\-](?P<y>\d{2,4}),?\s+"
      r"(?P<H>\d{1,2})[:.](?P<M>\d{2})(?:[:.](?P<S>\d{2}))?\s*"
      r"(?P<ap>[AaPp]\.?\s?[Mm]\.?)?")
IOS_RE = re.compile(r"^\[" + DT + r"\]\s*(?P<rest>.*)$")       # [20/10/26, 9:14:02 PM] N: m
ANDROID_RE = re.compile(r"^" + DT + r"\s*[-–]\s(?P<rest>.*)$")  # 20/10/26, 21:14 - N: m

SKIP_RE = re.compile(
    r"^(?:<media omitted>|<[^>]*omitted>"
    r"|(?:image|video|audio|sticker|gif|document|contact card) omitted"
    r"|this message was deleted\.?|you deleted this message\.?|null"
    r"|missed (?:group )?(?:voice|video) call.*|waiting for this message.*"
    r"|<attached: [^>]*>.*|location: https?://\S+"
    r"|messages and calls are end-to-end encrypted.*)$", re.I | re.S)
EDITED_RE = re.compile(r"\s*<this message was edited>\s*$", re.I)
LINK_ONLY_RE = re.compile(r"^\s*https?://\S+\s*$")


def clean_line(s):
    return (s.translate(INVISIBLE).replace(" ", " ")
             .replace(" ", " ").rstrip("\r\n"))


def norm(s):
    return re.sub(r"\s+", " ",
                  s.translate(INVISIBLE).translate(QUOTES)).strip().lower()


def read_export(path):
    """(chat name, lines) for one .txt or .zip export."""
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as z:
            names = [n for n in z.namelist() if n.lower().endswith(".txt")]
            if not names:
                return None, []
            raw = z.read(next((n for n in names if n.endswith("_chat.txt")), names[0]))
    else:
        raw = path.read_bytes()
    stem = path.parent.name if path.stem == "_chat" else path.stem
    name = re.sub(r"^WhatsApp Chat( with| -)\s*", "", stem, flags=re.I).strip() or stem
    return name, raw.decode("utf-8-sig", errors="replace").splitlines()


def detect_order(lines, setting="auto"):
    """A day above 12 in either slot settles the ambiguity; default to DMY."""
    if (setting or "").upper() in ("DMY", "MDY"):
        return setting.upper()
    for line in lines:
        m = IOS_RE.match(clean_line(line)) or ANDROID_RE.match(clean_line(line))
        if m:
            if int(m.group("a")) > 12:
                return "DMY"
            if int(m.group("b")) > 12:
                return "MDY"
    return "DMY"


def to_datetime(m, order):
    a, b = int(m.group("a")), int(m.group("b"))
    day, month = (a, b) if order == "DMY" else (b, a)
    year = int(m.group("y")) + (2000 if len(m.group("y")) <= 2 else 0)
    hour, minute = int(m.group("H")), int(m.group("M"))
    sec = int(m.group("S") or 0)
    ap = (m.group("ap") or "").lower().replace(".", "").replace(" ", "")
    if ap == "pm" and hour < 12:
        hour += 12
    elif ap == "am" and hour == 12:
        hour = 0
    try:
        return datetime(year, month, day, hour, minute, sec)
    except ValueError:
        return None


def parse_chat(lines, order, me_names):
    """-> [{sender, ts, text, me}], oldest first."""
    msgs, cur = [], None
    for raw in lines:
        line = clean_line(raw)
        m = IOS_RE.match(line) or ANDROID_RE.match(line)
        if m:
            ts, rest = to_datetime(m, order), m.group("rest")
            if ts is None or ": " not in rest:
                cur = None            # system message (joined, left, encryption notice)
                continue
            sender, text = rest.split(": ", 1)
            sender = sender.strip()
            if not sender or len(sender) > 60:
                cur = None
                continue
            cur = {"sender": sender, "ts": ts, "text": text}
            msgs.append(cur)
        elif cur is not None:
            cur["text"] += "\n" + line        # multi-line message continues
    out = []
    for msg in msgs:
        text = EDITED_RE.sub("", msg["text"]).strip()
        if not text or SKIP_RE.match(text) or LINK_ONLY_RE.match(text):
            continue
        out.append({"sender": msg["sender"], "ts": msg["ts"], "text": text,
                    "me": msg["sender"].lower() in me_names})
    return out


def exports(cfg):
    return sorted(p for p in Path(cfg["exports_dir"]).rglob("*")
                  if p.suffix.lower() in (".txt", ".zip"))


def read_all(cfg):
    """Every export in exports_dir, as (chat name, [messages]) pairs.

    Two files can carry one name. Whether they are the same chat exported twice or two
    people called the same is a question about their messages, answered in ingest.py.
    """
    me_names = {n.strip().lower() for n in (cfg.get("my_sender_names") or [])}
    out = []
    for path in exports(cfg):
        name, lines = read_export(path)
        if not lines:
            print("  skipping %s: no chat text found" % path.name)
            continue
        msgs = parse_chat(lines, detect_order(lines, cfg.get("date_order")), me_names)
        out.append((name, msgs))
    return out
