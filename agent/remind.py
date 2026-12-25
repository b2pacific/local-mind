"""Reminders: the one thing here that speaks first.

Two kinds, and neither is guessed at:

  asked for     "remind me tomorrow at 10 to call the plumber". Read by code rather than
                by the model: a 4B model asked for the date got 4 of 13 right, and a
                reminder on the wrong day is worse than none. What people write for a
                time is a small language, and the reply says back the moment it stored.
  commitments   an open one that has a due date, once, on the morning it falls due.

They run on a thread of their own, because a pass can hold the scheduler for minutes.
Each is marked before it is shown, so a crash can lose a banner but never repeat one:
the page lists what fell due until it is answered.
"""
import re
import shutil
import subprocess
import sys
from datetime import datetime, timedelta, timezone

from . import db
from .config import log

TICK_S = 15
LATE_DAYS = 3           # a commitment that fell due while this was off is still worth it

DAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
MONTHS = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov",
          "dec"]
PARTS = {"morning": 9, "afternoon": 15, "evening": 18, "night": 20}
UNITS = {"min": 1, "hour": 60, "hr": 60, "day": 1440, "week": 10080}

_MONTH = r"(?P<month>%s)[a-z]*\.?" % "|".join(MONTHS)
_NTH = r"(?P<day>\d{1,2})(?:st|nd|rd|th)?"
_YEAR = r"(?:,?\s+(?P<year>20\d\d))?"

# (what it settles, pattern). Each is looked for at either end of the words, never in
# the middle: "read the monday report tomorrow" is about tomorrow.
WHEN = [(kind, re.compile(r"(?:%s)" % pattern, re.I)) for kind, pattern in (
    ("delta", r"in\s+(?P<n>\d+|an?|half\s+an?)\s+(?P<unit>min|hour|hr|day|week)"
              r"(?:ute)?s?(?:'s)?(?:\s+time)?"),
    ("date", r"(?:on\s+|for\s+|by\s+)?(?P<iso>20\d\d-\d\d-\d\d)"),
    ("date", r"(?:on\s+|for\s+|by\s+)?(?:the\s+)?" + _NTH + r"\s+(?:of\s+)?" + _MONTH
             + _YEAR),
    ("date", r"(?:on\s+|for\s+|by\s+)?" + _MONTH + r"\s+(?:the\s+)?" + _NTH + _YEAR),
    ("date", r"(?:on|for|by)\s+the\s+(?P<day>\d{1,2})(?:st|nd|rd|th)"),
    ("date", r"(?:for\s+|by\s+)?(?P<rel>today|tomorrow)"),
    ("date", r"(?:(?:on|for|by|this|next)\s+)*(?P<weekday>%s)" % "|".join(DAYS)),
    ("time", r"(?:at|by|for|around)\s+(?P<h>\d{1,2})(?:[:.](?P<m>\d\d))?"
             r"(?:\s*(?P<ap>[ap]\.?m\b\.?))?(?:\s*o'?clock)?"),
    ("time", r"(?P<h>\d{1,2})(?:[:.](?P<m>\d\d))?\s*(?P<ap>[ap]\.?m\b\.?)"),
    ("time", r"(?P<h>\d{1,2}):(?P<m>\d\d)"),
    ("time", r"(?:at\s+)?(?P<noon>noon|midday)"),
    ("part", r"(?:(?:in\s+the|this|at)\s+)?(?P<part>morning|afternoon|evening|night)"),
    ("part", r"(?P<part>tonight)"),
)]

ASKS = re.compile(r"\b(?:remind\s+me|set\s+(?:me\s+)?(?:a|another)\s+reminder)\b", re.I)
POLITE = re.compile(r"^(?:(?:hey|hi|ok|okay|and|also|please|pls|can|could|would|will|you|"
                    r"i|need|want|to|then)\b[\s,]*)+", re.I)
THANKS = re.compile(r"[\s,.!?]*(?:\b(?:please|pls|thanks|thank\s+you)\b)?[\s.!?]*$", re.I)
# "Remind me what she said" wants an answer, not an alarm.
QUESTION = re.compile(r"^\s*(?:again\s+)?(?:what|who|whom|whose|when|where|why|how|which|if|"
                      r"whether)\b", re.I)


def _peel(text, found):
    """Take the words for a time off both ends. Returns what is left."""
    again = True
    while again:
        again = False
        text = text.strip(" \t\n,:;-")
        for kind, pattern in WHEN:
            if kind in found or ("delta" in found and kind == "date"):
                continue
            hit = pattern.match(text)
            if hit and not re.match(r"[\s,:;.\-]|$", text[hit.end():]):
                hit = None
            if hit:
                rest = text[hit.end():]
            else:
                hit = next((m for m in pattern.finditer(text)
                            if m.end() == len(text)
                            and (m.start() == 0 or text[m.start() - 1] in " ,:;-")), None)
                rest = text[:hit.start()] if hit else None
            if hit:
                found[kind] = hit.groupdict()
                text, again = rest, True
                break
    return text


def _date(got, now):
    """The day meant, or None when there is no such day."""
    today = now.date()
    try:
        if got.get("iso"):
            return datetime.strptime(got["iso"], "%Y-%m-%d").date()
        if got.get("rel"):
            return today + timedelta(days=got["rel"].lower() == "tomorrow")
        if got.get("weekday"):
            ahead = (DAYS.index(got["weekday"].lower()) - today.weekday()) % 7
            return today + timedelta(days=ahead or 7)
        day = int(got["day"])
        if got.get("month"):
            month = MONTHS.index(got["month"].lower()[:3]) + 1
            when = today.replace(year=int(got.get("year") or today.year), month=month,
                                 day=day)
            return when if got.get("year") or when >= today \
                else when.replace(year=today.year + 1)
        for months in range(12):                # the next month that has such a day
            year, month = divmod(today.year * 12 + today.month - 1 + months, 12)
            try:
                when = today.replace(year=year, month=month + 1, day=day)
            except ValueError:
                continue
            if when > today:
                return when
    except ValueError:
        pass
    return None


def _clock(found, now, day, usual):
    """(hour, minute) for that day, or None when it makes no sense."""
    part = (found.get("part") or {}).get("part")
    part = "night" if part and part.lower() == "tonight" else (part or "").lower()
    got = found.get("time")
    if not got:
        return PARTS.get(part, usual), 0
    if got.get("noon"):
        return 12, 0
    hour, minute = int(got["h"]), int(got.get("m") or 0)
    half = (got.get("ap") or "").lower()[:1]
    if hour > 23 or minute > 59 or (half and not 1 <= hour <= 12):
        return None
    if half:
        hour = hour % 12 + (12 if half == "p" else 0)
    elif 1 <= hour < 12 and part != "morning":
        # Said without am or pm: whichever people mean. Six is the evening, nine the
        # morning, unless the morning is gone.
        late = part in ("afternoon", "evening", "night") or hour < 7
        gone = day == now.date() and (hour, minute) <= (now.hour, now.minute)
        if late or gone:
            hour += 12
    return hour, minute


def read(message, now, usual=9):
    """What was asked for: (text, when, whether a time was named), or None.

    None means this is not a request for a reminder. `when` is None when the time named
    has passed or does not exist.
    """
    asks = ASKS.search(message)
    if not asks:
        return None
    found = {}
    # Only a time may come before it: "Nina said to remind me" is somebody talking.
    if _peel(POLITE.sub("", _peel(message[:asks.start()], found)), found):
        return None
    rest = THANKS.sub("", message[asks.end():])
    if QUESTION.match(rest):
        return None
    what = _peel(rest, found)
    what = _peel(re.sub(r"^(?:to|about|that|of|for)\b\s*", "", what, flags=re.I), found)
    what = " ".join(what.split())

    if "delta" in found:
        n, unit = found["delta"]["n"].lower(), found["delta"]["unit"].lower()
        minutes = (0.5 if n.startswith("half") else 1 if n[0] == "a" else int(n)) \
            * UNITS[unit]
        if minutes > 5256000:                       # ten years
            return what, None, True
        if minutes < 1440 or not ("time" in found or "part" in found):
            # Through UTC, so an hour is an hour on the night the clocks change.
            when = now.astimezone(timezone.utc) + timedelta(minutes=minutes)
            return what, when.astimezone(now.tzinfo), True
        day = (now + timedelta(minutes=minutes)).date()
    elif "date" in found:
        day = _date(found["date"], now)
    else:
        day = now.date() if "time" in found or "part" in found \
            else now.date() + timedelta(days=1)
    clock = day and _clock(found, now, day, usual)
    if not clock:
        return what, None, True
    when = datetime(day.year, day.month, day.day, clock[0], clock[1], tzinfo=now.tzinfo)
    if when <= now:
        if "date" not in found:
            when += timedelta(days=1)               # "at 8", said at nine
        elif day == now.date() and "time" not in found:
            when = now + timedelta(hours=1)         # "today", with no time left unsaid
        else:
            when = None
    return what, when, bool(found)


def say(when):
    return when.strftime("%a %d %b %Y at %H:%M")


def ask(cfg, conn, message):
    """Set a reminder if that is what `message` asks for. Returns (reply, id) or None."""
    if not ASKS.search(message):
        return None
    now = db.scalar(conn, "SELECT now()").replace(microsecond=0)
    got = read(message, now, int(cfg["remind_hour"]))
    if got is None:
        return None
    what, when, named = got
    if not what:
        return "What should I remind you about? Say it in one go, with the time.", None
    if when is None:
        return ("I did not set that: the time you named has passed or does not exist. "
                "Say it again with another one."), None
    rid = db.scalar(conn, "INSERT INTO reminders (text, due_at) VALUES (%s, %s) "
                          "RETURNING id", (what[:500], when))
    reply = "I'll remind you on %s: %s." % (say(when), what.rstrip("."))
    if not named:
        reply += (" You named no time I could read, so I picked that one. To change it, "
                  "cancel it under Reminders and ask again with a time.")
    return reply, rid


def answer(cfg, conn, reminder_id, said):
    """done | cancel | hour | tomorrow. Returns the new status, or None."""
    if said in ("done", "cancel"):
        return db.scalar(
            conn, "UPDATE reminders SET status = %s WHERE id = %s "
                  "AND status IN ('waiting', 'due') RETURNING status",
            ("done" if said == "done" else "cancelled", reminder_id))
    if said not in ("hour", "tomorrow"):
        return None
    now = db.scalar(conn, "SELECT now()")
    when = now + timedelta(hours=1) if said == "hour" else (
        now + timedelta(days=1)).replace(hour=int(cfg["remind_hour"]), minute=0, second=0,
                                         microsecond=0)
    return db.scalar(conn, "UPDATE reminders SET status = 'waiting', due_at = %s "
                           "WHERE id = %s AND status = 'due' RETURNING status",
                     (when, reminder_id))


def panel(conn, limit=20):
    """What fell due and was not answered, then what is coming."""
    return [{"id": rid, "text": text, "due": status == "due", "at": say(when)}
            for rid, text, status, when in db.all_rows(
                conn, "SELECT id, text, status, due_at FROM reminders "
                      "WHERE status IN ('waiting', 'due') "
                      "ORDER BY status <> 'due', due_at, id LIMIT %s", (limit,))]


# ---------------------------------------------------------------- saying it

def notify(cfg, title, text):
    """A banner from this machine's own notifier. Nothing goes over a network."""
    if not cfg["remind_notify"]:
        return False
    if sys.platform == "darwin":
        # Handed over as arguments, never as part of the script, and the title first:
        # after it nothing is read as an option.
        cmd = ["osascript", "-e", "on run argv",
               "-e", "display notification (item 2 of argv) with title (item 1 of argv)",
               "-e", "end run", title, text]
    elif shutil.which("notify-send"):
        cmd = ["notify-send", "--", title, text]
    else:
        return False
    try:
        return subprocess.run(cmd, capture_output=True, timeout=10).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def fire(cfg, conn):
    """Say everything that has fallen due. Returns how many banners that took."""
    told = 0
    now = db.scalar(conn, "SELECT now()")
    for text, when in db.all_rows(
            conn, "UPDATE reminders SET status = 'due' WHERE status = 'waiting' "
                  "AND due_at <= now() RETURNING text, due_at"):
        late = now - when > timedelta(minutes=5)
        notify(cfg, "Reminder", text + (" (was for %s)" % say(when) if late else ""))
        told += 1
    if cfg["remind_commitments"] and now.hour >= int(cfg["remind_hour"]):
        rows = db.all_rows(
            conn, "UPDATE commitments c SET reminded_at = now() "
                  "WHERE status = 'open' AND reminded_at IS NULL "
                  "  AND suggested_quote IS NULL "
                  "  AND due_at::date BETWEEN current_date - %s AND current_date "
                  "RETURNING direction, description, (SELECT display_name FROM entities "
                  "          WHERE id = c.counterparty_entity_id)", (LATE_DAYS,))
        if rows:
            # One banner however many there are.
            way, what, who = rows[0]
            text = "%s %s: %s" % ("You owe" if way == "i_owe" else "Owed to you by",
                                  who or "someone", what)
            if len(rows) > 1:
                text += " (and %d more, in the chat)" % (len(rows) - 1)
            notify(cfg, "Due", text)
            told += 1
    return told


def loop(cfg, stop):
    conn, trouble = None, None
    while not stop.is_set():
        try:
            if conn is None or conn.closed:
                conn = db.connect(cfg)
            fire(cfg, conn)
            trouble = None
        except (Exception, SystemExit) as e:                # noqa: BLE001
            if str(e) != trouble:                           # once, not every tick
                log(cfg, "reminders: %s; will keep trying" % e)
            trouble = str(e)
        stop.wait(TICK_S)
    if conn is not None:
        conn.close()
