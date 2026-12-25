"""Config loading, plus the two output helpers every module shares."""
import json
import sys
import time
from pathlib import Path

CONFIG_PATH = Path("config.json")

DEFAULTS = {
    # storage
    "db_url": "postgresql://agent:agent@localhost:5433/personal_agent",
    "timezone": "",             # "" -> this machine's. Or a name, like "Asia/Kolkata"
    "work_dir": "work",
    "exports_dir": "exports",
    # local model server
    "backend": "ollama",
    "base_url": "http://localhost:11434",
    "model": "qwen3.5:4b",
    "embed_model": "nomic-embed-text",
    "embed_dim": 768,
    "ollama_think": False,
    "keep_alive": "30m",
    "temperature": 0.3,
    "num_ctx": 8192,
    "max_output_tokens": 2048,
    "request_timeout_s": 1200,
    "heartbeat_s": 15,
    "json_retries": 2,
    # who I am
    "my_name": "Me",
    "my_emails": [],            # filled in by `gmail-auth`
    "my_sender_names": [],      # how chat exports label me
    # gmail
    "gmail_credentials": "credentials.json",
    "gmail_token": "work/gmail_token.json",
    "gmail_query": "",
    "gmail_since": "",          # "2023-01-01" -> only mail after this date
    "gmail_batch": 50,
    # chat exports
    "date_order": "auto",       # auto | dmy | mdy
    # indexing
    "index_sources": ["gmail", "whatsapp"],
    "index_kinds": ["human", "transactional"],
    "chunk_chars": 1200,
    "chunk_overlap": 150,
    "embed_batch": 16,
    # retrieval
    "ask_candidates": 40,       # per retrieval arm, before fusion
    "ask_top_k": 12,            # chunks handed to the model
    "hnsw_ef_search": 120,      # HNSW candidate width; raise for recall
    "ask_num_ctx": 16384,
    # the chat: a local page, served from this machine only
    "chat_host": "127.0.0.1",   # loopback. Anything else exposes the archive; see chat.py
    "chat_port": 8765,
    "chat_history_turns": 8,    # earlier turns shown to the loop
    "chat_history_chars": 500,  # per turn
    "chat_open_browser": True,
    "agent_stop_grace_s": 20,   # how long to wait for a pass on ctrl-c
    # whether a message needs the archive: fitted in gate.py from whether
    # searching helped. The only knob is how much evidence it waits for.
    "gate_min_labels": 4,
    # the reasoning loop
    "agent_max_steps": 4,       # tool calls before the agent must answer
    "agent_tool_top_k": 8,      # excerpts one search_archive call returns
    "agent_tool_summaries": 2,  # thread and day summaries it returns beside them
    # segments: the unit the persona is learned from, from any source
    "segment_sources": ["gmail", "whatsapp"],
    "segment_gap_hours": 6,          # a longer silence ends a conversation
    "segment_min_me_messages": 3,    # fewer of mine than this teaches nothing
    "segment_max_chars": 4000,
    # audiences: who someone is to me, clustered from how I write to them. Budgets
    # and mechanism only — the number of groups and their names are fitted.
    "audience_min_my_messages": 8,      # below this I have not written enough to place
    "audience_min_cluster_members": 3,  # a group of one or two is noise
    "audience_max_groups": 8,           # ceiling for the silhouette search, not a target
    "audience_seed": 42,                # same archive, same grouping
    "audience_iterations": 60,          # k-means steps before it stops
    "audience_match_radius": 4.0,       # how near a centroid must be to keep its name
    "audience_name_sensors": 4,         # distinguishing sensors shown when naming
    "audience_name_exchanges": 3,
    "audience_name_chars": 700,
    # persona
    "persona_map_limit": 40,         # segments mapped per pass
    "persona_per_audience": 200,     # segments mapped per audience, ever
    "persona_recent_years": 2,
    "persona_recent_weight": 2.0,    # how much harder recent conversations count
    "persona_seed": 42,              # same database, same sample
    "persona_max_observations_per_segment": 8,
    "persona_reduce_batch": 60,
    "persona_min_count": 2,          # conversations a pattern needs to be stated
    "persona_top_patterns_per_category": 40,
    "audiences": {},                 # thread_id -> label: my own override, for group chats
    # preferences: what I like, from everything archived (prefs.py). Budgets only:
    # which correspondents matter and where the line falls come from the fit in
    # attention.py, never from here.
    "prefs_cluster_min_messages": 2,   # one stray message names no one
    "prefs_map_limit": 60,             # clusters mapped per pass
    "prefs_remap_growth": 2.0,         # re-read a cluster once it doubles
    "prefs_subjects_per_cluster": 25,
    "prefs_excerpts_per_cluster": 2,
    "prefs_excerpt_chars": 900,
    "prefs_max_entries_per_cluster": 6,
    "prefs_stated_batch": 10,          # my own sent messages per model call
    "prefs_stated_batches": 6,         # batches per pass
    "prefs_stated_min_chars": 80,
    "prefs_stated_chars": 700,
    "prefs_reduce_batch": 60,
    "prefs_top_items_per_facet": 30,
    # attention: what is worth telling me about. Every knob here is a budget or a
    # mechanism. What counts as important is fitted from the archive and from my
    # verdicts, and is never written down here. See attention.py.
    "attention_seed": 42,                 # same archive, same sample and split
    "attention_examples_per_side": 14,    # examples shown when deriving the standard
    "attention_sample_pool": 4,           # pool to sample those from, as a multiple
    "attention_min_examples": 4,          # below this there is nothing to contrast
    "attention_example_chars": 600,
    "attention_example_min_chars": 40,
    "attention_judge_limit": 40,          # model calls per pass
    "attention_judge_chars": 2000,
    "attention_min_labels": 40,           # below this a fit would be noise
    "attention_holdout": 0.25,            # share held out to choose the cut-off
    "attention_l2": 0.01,
    "attention_epochs": 300,
    "attention_lr": 0.5,
    "attention_escalate_limit": 200,      # events scored per pass
    "attention_escalate_days": 14,        # how far back a new escalation may reach
    "attention_reprofile_verdicts": 10,   # verdicts before the standard is rewritten
    "attention_signal_min_messages": 20,  # below this a signal cannot be fitted
    "attention_signal_smoothing": 1.0,    # Laplace term on the signal fit
    # acting: layer 16. The agent does something instead of reporting something,
    # so these are the only settings that govern consequences rather than budgets.
    # The model is the local one either way: act.py calls llm.chat, which refuses a
    # base_url that is not loopback, so browsing cannot be outsourced to a cloud model.
    "act_model": "",             # "" -> the same model as everything else
    "act_num_ctx": 16384,
    "act_max_steps": 14,         # actions before a task must finish or give up
    "act_max_tasks": 1,          # one browser per profile. Chromium will not open a
                                 # second process on one profile directory, so asking
                                 # for two gets you extra tabs in the first.
    "act_wait_s": 240,           # how long `browse` holds the answer up before it
                                 # lets the task finish on its own. Waiting on a
                                 # person to approve something does not count.
    "act_max_elements": 120,     # numbered controls per snapshot. A date picker is
                                 # thirty cells by itself, so 60 fitted the calendar
                                 # and nothing else on the page.
    "act_snapshot_chars": 2500,  # page text per snapshot, clipped
    "act_profile_dir": "browser-profile",   # under work_dir; its own logins
    "act_headless": False,       # visible, because logging it in means watching it
    "act_nav_timeout_s": 30,
    "act_action_timeout_s": 15,
    "act_approval": "commits",   # all | commits | none; see act.py
    "act_confirm_task": True,    # show a task written after reading the archive first
    # Where the browser starts when it does not know the site. It guessed domain names
    # before this existed and landed on a parking page full of adverts. This is the one
    # address the agent names on its own behalf; point it anywhere you prefer.
    "act_search_url": "https://duckduckgo.com/?q=",
    "act_approval_timeout_s": 900,   # how long a task waits on you before giving up
    "act_poll_s": 1.0,           # how often a waiting task checks for your answer
    # reminders. A banner can show on a locked screen, so it can be turned off; what
    # fell due is on the chat page either way.
    "remind_notify": True,
    "remind_commitments": True,  # also say when an open commitment falls due
    "remind_hour": 9,            # when a day is named but no time
    # derived layers
    "extract_limit": 60,        # events per extract pass
    "extract_min_chars": 120,   # shorter events carry no extractable facts
    "commitment_check_limit": 20,   # open commitments checked against new mail per pass
    "episode_limit": 20,        # threads (and days) summarized per pass
    "episode_sources": ["gmail"],  # sources whose threads are conversations
    "fact_min_confidence": 0.5,
    # the autonomous loop: seconds between passes
    "schedule": {
        "sync": 60,             # 1 min; history.list is empty when idle
        "extract": 21600,       # 6 h
        "episodes": 21600,      # 6 h
        "brief": 0,             # off: no daily summary. `brief` still
                                # runs on demand if ever asked for.
        "audiences": 86400,     # 24 h: re-cluster who people are to me
        "persona": 86400,       # 24 h, and it only rewrites when something changed
        "prefs": 86400,         # 24 h, same: it only rewrites when something changed
        "signals": 3600,        # 1 h: ask Gmail what I did with things
        "attention": 900,       # 15 min: this is the pass that decides to speak up
        "gate": 3600,           # 1 h: refit when to search at all
    },
    "serve_tick_s": 15,         # must be well under the shortest interval
    "log_file": "",             # "" -> stdout only
}


class Unavailable(Exception):
    """The model server or the database is not answering just now.

    Not `die`: that is for a mistake someone has to fix, and it ends the process. This
    may be over in a minute, so whoever is running decides. The command line stops, the
    scheduler tries again, and the chat says so.
    """


def die(msg):
    print("error: " + msg, file=sys.stderr)
    raise SystemExit(1)


def load():
    cfg = dict(DEFAULTS)
    if CONFIG_PATH.exists():
        try:
            cfg.update(json.loads(CONFIG_PATH.read_text(encoding="utf-8")))
        except json.JSONDecodeError as e:
            die("config.json is not valid JSON: %s" % e)
    for k, v in DEFAULTS.items():
        cfg.setdefault(k, v)
    sched = dict(DEFAULTS["schedule"])
    sched.update(cfg.get("schedule") or {})
    cfg["schedule"] = sched
    return cfg


def save(cfg):
    CONFIG_PATH.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n",
                           encoding="utf-8")


def work_path(cfg, *parts):
    path = Path(cfg.get("work_dir", "work")).joinpath(*parts)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def progress(msg):
    """Carriage-return progress, but only when a human is watching."""
    if sys.stdout.isatty():
        print(msg, end="\r", flush=True)


def log(cfg, msg):
    """Timestamped line for unattended runs. Mirrors to log_file when one is set."""
    line = "%s  %s" % (time.strftime("%Y-%m-%d %H:%M:%S"), msg)
    print(line, flush=True)
    target = cfg.get("log_file")
    if target:
        path = Path(target)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")
