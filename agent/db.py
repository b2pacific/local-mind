"""Postgres access. Thin wrapper over psycopg so call sites stay readable."""
import ipaddress
import os
from pathlib import Path

from .config import Unavailable, die

SCHEMA_PATH = Path("schema.sql")


def assert_local(db_url):
    """The archive lives on this machine, so its database has to be here too.

    A db_url pointing at a remote Postgres would copy every message body off-box,
    which is the one thing this project promises not to do.
    """
    from psycopg.conninfo import conninfo_to_dict
    try:
        info = conninfo_to_dict(db_url)
    except Exception as e:                                  # noqa: BLE001
        die("db_url is not a valid connection string: %s" % e)
    for key in ("hostaddr", "host"):
        host = (info.get(key) or "").split(",")[0].strip()
        if not host or host.startswith("/"):
            continue                                        # unix socket: local
        try:
            addr = ipaddress.ip_address(host)
        except ValueError:
            if host in ("localhost", "localhost.localdomain"):
                continue
            import socket
            try:
                addrs = {i[4][0] for i in socket.getaddrinfo(host, None)}
            except socket.gaierror as e:
                die("cannot resolve the database host %r: %s" % (host, e))
            remote = [a for a in addrs
                      if not ipaddress.ip_address(a.split("%")[0]).is_loopback]
            if remote:
                die("db_url host %r resolves to %s, which is not this machine.\n"
                    "  Your mail and chats are only ever stored locally."
                    % (host, ", ".join(sorted(remote))))
            continue
        if not addr.is_loopback:
            die("db_url host %r is not this machine.\n"
                "  Your mail and chats are only ever stored locally." % host)


def local_timezone():
    """This machine's zone by name, or "" when it does not say."""
    named = (os.environ.get("TZ") or "").lstrip(":")
    if "/" in named and not named.startswith("/"):
        return named
    path = os.path.realpath("/etc/localtime")
    if "zoneinfo/" in path:
        return path.split("zoneinfo/", 1)[1]
    try:
        return Path("/etc/timezone").read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def _use_timezone(conn, configured):
    """Read and write times as this person lives them.

    Postgres in a container keeps UTC. Left alone, that put every hour on the page and
    in the sensors in UTC, ended days at the wrong midnight, and took a chat export's
    local times for UTC ones.
    """
    name = configured or local_timezone()
    if not name:
        return
    try:
        conn.execute("SELECT set_config('TimeZone', %s, false)", (name,))
    except Exception as e:                                  # noqa: BLE001
        if configured:
            die("timezone %r is not one Postgres knows: %s" % (name, e))


def connect(cfg):
    try:
        import psycopg
    except ImportError:
        die("psycopg is not installed. Run: pip install -r requirements.txt")
    assert_local(cfg["db_url"])
    try:
        conn = psycopg.connect(cfg["db_url"], autocommit=True)
    except Exception as e:                                  # noqa: BLE001
        raise Unavailable(
            "cannot reach Postgres at %s\n  %s\n  Is it up?  docker compose up -d"
            % (cfg["db_url"], e))
    _use_timezone(conn, cfg.get("timezone"))
    return conn


def init_schema(cfg, conn):
    if not SCHEMA_PATH.exists():
        die("schema.sql not found; run from the project root")
    sql = SCHEMA_PATH.read_text(encoding="utf-8").replace(
        "{EMBED_DIM}", str(int(cfg["embed_dim"])))
    with conn.cursor() as cur:
        cur.execute(sql)


def one(conn, sql, params=()):
    with conn.cursor() as cur:
        cur.execute(sql, params)
        row = cur.fetchone()
    return row


def all_rows(conn, sql, params=()):
    with conn.cursor() as cur:
        cur.execute(sql, params)
        return cur.fetchall()


def scalar(conn, sql, params=()):
    row = one(conn, sql, params)
    return row[0] if row else None


def get_state(conn, key, default=None):
    row = one(conn, "SELECT value FROM sync_state WHERE key = %s", (key,))
    return row[0] if row else default


def set_state(conn, key, value):
    import json
    with conn.cursor() as cur:
        cur.execute(
            "INSERT INTO sync_state (key, value, updated_at) VALUES (%s, %s, now()) "
            "ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value, updated_at = now()",
            (key, json.dumps(value)))


def vec_literal(values):
    """pgvector accepts a text literal, which avoids a pgvector-python dependency."""
    return "[" + ",".join("%.7g" % v for v in values) + "]"
