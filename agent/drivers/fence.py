"""Where the browser may connect, enforced below the browser.

Checking an address before `goto` covers one way of reaching it. A link, a redirect, a
script, a form and a hostname that resolves to loopback are five others, and none of
them passes through this package. What they all share is a connection, so that is where
the fence is: Chromium is given this proxy for everything, loopback included, and the
proxy resolves each name itself and connects only to a public address. It connects to
the address it checked, so a name cannot answer differently the second time.
"""
import ipaddress
import select
import socket
import socketserver
import threading
from urllib.parse import urlsplit

NAT64 = ipaddress.ip_network("64:ff9b::/96")
MAX_HEAD = 256 * 1024
IDLE_S = 300


def is_public(address):
    """Whether an ip address is out on the internet rather than here or next door."""
    ip = ipaddress.ip_address(str(address).split("%")[0])
    if ip.version == 6:
        # Forms that carry an ipv4 address inside them are judged by that address.
        inner = ip.ipv4_mapped or ip.sixtofour
        if inner is None and ip in NAT64:
            inner = ipaddress.ip_address(int(ip) & 0xFFFFFFFF)
        if inner is not None:
            return is_public(inner)
    return ip.is_global and not ip.is_multicast


def literal(host):
    """The ip address a host spells out, in any form a browser accepts, or None."""
    host = host.strip("[]").rstrip(".")
    try:
        return ipaddress.ip_address(host.split("%")[0])
    except ValueError:
        pass
    try:
        return ipaddress.ip_address(socket.inet_aton(host))     # 2130706433, 127.1
    except (OSError, ValueError):
        return None


class Refused(Exception):
    """This proxy will not connect there."""


def connect(host, port, timeout=15):
    """A socket to a public address for `host`, or Refused."""
    found = socket.getaddrinfo(host.strip("[]"), port, type=socket.SOCK_STREAM)
    public = [i for i in found if is_public(i[4][0])]
    if not public:
        raise Refused("%s is on this machine or this network, not the public web"
                      % host)
    error = None
    for family, kind, proto, _name, address in sorted(
            public, key=lambda i: i[0] != socket.AF_INET):
        sock = socket.socket(family, kind, proto)
        sock.settimeout(timeout)
        try:
            sock.connect(address)
            # This machine may hold a public address of its own.
            if sock.getpeername()[0] == sock.getsockname()[0]:
                raise Refused("%s is this machine" % host)
            return sock
        except Refused:
            sock.close()
            raise
        except OSError as e:
            sock.close()
            error = e
    raise error


def _relay(client, upstream):
    """Copy both ways until the far side is done, or nothing moves for a while."""
    open_ends = [client, upstream]
    while upstream in open_ends:
        ready, _w, _x = select.select(open_ends, [], [], IDLE_S)
        if not ready:
            return
        for sock in ready:
            other = upstream if sock is client else client
            data = sock.recv(65536)
            if data:
                other.sendall(data)
                continue
            open_ends.remove(sock)
            try:
                other.shutdown(socket.SHUT_WR)
            except OSError:
                pass


class _Handler(socketserver.BaseRequestHandler):
    def _answer(self, status, text):
        body = text.encode("utf-8", "replace")
        self.request.sendall(
            ("HTTP/1.1 %s\r\nContent-Type: text/plain; charset=utf-8\r\n"
             "Content-Length: %d\r\nCache-Control: no-store\r\n"
             "Connection: close\r\n\r\n" % (status, len(body))).encode("latin-1") + body)

    def handle(self):
        try:
            self._serve()
        except (OSError, ValueError):
            pass                        # a dropped connection is the browser's to report

    def _serve(self):
        self.request.settimeout(30)
        data = b""
        while b"\r\n\r\n" not in data:
            more = self.request.recv(65536)
            if not more or len(data) > MAX_HEAD:
                return
            data += more
        head, rest = data.split(b"\r\n\r\n", 1)
        lines = head.decode("latin-1").split("\r\n")
        method, target, version = lines[0].split(" ", 2)
        tunnel = method.upper() == "CONNECT"
        parts = urlsplit("//" + target if tunnel else target)
        if not parts.hostname or not (tunnel or parts.scheme == "http"):
            return self._answer("400 Bad Request", "not a proxy request")
        try:
            upstream = connect(parts.hostname, parts.port or (443 if tunnel else 80))
        except Refused as e:
            return self._answer("403 Forbidden", "The browser may not open this: %s." % e)
        except OSError as e:
            return self._answer("502 Bad Gateway", "could not reach %s: %s"
                                % (parts.hostname, e))
        with upstream:
            self.request.settimeout(IDLE_S)
            upstream.settimeout(IDLE_S)
            if tunnel:
                self.request.sendall(b"HTTP/1.1 200 Connection established\r\n\r\n")
            else:
                # One request per connection: the next may be for another host.
                path = (parts.path or "/") + ("?" + parts.query if parts.query else "")
                keep = [ln for ln in lines[1:] if ln.split(":", 1)[0].strip().lower()
                        not in ("connection", "proxy-connection", "keep-alive",
                                "proxy-authorization")]
                upstream.sendall("\r\n".join(
                    ["%s %s %s" % (method, path, version)] + keep
                    + ["Connection: close", "", ""]).encode("latin-1"))
            if rest:
                upstream.sendall(rest)
            _relay(self.request, upstream)


class _Server(socketserver.ThreadingTCPServer):
    daemon_threads = True
    block_on_close = False


class Fence:
    """The proxy, for as long as one browser is open."""

    def __init__(self):
        self._server = _Server(("127.0.0.1", 0), _Handler)
        self.url = "http://127.0.0.1:%d" % self._server.server_address[1]
        threading.Thread(target=self._server.serve_forever, name="browser-fence",
                         daemon=True).start()

    def close(self):
        self._server.shutdown()
        self._server.server_close()
