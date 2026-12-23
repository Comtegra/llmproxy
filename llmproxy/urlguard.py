"""Refuse client-chosen URLs that point at internal addresses (SSRF).

Some backends fetch URLs the client names: Firecrawl scrapes, crawls and
maps ``url`` (and calls a crawl's ``webhook``), a multimodal vLLM downloads
``image_url``/``audio_url``/``video_url`` content parts. Those fetches run
inside the cluster, so a URL like ``http://169.254.169.254/`` or
``http://some-service.namespace.svc/`` would read internal services.

The proxy refuses, with a 400, URLs whose scheme is not http(s) and URLs
whose host is an IP literal outside public unicast space (loopback, private,
link-local, CGNAT, multicast, reserved, ... -- IPv4 in any of the decimal,
octal, hex or shortened forms URL parsers accept, IPv6 including
IPv4-mapped addresses) or an internal name: ``localhost``, names without a
dot, ``*.local``, ``*.internal``, ``*.svc``, ... and any name whose last
label is not a top-level domain of the public root zone. That last rule
covers the Kubernetes short forms (``kubernetes.default``,
``<service>.<namespace>``) that the pods' DNS search list completes to
cluster services -- except for a namespace named like a public top-level
domain (``prod``, ``dev``, ``app``, ...): list those in ``[security]
internal_tlds``. The host is read after UTS 46 mapping, as URL parsers
do, so invisible characters (soft hyphen, zero-width space) cannot hide an
IP address.

This is a first layer only. The proxy does no DNS resolution: a public name
that resolves to an internal address (or is rebound to one), and a public URL
that redirects to an internal one, can only be stopped where the fetch
happens -- the egress policy of the backend pods (cgc/cgc#614). The check is
on by default; ``[security] block_internal_urls = false`` turns it off.
"""

import ipaddress
import re
import unicodedata
import urllib.parse

import idna

from . import errors, tlds

# Not public unicast: what a fetcher outside the cluster could never reach
# either, plus the ranges cluster networks use.
_BLOCKED_V4 = tuple(ipaddress.IPv4Network(n) for n in (
    "0.0.0.0/8", "10.0.0.0/8", "100.64.0.0/10", "127.0.0.0/8",
    "169.254.0.0/16", "172.16.0.0/12", "192.0.0.0/24", "192.0.2.0/24",
    "192.88.99.0/24", "192.168.0.0/16", "198.18.0.0/15", "198.51.100.0/24",
    "203.0.113.0/24", "224.0.0.0/4", "240.0.0.0/4"))
# IPv4-mapped (::ffff:0:0/96) addresses are checked as the IPv4 they carry;
# every other IPv4-embedding range (IPv4-compatible, NAT64, 6to4, Teredo) is
# refused outright.
_BLOCKED_V6 = tuple(ipaddress.IPv6Network(n) for n in (
    "::/96", "64:ff9b::/96", "64:ff9b:1::/48", "100::/64", "2001::/23",
    "2001:db8::/32", "2002::/16", "3fff::/20", "5f00::/16", "fc00::/7",
    "fe80::/10", "fec0::/10", "ff00::/8"))

_INTERNAL_NAMES = ("localhost",)
_INTERNAL_SUFFIXES = (".localhost", ".local", ".localdomain", ".internal",
    ".intranet", ".svc", ".cluster.local", ".home.arpa", ".lan", ".corp")

# Characters a URL parser may read as a host label separator (UTS 46).
_DOTS = str.maketrans({"\u3002": ".", "\uff0e": ".", "\uff61": "."})
# ASCII a host name may contain; anything else ASCII is refused (non-ASCII
# letters are IDN labels and pass).
_HOST_CHARS = re.compile(r"[a-z0-9._\-\x80-\U0010ffff]*")
_SCHEME = re.compile(r"([A-Za-z][A-Za-z0-9+.\-]*):")
# Firecrawl prefixes http:// to a URL without "<scheme>://".
_FIRECRAWL_PROTOCOL = re.compile(r"[^.:]+://")


# Longest host read at all (as idna 3.13+ does) and longest name a DNS
# lookup takes. idna 3.11 (Alpine 3.23) has no limit of its own, and
# encoding one long non-ASCII label takes time quadratic in its length,
# which would stall the event loop.
_HOST_MAX = 1024
_NAME_MAX = 253
_LABEL_MAX = 63
# Most URLs one request may carry: each one costs a check.
MAX_URLS = 1000


class Refused(ValueError):
    """A URL the proxy does not forward; the message says why."""


def enabled(app):
    return app["config"].get("security", {}).get("block_internal_urls", True)


def internal_tlds(app):
    """Last labels refused although public ([security] internal_tlds)."""
    return frozenset(app["config"].get("security", {}).get("internal_tlds",
        ()))


def _ipv4_number(part):
    """One part of an IPv4 address the WHATWG way (0x hex, 0 octal)."""
    if part[:2] in ("0x", "0X"):
        digits, base = part[2:], 16
    elif len(part) > 1 and part[0] == "0":
        digits, base = part[1:], 8
    else:
        digits, base = part, 10
    if digits == "":
        return 0
    if not re.fullmatch(r"[0-9a-fA-F]+", digits):
        raise ValueError(part)
    return int(digits, base)


def _ends_in_number(parts):
    last = parts[-1]
    if re.fullmatch(r"[0-9]+", last):
        return True
    try:
        _ipv4_number(last)
    except ValueError:
        return False
    return last[:2] in ("0x", "0X")


def _parse_ipv4(parts):
    """WHATWG IPv4 parser: 127.1, 0x7f.0.0.1, 017700000001, 2130706433."""
    if len(parts) > 4 or "" in parts:
        raise Refused("invalid IPv4 address")
    try:
        numbers = [_ipv4_number(p) for p in parts]
    except ValueError:
        raise Refused("invalid IPv4 address") from None
    if any(n > 255 for n in numbers[:-1]) \
            or numbers[-1] >= 256 ** (5 - len(numbers)):
        raise Refused("invalid IPv4 address")
    value = numbers[-1]
    for i, n in enumerate(numbers[:-1]):
        value += n * 256 ** (3 - i)
    return ipaddress.IPv4Address(value)


def _check_ip(ip):
    if isinstance(ip, ipaddress.IPv6Address):
        if ip.ipv4_mapped is not None:
            ip = ip.ipv4_mapped
        elif any(ip in net for net in _BLOCKED_V6):
            raise Refused("its host is not a public address")
        else:
            return
    if any(ip in net for net in _BLOCKED_V4):
        raise Refused("its host is not a public address")


def check_host(host, internal=frozenset()):
    """Raise Refused unless ``host`` (as a URL parser hands it out) is public.

    ``internal``: last labels to refuse although they are public TLDs."""
    if len(host) > _HOST_MAX * 3:  # %XX escapes
        raise Refused("its host is too long")
    host = urllib.parse.unquote(host)
    if len(host) > _HOST_MAX:
        raise Refused("its host is too long")
    host = unicodedata.normalize("NFKC", host).translate(_DOTS).lower()
    if len(host) > _HOST_MAX:
        raise Refused("its host is too long")
    if host.startswith("[") or ":" in host:
        inner = host[1:-1] if host.startswith("[") and host.endswith("]") \
            else host
        try:
            ip = ipaddress.IPv6Address(inner)
        except ValueError:
            raise Refused("its host is not a valid address") from None
        return _check_ip(ip)
    # UTS 46, as WHATWG URL parsers and yarl (aiohttp) apply it: drops
    # ignored code points (soft hyphen, zero-width space), so
    # "127.0.0.\u00ad1" is the IP address it becomes for the fetcher.
    try:
        host = idna.uts46_remap(host, std3_rules=False, transitional=False)
    except (idna.IDNAError, ValueError):
        raise Refused("its host is not valid") from None
    if host.endswith("."):
        host = host[:-1]
    if len(host) > _NAME_MAX:
        raise Refused("its host is too long")
    if not host or not _HOST_CHARS.fullmatch(host):
        raise Refused("its host is not valid")
    parts = host.split(".")
    if _ends_in_number(parts):
        return _check_ip(_parse_ipv4(parts))
    if "." not in host or host in _INTERNAL_NAMES \
            or host.endswith(_INTERNAL_SUFFIXES):
        raise Refused("its host is an internal name")
    tld = parts[-1]
    if len(tld) > _LABEL_MAX:
        raise Refused("its host is not valid")
    if not tld.isascii():
        try:
            tld = idna.encode(tld).decode("ascii")
        except (idna.IDNAError, UnicodeError):
            raise Refused("its host is not valid") from None
    if tld not in tlds.TLDS:
        raise Refused("its host is not under a public top-level domain")
    if tld in internal or parts[-1] in internal:
        raise Refused("its host is an internal name")


def _whatwg_host(rest):
    """The host a WHATWG parser (Node, browsers) reads after ``scheme:``.

    For http(s) a backslash is a slash there, unlike in Python's urllib:
    ``http://127.0.0.1\\@example.com`` is 127.0.0.1 to Node and example.com
    to urllib, so both readings are checked.
    """
    rest = rest.lstrip("/\\")
    authority = re.split(r"[/\\?#]", rest, maxsplit=1)[0]
    hostport = authority.rpartition("@")[2]
    if hostport.startswith("["):
        return hostport[:hostport.find("]") + 1] if "]" in hostport \
            else hostport
    return hostport.partition(":")[0]


def check_url(url, *, default_scheme=None, allow_data=False,
        internal=frozenset()):
    """Raise Refused unless ``url`` is an http(s) URL to a public host.

    ``default_scheme`` is prefixed to a URL without one (Firecrawl's
    reading); ``allow_data`` lets ``data:`` URLs (inline media) through;
    ``internal`` is passed to check_host.
    """
    # What WHATWG parsers drop before parsing.
    url = re.sub(r"[\t\n\r]", "", url.strip("".join(map(chr, range(33)))))
    if default_scheme is not None and not _FIRECRAWL_PROTOCOL.match(url):
        url = "%s://%s" % (default_scheme, url)
    m = _SCHEME.match(url)
    scheme = m.group(1).lower() if m else None
    if scheme == "data" and allow_data:
        return
    if scheme not in ("http", "https"):
        raise Refused("only http and https URLs are allowed")
    try:
        py_host = urllib.parse.urlsplit(url).hostname
    except ValueError:
        raise Refused("it is not a valid URL") from None
    hosts = {_whatwg_host(url[m.end():])}
    hosts.add(py_host or "")
    for host in hosts:
        check_host(host, internal)


def refuse(f_req, param, reason):
    return errors.bad_request(f_req,
        "The URL in %r is not allowed: %s." % (param, reason), param=param)


# Content-part keys whose value (a string, or an object with ``url``) is a
# URL the backend downloads: OpenAI chat (image_url, audio_url, video_url),
# Responses (input_image.image_url, input_file.file_url, mcp server_url).
MEDIA_KEYS = ("image_url", "audio_url", "video_url", "file_url", "server_url")
# Where a chat-type request carries them.
MEDIA_ROOTS = ("messages", "input", "tools", "mcp_servers")


# How much of a client-chosen field name, and of the whole path, goes into
# the ``param`` of a refusal.
_PARAM_KEY_MAX = 64
_PARAM_MAX = 200


def _param(path):
    """The ``param`` text for a path node: ``messages[0].content[1].url``.

    A node is ``(parent, key)``: ``key`` is a field name or a list index.
    The text is built only for a refused URL, and every field name in it
    is cut, so a body with long field names costs no memory per element.
    """
    keys = []
    while path is not None:
        path, key = path
        keys.append(key)
    out = ""
    for key in reversed(keys):
        if isinstance(key, int):
            out += "[%d]" % key
        else:
            if len(key) > _PARAM_KEY_MAX:
                key = key[:_PARAM_KEY_MAX] + "..."
            out += "." + key if out else key
        if len(out) > _PARAM_MAX:
            return out[:_PARAM_MAX] + "..."
    return out


def _media_urls(body):
    """Yield (path, url) for every URL a chat-type backend may fetch; see
    _param for the path. Paths share their parents, so a deep or wide body
    with long field names takes no more memory than the body itself."""
    stack = [((None, root), body[root]) for root in MEDIA_ROOTS
        if root in body]
    while stack:
        path, node = stack.pop()
        if isinstance(node, dict):
            for key in MEDIA_KEYS:
                value = node.get(key)
                if isinstance(value, str):
                    yield (path, key), value
                elif isinstance(value, dict) \
                        and isinstance(value.get("url"), str):
                    yield ((path, key), "url"), value["url"]
            # Anthropic image/document source {"type": "url", "url": ...}
            # and mcp_servers entries.
            if node.get("type") == "url" and isinstance(node.get("url"), str):
                yield (path, "url"), node["url"]
            for key, value in node.items():
                if isinstance(value, (dict, list)):
                    stack.append(((path, key), value))
        elif isinstance(node, list):
            for i, value in enumerate(node):
                if isinstance(value, (dict, list)):
                    stack.append(((path, i), value))


def check_media(f_req, body):
    """body_transform part for chat, messages and responses: refuse (400)
    media URLs to internal hosts; ``data:`` URLs pass."""
    if not enabled(f_req.app):
        return
    internal = internal_tlds(f_req.app)
    count = 0
    for path, url in _media_urls(body):
        count += 1
        if count > MAX_URLS:
            raise errors.bad_request(f_req,
                "Too many URLs in the request (at most %d)." % MAX_URLS)
        try:
            check_url(url, allow_data=True, internal=internal)
        except Refused as e:
            raise refuse(f_req, _param(path), e) from None


def media_transform(f_req, then=None):
    """A body_transform that checks media URLs, then runs ``then``."""
    def transform(body):
        check_media(f_req, body)
        if then is not None:
            then(body)
    return transform
