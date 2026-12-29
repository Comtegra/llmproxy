import asyncio
import collections
import datetime
import hashlib
import time

import aiohttp.web

from . import health, metrics
from .db import DatabaseError, get_db

# Default TTL (seconds) for the in-process auth cache. 0 disables it.
DEFAULT_CACHE_TTL = 5

# Negative results (unknown key) are cached too, otherwise a flood of invalid
# keys still costs one database round trip each. Their TTL is capped
# independently of auth_cache_ttl so that a key created moments after someone
# probed for it does not stay rejected for a long configured TTL.
NEGATIVE_CACHE_TTL = 5

# The cache is an LRU because digests of *unknown* keys are attacker-controlled:
# without a cap, negative caching hands over unbounded memory growth.
CACHE_MAX_ENTRIES = 8192

# Default cap on auth database lookups running at once
# (auth_max_concurrent_lookups). Lookups happen before the key is known to be
# valid, so without a cap a flood of random keys opened one SQLite connection
# (and thread) per request, until thread creation failed and every request,
# valid or not, got a 500. 0 disables the cap.
DEFAULT_MAX_LOOKUPS = 64

# How long (seconds) a lookup may wait for a free slot before the request is
# answered 503 with Retry-After.
LOOKUP_SLOT_WAIT = 2.0

# (event loop, limit, semaphore); rebuilt when the limit changes (SIGHUP
# reloads it, see app.reload_config) or
# the loop changes (tests run each case on a fresh loop).
_lookup_slots = None

# digest -> Future of the database rows, for the lookup currently running for
# that digest. Concurrent cache misses for the same key wait for it instead of
# each starting their own query (single-flight).
_inflight = {}


class _LeaderGone(Exception):
    """The request running a shared lookup went away (cancelled, or failed in
    an unexpected way) before it produced rows; waiters retry on their own."""


class _NoSlot(Exception):
    """No lookup slot freed up within LOOKUP_SLOT_WAIT."""


# digest -> (row | None, expires_at | None, monotonic deadline).
# row is None for a negative entry; expires_at is kept alongside the row rather
# than inside it so the dict handed to callers is identical on hit and miss.
_cache = collections.OrderedDict()

# Sentinel: this row's expires could not be parsed, so it must never be cached
# (we cannot re-evaluate expiry in-process and would risk honouring a stale key).
_UNPARSEABLE = object()


def flush_cache():
    """Drop every cached lookup.

    Wired to SIGHUP via reload_config: the TTL bounds how long a REVOKED key
    keeps working, and this is the operator's lever to make that immediate
    without restarting the proxy."""
    _cache.clear()


def _normalize_expires(value):
    """Coerce a row's ``expires`` into an aware UTC datetime, or None.

    SQLite hands back an ISO string (datetimes are stored via the isoformat
    adapter registered in db.py); Mongo hands back a datetime that is already
    aware because the client is built with tz_aware=True. Normalizing once, at
    insertion, keeps the per-request check to a single comparison."""
    if value is None:
        return None

    if isinstance(value, str):
        try:
            value = datetime.datetime.fromisoformat(value)
        except ValueError:
            return _UNPARSEABLE

    if not isinstance(value, datetime.datetime):
        return _UNPARSEABLE

    if value.tzinfo is None:
        return value.replace(tzinfo=datetime.UTC)

    return value


def _cache_get(digest, now):
    entry = _cache.get(digest)
    if entry is None:
        return None

    if entry[2] <= now:
        del _cache[digest]
        return None

    _cache.move_to_end(digest)
    return entry


def _cache_put(digest, row, expires_at, ttl, now):
    _cache[digest] = (row, expires_at, now + ttl)
    _cache.move_to_end(digest)
    while len(_cache) > CACHE_MAX_ENTRIES:
        _cache.popitem(last=False)


async def require_auth(req):
    scheme, _, token = req.headers.get("Authorization", "").partition(" ")
    if scheme != "Bearer":
        raise aiohttp.web.HTTPUnauthorized(text="Unsupported authorization scheme")

    return await _lookup(req, hashlib.sha256(token.encode()).hexdigest())


async def revalidate(req, user):
    """Re-check a key that already authenticated a long-lived session.

    Returns the current row (its ``expires`` may have moved), or None once
    the key is unknown, expired or revoked. Goes through the same cache as
    require_auth, so it costs a database query at most once per
    ``auth_cache_ttl`` and sees a SIGHUP flush at once. A database outage
    does not end a live session: the row it started with is returned.

    It skips the lookup slots (auth_max_concurrent_lookups): they guard
    against floods of unknown keys, and with them a flood of failing logins
    kept every slot busy, so a revoked key's session lived on as if the
    database were down (LP3-05). Live sessions are few and have their own
    limits, and each re-checks once per REAUTH_INTERVAL."""
    try:
        return await _lookup(req, user["secret"], slots=False)
    except aiohttp.web.HTTPUnauthorized:
        return None
    except aiohttp.web.HTTPServiceUnavailable:
        return user


async def _lookup(req, digest, *, slots=True):
    ttl = req.app["config"].get("auth_cache_ttl", DEFAULT_CACHE_TTL)
    now = time.monotonic()

    if ttl > 0 and (entry := _cache_get(digest, now)) is not None:
        metrics.AUTH_CACHE_HITS_TOTAL.inc()
        row, expires_at, _ = entry
        if row is None:
            raise aiohttp.web.HTTPUnauthorized(text="Incorrect API key")
        # Expiry is re-evaluated here rather than trusted from the cached
        # lookup. user_list filters expired keys in the query, so a cached row
        # would otherwise keep an expired key alive for the whole TTL — which
        # matters most for exactly the short-lived keys expiry exists for.
        if expires_at is not None \
                and expires_at <= datetime.datetime.now(datetime.UTC):
            del _cache[digest]
            raise aiohttp.web.HTTPUnauthorized(text="Incorrect API key")
        # A copy, so a handler mutating the user dict cannot poison the cache.
        return dict(row)

    metrics.AUTH_CACHE_MISSES_TOTAL.inc()

    try:
        rows = await _fetch(req, digest, slots=slots)
    except DatabaseError as e:
        # Nothing has been sent to the client and no backend was called, so
        # rejecting this one request is safe; killing the worker would also
        # take down every in-flight request on it and, with all replicas
        # hitting the same outage, the whole proxy.
        req.app.logger.error("Auth lookup failed, returning 503: %s", e)
        raise health.unavailable(req) from e
    except _NoSlot:
        raise health.unavailable(req, "Service temporarily unavailable: "
            "too many concurrent authentications") from None

    if not rows:
        if ttl > 0:
            _cache_put(digest, None, None, min(ttl, NEGATIVE_CACHE_TTL), now)
        raise aiohttp.web.HTTPUnauthorized(text="Incorrect API key")

    # A copy: rows may be shared with concurrent requests (single-flight), and
    # a handler mutating its user dict must not affect another request.
    row = dict(rows[0])

    # Expiry is checked here too, not only trusted from the query: the
    # database filter is one implementation per backend (SQLite once compared
    # it as text and let revoked keys through until midnight UTC), and this is
    # the single place both the cached and the uncached path go through. A
    # value that cannot be parsed fails closed.
    expires_at = _normalize_expires(row.get("expires"))
    if expires_at is _UNPARSEABLE:
        req.app.logger.warning("API key %s has an unparseable expiry %r; "
            "rejecting it", row.get("id"), row.get("expires"))
        raise aiohttp.web.HTTPUnauthorized(text="Incorrect API key")
    if expires_at is not None \
            and expires_at <= datetime.datetime.now(datetime.UTC):
        raise aiohttp.web.HTTPUnauthorized(text="Incorrect API key")

    if ttl > 0:
        _cache_put(digest, dict(row), expires_at, ttl, now)

    return row


async def _fetch(req, digest, *, slots=True):
    """The database rows for ``digest``, with at most one query per digest in
    flight: a request that misses while another request is already looking
    the same digest up waits for that result instead of querying again."""
    while (fut := _inflight.get(digest)) is not None:
        try:
            # shield: a waiter that is cancelled must not cancel the future
            # every other waiter (and the leader) depends on.
            return await asyncio.shield(fut)
        except _LeaderGone:
            continue
        except _NoSlot:
            # The leader found no slot; a caller that skips them asks itself.
            if slots:
                raise
            continue

    fut = asyncio.get_running_loop().create_future()
    _inflight[digest] = fut
    try:
        rows = await (_query(req, digest) if slots
            else _query_db(req, digest))
    except (DatabaseError, _NoSlot) as e:
        # The same outcome applies to everyone waiting for this digest.
        fut.set_exception(e)
        raise
    except BaseException:
        fut.set_exception(_LeaderGone())
        raise
    else:
        fut.set_result(rows)
        return rows
    finally:
        del _inflight[digest]
        if fut.done() and not fut.cancelled():
            fut.exception()  # mark retrieved when nobody was waiting


async def _query(req, digest):
    limit = req.app["config"].get("auth_max_concurrent_lookups",
        DEFAULT_MAX_LOOKUPS)
    if limit == 0:
        return await _query_db(req, digest)

    global _lookup_slots
    loop = asyncio.get_running_loop()
    if _lookup_slots is None or _lookup_slots[:2] != (loop, limit):
        _lookup_slots = (loop, limit, asyncio.Semaphore(limit))
    sem = _lookup_slots[2]

    if not sem.locked():
        await sem.acquire()  # a free slot: returns without suspending
    else:
        try:
            async with asyncio.timeout(LOOKUP_SLOT_WAIT):
                await sem.acquire()
        except TimeoutError:
            raise _NoSlot() from None
    try:
        return await _query_db(req, digest)
    finally:
        sem.release()


async def _query_db(req, digest):
    # Only on a miss do we need a database connection at all; on the hit path
    # the request never opens one.
    db = await get_db(req.app["config"]["db"]["uri"], req)
    return await db.user_list(digest, exact=True)
