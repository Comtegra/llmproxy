"""Phase 1 rate limiting: in-memory ``rpm`` + ``concurrency``.

Limits resolve by precedence from two levels — per-model
(``[backends.X.rate_limit]``) then global (``[rate_limit]``). The resolver
loops over a dimension tuple and walks a level list, so phase 2 extends it
additively: prepend a per-user level and append ``prompt_tpd`` /
``completion_tpd``. ``slot`` enforces whatever dimensions the resolver returns
and needs no change when a dimension or level is added.

0 means unlimited (exempt -> not enforced); absent/None means fall through to
the next level. The counter key ("bucket") is per ``(user, model)`` when the
limit came from a per-model config and per ``(user,)`` when it came from the
global config, so a global ``rpm`` is N-per-user (not one hard cap shared by
all users) and a per-model limit is scoped to that model.

Without any configured ``concurrency`` an HTTP request still gets
DEFAULT_CONCURRENCY per user: every HTTP backend call shares one connection
pool, and one key holding all of it made every other client's request time
out with 504 (audit run-3 #5). An explicit ``concurrency`` (0 included)
replaces the default. Realtime sessions are left out: they have a pool and a
per-key limit of their own (realtime_max_sessions_per_key).

Counters are process-local and in-memory; a restart resets the windows.
"""

import collections
import contextlib
import math
import time

import aiohttp.web

from . import errors, metrics

# Dimensions enforced in phase 1. Phase 2 appends the two ``*_tpd`` entries.
_DIMENSIONS = ("rpm", "concurrency")

# In-flight HTTP requests per user when no concurrency is configured at any
# level. Well above what one client needs, and well below the shared backend
# pool (backend_max_connections, default 100).
DEFAULT_CONCURRENCY = 32

# Sliding-window length for rpm, in seconds.
RPM_WINDOW = 60

# In-memory state. Keyed by the bucket tuple returned from resolve().
# _rpm: bucket -> deque of monotonic timestamps (one entry per admitted request;
#   evicted lazily when older than RPM_WINDOW). len() == count, never sum().
# _concurrency: bucket -> in-flight count; released in slot's finally.
_rpm = {}
_concurrency = {}

# User-id component for the bucket when no auth row is available.
_ANON = "__anon__"


def flush_windows():
    """Drop the rpm windows, keep the in-flight counters.

    Wired to SIGHUP (reload_config) so an operator can reset the windows
    without a restart. The concurrency counters count requests and sessions
    that are still running: clearing them let new sessions start from 0 while
    the old ones still held their slots, and the old slots' release then
    popped the new count (audit run-2, X-d4f5d32f0c)."""
    _rpm.clear()


def flush():
    """Drop all in-memory counters (tests; the state is module-global)."""
    _rpm.clear()
    _concurrency.clear()


def resolve(user, model, cfg, default_concurrency=None):
    """Return ``{dimension: (limit, bucket_key)}`` for dimensions with a limit.

    Precedence (phase 1): per-model then global, then ``default_concurrency``
    for concurrency only. ``0`` exempts (omitted); absent falls through.
    Bucket key is ``(uid, model)`` for a per-model limit and ``(uid,)`` for a
    global one or the default, so the counter is per-user in all cases.
    """
    uid = user["id"] if user else _ANON
    model_rl = cfg.get("backends", {}).get(model, {}) \
        .get("rate_limit", {})
    global_rl = cfg.get("rate_limit", {})

    resolved = {}
    for dim in _DIMENSIONS:
        v = model_rl.get(dim)
        if v is not None:
            if v != 0:
                resolved[dim] = (v, (uid, model))
            continue  # 0 => unlimited; per-model present => stop here
        v = global_rl.get(dim)
        if v is None and dim == "concurrency":
            v = default_concurrency
        if v is not None and v != 0:
            resolved[dim] = (v, (uid,))
        # else: nothing configured => no enforcement for this dimension
    return resolved


def _reject(f_req, dimension, limit, b_name, oldest=None):
    """Build (and return, not raise) the 429 for one dimension.

    Body flavour follows the client's API (errors.json_error). Retry-After
    is deterministic only for rpm (seconds to the oldest in-window entry
    expiring); concurrency omits it. The rejection metric is incremented here.
    """
    metrics.RATE_LIMIT_REJECTIONS_TOTAL.labels(b_name, dimension).inc()

    if dimension == "rpm":
        msg = "Rate limit exceeded: %d rpm (model '%s')." % (limit, b_name)
        retry_after = max(1, math.ceil(
            RPM_WINDOW - (time.monotonic() - oldest)))
    else:
        msg = "Concurrency limit exceeded: %d." % limit
        retry_after = None

    headers = {}
    if retry_after is not None:
        headers["Retry-After"] = str(retry_after)
    return errors.json_error(f_req, aiohttp.web.HTTPTooManyRequests, msg,
        openai_type="rate_limit_exceeded", anthropic_type="rate_limit_error",
        code="rate_limit_exceeded", headers=headers)


@contextlib.asynccontextmanager
async def slot(f_req, user, b_name, b_cfg):
    """Enforce rate limits around one backend request.

    Ordering (§6.2): rpm then concurrency — both free in-memory checks. A
    rejected request never opens the backend connection (the 429 is raised
    before ``yield``). Concurrency is released in ``finally`` so it covers
    normal completion, handler exceptions, backend timeouts and mid-stream
    client disconnect (the streaming drain keeps the handler alive).
    """
    default = (None if b_cfg.get("type") == "realtime"
        else DEFAULT_CONCURRENCY)
    resolved = resolve(user, b_name, f_req.app["config"], default)

    # 1. rpm — sliding window of admitted timestamps.
    if "rpm" in resolved:
        limit, key = resolved["rpm"]
        now = time.monotonic()
        dq = _rpm.get(key)
        if dq is not None:
            while dq and now - dq[0] >= RPM_WINDOW:
                dq.popleft()
            if not dq:
                del _rpm[key]
                dq = None
        if dq is not None and len(dq) >= limit:
            raise _reject(f_req, "rpm", limit, b_name, oldest=dq[0])
        if dq is None:
            dq = _rpm[key] = collections.deque()
        dq.append(now)

    # 2. concurrency — in-flight counter. Never hold a slot for a rejection.
    acquired = None
    if "concurrency" in resolved:
        limit, key = resolved["concurrency"]
        cur = _concurrency.get(key, 0)
        if cur >= limit:
            raise _reject(f_req, "concurrency", limit, b_name)
        _concurrency[key] = cur + 1
        acquired = key

    try:
        yield
    finally:
        if acquired is not None:
            n = _concurrency.get(acquired, 0) - 1
            if n <= 0:
                _concurrency.pop(acquired, None)
            else:
                _concurrency[acquired] = n
