"""Database availability: startup wait, background monitor, readiness gate.

A Mongo outage (e.g. its single pod being rescheduled during a node drain)
must not kill the proxy. Instead:

* at startup, check_db() retries with exponential backoff for a bounded
  budget (``db.startup_timeout``) and only then fails loud;
* while running, a background task pings the database every
  ``db.health_interval`` seconds and keeps ``app["db_state"].healthy``
  current;
* ``GET /readyz`` reports that flag, so the readiness probe takes the pod out
  of the Service while the database is unreachable;
* require_db rejects API requests with 503 the moment the flag drops, before
  they reach a backend. The readiness probe alone reacts too late (period x
  failure threshold) and API keys in the auth cache never touch the database,
  so without this gate requests would be served that cannot be billed.

SQLite is a local file, not a network service: it is checked once at startup
and then assumed healthy.
"""

import asyncio
import logging
import time

import aiohttp.web
import prometheus_client

from . import errors, metrics
from .db import DatabaseError, get_db

DEFAULT_STARTUP_TIMEOUT = 300
DEFAULT_HEALTH_INTERVAL = 5

BACKOFF_INITIAL = 1
BACKOFF_MAX = 30

# Seconds a rejected client is told to wait before retrying.
RETRY_AFTER = 5

READYZ_PATH = "/readyz"
LIVEZ_PATH = "/livez"

# Only the API is gated; probes and metrics must stay reachable while the
# database is down so the kubelet and Prometheus can see the pod's state.
GATED_PREFIX = "/v1/"

DB_UP = prometheus_client.Gauge(
    "llmproxy_db_up",
    "1 if the last database health check succeeded, 0 otherwise.",
    registry=metrics._REGISTRY,
)

logger = logging.getLogger(__name__)


def _db_cfg(app):
    return app["config"]["db"]


def _is_sqlite(uri):
    return uri.startswith("sqlite://")


class DbState:
    """Mutable holder for the health flag.

    Stored once in app["db_state"] before startup: aiohttp deprecates
    assigning app keys after the app has started, so the monitor mutates this
    object instead of the app mapping."""

    def __init__(self):
        self.healthy = False


def is_healthy(app):
    state = app.get("db_state")
    return state is not None and state.healthy


def _set_healthy(app, healthy):
    app["db_state"].healthy = healthy
    DB_UP.set(1 if healthy else 0)


async def _ping(uri):
    db = await get_db(uri)
    try:
        if hasattr(db, "ping"):
            await db.ping()
    finally:
        await db.close()


async def check_db(app):
    """Wait until the database answers, retrying with exponential backoff.

    Raises DatabaseError once ``db.startup_timeout`` seconds have passed
    without a successful ping, so a wrong URI still fails loud (exit != 0)."""
    cfg = _db_cfg(app)
    uri = cfg["uri"]
    budget = cfg.get("startup_timeout", DEFAULT_STARTUP_TIMEOUT)
    deadline = time.monotonic() + budget
    delay = BACKOFF_INITIAL
    attempt = 0

    while True:
        attempt += 1
        try:
            await _ping(uri)
            break
        except DatabaseError as e:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                logger.critical("Database not ready after %d attempts "
                    "(startup_timeout=%ss), giving up: %s",
                    attempt, budget, e)
                raise
            wait = min(delay, remaining)
            logger.warning("Database not ready (attempt %d), retrying in "
                "%.0fs: %s", attempt, wait, e)
            await asyncio.sleep(wait)
            delay = min(delay * 2, BACKOFF_MAX)

    _set_healthy(app, True)
    logger.info("Database ready")


async def _monitor(app):
    cfg = _db_cfg(app)
    uri = cfg["uri"]
    interval = cfg.get("health_interval", DEFAULT_HEALTH_INTERVAL)

    while True:
        await asyncio.sleep(interval)
        try:
            await _ping(uri)
        except DatabaseError as e:
            if is_healthy(app):
                logger.error("Database became unreachable, rejecting API "
                    "requests with 503: %s", e)
            _set_healthy(app, False)
        except Exception:
            # The monitor must never die: a dead monitor would freeze the
            # flag in whatever state it last had.
            logger.exception("Database health check failed unexpectedly")
            _set_healthy(app, False)
        else:
            if not is_healthy(app):
                logger.warning("Database reachable again, accepting API "
                    "requests")
            _set_healthy(app, True)


async def monitor_ctx(app):
    """cleanup_ctx: run the health monitor for the app's lifetime."""
    if _is_sqlite(_db_cfg(app)["uri"]):
        yield
        return

    task = asyncio.create_task(_monitor(app))
    try:
        yield
    finally:
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass


async def livez(req):
    """Liveness: the event loop answers. Never depends on the database, so
    a database outage takes the pod out of the Service (readyz) without
    restarting it."""
    return aiohttp.web.Response(text="ok")


async def readyz(req):
    if is_healthy(req.app):
        return aiohttp.web.Response(text="ok")
    raise aiohttp.web.HTTPServiceUnavailable(text="database unreachable",
        headers={"Retry-After": str(RETRY_AFTER)})


def unavailable(req, message="Service temporarily unavailable: database "
        "unreachable"):
    """Build (not raise) a 503 in the client's API format."""
    return errors.json_error(req, aiohttp.web.HTTPServiceUnavailable, message,
        openai_type="server_error", anthropic_type="api_error",
        headers={"Retry-After": str(RETRY_AFTER)})


@aiohttp.web.middleware
async def require_db(req, handler):
    if req.path.startswith(GATED_PREFIX) and not is_healthy(req.app):
        raise unavailable(req)
    return await handler(req)
