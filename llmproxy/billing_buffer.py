"""Durable buffer for billing records whose Mongo write failed.

When billing.record() cannot write a record (Mongo unreachable), the response
has usually already been delivered -- streams are billed after the last chunk
-- so rejecting the request is not an option and killing the worker would not
save the record either. Instead the full Mongo document is written here, one
file per record, and a background task inserts it once Mongo is back.

Layout: ``<dir>/<_id>.json``, the document in MongoDB Extended JSON
(canonical, so ObjectId / datetime / Decimal128 / int64 round-trip exactly).
Files are written to a temp name, fsync'ed and atomically renamed, so a reader
never sees a partial record.

The directory is meant to be a volume SHARED by every replica (an RWX PVC):
pods are rescheduled under new names during the very node drains that take
Mongo down, so a per-pod directory would strand records. Every replica
therefore replays the WHOLE directory. That is safe without locking because
each document carries a client-assigned _id: if two replicas insert the same
record, the second gets a duplicate key, which counts as done.

Enabled by the [billing_buffer] config table; without it, billing keeps the
old fail-loud behavior (the worker exits when a billing write fails).
"""

import asyncio
import datetime
import logging
import os
import pathlib

import prometheus_client

from . import health, metrics
from .db import DatabaseError, get_db

DEFAULT_REPLAY_INTERVAL = 10

SUFFIX = ".json"
CORRUPT_SUFFIX = ".corrupt"

BILLING_WRITES_FAILED_TOTAL = prometheus_client.Counter(
    "llmproxy_billing_writes_failed_total",
    "Billing records whose Mongo write failed in-request (then buffered, or "
    "lost if buffering failed too).",
    registry=metrics._REGISTRY,
)

BILLING_BUFFER_SIZE = prometheus_client.Gauge(
    "llmproxy_billing_buffer_size",
    "Billing records waiting in the shared buffer directory. The directory is "
    "shared, so every replica reports the same total: aggregate with max().",
    registry=metrics._REGISTRY,
)

BILLING_BUFFER_REPLAYED_TOTAL = prometheus_client.Counter(
    "llmproxy_billing_buffer_replayed_total",
    "Buffered billing records written to Mongo (or found already there).",
    registry=metrics._REGISTRY,
)

BILLING_BUFFER_CORRUPT_TOTAL = prometheus_client.Counter(
    "llmproxy_billing_buffer_corrupt_total",
    "Buffered billing files that could not be parsed and were set aside "
    "(renamed to *.corrupt) for manual recovery.",
    registry=metrics._REGISTRY,
)

logger = logging.getLogger(__name__)


def _json_options():
    import bson.json_util

    return bson.json_util.JSONOptions(
        json_mode=bson.json_util.JSONMode.CANONICAL,
        tz_aware=True, tzinfo=datetime.UTC)


def dumps(doc):
    import bson.json_util

    return bson.json_util.dumps(doc, json_options=_json_options())


def loads(text):
    import bson.json_util

    return bson.json_util.loads(text, json_options=_json_options())


class BillingBuffer:
    def __init__(self, path):
        self.path = pathlib.Path(path)

    def check(self):
        """Create the directory and prove it is writable (raises OSError).

        Run at startup so a missing or read-only volume fails the deploy
        instead of surfacing only during the next Mongo outage."""
        self.path.mkdir(parents=True, exist_ok=True)
        probe = self.path / (".probe.%d.tmp" % os.getpid())
        with open(probe, "wb") as f:
            f.write(b"ok")
            f.flush()
            os.fsync(f.fileno())
        probe.unlink()

    def _fsync_dir(self):
        # Persist the rename itself. Not possible on Windows (dev only).
        if os.name == "nt":
            return
        fd = os.open(self.path, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)

    def put_sync(self, doc):
        name = "%s%s" % (doc["_id"], SUFFIX)
        final = self.path / name
        tmp = self.path / (".%s.%d.tmp" % (name, os.getpid()))
        try:
            with open(tmp, "w", encoding="utf-8") as f:
                f.write(dumps(doc))
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, final)
        except BaseException:
            try:
                tmp.unlink()
            except OSError:
                pass
            raise
        self._fsync_dir()
        return final

    async def put(self, doc):
        # fsync on a network filesystem can take a while; keep it off the
        # event loop that serves every other request.
        return await asyncio.to_thread(self.put_sync, doc)

    def pending(self):
        # ObjectIds start with their creation time, so name order is
        # (roughly) chronological.
        return sorted(p for p in self.path.glob("*" + SUFFIX) if p.is_file())

    def load(self, path):
        return loads(path.read_text(encoding="utf-8"))

    def remove(self, path):
        path.unlink(missing_ok=True)

    def quarantine(self, path):
        try:
            path.rename(path.with_name(path.name + CORRUPT_SUFFIX))
        except FileNotFoundError:
            pass


async def replay_once(app):
    """Insert every buffered record into Mongo; stop at the first DB error.

    Returns the number of records cleared from the buffer."""
    buffer = app["billing_buffer"]
    paths = await asyncio.to_thread(buffer.pending)
    BILLING_BUFFER_SIZE.set(len(paths))
    if not paths or not health.is_healthy(app):
        return 0

    try:
        db = await get_db(app["config"]["db"]["uri"])
    except DatabaseError as e:
        logger.warning("Billing replay: database unavailable: %s", e)
        return 0

    done = 0
    for path in paths:
        try:
            doc = await asyncio.to_thread(buffer.load, path)
        except FileNotFoundError:
            continue  # another replica replayed it meanwhile
        except Exception as e:
            logger.critical("Billing replay: unreadable buffer file %s, "
                "renamed to *%s for manual recovery: %s",
                path, CORRUPT_SUFFIX, e)
            await asyncio.to_thread(buffer.quarantine, path)
            BILLING_BUFFER_CORRUPT_TOTAL.inc()
            continue

        try:
            inserted = await db.billing_document_insert(doc)
        except DatabaseError as e:
            logger.warning("Billing replay stopped, %d record(s) left: %s",
                len(paths) - done, e)
            break

        await asyncio.to_thread(buffer.remove, path)
        done += 1
        BILLING_BUFFER_REPLAYED_TOTAL.inc()
        logger.info("Billing replay: record %s %s", doc["_id"],
            "written" if inserted else "was already stored")

    BILLING_BUFFER_SIZE.set(len(await asyncio.to_thread(buffer.pending)))
    return done


async def _replayer(app):
    interval = app["config"]["billing_buffer"].get("replay_interval",
        DEFAULT_REPLAY_INTERVAL)
    while True:
        try:
            await replay_once(app)
        except Exception:
            # Never let the replayer die: buffered records would then wait
            # for the next restart.
            logger.exception("Billing replay failed unexpectedly")
        await asyncio.sleep(interval)


async def replayer_ctx(app):
    """cleanup_ctx: run the replayer for the app's lifetime."""
    task = asyncio.create_task(_replayer(app))
    try:
        yield
    finally:
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
