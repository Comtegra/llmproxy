import asyncio
import datetime

import aiohttp.web

from . import billing_buffer, health
from .db import DatabaseError, billing_document_mongo, get_db

# Pauses between in-request write attempts. Only used while the health monitor
# considers the database up (a transient error); when it is known to be down
# the record goes straight to the buffer (see record()) instead of stalling the
# handler for serverSelectionTimeoutMS per attempt.
RETRY_DELAYS = (0.5,)


async def record(f_req, user, resources):
    """Write one billing record for a successful request.

    Centralizes the billing write that every billed endpoint shares, so usage
    extraction is the only per-endpoint concern.

    Policy when the write fails (Mongo):

    * one quick retry if the database is believed healthy (the document has
      a client-assigned _id, so a retry can never double-bill); if the health
      monitor already marks it down and a buffer is configured, no attempt
      is made at all and the record goes straight to the buffer;
    * then, if [billing_buffer] is configured, the full document goes to the
      durable buffer and is replayed by a background task once Mongo is
      back; the request completes normally. The response has typically
      already been delivered (streams bill after the last chunk), so this is
      the only way the revenue is not lost;
    * if no buffer is configured, or writing to it fails too (e.g. disk
      full), the worker is killed (GracefulExit): fail loud rather than keep
      serving traffic that cannot be billed.

    Every failed write is logged at CRITICAL with the full document, so a
    record can be reconstructed by hand even in the worst case.
    """
    app = f_req.app
    uri = app["config"]["db"]["uri"]
    time = datetime.datetime.now(datetime.UTC)

    if not uri.startswith("mongodb://"):
        # SQLite (dev/tests) is a local file: no buffering, fail loud.
        try:
            db = await get_db(uri, f_req)
            await db.billing_record_add(user=user, time=time,
                resources=resources, request_id=f_req["request_id"])
        except DatabaseError as e:
            app.logger.critical(e)
            raise aiohttp.web.GracefulExit() from e
        return

    doc = billing_document_mongo(user, time, resources, f_req["request_id"])
    buffer = app.get("billing_buffer")

    if buffer is not None and not health.is_healthy(app):
        # The monitor already knows Mongo is down: an attempt would only stall
        # this handler for serverSelectionTimeoutMS before buffering anyway
        # (for a non-stream request the client waits for that). A false alarm
        # costs nothing: the record is replayed within seconds. Without a
        # buffer we still try, since the only alternative is exiting.
        error = DatabaseError("database marked unreachable by the health "
            "monitor, writing straight to the billing buffer")
    else:
        error = await _insert(f_req, uri, doc)
    if error is None:
        return

    billing_buffer.BILLING_WRITES_FAILED_TOTAL.inc()
    payload = billing_buffer.dumps(doc)

    if buffer is None:
        app.logger.critical("Billing write failed and no billing_buffer is "
            "configured, record LOST, exiting: %s | record: %s", error, payload)
        raise aiohttp.web.GracefulExit() from error

    try:
        await buffer.put(doc)
    except OSError as e:
        app.logger.critical("Billing write failed and buffering failed too, "
            "record LOST, exiting: %s / %s | record: %s", error, e, payload)
        raise aiohttp.web.GracefulExit() from e

    app.logger.critical("Billing write failed, record buffered for replay: "
        "%s | record: %s", error, payload)
    billing_buffer.BILLING_BUFFER_SIZE.inc()


async def _insert(f_req, uri, doc):
    """Try to insert doc; return None on success, else the last error."""
    delays = RETRY_DELAYS if health.is_healthy(f_req.app) else ()
    error = None
    for attempt in range(len(delays) + 1):
        if attempt:
            await asyncio.sleep(delays[attempt - 1])
        try:
            db = await get_db(uri, f_req)
            await db.billing_document_insert(doc)
            return None
        except DatabaseError as e:
            error = e
    return error
