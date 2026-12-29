"""Realtime transcription: a WebSocket proxy with per-segment billing.

The client speaks the OpenAI Realtime transcription subset to
``/v1/realtime``; the proxy authenticates the API key (the same
``require_auth`` Bearer path as the HTTP endpoints), selects the backend from
the optional ``?model=`` query param, opens a second WebSocket to the backend
with the backend's own token and pumps frames both ways. The client's key
never reaches the backend: it sees only the configured ``token``.

Downstream frames are sniffed for ``conversation.item.input_audio_transcription.completed``
events so their ``usage.seconds`` lands both in ``llmproxy_audio_seconds_total``
and in one ONEOFF billing event per segment (``MODEL/DEVICE/transcription``:
the same product shape as offline transcription). Billing per segment, not
per session: an hours-long call must never lose more than the segment that
was in flight when the worker died.
"""

import asyncio
import contextlib
import datetime
import decimal
import json
import math
import socket
import struct
import time

import aiohttp
import aiohttp.web
import yarl

from . import auth, billing, errors, metrics, proxy, provenance, ratelimit

COMPLETED = "conversation.item.input_audio_transcription.completed"

# WebSocket close codes. 1008 from the backend means the backend rejected the
# proxy's credentials or request -- a configuration fault, never the client's;
# it is masked as 1011 so no internal reason leaks. 1013 (try again later)
# passes through: it is the backend saying it is out of sessions.
BACKEND_AUTH_FAILED = 1008
SESSION_LIMIT = 1013
KEY_EXPIRED = 1008
INTERNAL_ERROR = 1011
PASSTHROUGH_CLOSES = frozenset({1000, 1001, SESSION_LIMIT})

# Bounded drain after one side ends: the backend should close promptly once
# the proxy closes its end, but a stuck backend must not pin the handler.
DRAIN_TIMEOUT = 30

# After the CLIENT disconnects, the backend's reply to its last forwarded
# frame may still be in flight. The down pump keeps reading (and metering)
# for this grace period before the proxy closes the backend, because
# ClientWebSocketResponse.close() ends the concurrent reader and then
# discards every non-close frame its ack drain reads. With the client gone
# no new audio arrives, so after the grace the backend has nothing left to
# send; the bound covers RTT plus the backend's final flush.
DRAIN_GRACE = 2.0

HEARTBEAT_DEFAULT = 30

# Size limit of one WebSocket message, from the client and from the backend,
# bytes: a message of this size or more ends the session. aiohttp refuses it
# by the length in the frame header, before it buffers the payload. The
# largest valid message is an input_audio_buffer.append with the 5 s of 24 kHz
# PCM16 the backend takes at once: 320 kB of base64 and a little JSON.
MAX_MESSAGE_BYTES = 1024 ** 2
TOO_BIG = "too_big"

# After refusing a client's message the proxy drops what the client still
# sends (see _drop_input) until nothing came for DROP_INPUT_SILENCE seconds,
# DROP_INPUT_TIMEOUT at most (as long as aiohttp waits for the client's close
# frame when it closes a session).
DROP_INPUT_SILENCE = 1
DROP_INPUT_TIMEOUT = 10

# When a session closes, the client has this long to take what is still
# buffered for it; then its connection is aborted (see _ClientWebSocket). As
# long as aiohttp waits for the client's close frame.
CLOSE_TIMEOUT = 10

# How often a live session re-checks its API key (see _watch_key).
REAUTH_INTERVAL = 1.0

# A client that sends nothing for this long is disconnected (backend option
# idle_timeout overrides it). Audio clients stream continuously, silence
# included; an idle socket only pins a backend session.
IDLE_TIMEOUT_DEFAULT = 300
IDLE = "idle"
IDLE_CLOSE = 1000

# Sessions open at once, all realtime backends together (top-level option
# realtime_max_sessions). They use their own connection pool, so they can no
# longer starve the HTTP endpoints, but the proxy still bounds them.
MAX_SESSIONS_DEFAULT = 100

# Sessions one API key may hold at once (top-level option
# realtime_max_sessions_per_key), on top of any rate_limit.concurrency.
MAX_SESSIONS_PER_KEY_DEFAULT = 10


def _select_backend(req):
    """Pick the realtime backend for this handshake.

    ``?model=`` is optional (OpenAI clients always send it): absent means
    "the" realtime backend and is a 400 only when the config offers more
    than one to choose from. A model of another type never reaches a
    backend (404), exactly as on the HTTP endpoints."""
    backends = req.app["config"].get("backends", {})
    b_name = req.query.get("model")

    if b_name is None:
        candidates = [name for name, cfg in backends.items()
            if cfg.get("type") == "realtime"]
        if len(candidates) == 1:
            b_name = candidates[0]
        elif not candidates:
            raise proxy._model_error(req,
                "No realtime model is configured.", "model_not_found")
        else:
            raise errors.bad_request(req,
                "Missing required parameter: 'model'.", param="model")

    b_cfg = backends.get(b_name)
    if b_cfg is None:
        raise proxy._model_error(req, "The model %r does not exist." % b_name,
            "model_not_found")
    if b_cfg["type"] != "realtime":
        raise proxy._model_error(req,
            "The model %r has type %r and is not supported on %s." %
                (b_name, b_cfg["type"], req.rel_url.path),
            "model_not_supported")
    req["metric_model"] = b_name
    return b_name, b_cfg


class UnbillableSegment(Exception):
    pass


class KeyExpired(Exception):
    pass


def _billable_seconds(evt):
    usage = evt.get("usage")
    seconds = usage.get("seconds") if isinstance(usage, dict) else None
    if (not isinstance(seconds, (int, float)) or isinstance(seconds, bool)
            or not math.isfinite(seconds) or seconds <= 0):
        return None
    return seconds


class _KeyState:
    """What the pumps know about the session's API key: its current expiry,
    refreshed by _watch_key from the database (via the auth cache)."""

    def __init__(self, user):
        self.update(user)

    def update(self, user):
        expires_at = auth._normalize_expires(user.get("expires"))
        self.expires_at = None if expires_at is auth._UNPARSEABLE \
            else expires_at

    def expired(self):
        return (self.expires_at is not None
            and datetime.datetime.now(datetime.UTC) >= self.expires_at)


# Where a session configuration event (session.update,
# transcription_session.update; beta and GA shapes) names a model.
SESSION_MODEL_PATHS = (("model",), ("input_audio_transcription", "model"),
    ("audio", "input", "transcription", "model"))


def _pin_model(data, model):
    """A client TEXT frame as the backend gets it: a session configuration
    names only ``model``, the one the proxy routed and bills (in
    ``session`` or, for a ``*session.update``, at the top level).

    The backend URL carries the routed model, but a session.update naming
    another one would reach the backend too (the HTTP endpoints overwrite
    ``model`` in the body likewise). Any JSON object with a ``session``
    object is rewritten, whatever its ``type``: re-encoding it also drops
    duplicate keys another parser might read differently. Other frames,
    and frames that are not JSON, pass verbatim."""
    try:
        evt = json.loads(data)
    except ValueError:
        return data
    if not isinstance(evt, dict):
        return data
    # vLLM also takes {"type": "session.update", "model": ...} with the
    # model at the top level.
    top = (isinstance(evt.get("type"), str)
        and evt["type"].endswith("session.update") and "model" in evt)
    if top:
        evt["model"] = model
    if not isinstance(evt.get("session"), dict):
        return json.dumps(evt) if top else data
    for path in SESSION_MODEL_PATHS:
        node = evt["session"]
        for key in path[:-1]:
            node = node.get(key)
            if not isinstance(node, dict):
                break
        else:
            if path[-1] in node:
                node[path[-1]] = model
    return json.dumps(evt)


def _unread(transport):
    """Does ``transport`` hold data that the client did not make room for?"""
    try:
        return transport.get_write_buffer_size() > 0
    except AttributeError:
        return False  # a closed TLS transport: it gives up after 30 s itself


def _abort_unread(f_req, transport):
    if not _unread(transport):
        return
    f_req.app.logger.warning("Realtime client stopped reading; connection "
        "dropped: request_id=%s", f_req["request_id"])
    # Linger 0: drop what is in the kernel's send buffer as well.
    with contextlib.suppress(OSError):
        transport.get_extra_info("socket").setsockopt(socket.SOL_SOCKET,
            socket.SO_LINGER, struct.pack("ii", 1, 0))
    transport.abort()


class _ClientWebSocket(aiohttp.web.WebSocketResponse):
    """The client's end of a session, which a client that stopped reading
    cannot hold open.

    aiohttp waits without a limit until the client makes room for more data:
    when it sends or closes, and so also in receive(), which answers pings and
    closes after an error. Here the connection is aborted when one send waited
    for ``idle_timeout`` seconds, or CLOSE_TIMEOUT seconds after the close
    began. For the pumps that is a client that disconnected.

    Do not cancel such a wait instead (wait_for, timeout): all waits of one
    connection share a future, so that would also cancel _forward_down, which
    may still have segments to bill.

    No compression, so that the work for a message is in proportion to what
    the client sent."""

    def __init__(self, f_req, idle_timeout):
        super().__init__(max_msg_size=MAX_MESSAGE_BYTES, compress=False)
        # Not looked up later: aiohttp forgets a transport it has closed,
        # though it may still be flushing.
        self._client = f_req, f_req.transport
        self._idle_timeout = idle_timeout

    @property
    def unread(self):
        return _unread(self._client[1])

    def abort_unread(self):
        _abort_unread(*self._client)

    def _abort_later(self, seconds):
        # Without a reference to self, which can hold received messages.
        return asyncio.get_running_loop().call_later(seconds, _abort_unread,
            *self._client)

    async def _send(self, coro):
        timer = self._abort_later(self._idle_timeout)
        try:
            await coro
        finally:
            timer.cancel()

    async def send_str(self, data, compress=None):
        await self._send(super().send_str(data, compress))

    async def send_bytes(self, data, compress=None):
        await self._send(super().send_bytes(data, compress))

    async def pong(self, message=b""):
        await self._send(super().pong(message))
        await asyncio.sleep(0)  # as in _forward_up: receive() answers pings itself

    async def close(self, **kwargs):
        if not self.closed:
            # Runs on when close() returns: the transport may still have to
            # flush.
            self._abort_later(CLOSE_TIMEOUT)
        try:
            return await super().close(**kwargs)
        except asyncio.CancelledError:
            if asyncio.current_task().cancelling():
                raise
            # Not this task was cancelled, but a pump that waited for the
            # same future. The connection is already being closed.
            return True


async def _drop_input(ws_client):
    """Let a client whose message was refused see the close frame.

    aiohttp sends close 1009 and closes the socket at once, mostly while the
    client is still sending that message. The kernel answers the rest with a
    connection reset, and many clients then report only that. So keep a
    duplicate of the socket open and drop what still comes in, until the
    client disconnects or falls silent."""
    sock = ws_client.get_extra_info("socket")
    if sock is None or ws_client.get_extra_info("sslcontext"):
        return  # disconnected, or TLS: asyncio still reads its shutdown
    loop = asyncio.get_running_loop()
    with contextlib.suppress(OSError):  # TimeoutError is an OSError
        with sock.dup() as dup:
            async with asyncio.timeout(DROP_INPUT_TIMEOUT):
                while await asyncio.wait_for(loop.sock_recv(dup, 2 ** 18),
                        DROP_INPUT_SILENCE):
                    # sock_recv does not yield while there is data to read
                    await asyncio.sleep(0)


async def _forward_up(ws_client, ws_backend, key=None, idle_timeout=None,
        model=None):
    """Client -> backend frames, verbatim but for the session model.

    With ``model`` set, a session configuration in a TEXT frame is pinned
    to it (_pin_model). Ends with KEY_EXPIRED before forwarding a frame
    once the key has expired, with IDLE when the client sent nothing for
    ``idle_timeout`` seconds (an idle session still holds a backend
    connection), and with TOO_BIG after a message over MAX_MESSAGE_BYTES."""
    while True:
        try:
            msg = await ws_client.receive(timeout=idle_timeout)
        except asyncio.TimeoutError:
            return IDLE
        if msg.type in (aiohttp.WSMsgType.CLOSE, aiohttp.WSMsgType.CLOSING,
                aiohttp.WSMsgType.CLOSED):
            return None
        if (msg.type == aiohttp.WSMsgType.ERROR
                and isinstance(msg.data, aiohttp.WebSocketError)
                and msg.data.code == aiohttp.WSCloseCode.MESSAGE_TOO_BIG):
            await _drop_input(ws_client)
            return TOO_BIG
        if key is not None and key.expired():
            return KEY_EXPIRED
        if msg.type == aiohttp.WSMsgType.TEXT:
            await ws_backend.send_str(msg.data if model is None
                else _pin_model(msg.data, model))
        elif msg.type == aiohttp.WSMsgType.BINARY:
            await ws_backend.send_bytes(msg.data)
        # receive() and send do not yield while more messages are queued.
        await asyncio.sleep(0)


async def _watch_key(f_req, user, key):
    """Re-authorize the session's key every REAUTH_INTERVAL seconds.

    The handshake is not the only check (LP-03): a key revoked with
    ``llmproxyctl user update -e`` (and SIGHUP) ends a live session within
    REAUTH_INTERVAL plus the auth cache TTL, also one that only receives."""
    while True:
        await asyncio.sleep(REAUTH_INTERVAL)
        row = await auth.revalidate(f_req, user)
        if row is None:
            return KEY_EXPIRED
        key.update(row)
        if key.expired():
            return KEY_EXPIRED


async def _forward_down(ws_backend, ws_client, on_completed):
    """Backend -> client frames, sniffed for the usage hook on the way.

    The hook (metering + ONEOFF billing) runs before the frame is
    forwarded, so like on the HTTP endpoints a segment is only ever
    delivered billed."""
    async for msg in ws_backend:
        if msg.type == aiohttp.WSMsgType.TEXT:
            try:
                evt = json.loads(msg.data)
            except ValueError:
                evt = None  # not JSON: still forwarded, the pipe stays transparent
            if isinstance(evt, dict) and evt.get("type") == COMPLETED:
                await on_completed(evt)
            try:
                await ws_client.send_str(msg.data)
            except (ConnectionError, aiohttp.ClientError):
                pass  # client gone: keep draining for the usage it owes
        elif msg.type == aiohttp.WSMsgType.BINARY:
            try:
                await ws_client.send_bytes(msg.data)
            except (ConnectionError, aiohttp.ClientError):
                pass
        await asyncio.sleep(0)  # as in _forward_up


def _backend_model(b_name, b_cfg):
    """The model id the backend serves this session with."""
    return b_cfg.get("model") or b_name


def _map_close_code(code):
    """Backend close code -> (client close code, log level)."""
    if code in PASSTHROUGH_CLOSES:
        return code, "info"
    # 1008 is the backend rejecting the proxy's request (bad token, unknown
    # model): the client cannot have caused it and must not see the reason.
    return INTERNAL_ERROR, "critical" if code == BACKEND_AUTH_FAILED else "error"


async def _connect_backend(req, b_name, b_cfg):
    """Open the backend WebSocket; map connect failures to 502/504."""
    app = req.app
    # Path-preserving like the HTTP endpoints: the backend serves the same
    # /v1/realtime path it would speak directly. The model is rewritten to
    # the backend's real id when the config provides one.
    b_url = (yarl.URL(b_cfg["url"]) / "v1/realtime").with_query(
        {"model": _backend_model(b_name, b_cfg)})
    b_start = time.monotonic()
    try:
        # aiohttp 3.10 deprecates ws_connect(ssl=None): pass the switch
        # explicitly (True verifies, like the HTTP endpoints' default).
        ssl_verify = bool(b_cfg.get("verify_ssl", True))
        ws_backend = await app["ws_client"].ws_connect(
            b_url,
            headers={"Authorization": "Bearer %s" % b_cfg["token"]},
            heartbeat=b_cfg.get("heartbeat", HEARTBEAT_DEFAULT),
            max_msg_size=MAX_MESSAGE_BYTES,
            ssl=ssl_verify)
    except aiohttp.ServerTimeoutError as e:
        metrics.BACKEND_DURATION_SECONDS.labels(b_name).observe(
            time.monotonic() - b_start)
        metrics.BACKEND_ERRORS_TOTAL.labels(b_name, "timeout").inc()
        req.app.logger.error("Backend timeout: request_id=%s model=%s error=%s",
            req["request_id"], b_name, e)
        raise aiohttp.web.HTTPGatewayTimeout() from e
    except aiohttp.ClientError as e:
        metrics.BACKEND_DURATION_SECONDS.labels(b_name).observe(
            time.monotonic() - b_start)
        metrics.BACKEND_ERRORS_TOTAL.labels(b_name, "connection").inc()
        req.app.logger.error("Backend error: request_id=%s model=%s error=%s",
            req["request_id"], b_name, e)
        raise aiohttp.web.HTTPBadGateway() from e
    metrics.BACKEND_DURATION_SECONDS.labels(b_name).observe(
        time.monotonic() - b_start)
    metrics.BACKEND_REQUESTS_TOTAL.labels(b_name, "101").inc()
    return ws_backend


async def realtime(f_req):
    app = f_req.app

    try:
        user = await auth.require_auth(f_req)
    except aiohttp.web.HTTPUnauthorized as exc:
        raise errors.json_error(f_req, aiohttp.web.HTTPUnauthorized,
            "Invalid or missing API key.",
            openai_type="authentication_error",
            anthropic_type="authentication_error") from exc

    # The request's database connection stays for the whole session: auth
    # already opened it (a cache hit means billing opens it on the first
    # completed segment) and every segment bills through it, while the
    # close_db middleware owns the end-of-session close. On SQLite that is
    # one dedicated connection per session, bounded by the concurrency
    # slot -- the release-at-handshake that predated billing would instead
    # make every segment pay a blocking thread start inside its latency.
    # On Mongo it is the process-global client either way.

    b_name, b_cfg = _select_backend(f_req)

    # Only after auth and routing does a session exist. The concurrency slot
    # and the per-user gauge span the WHOLE session: a 429 never opens the
    # backend connection.
    async with ratelimit.slot(f_req, user, b_name, b_cfg):
        # A plain GET (no Upgrade) must not open and drop a backend session.
        if not aiohttp.web.WebSocketResponse().can_prepare(f_req).ok:
            raise errors.bad_request(f_req,
                "This endpoint requires a WebSocket upgrade.")

        # Bound the sessions open at once (LP-11): each holds a backend
        # connection for as long as the client keeps the socket.
        max_sessions = app["config"].get("realtime_max_sessions",
            MAX_SESSIONS_DEFAULT)
        if app.get("realtime_sessions", 0) >= max_sessions:
            app.logger.warning("Realtime session limit (%d) reached; "
                "request_id=%s", max_sessions, f_req["request_id"])
            raise errors.json_error(f_req,
                aiohttp.web.HTTPServiceUnavailable,
                "Too many realtime sessions are open, try again later.",
                openai_type="server_error",
                anthropic_type="overloaded_error",
                headers={"Retry-After": "5"})

        # And per API key, also without a configured rate_limit: otherwise
        # one key's idle sessions could hold every global slot (audit run-2).
        per_key = app.setdefault("realtime_sessions_per_key", {})
        key_id = user["id"]
        key_limit = app["config"].get("realtime_max_sessions_per_key",
            MAX_SESSIONS_PER_KEY_DEFAULT)
        if per_key.get(key_id, 0) >= key_limit:
            raise ratelimit._reject(f_req, "concurrency", key_limit, b_name)

        with metrics.track_user_request(user, b_name):
            app["realtime_sessions"] = app.get("realtime_sessions", 0) + 1
            per_key[key_id] = per_key.get(key_id, 0) + 1
            try:
                return await _session(f_req, user, b_name, b_cfg)
            finally:
                app["realtime_sessions"] -= 1
                per_key[key_id] -= 1
                if per_key[key_id] <= 0:
                    del per_key[key_id]

async def _session(f_req, user, b_name, b_cfg):
    app = f_req.app
    idle_timeout = b_cfg.get("idle_timeout", IDLE_TIMEOUT_DEFAULT)
    pumps = ()
    ws_backend = await _connect_backend(f_req, b_name, b_cfg)
    try:
        ws_client = _ClientWebSocket(f_req, idle_timeout)
        # Transcript semantics come from the input audio (the Art. 50(2)
        # no-substantial-alteration carve-out): header-only marking, and the
        # 101 is the only header carrier a WS has.
        ws_client.headers.update(provenance.headers(app["config"]))
        await ws_client.prepare(f_req)

        async def on_completed(evt):
            seconds = _billable_seconds(evt)
            if seconds is None:
                raise UnbillableSegment()
            # The key is re-checked before billing (and so before the
            # segment is delivered): nothing is billed to, or delivered on,
            # a key that expired since the last check.
            if key.expired():
                raise KeyExpired()
            # Bill FIRST, in the offline order (record, log, metric): one
            # ONEOFF event per completed segment, the same product shape as
            # /v1/audio/transcriptions (Decimal keeps the fractional-seconds
            # path identical on Mongo).
            await billing.record(f_req, user, {
                "%s/%s/transcription" % (b_name, b_cfg["device"]):
                    decimal.Decimal(str(seconds)),
            })
            # billing.record reuses the session's cached connection
            # (get_db); close_db closes it when the session ends.
            app.logger.info("Client used: %.3f s of %s (realtime)",
                float(seconds), b_name)
            # The metric is the hook's LAST side effect (as in audio.py):
            # "metered" always means "billed", so the drain tests that poll
            # this metric never race an in-flight write against their
            # teardown.
            metrics.AUDIO_SECONDS_TOTAL.labels(b_name).inc(float(seconds))

        key = _KeyState(user)
        up = asyncio.create_task(
            _forward_up(ws_client, ws_backend, key, idle_timeout,
                _backend_model(b_name, b_cfg)))
        down = asyncio.create_task(
            _forward_down(ws_backend, ws_client, on_completed))
        watch = asyncio.create_task(_watch_key(f_req, user, key))
        pumps = up, watch
        done, _ = await asyncio.wait({up, down, watch},
            return_when=asyncio.FIRST_COMPLETED)

        revoked = ((watch in done and watch.exception() is None
                and watch.result() == KEY_EXPIRED)
            or (up in done and up.exception() is None
                and up.result() == KEY_EXPIRED)
            or (down in done and isinstance(down.exception(), KeyExpired)))
        up_end = up.result() if up in done and up.exception() is None else None
        idle = up_end == IDLE

        if revoked:
            # No drain grace: nothing more may be billed to, or delivered
            # on, a revoked or expired key.
            app.logger.info("Realtime session ended: API key expired or "
                "revoked; request_id=%s", f_req["request_id"])
            down.cancel()
            await ws_backend.close(code=1000)
            await ws_client.close(code=KEY_EXPIRED)
        elif down in done and isinstance(down.exception(), UnbillableSegment):
            app.logger.error(
                "Realtime backend %s sent a completed segment with no "
                "billable usage.seconds; request_id=%s",
                b_name, f_req["request_id"])
            await ws_client.close(code=INTERNAL_ERROR)
        elif down in done:
            b_close = ws_backend.close_code
            code, level = _map_close_code(b_close)
            if level == "critical":
                app.logger.critical(
                    "Realtime backend %s rejected the session (close code "
                    "%d): check its token and model config; request_id=%s",
                    b_name, b_close, f_req["request_id"])
            elif level == "error":
                app.logger.error(
                    "Realtime backend %s closed the session with code %s; "
                    "request_id=%s", b_name, b_close, f_req["request_id"])
            await ws_client.close(code=code)
        else:
            # The client went first (or idled out). Let the down pump drain
            # the backend's in-flight reply for the grace period (it is the
            # only reader, so nothing is lost), THEN close the backend so it
            # ends its session.
            if idle:
                app.logger.info("Realtime session ended: client idle for "
                    "%s s; request_id=%s", idle_timeout, f_req["request_id"])
            elif up_end == TOO_BIG:
                app.logger.info("Realtime session ended: client message of "
                    "%d bytes or more; request_id=%s", MAX_MESSAGE_BYTES,
                    f_req["request_id"])
            b_code = ws_client.close_code or 1000
            code = IDLE_CLOSE if idle else INTERNAL_ERROR
            await asyncio.wait({down}, timeout=DRAIN_GRACE)
            if ws_client.unread:
                # The client does not read, so the down pump may be waiting
                # for it, with segments left to bill. End that wait first,
                # then give the pump its grace period.
                await ws_client.close(code=code)
                ws_client.abort_unread()
                await asyncio.wait({down}, timeout=DRAIN_GRACE)
            await ws_backend.close(code=b_code)
            # Up can also end on a BACKEND error (its send failed) with the
            # client still connected: make sure the client gets a close
            # frame. When the disconnect was the client's this is a no-op
            # (aiohttp already closed it).
            await ws_client.close(code=code)
        up.cancel()
        watch.cancel()
        try:
            await asyncio.wait_for(
                asyncio.gather(up, down, watch, return_exceptions=True),
                DRAIN_TIMEOUT)
        except asyncio.TimeoutError:
            down.cancel()
            await asyncio.gather(up, down, watch, return_exceptions=True)
        return ws_client
    finally:
        # Also when ending the session failed: a pump left behind would go on
        # waiting for the client.
        for pump in pumps:
            pump.cancel()
        await ws_backend.close()
