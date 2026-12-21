import asyncio
import contextlib
import decimal
import json

import aiohttp.web

from .budget_headers import EXPOSE_HEADERS


# Largest SSE event (block up to the blank line) read from a backend, unless
# the top-level option max_sse_event_bytes says otherwise.
MAX_EVENT_BYTES_DEFAULT = 16 * 1024 ** 2

# An SSE event ends with a blank line; lines end with LF, CRLF or CR.
_EVENT_ENDS = (b"\n\n", b"\r\n\r\n", b"\r\r")


class EventTooLarge(aiohttp.ClientPayloadError):
    """A backend SSE event grew past the cap (a backend failure: 502)."""


class EventReader:
    """Read SSE events (each up to and including its blank line) from a
    backend stream.

    Reads whatever the stream has buffered and splits it in memory. The
    former reader took one byte per await with no bound, so a single huge
    event (echo + logprobs grow the first one with the prompt) cost about
    0.3 s of CPU per MB and all of it in memory (audit run-3 #12, RE-04).
    An event longer than ``max_bytes`` raises EventTooLarge. At EOF the
    rest (an unterminated event) is returned once, then ``b""``.
    """

    def __init__(self, stream, max_bytes=MAX_EVENT_BYTES_DEFAULT):
        self._stream = stream
        self._max = max_bytes
        self._buf = bytearray()
        self._scanned = 0  # no event end starts before this offset
        self._eof = False

    def _event_end(self):
        start = max(0, self._scanned - 3)
        ends = [i + len(sep) for sep in _EVENT_ENDS
            if (i := self._buf.find(sep, start)) != -1]
        self._scanned = len(self._buf)
        return min(ends) if ends else None

    async def __call__(self):
        while True:
            end = self._event_end()
            if (end or len(self._buf)) > self._max:
                raise EventTooLarge("SSE event larger than %d bytes"
                    % self._max)
            if end is not None:
                event = bytes(self._buf[:end])
                del self._buf[:end]
                self._scanned = 0
                return event
            if self._eof:
                event = bytes(self._buf)
                self._buf.clear()
                return event
            if data := await self._stream.readany():
                self._buf += data
            else:
                self._eof = True


def parse_sse_event(raw_event):
    """Decode the JSON from the ``data:`` field(s) of one SSE block (bytes up to
    the blank line). Returns the decoded object, or None for blocks with no JSON
    payload (SSE comments, ``[DONE]``, keep-alives, a bare ``event:`` line).
    Joins multi-line ``data:`` per the SSE spec. Used by the Anthropic and
    OpenAI-Responses usage accumulators (both send named ``event:``/``data:``
    blocks, unlike chat's plain ``data: {json}``)."""
    data_lines = []
    for line in raw_event.split(b"\n"):
        line = line.rstrip(b"\r")
        if line.startswith(b"data:"):
            payload = line[len(b"data:"):]
            if payload.startswith(b" "):
                payload = payload[1:]
            data_lines.append(payload)

    if not data_lines:
        return None

    raw = b"\n".join(data_lines)
    if raw == b"[DONE]":
        return None

    try:
        return json.loads(raw, parse_float=decimal.Decimal)
    except json.decoder.JSONDecodeError:
        return None


async def drain(read_block, write_block, on_chunk, on_disconnect=None,
        disconnected=False):
    """Forward SSE blocks from a backend to the client without ever losing usage.

    Reads blocks via ``read_block()`` until it returns ``b""`` (backend EOF),
    feeding every block to ``on_chunk`` and forwarding it via ``write_block``.
    If the client goes away (``write_block`` raises ``OSError``) we STOP writing
    but KEEP reading and feeding ``on_chunk`` — so a mid-stream disconnect never
    costs us the usage, and therefore the billing. This is the billing moat.

    ``read_block``/``write_block`` are injected, keeping this pure w.r.t. aiohttp
    and unit-testable without a real connection. Pass ``disconnected=True`` to
    start already disconnected (e.g. the client vanished during the header
    flush): we then drain the backend for usage without writing.
    """
    while (chunk := await read_block()):
        on_chunk(chunk)
        if disconnected:
            continue
        try:
            await write_block(chunk)
        except OSError as e:
            disconnected = True
            if on_disconnect is not None:
                on_disconnect(e)


async def write_in_time(f_req, aw):
    """Await one write to the client (``prepare``, ``write``, ``write_eof``),
    giving up after ``timeout_read`` seconds.

    A client that stops reading makes aiohttp's write wait in drain() for
    good, and the handler keeps its backend connection (of the shared pool)
    and its concurrency slot all that time (audit run-3 #5/#11, RE-03). On
    timeout the connection is aborted -- not closed, which would keep
    flushing the buffered data -- and asyncio.TimeoutError is raised. It is
    an OSError since Python 3.11, so callers treat it like a disconnect.
    """
    timeout = f_req.app["config"]["timeout_read"]
    try:
        return await asyncio.wait_for(aw, timeout)
    except asyncio.TimeoutError:
        f_req.app.logger.warning(
            "Client stopped reading for %ss; connection dropped: "
            "request_id=%s", timeout, f_req["request_id"])
        if (transport := f_req.transport) is not None:
            transport.abort()
        raise


def set_prepared_headers(f_req, f_res):
    """Set the headers the middlewares add, on a response the handler prepares.

    A response prepared before the handler returns is past
    add_request_id_header and add_cors_headers, so X-Request-ID and CORS must
    be on it before prepare().
    """
    f_res.headers["X-Request-ID"] = str(f_req["request_id"])
    f_res.headers["Access-Control-Allow-Headers"] = "Authorization, Content-Type"
    f_res.headers["Access-Control-Expose-Headers"] = EXPOSE_HEADERS
    if o := f_req.app["config"].get("http_origin"):
        f_res.headers["Access-Control-Allow-Origin"] = o


async def stream_through(f_req, b_res, on_chunk, extra_headers=None):
    """Wire a chunked backend response to the client, invoking ``on_chunk`` for
    every SSE block (including during the post-disconnect drain). Returns the
    prepared client ``StreamResponse``.

    ``on_chunk`` is a per-format usage accumulator, so the same pump/drain logic
    serves chat, Anthropic messages and OpenAI responses.

    ``extra_headers`` (e.g. the provenance marking) must be passed HERE, not
    added by middleware: the response is prepared before the handler returns,
    and prepared responses skip add_request_id_header/add_cors_headers -- the
    same reason X-Request-ID and CORS are set manually below.
    """
    app = f_req.app
    headers = {"Content-Type":
        b_res.headers.get("Content-Type", "application/octet-stream")}
    headers["X-Request-ID"] = str(f_req["request_id"])
    if extra_headers:
        headers.update(extra_headers)
    f_res = aiohttp.web.StreamResponse(headers=headers)
    set_prepared_headers(f_req, f_res)

    # Prepare (flush) response headers. If the client is already gone, prepare()
    # raises OSError — but we still MUST drain the backend to capture usage, so
    # treat a prepare-time disconnect as an immediate disconnected state instead
    # of letting it abort billing (matches the pre-refactor handle_resp_stream,
    # which wrapped prepare in the same try/except as the write loop).
    disconnected = False
    try:
        await write_in_time(f_req, f_res.prepare(f_req))
    except OSError as e:
        app.logger.info("Client disconnected: %s", e)
        disconnected = True

    read_block = EventReader(b_res.content, app["config"].get(
        "max_sse_event_bytes", MAX_EVENT_BYTES_DEFAULT))

    # A client that stops reading is cut off like one that disconnects: the
    # drain keeps reading the backend for usage, so it is billed as before.
    try:
        await drain(read_block, lambda chunk: write_in_time(f_req,
                f_res.write(chunk)), on_chunk,
            on_disconnect=lambda e: app.logger.info("Client disconnected: %s",
                e),
            disconnected=disconnected)
    except EventTooLarge:
        # Headers and earlier events are out: no error response can follow,
        # so cut the connection (the client sees an unterminated stream)
        # and let proxy.backend_errors log and count it like a backend
        # that died mid-stream. Nothing is billed, as then.
        if (transport := f_req.transport) is not None:
            transport.abort()
        raise

    with contextlib.suppress(OSError):
        await write_in_time(f_req, f_res.write_eof())

    return f_res
