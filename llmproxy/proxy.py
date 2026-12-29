import asyncio
import contextlib
import decimal
import functools
import hashlib
import hmac
import json
import math
import os
import re
import tempfile
import time
import traceback

import aiohttp
import multidict
import yarl
from aiohttp import http_exceptions

from . import budget, errors, metrics, ratelimit


CONTEXT_LENGTH_MARKERS = (
    "context length",
    "maximum context",
    "max_model_len",
    "max model length",
    "prompt too long",
    "input too long",
    # Basal: "the prompt is N tokens (state, question and options), more than
    # the M tokens of <the model's context | llama-server's context per slot
    # | vLLM's --max-len ...>"; only this part is the same for every engine.
    "(state, question and options), more than the",
)


# Multipart fields that must not repeat: the ones the proxy routes, checks
# or bills by.
SINGLE_MULTIPART_FIELDS = ("model", "file", "response_format", "stream")


def looks_like_context_length_error(body):
    text = body.decode("utf-8", errors="replace").lower()
    return any(marker in text for marker in CONTEXT_LENGTH_MARKERS)


def _model_error(f_req, message, code):
    # 404 like OpenAI for both an unknown model and a model that exists but is
    # not served on this endpoint ("This is not a chat model...").
    return errors.json_error(f_req, aiohttp.web.HTTPNotFound, message,
        openai_type="invalid_request_error", anthropic_type="not_found_error",
        code=code, param="model")


# What aiohttp and the stdlib raise while reading a body the client got wrong:
# ValueError (bad JSON, text not valid in its charset, an int over Python's
# digit limit, a bad multipart boundary or base64), LookupError (unknown
# charset), RuntimeError (JSON nested too deep, unknown transfer encoding),
# HttpProcessingError (bad multipart part headers), RequestPayloadError (body
# doesn't match its Content-Encoding) and AssertionError (truncated multipart
# body, part without a name).
_MALFORMED_BODY_ERRORS = (ValueError, LookupError, RuntimeError,
    AssertionError, http_exceptions.HttpProcessingError,
    aiohttp.web.RequestPayloadError)


def _is_malformed_body(e):
    # KeyError and IndexError are LookupErrors too, but from aiohttp or json
    # they would be a bug. Those, and anything else (e.g. OSError spooling an
    # upload to disk), stay 500s.
    return (isinstance(e, _MALFORMED_BODY_ERRORS)
        and not isinstance(e, (KeyError, IndexError)))


def _raised_at(e):
    # Where in aiohttp/json it failed, so a bug caught as a "malformed body"
    # can still be told apart from bad input in the logs.
    tb = e.__traceback__
    while tb.tb_next is not None:
        tb = tb.tb_next
    code = tb.tb_frame.f_code
    return "%s:%d %s" % (os.path.basename(code.co_filename), tb.tb_lineno,
        code.co_name)


# Defaults for the non-file parts of a multipart upload (top-level
# max_form_field / max_form_fields). The upload forms carry a model name and a
# few short options; whisper's prompt is at most 224 tokens.
FORM_FIELD_LIMIT = 64 * 1024
FORM_FIELDS_LIMIT = 100

# Control characters aiohttp (since 3.14) refuses to write into the headers of
# a part sent to the backend. name*= and filename*= can percent-encode them.
_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0a-\x1f\x7f]")


def _form_too_large(f_req, message, limit, size):
    return errors.json_error(f_req,
        functools.partial(aiohttp.web.HTTPRequestEntityTooLarge, limit, size),
        message, openai_type="invalid_request_error",
        anthropic_type="request_too_large")


async def _read_form(f_req):
    """Parse a multipart/form-data body like aiohttp's ``post()``, bounded.

    ``post()`` buffers every non-file part whole (then copies it to decode
    it), bounded only by client_max_size, 2 GiB by default on the upload
    routes: one request could make the single worker hold gigabytes (audit
    run-3 #10). Here a non-file part is capped at ``max_form_field`` bytes
    and the form at ``max_form_fields`` parts; over either: 413. File parts
    are still spooled to a temporary file, and the whole body is still
    bounded by client_max_size. Same result type and the same values as
    ``post()``: FileField for files, str for text parts, bytearray otherwise.
    """
    cfg = f_req.app["config"]
    field_limit = cfg.get("max_form_field", FORM_FIELD_LIMIT)
    fields_limit = cfg.get("max_form_fields", FORM_FIELDS_LIMIT)
    max_size = f_req._client_max_size
    loop = asyncio.get_running_loop()
    out = multidict.MultiDict()
    try:
        reader = await f_req.multipart()
        size = 0
        count = 0
        while (field := await reader.next()) is not None:
            count += 1
            if count > fields_limit:
                raise _form_too_large(f_req,
                    "Too many multipart/form-data parts (at most %d)." %
                        fields_limit, fields_limit, count)
            if not isinstance(field, aiohttp.BodyPartReader):
                raise ValueError(
                    "To decode nested multipart you need to use custom reader")
            if field.name is None:
                raise ValueError("Multipart field missing name.")
            if _CONTROL_CHARS.search(field.name + (field.filename or "")):
                raise ValueError("Control character in a multipart name.")
            field_ct = field.headers.get(aiohttp.hdrs.CONTENT_TYPE)
            if field.filename:
                tmp = await loop.run_in_executor(None, tempfile.TemporaryFile)
                # In ``out`` before it is written, so a failure while it is
                # written closes it too.
                out.add(field.name, aiohttp.web.FileField(field.name,
                    field.filename, tmp,
                    field_ct or "application/octet-stream", field.headers))
                while chunk := await field.read_chunk(size=2**18):
                    async for decoded in field.decode_iter(chunk):
                        await loop.run_in_executor(None, tmp.write, decoded)
                        size += len(decoded)
                        if 0 < max_size < size:
                            raise aiohttp.web.HTTPRequestEntityTooLarge(
                                max_size=max_size, actual_size=size)
                await loop.run_in_executor(None, tmp.seek, 0)
            else:
                raw = bytearray()
                while chunk := await field.read_chunk():
                    size += len(chunk)
                    if 0 < max_size < size:
                        raise aiohttp.web.HTTPRequestEntityTooLarge(
                            max_size=max_size, actual_size=size)
                    if len(raw) + len(chunk) > field_limit:
                        raise _form_too_large(f_req,
                            "Form field %r is too large (at most %d bytes)." %
                                (field.name[:64], field_limit),
                            field_limit, len(raw) + len(chunk))
                    raw.extend(chunk)
                value = bytearray()
                async for decoded in field.decode_iter(raw):
                    value.extend(decoded)
                if field_ct is None or field_ct.startswith("text/"):
                    out.add(field.name,
                        value.decode(field.get_charset(default="utf-8")))
                else:
                    out.add(field.name, value)
    except BaseException:
        # Close the spooled files now rather than when the GC finds them.
        for value in out.values():
            if isinstance(value, aiohttp.web.FileField):
                value.file.close()
        raise
    # Where post() keeps its result: aiohttp closes the spooled files in it
    # when the request is finished (BaseRequest._finish).
    f_req._post = multidict.MultiDictProxy(out)
    return f_req._post


async def _read_body(f_req):
    """Parse the JSON or multipart body, or raise a 400 if it is malformed."""
    multipart = f_req.content_type == "multipart/form-data"
    try:
        body = await (_read_form(f_req) if multipart else f_req.json())
    except BaseException as e:
        # The temp files _read_form spools file parts to live on in its
        # frame, which this traceback (or an exception chained to it) keeps
        # until the cyclic GC runs. Clearing the frames frees them now,
        # whatever went wrong.
        traceback.clear_frames(e.__traceback__)
        if not _is_malformed_body(e):
            raise
        # Only the error type: aiohttp's message can quote a whole line of
        # the body, i.e. the client's prompt or file.
        f_req.app.logger.info(
            "Malformed request body: request_id=%s error_type=%s at %s",
            f_req["request_id"], type(e).__name__, _raised_at(e))
        if multipart:
            message = "Malformed multipart/form-data body."
        elif isinstance(e, json.JSONDecodeError):
            message = "JSON decode error: %s" % e
        else:
            # The rest is Python's wording (codecs, digit limits, recursion).
            message = "Could not decode the request body."
        raise errors.bad_request(f_req, message)

    if not multipart and not isinstance(body, dict):
        raise errors.bad_request(f_req, "The request body must be a JSON object.")
    return body


# Frontend related variables are prefixed with f_.
# Backend related variables are prefixed with b_.
@contextlib.asynccontextmanager
async def request(f_req, body_transform=None, user=None, path=None, *,
        backend_type, backend_body_transform=None, post_budget_transform=None,
        default_model=None, backend_headers=None):
    """Forward a client request to the backend selected by ``model``.

    ``backend_type`` is the backend type (or tuple of allowed types) the calling
    endpoint serves; a model of any other type is rejected with 404 before
    rate limiting, the backend call and billing.

    ``path`` overrides the path appended to the backend URL. By default the
    frontend path is preserved (vLLM / whisper). File conversion rewrites to
    the marker microservice's ``/api/v1/marker`` instead.
    A callable receives the selected backend config, for adapter-specific paths.

    ``post_budget_transform`` runs after the budget contract, so it sees the
    max output tokens the contract may have clamped or defaulted (used by
    /v1/messages to fill thinking.budget_tokens against the final max_tokens).

    ``default_model`` is used when the body names no model (web endpoints,
    whose Firecrawl-shaped bodies have none). ``backend_headers`` are added to
    the backend request.
    """
    app = f_req.app

    if f_req.content_type not in ("application/json", "multipart/form-data"):
        raise aiohttp.web.HTTPUnsupportedMediaType()
    f_body = await _read_body(f_req)

    if f_req.content_type == "multipart/form-data":
        # A repeated field would let the proxy route, check and bill by the
        # first copy while the backend reads another (Starlette takes the
        # last): e.g. model=cheap&model=expensive (LP-05).
        for key in SINGLE_MULTIPART_FIELDS:
            if len(f_body.getall(key, [])) > 1:
                raise errors.bad_request(f_req,
                    "Invalid value for %r: expected a single field." % key,
                    param=key)

    b_name = f_body.get("model")
    if b_name is None:
        b_name = default_model
    # A missing model (absent or null) is a malformed request, as in the
    # OpenAI and Anthropic APIs: 400, not "model None does not exist".
    if b_name is None:
        raise errors.bad_request(f_req,
            "Missing required parameter: 'model'.", param="model")
    # A list or object is unhashable (the lookup below would raise), and a
    # number or bool is never a model name.
    if not isinstance(b_name, str):
        raise errors.bad_request(f_req,
            "Invalid type for 'model': expected a string.", param="model")
    b_cfg = app["config"].get("backends", {}).get(b_name)
    if b_cfg is None:
        raise _model_error(f_req, "The model %r does not exist." % b_name,
            "model_not_found")

    allowed_types = (backend_type,) if isinstance(backend_type, str) else backend_type
    if b_cfg["type"] not in allowed_types:
        raise _model_error(f_req, "The model %r has type %r and is not supported on %s." %
                (b_name, b_cfg["type"], f_req.rel_url.path),
            "model_not_supported")

    f_req["metric_model"] = b_name
    app.logger.debug("Frontend request: request_id=%s path=%s model=%s",
        f_req["request_id"], f_req.rel_url.path, b_name)

    # Forward the path only. Joining the full rel_url would percent-encode a
    # query string into the backend path ("?beta=true" -> "%3Fbeta=true"),
    # which the backend 404s -- Claude Code sends ?beta=true on every request.
    # Query params carry no semantics on these endpoints, so they are dropped.
    # ``path`` lets a handler rewrite (e.g. /v1/files/convert -> api/v1/marker).
    b_path = path(b_cfg) if callable(path) else path
    if b_path is None:
        b_path = f_req.rel_url.path[1:]
    b_url = yarl.URL(b_cfg["url"]) / b_path
    b_hdrs = {}
    if b_cfg["type"] != "decision" or b_cfg.get("token"):
        b_hdrs["Authorization"] = "Bearer %s" % b_cfg["token"]
    if backend_headers:
        b_hdrs.update(backend_headers)

    b_body = f_body.copy()
    if (m := b_cfg.get("model")) is not None:
        b_body["model"] = m

    if body_transform is not None:
        body_transform(b_body)
    # Opt-in callback with the selected config; existing one-argument
    # transforms retain their interface and ordering.
    if backend_body_transform is not None:
        backend_body_transform(b_body, b_cfg)

    # Apply after backend selection/model rewriting, using this request's
    # backend config snapshot. A reload cannot change an in-flight policy.
    try:
        budget.prepare(f_req, b_cfg, b_body)
    except budget.BudgetError as e:
        raise errors.bad_request(f_req, str(e)) from e

    if post_budget_transform is not None:
        post_budget_transform(b_body)

    if (b_cfg.get("cache_salt") and user is not None
            and f_req.content_type == "application/json"):
        # Isolate vLLM's prefix cache per API key (LP-06): without a salt a
        # key can learn whether another key recently sent the same prefix
        # (cached_tokens, or just latency). Always overwritten, so a client
        # cannot pick another key's salt; keyed by the backend token, so it
        # cannot be computed from the key id alone.
        b_body["cache_salt"] = hmac.new(b_cfg["token"].encode(),
            str(user["id"]).encode(), hashlib.sha256).hexdigest()

    if f_req.content_type == "application/json":
        b_body = json.dumps(b_body)
        b_hdrs["Content-Type"] = "application/json"
    elif f_req.content_type == "multipart/form-data":
        # Manually add fields to FormData as aiohttp can't serialize FileField.
        # FileField.file may be a tempfile._TemporaryFileWrapper, which newer
        # aiohttp payload registries reject -- unwrap to the real file object
        # (or fall back to reading bytes) so audio/PDF uploads forward cleanly.
        d = aiohttp.FormData()
        for key, value in b_body.items():
            if isinstance(value, aiohttp.web.FileField):
                raw = value.file
                if hasattr(raw, "file"):
                    raw = raw.file
                d.add_field(key, raw, content_type=value.content_type,
                    filename=value.filename)
            else:
                d.add_field(key, value)
        b_body = d

    app.logger.debug("Sending backend request")
    ssl = None if b_cfg.get("verify_ssl", True) else False
    # Per-backend response timeout overrides the global sock_read (e.g. audio
    # transcription is silent for minutes; the global timeout would 504 it).
    timeout = aiohttp.ClientTimeout(
        connect=app["config"]["timeout_connect"],
        sock_read=b_cfg.get("timeout", app["config"]["timeout_read"]))
    with backend_errors(f_req, b_name) as b_start:
        async with ratelimit.slot(f_req, user, b_name, b_cfg):
            # Per-user visibility, inside the slot: a 429 never reaches the
            # backend, so it must not count as that user's model usage. The
            # in-flight gauge is released on every exit path (see finally).
            with metrics.track_user_request(user, b_name):
                async with app["client"].post(
                        b_url, headers=b_hdrs, data=b_body, ssl=ssl,
                        timeout=timeout) as b_res:
                    observe_backend_response(b_name, b_res, b_start)
                    yield b_res, b_name, b_cfg


def observe_backend_response(b_name, b_res, b_start):
    """Record latency and status of a backend response (headers received)."""
    metrics.BACKEND_DURATION_SECONDS.labels(b_name).observe(
        time.monotonic() - b_start)
    metrics.BACKEND_REQUESTS_TOTAL.labels(b_name, str(b_res.status)).inc()


@contextlib.contextmanager
def backend_errors(f_req, b_name):
    """Map client-side failures talking to backend ``b_name`` to 504/502/500.

    Yields the start time for observe_backend_response. Shared by every call to
    a backend (request() and the conversion poll), so the status a client sees,
    the log line and the error metrics cannot drift apart between them. The
    block covers reading the response body too: a backend dying mid-body is a
    502, not an unhandled 500.
    """
    app = f_req.app
    b_start = time.monotonic()
    try:
        yield b_start
    except aiohttp.ServerTimeoutError as e:
        metrics.BACKEND_DURATION_SECONDS.labels(b_name).observe(
            time.monotonic() - b_start)
        metrics.BACKEND_ERRORS_TOTAL.labels(b_name, "timeout").inc()
        app.logger.error("Backend timeout: request_id=%s model=%s error=%s",
            f_req["request_id"], b_name, e)
        raise aiohttp.web.HTTPGatewayTimeout() from e
    except (aiohttp.ClientConnectorError, aiohttp.ServerConnectionError,
            aiohttp.ClientPayloadError, aiohttp.ClientResponseError,
            aiohttp.InvalidURL) as e:
        metrics.BACKEND_DURATION_SECONDS.labels(b_name).observe(
            time.monotonic() - b_start)
        metrics.BACKEND_ERRORS_TOTAL.labels(b_name, "connection").inc()
        app.logger.error("Backend error: request_id=%s model=%s error=%s",
            f_req["request_id"], b_name, e)
        raise aiohttp.web.HTTPBadGateway() from e
    except aiohttp.ClientError as e:
        metrics.BACKEND_DURATION_SECONDS.labels(b_name).observe(
            time.monotonic() - b_start)
        metrics.BACKEND_ERRORS_TOTAL.labels(b_name, "client_error").inc()
        app.logger.error("HTTP client error: request_id=%s model=%s error=%s",
            f_req["request_id"], b_name, e)
        raise aiohttp.web.HTTPInternalServerError() from e


async def check_response(app, b_name, b_res, expected_status=200,
        request_id=None, *, max_bytes=None, map_context_length=True):
    """Raise on backend responses that don't match the expected status.

    4xx errors are forwarded as-is (client errors from the backend).
    Everything else (5xx, unexpected 2xx/3xx) is masked with a generic 502
    to avoid leaking internals or parsing unexpected response bodies; with
    ``map_context_length`` a 5xx that reads as a context-length error is a
    422 instead.

    The body is never logged: backends quote the prompt in their errors.
    """
    if b_res.status == expected_status:
        return

    body = await read_limited(b_res, max_bytes) if max_bytes is not None else await b_res.read()

    app.logger.error(
        'Backend "%s" unexpected status: request_id=%s status=%d '
        'content_type=%s body_len=%d',
        b_name, request_id, b_res.status, b_res.content_type, len(body))

    if 400 <= b_res.status < 500:
        exc = aiohttp.web.HTTPBadRequest(content_type=b_res.content_type)
        exc.set_status(b_res.status)
        exc.body = body
        raise exc

    if (map_context_length and b_res.status >= 500
            and looks_like_context_length_error(body)):
        raise aiohttp.web.HTTPUnprocessableEntity(
            text=json.dumps({
                "error": {
                    "message": "Context length exceeded for this model.",
                    "type": "invalid_request_error",
                    "code": "context_length_exceeded",
                },
            }),
            content_type="application/json",
        )

    raise aiohttp.web.HTTPBadGateway()


# Default cap on a non-streaming backend reply that the proxy buffers and
# parses (top-level max_response_body). A safety net, set above any
# legitimate reply: the largest is an embedding batch, and 2048 inputs of
# 4096 dimensions take about 180 MB as JSON floats (~21 bytes a number).
RESPONSE_BODY_LIMIT = 256 * 1024 * 1024


def _parse_float(text):
    value = float(text)
    if math.isinf(value):
        # A finite literal beyond double range: kept exact, so that
        # provenance.mark sees it cannot be re-emitted and forwards the
        # upstream bytes (a float inf would re-serialize as bare Infinity).
        return decimal.Decimal(text)
    return value


def parse_reply(body):
    """Parse a non-streaming JSON reply from a backend.

    Numbers become floats, not Decimals: a reply can hold millions of them
    (logprobs, embedding vectors), and a Decimal is over four times the size
    of a float, which made a reply near max_response_body cost gigabytes
    (audit run-3 #6, #8, #25). Billing reads only ``usage``, whose token
    counts are ints either way; a re-serialized body is the same as before,
    since the floats are the doubles any JSON client reads."""
    return json.loads(body, parse_float=_parse_float)


_JSON_WS = b" \t\n\r"
# How far from the end of a reply its trailing ``usage`` object may start.
_USAGE_TAIL = 64 * 1024


def reply_usage(body):
    """The top-level ``usage`` object of a JSON reply, cheaply when possible.

    For a reply that is only forwarded as-is (embeddings), parsing every
    vector just to read ``usage`` costs several times the body in memory and
    blocks the worker for seconds. vLLM and OpenAI put ``usage`` last, so it
    is decoded from the tail when the reply ends with a top-level
    ``"usage": {...}``. In valid JSON a ``"usage"`` preceded by ``,`` or ``{``
    is a key (an unescaped quote can't follow those in a string), and one
    whose object is followed only by the closing ``}`` belongs to the
    outermost object. Anything else: the whole reply is parsed.
    """
    start = body.rfind(b'"usage"', max(0, len(body) - _USAGE_TAIL))
    if start != -1:
        i = start - 1
        while i >= 0 and body[i] in _JSON_WS:
            i -= 1
        if i >= 0 and body[i] in b",{":
            tail = body[start + len(b'"usage"'):].lstrip(_JSON_WS)
            if tail[:1] == b":":
                try:
                    text = tail[1:].decode("utf-8").lstrip()
                    usage, end = json.JSONDecoder().raw_decode(text)
                except ValueError:
                    usage = None
                if isinstance(usage, dict) and text[end:].strip() == "}":
                    return usage
    return parse_reply(body)["usage"]


async def read_body(f_req, b_name, b_res, limit=None):
    """Read a non-streaming backend reply, at most ``limit`` bytes.

    The reply is buffered and parsed in the single worker; without a cap a
    client could make it grow with the prompt (prompt_logprobs, echo,
    top_logprobs, many embedding inputs) until the worker runs out of
    memory (audit run-2). Above the cap: 502, logged."""
    app = f_req.app
    if limit is None:
        limit = app["config"].get("max_response_body", RESPONSE_BODY_LIMIT)
    try:
        return await read_limited(b_res, limit)
    except ValueError as e:
        app.logger.error("Backend %s reply exceeds %d bytes, not forwarded: "
            "request_id=%s", b_name, limit, f_req["request_id"])
        raise aiohttp.web.HTTPBadGateway(
            text="Backend response too large") from e


async def read_limited(response, limit):
    """Bound actual decoded bytes, including chunked/compressed responses."""
    body = bytearray()
    async for chunk in response.content.iter_chunked(min(65536, limit + 1)):
        if len(body) + len(chunk) > limit:
            raise ValueError("response_too_large")
        body.extend(chunk)
    return bytes(body)
