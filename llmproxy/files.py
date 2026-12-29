import asyncio
import collections
import contextlib
import json
import math
import time

import aiohttp
import yarl

from . import (
    auth, billing, conversion_id, errors, metrics, provenance, proxy, streaming,
)
from .db import DatabaseError


# Marker Datalab-compat path (PDF -> Markdown). Not path-preserving:
# the public route is /v1/files/convert.
MARKER_PATH = "api/v1/marker"

OBJECT = "file.conversion"

# Seconds a client should wait before polling a background conversion again.
RETRY_AFTER = "5"

# POST {job}/claim: the backend answers delivery_claimed=true exactly once per
# completed job, which is when the proxy bills. The proxy keeps no state, so
# this one-time claim is what makes "bill at the first pickup" hold across
# repeated polls, restarts and replicas. Two-phase: the GET that fetches the
# result changes nothing, and the claim is made only with a complete, valid
# result in hand, so a fetch that fails or is refused never spends it.
CLAIM_PATH = "claim"

# The claim answer is a one-field JSON object.
_MAX_CLAIM_RESPONSE_BYTES = 64 * 1024

# A result is handed to the client in pieces of this size, each of which must
# be taken within timeout_read: a client that stops reading is cut off instead
# of holding its slot and the result in memory for good, while a slow one that
# keeps reading gets the whole result.
_WRITE_CHUNK = 1024 * 1024

# Polls one API key may have in flight at once ([files] max_polls_in_flight).
# Polls skip the model's rate limits, so without a limit of their own one
# client could tie up the backend connection pool and the memory of the single
# worker with results, for every other client.
DEFAULT_MAX_POLLS_IN_FLIGHT = 4

# Largest poll answer read from the backend ([files] max_poll_response_bytes):
# a completed result carries the Markdown and base64 images. A poll holds a
# few copies of it while decoding and re-encoding, times the polls in flight,
# and decoding it blocks the event loop of the single worker (a thread would
# not help, json holds the GIL): this limit is what bounds both.
DEFAULT_MAX_POLL_RESPONSE_BYTES = 128 * 1024 ** 2

# API key id -> polls in flight. Process-local like the rate-limit counters.
_polls_in_flight = {}

# Seconds before a completed result that was handed out may be fetched
# again ([files] redelivery_interval, 0: no limit). Later polls are unbilled
# yet each one downloads, decodes and re-encodes up to
# max_poll_response_bytes on the single worker; the first pickup and polls
# of unfinished jobs are not limited. Keyed by the job, which is bound to
# its API key, so the re-downloads a key can make scale with the
# conversions it paid for.
DEFAULT_REDELIVERY_INTERVAL = 30

# (backend, backend request id) -> monotonic time of the last delivery.
# Process-local; the oldest entries go beyond _MAX_DELIVERED.
_delivered = collections.OrderedDict()
_MAX_DELIVERED = 10000

# Multipart values are strings; accept the spellings clients send for a bool.
_BOOL = {"true": True, "1": True, "false": False, "0": False}

# ocr_engine values (file-processor contract). "vision" converts page by page
# with a vision model and is billed by its tokens only.
OCR_ENGINES = ("marker", "vision")

# Fields only the backend's answer may carry. Billing reads them from that
# answer alone; dropping them from the form keeps a client from handing the
# backend a value it might echo.
_RESPONSE_ONLY_FIELDS = ("page_count", "vision_usage", "delivery_claimed")

# The form fields a client may send (README: file conversion, vision OCR).
# Anything else is a 400, not forwarded: the backend may honour an option
# (use_llm, force_ocr, ...) that adds work the bill does not show.
FORM_FIELDS = frozenset({"file", "model", "background", "output_format",
    "ocr_engine", "read_images", "vision_model", "vision_prompt"})

# What the client ordered: vision_model is None unless a vision model runs.
Order = collections.namedtuple("Order",
    "background ocr_engine read_images vision_model")

# Fields of the backend's poll response the converted text can never be
# stored under (mirrors the backend's choice of the content key). A copy of
# _RESERVED_KEYS in the file-processor's app/api/datalab_compat.py: change
# both together, or a client choosing such an output_format gets a 502.
_RESERVED_KEYS = frozenset({"status", "success", "images", "page_count",
    "output_format", "provenance", "delivery_claimed", "error_code", "error",
    "request_id", "ocr_engine", "vision_usage"})


def _bad_background(f_req):
    return errors.json_error(f_req, aiohttp.web.HTTPBadRequest,
        "Invalid value for 'background': expected 'true' or 'false'.",
        openai_type="invalid_request_error",
        anthropic_type="invalid_request_error", param="background")


def _not_found(f_req):
    # One answer for a malformed id, another key's id, an unknown backend and
    # a job the backend no longer has: telling them apart would let a client
    # probe which ids exist.
    return errors.json_error(f_req, aiohttp.web.HTTPNotFound,
        "No file conversion found with that id.",
        openai_type="invalid_request_error", anthropic_type="not_found_error",
        code="conversion_not_found")


def vision_backend(cfg, name):
    """Config of the chat backend serving vision model ``name``, or None.

    A vision model is usable while it is in [files] vision_models and a chat
    backend: the same check a chat request gets, since any API key may use any
    chat model. Checked again at delivery, after a reload may have changed it.
    """
    if not isinstance(name, str) \
            or name not in cfg.get("files", {}).get("vision_models", []):
        return None
    b_cfg = cfg.get("backends", {}).get(name)
    if b_cfg is None or b_cfg["type"] != "chat":
        return None
    return b_cfg


def _form_value(f_req, body, key):
    """The single text value of an optional form field, or None.

    A repeated field is refused: the proxy and the backend could each read a
    different copy, and the proxy bills by the one it checked.
    """
    values = body.popall(key, [])
    if len(values) > 1 or any(not isinstance(v, str) for v in values):
        raise errors.bad_request(f_req,
            "Invalid value for %r: expected a single text field." % key,
            param=key)
    return values[0] if values else None


def _ocr_order(f_req, body):
    """Check the OCR fields and put them on the form; return them.

    ``ocr_engine`` and ``read_images`` are always sent, and so is the vision
    model whenever one runs: the backend's defaults are its operator's, and
    what the client is billed for must not depend on them.
    """
    cfg = f_req.app["config"]

    engine = _form_value(f_req, body, "ocr_engine")
    engine = "marker" if engine is None else engine.strip().lower()
    if engine not in OCR_ENGINES:
        raise errors.bad_request(f_req,
            "Invalid value for 'ocr_engine': expected one of: %s." %
                ", ".join(OCR_ENGINES), param="ocr_engine")

    value = _form_value(f_req, body, "read_images")
    read_images = False if value is None else _BOOL.get(value.lower())
    if read_images is None:
        raise errors.bad_request(f_req,
            "Invalid value for 'read_images': expected 'true' or 'false'.",
            param="read_images")
    if read_images and engine == "vision":
        raise errors.bad_request(f_req,
            "'read_images' applies to ocr_engine 'marker' only.",
            param="read_images")

    model = _form_value(f_req, body, "vision_model")
    uses_vision = engine == "vision" or read_images
    if uses_vision or model is not None:
        allowed = cfg.get("files", {}).get("vision_models", [])
        if not allowed:
            raise errors.bad_request(f_req,
                "Vision OCR is not available on this server.",
                param="vision_model" if model is not None
                    else "ocr_engine" if engine == "vision"
                    else "read_images")
        # vision_models turns on reading the images; the vision engine,
        # billed by tokens alone, needs [files] vision_engine as well.
        if engine == "vision" \
                and cfg.get("files", {}).get("vision_engine") is not True:
            raise errors.bad_request(f_req,
                "Vision OCR is not available on this server.",
                param="ocr_engine")
        if model is None:
            model = allowed[0]
        if vision_backend(cfg, model) is None:
            raise errors.bad_request(f_req,
                "The model %r is not available for vision OCR; use one of: "
                "%s." % (model, ", ".join(allowed)), param="vision_model")

    body["ocr_engine"] = engine
    body["read_images"] = "true" if read_images else "false"
    if uses_vision:
        body["vision_model"] = model
    return engine, read_images, model if uses_vision else None


def prepare_marker_body(f_req, body):
    """Validate upload fields and strip llmproxy-only form keys.

    Marker expects ``file`` (and optional ``output_format``); ``model`` is only
    used by the proxy for backend selection / billing. Only FORM_FIELDS are
    accepted. Returns the client's Order. ``background`` is always sent
    explicitly: the backend's own default (MARKER_DATALAB_COMPAT_SYNC) may be
    async for other clients, and a sync request must not inherit it.
    """
    file_field = body.get("file")
    if not isinstance(file_field, aiohttp.web.FileField):
        raise aiohttp.web.HTTPUnprocessableEntity(text="file is required")

    for key in _RESPONSE_ONLY_FIELDS:
        body.popall(key, None)
    unknown = sorted(set(body) - FORM_FIELDS)
    if unknown:
        raise errors.bad_request(f_req,
            "Unrecognized request argument supplied: %s." % unknown[0],
            param=unknown[0])

    value = body.pop("background", "false")
    background = _BOOL.get(value.lower()) \
        if isinstance(value, str) else None
    if background is None:
        raise _bad_background(f_req)
    body["background"] = "true" if background else "false"

    order = Order(background, *_ocr_order(f_req, body))

    body.popall("model", None)
    if "output_format" not in body:
        body["output_format"] = "markdown"
    return order


def billing_product(f_req, b_name, b_cfg):
    """The billed resource, ``<backend>/<device>/conversion``, or raise 500.

    The config check guarantees a device; this guards the one place where a
    gap would cost money. A poll computes it before it asks the backend for
    anything, so a broken config can never fail after the one-time delivery
    claim was spent.
    """
    device = b_cfg.get("device")
    if not isinstance(device, str) or not device.strip():
        f_req.app.logger.error(
            "File-convert backend %s has no device to bill: request_id=%s",
            b_name, f_req["request_id"])
        raise aiohttp.web.HTTPInternalServerError()
    return "%s/%s/conversion" % (b_name, device)


# Largest quantity a result is billed for. A larger one would fail to be
# written (Mongo's int64, SQLite's integer) after the delivery claim was
# spent, leaving a delivered result with no record; 2**53 also stays exact
# for consumers that read the quantities as doubles.
MAX_QUANTITY = 2 ** 53


def billable_quantity(value, minimum=0):
    """Whether ``value`` can be billed: an int (not a bool) in range.

    The one check of every quantity taken from a backend's answer.
    """
    return type(value) is int and minimum <= value <= MAX_QUANTITY


def page_count_from_response(data):
    """Return a billable page count, or None if missing/unusable."""
    pages = data.get("page_count")
    return pages if billable_quantity(pages, minimum=1) else None


# Images one page billed at the image price covers: a result whose vision
# model read N images is billed for at least ceil(N / IMAGES_PER_PAGE) such
# pages (pages_with_images), so a page full of images is not read below cost.
IMAGES_PER_PAGE = 10


def pages_with_images(pages, images):
    """Pages billed at the image price for ``pages`` pages with ``images``
    images read.

    max(pages, ceil(images / IMAGES_PER_PAGE)), in integers: exact for any
    billable quantity.
    """
    return max(pages, -(-images // IMAGES_PER_PAGE))


def converted_pages(data):
    """Pages marker converted in a billed result, or None for the vision
    engine: what llmproxy_file_conversions_total counts, whatever they were
    billed as."""
    if data.get("ocr_engine") == "vision":
        return None
    return page_count_from_response(data)


class Unbillable(Exception):
    """A result the proxy cannot bill exactly; the message says why."""


# A result's checked vision_usage; device is the vision model's own.
# image_pages: pages the images read are on, None from a file-processor that
# does not report it (before 2.6.3).
VisionCalls = collections.namedtuple("VisionCalls",
    "model device prompt completion requests image_pages")


def vision_calls(cfg, usage):
    """A result's ``vision_usage`` as VisionCalls, or raise Unbillable.

    ``vision_usage`` sums the vision model calls that got an answer: tokens,
    ``requests``, and ``unmetered_requests`` (answers without usage). None
    when no call was made.
    """
    if not isinstance(usage, dict):
        raise Unbillable("vision_usage is not an object")
    model = usage.get("model")
    prompt = usage.get("prompt_tokens")
    completion = usage.get("completion_tokens")
    requests = usage.get("requests")
    # Required: without it calls answered without usage would go unbilled.
    unmetered = usage.get("unmetered_requests")
    if not isinstance(model, str) or not all(map(billable_quantity,
            (prompt, completion, requests, unmetered))):
        raise Unbillable("malformed vision_usage")
    if unmetered:
        raise Unbillable("%d vision model call(s) answered without usage"
            % unmetered)
    if not requests:
        if prompt or completion:
            raise Unbillable("vision_usage has tokens but no requests")
        return None
    if not prompt and not completion:
        raise Unbillable("vision model calls reported no tokens")
    b_cfg = vision_backend(cfg, model)
    if b_cfg is None:
        raise Unbillable("vision model %.64r is not in [files] vision_models"
            % model)
    device = b_cfg.get("device")
    if not isinstance(device, str) or not device.strip():
        raise Unbillable("vision model %.64r has no device to bill" % model)
    image_pages = None
    if "image_pages" in usage:
        image_pages = usage["image_pages"]
        # Every image read is on one page.
        if (not billable_quantity(image_pages, minimum=1)
                or image_pages > requests):
            raise Unbillable("malformed vision_usage image_pages")
    return VisionCalls(model, device, prompt, completion, requests,
        image_pages)


def billed_resources(cfg, product, data, order=None):
    """Everything one delivered result is billed for, or raise Unbillable.

    ``product`` is the conversion product, ``<backend>/<device>/conversion``.
    What is billed depends on how the document was converted:

    * marker: ``product`` x pages, also with read_images when the vision
      model read no image;
    * marker with N images read by the vision model (read_images,
      ``vision_usage.requests`` = N > 0) on I pages
      (``vision_usage.image_pages``): ``<product>-images-<model>`` x
      pages_with_images(I, N), the conversion included, ``product`` x the
      pages without an image read, if any, and the tokens as
      ``<model>/<device>/prompt-ocr`` and ``/completion-ocr``, for
      statistics: never under the model's chat products, whose prices are
      the chat's. Without ``image_pages`` (an older file-processor) every
      page counts as one with an image;
    * the vision engine: the model's chat products,
      ``<model>/<device>/prompt`` and ``/completion``.

    ``order`` is what the client asked for, known on the synchronous path
    only: a poll checks the answer by itself. The result is never empty, so
    no zero record is written.
    """
    engine = data.get("ocr_engine")
    usage = data.get("vision_usage")
    if "ocr_engine" not in data:
        # A file-processor from before vision OCR: marker only, as before.
        if usage is not None:
            raise Unbillable("vision_usage without ocr_engine")
        if order is not None and (order.ocr_engine == "vision"
                or order.read_images):
            raise Unbillable("a vision model was ordered but the backend "
                "does not report ocr_engine (update the file-processor)")
        engine = "marker"
    elif engine not in OCR_ENGINES:
        raise Unbillable("unknown ocr_engine")
    elif "vision_usage" not in data:
        # A backend that reports ocr_engine always sends vision_usage, null
        # when no vision model ran: a missing key is a broken answer, and
        # images read without it would go unbilled.
        raise Unbillable("ocr_engine reported without vision_usage")

    if engine != "vision":
        pages = page_count_from_response(data)
        if pages is None:
            raise Unbillable("no billable page_count")
    elif usage is None:
        raise Unbillable("ocr_engine 'vision' without vision_usage")

    calls = None if usage is None else vision_calls(cfg, usage)

    if order is not None:
        if engine != order.ocr_engine:
            raise Unbillable("ocr_engine %r was ordered, the backend used %.64r"
                % (order.ocr_engine, engine))
        if calls is not None and calls.model != order.vision_model:
            raise Unbillable("the backend used vision model %.64r, the "
                "order was %.64r" % (calls.model, order.vision_model))

    if calls is None:
        if engine == "vision":
            raise Unbillable("no tokens or pages to bill")
        return {product: pages}
    if engine == "vision":
        return {
            "%s/%s/prompt" % (calls.model, calls.device): calls.prompt,
            "%s/%s/completion" % (calls.model, calls.device):
                calls.completion,
        }
    image_pages = pages if calls.image_pages is None else calls.image_pages
    if image_pages > pages:
        raise Unbillable("vision_usage image_pages above page_count")
    resources = {
        "%s-images-%s" % (product, calls.model):
            pages_with_images(image_pages, calls.requests),
        "%s/%s/prompt-ocr" % (calls.model, calls.device): calls.prompt,
        "%s/%s/completion-ocr" % (calls.model, calls.device):
            calls.completion,
    }
    if pages > image_pages:
        resources[product] = pages - image_pages
    return resources


def _refuse(f_req, user, b_name, reason, data, log_id=None, log_rid=None):
    """Log a result that cannot be billed, then raise 502 without it.

    The line carries what a person needs to bill the work by hand. Every
    part from the backend is cut short: a backend answer can be megabytes.
    """
    f_req.app.logger.error(
        "File-convert result not delivered, cannot bill it (%.200s): model=%s "
        "api_key_id=%s request_id=%s id=%s backend_request_id=%s "
        "ocr_engine=%.64r page_count=%.64r vision_usage=%.512r",
        reason, b_name, user["id"], f_req["request_id"], log_id, log_rid,
        data.get("ocr_engine"), data.get("page_count"),
        data.get("vision_usage"))
    raise aiohttp.web.HTTPBadGateway(
        text="File conversion backend returned a result that cannot be "
            "billed")


async def _bill(f_req, user, b_name, pages, resources, job_id=None,
        b_request_id=None):
    """Write the one billing record of a delivered result.

    ``pages`` is what converted_pages counts for the metrics, or None.

    On a poll (``job_id`` given) the delivery claim is already spent when
    this runs: if the record cannot be written, no later pickup bills the
    result, so the ids and quantities are logged in full for billing by
    hand. On the synchronous path a failure here means the client never
    gets the result, and the line says not to bill it. The error goes on
    either way (a DatabaseError still ends the worker, as everywhere).

    Only a DatabaseError says the insert failed. Anything else (a
    cancellation, a timeout after the insert was sent) may come after the
    record was written, so the line asks to look for it by request id.
    """
    try:
        await billing.record(f_req, user, resources)
    except BaseException as e:
        failed = isinstance(e, DatabaseError) \
            or isinstance(e.__cause__, DatabaseError)
        if job_id is not None:
            action = "bill by hand" if failed else "check billing_record " \
                "for request_id=%s before billing by hand" % f_req["request_id"]
        else:
            action = "result not delivered (do not bill%s)" % ("" if failed
                else "; check billing_record for request_id=%s and remove a "
                    "record there" % f_req["request_id"])
        f_req.app.logger.critical(
            "Billing record %s; %s (%s): id=%s model=%s "
            "backend_request_id=%s resources=%s api_key_id=%s request_id=%s",
            "not written" if failed else "may not have been written",
            action, type(e).__name__, job_id, b_name, b_request_id,
            resources, user["id"], f_req["request_id"])
        raise
    f_req.app.logger.info("Client used: %s for a conversion with %s",
        ", ".join("%s=%s" % item for item in resources.items()), b_name)
    if pages is not None:
        metrics.FILE_CONVERSIONS_TOTAL.labels(b_name).inc(pages)


def _conversion_failed(f_req, b_name, data):
    """The 422 for a conversion Marker reported as failed.

    Only Marker's ``error`` message reaches the client, as on the poll path;
    the rest of the body (which may hold document text) is neither returned
    nor logged.
    """
    f_req.app.logger.error(
        "File-convert backend %s reported failure: request_id=%s "
        "reason=conversion_failed", b_name, f_req["request_id"])
    message = data.get("error") if isinstance(data, dict) else None
    return errors.json_error(f_req, aiohttp.web.HTTPUnprocessableEntity,
        message if isinstance(message, str) else "Conversion failed.",
        openai_type="invalid_request_error",
        anthropic_type="invalid_request_error", code="conversion_failed")


_INVALID_JSON = object()


def _decode_json(body):
    try:
        return json.loads(body)
    except (ValueError, RecursionError):
        # ValueError covers bad JSON and bad UTF-8; RecursionError a body
        # nested deeper than the parser's recursion limit.
        return _INVALID_JSON


def _backend_json(f_req, b_name, body):
    """Decode a backend answer, or raise 502."""
    data = _decode_json(body)
    if data is _INVALID_JSON:
        f_req.app.logger.error(
            "File-convert backend %s returned invalid JSON: request_id=%s",
            b_name, f_req["request_id"])
        raise aiohttp.web.HTTPBadGateway(
            text="File conversion backend returned invalid JSON")
    return data


@contextlib.contextmanager
def poll_slot(f_req, user, b_name):
    """Hold one of the API key's poll slots, or raise 429.

    Every poll that reaches the backend goes through here.
    """
    limit = f_req.app["config"].get("files", {}).get("max_polls_in_flight",
        DEFAULT_MAX_POLLS_IN_FLIGHT)
    key = user["id"]
    n = _polls_in_flight.get(key, 0)
    if n >= limit:
        metrics.RATE_LIMIT_REJECTIONS_TOTAL.labels(b_name,
            "poll_concurrency").inc()
        raise errors.json_error(f_req, aiohttp.web.HTTPTooManyRequests,
            "Too many polls in flight for this API key: %d." % limit,
            openai_type="rate_limit_exceeded",
            anthropic_type="rate_limit_error", code="rate_limit_exceeded",
            headers={"Retry-After": RETRY_AFTER})
    _polls_in_flight[key] = n + 1
    try:
        yield
    finally:
        n = _polls_in_flight[key] - 1
        if n:
            _polls_in_flight[key] = n
        else:
            del _polls_in_flight[key]


def _ai_headers(app, b_res):
    """AI Act marking for a response carrying converted text.

    Header-only marking, same carve-out pattern as audio; Marker's own
    AI-processed headers are forwarded when present.
    """
    hdrs = provenance.headers(app["config"])
    for h in ("X-AI-Processed", "X-AI-Generated"):
        if h in b_res.headers and h not in hdrs:
            hdrs[h] = b_res.headers[h]
    return hdrs


# Frontend related variables are prefixed with f_.
# Backend related variables are prefixed with b_.
async def convert(f_req):
    """POST /v1/files/convert -- PDF upload to Markdown via marker.

    Synchronous by default. With ``background=true`` it answers 202 with a
    conversion id as soon as the backend has queued the job; the result is
    picked up (and billed) through GET /v1/files/convert/{id}.
    """
    app = f_req.app

    user = await auth.require_auth(f_req)

    order = None

    def transform(body):
        nonlocal order
        order = prepare_marker_body(f_req, body)

    async with proxy.request(
            f_req, transform, user=user, path=MARKER_PATH,
            backend_type="conversion") as (b_res, b_name, b_cfg):
        app.logger.debug("Backend request completed")

        await proxy.check_response(app, b_name, b_res,
            request_id=f_req["request_id"])

        # The same cap as the poll of a background result: the answer
        # carries base64 images and grows with the PDF.
        body = await proxy.read_body(f_req, b_name, b_res,
            app["config"].get("files", {}).get("max_poll_response_bytes",
                DEFAULT_MAX_POLL_RESPONSE_BYTES))
        data = _backend_json(f_req, b_name, body)

        # Datalab Marker returns HTTP 200 even on conversion failure, with
        # success=false. Do not bill those.
        if not isinstance(data, dict) or data.get("success") is not True:
            raise _conversion_failed(f_req, b_name, data)

        if order.background:
            return _accepted(f_req, user, b_name, b_cfg, data)

        # Same fail-loud policy as transcription duration: never emit a
        # zero/corrupt billing row.
        product = billing_product(f_req, b_name, b_cfg)
        try:
            resources = billed_resources(app["config"], product, data, order)
        except Unbillable as e:
            _refuse(f_req, user, b_name, e, data)

        f_hdrs = {"Content-Type":
            b_res.headers.get("Content-Type", "application/json")}
        # Forward Marker's JSON (may already include its own provenance
        # object) byte-for-byte.
        f_hdrs.update(_ai_headers(app, b_res))

        f_res = aiohttp.web.Response(body=body, headers=f_hdrs)

        await _bill(f_req, user, b_name, converted_pages(data), resources)

        return f_res


def _accepted(f_req, user, b_name, b_cfg, data):
    """202 for a conversion the backend queued. Nothing is billed yet."""
    app = f_req.app

    b_request_id = data.get("request_id")
    if not isinstance(b_request_id, str) \
            or not conversion_id.REQUEST_ID_RE.fullmatch(b_request_id):
        # A file-processor that predates background conversions either
        # ignores background=true and converts synchronously (no request id)
        # or, with MARKER_DATALAB_COMPAT_SYNC=False, queues the job under its
        # 16-hex content hash, for which it reports no delivery claims.
        app.logger.error(
            "File-convert backend %s returned no usable request_id for a "
            "background conversion (got %s; the backend does not support "
            "background conversions, update the file-processor): "
            "request_id=%s", b_name,
            "a 16-hex content hash" if isinstance(b_request_id, str)
                and len(b_request_id) == 16 else "none or malformed",
            f_req["request_id"])
        raise aiohttp.web.HTTPBadGateway(
            text="File conversion backend does not support background "
                "conversion")

    job_id = conversion_id.make(b_cfg["token"], user["id"], b_name,
        b_request_id)
    log_id, log_rid = _log_ids(job_id, b_request_id)
    app.logger.info(
        "Background conversion queued: id=%s request_id=%s "
        "backend_request_id=%s model=%s",
        log_id, f_req["request_id"], log_rid, b_name)

    return aiohttp.web.json_response({
        "id": job_id,
        "object": OBJECT,
        "model": b_name,
        "status": "queued",
    }, status=202, headers={
        "Location": "/v1/files/convert/%s" % job_id,
        "Retry-After": RETRY_AFTER,
    })


def _log_ids(job_id, b_request_id):
    """Short forms of a conversion's ids for routine log lines.

    The backend's request id is enough to fetch the result from the backend
    with its token, and the conversion id carries it (base64), so neither is
    logged in full except where a person needs it to bill by hand after the
    claim was spent ("Delivery claim outcome unknown", "Billing record not
    written" / "may not have been written"). The end of the id's tag and the
    start of the backend request id still tie the lines of one conversion
    together.
    """
    return "fc_...%s" % job_id[-8:], b_request_id[:8]


def _content_key(data):
    """Key the backend stored the converted text under (its output_format)."""
    fmt = data.get("output_format")
    if isinstance(fmt, str) and fmt.lower() not in _RESERVED_KEYS:
        return fmt.lower()
    return "markdown"


async def conversion(f_req):
    """GET /v1/files/convert/{id} -- state or result of a background conversion.

    Only the API key that submitted the conversion can read it. The result is
    billed the first time it is delivered; later polls return it unbilled.
    Polls do not count against the model's rpm/concurrency limits: a client
    polling every few seconds must not use up its budget for submitting. They
    have limits of their own instead: polls in flight per API key, and one
    re-delivery of a completed result per redelivery_interval.
    """
    app = f_req.app

    user = await auth.require_auth(f_req)

    job_id = f_req.match_info["id"]
    parsed = conversion_id.parse(job_id)
    if parsed is None:
        raise _not_found(f_req)
    b_name = parsed.backend
    b_cfg = app["config"].get("backends", {}).get(b_name)
    if b_cfg is None or b_cfg["type"] != "conversion" \
            or not conversion_id.verify(b_cfg.get("token"), user["id"],
                parsed):
        raise _not_found(f_req)

    f_req["metric_model"] = b_name
    _check_redelivery(f_req, b_name, parsed)
    with poll_slot(f_req, user, b_name):
        return await _poll(f_req, user, job_id, parsed, b_name, b_cfg)


def _redelivery_interval(app):
    return app["config"].get("files", {}).get("redelivery_interval",
        DEFAULT_REDELIVERY_INTERVAL)


def _check_redelivery(f_req, b_name, parsed):
    """429 for a poll of a result delivered less than redelivery_interval
    seconds ago, before anything is fetched."""
    interval = _redelivery_interval(f_req.app)
    last = _delivered.get((b_name, parsed.request_id))
    if not interval or last is None:
        return
    wait = last + interval - time.monotonic()
    if wait > 0:
        metrics.RATE_LIMIT_REJECTIONS_TOTAL.labels(b_name,
            "poll_redelivery").inc()
        raise errors.json_error(f_req, aiohttp.web.HTTPTooManyRequests,
            "This conversion result was already delivered; it can be "
            "fetched again in %d s." % math.ceil(wait),
            openai_type="rate_limit_exceeded",
            anthropic_type="rate_limit_error", code="rate_limit_exceeded",
            headers={"Retry-After": str(math.ceil(wait))})


def _record_delivery(app, b_name, parsed):
    if not _redelivery_interval(app):
        return
    key = (b_name, parsed.request_id)
    _delivered[key] = time.monotonic()
    _delivered.move_to_end(key)
    while len(_delivered) > _MAX_DELIVERED:
        _delivered.popitem(last=False)


async def _poll(f_req, user, job_id, parsed, b_name, b_cfg):
    app = f_req.app

    product = billing_product(f_req, b_name, b_cfg)
    b_url = yarl.URL(b_cfg["url"]) / MARKER_PATH / parsed.request_id
    b_hdrs = {"Authorization": "Bearer %s" % b_cfg["token"]}
    ssl = None if b_cfg.get("verify_ssl", True) else False
    # The global read timeout, not the backend's (which is for waiting out a
    # synchronous conversion): a poll answers at once, and a backend that
    # hangs must not hold the key's slot and a pooled connection for
    # half an hour. A timed-out GET spends nothing, the claim comes after.
    timeout = aiohttp.ClientTimeout(
        connect=app["config"]["timeout_connect"],
        sock_read=app["config"]["timeout_read"])

    with proxy.backend_errors(f_req, b_name) as b_start:
        async with app["client"].get(b_url, headers=b_hdrs, ssl=ssl,
                timeout=timeout) as b_res:
            proxy.observe_backend_response(b_name, b_res, b_start)
            limit = app["config"].get("files", {}).get(
                "max_poll_response_bytes", DEFAULT_MAX_POLL_RESPONSE_BYTES)
            try:
                await proxy.check_response(app, b_name, b_res,
                    request_id=f_req["request_id"], max_bytes=limit)
                body = await proxy.read_limited(b_res, limit)
            except ValueError:
                app.logger.error(
                    "File-convert backend %s poll answer exceeds %d bytes "
                    "(raise [files] max_poll_response_bytes): request_id=%s",
                    b_name, limit, f_req["request_id"])
                raise aiohttp.web.HTTPBadGateway(
                    text="File conversion backend answer too large")
            ai_headers = _ai_headers(app, b_res)

    data = _backend_json(f_req, b_name, body)
    del body
    if not isinstance(data, dict):
        app.logger.error(
            "File-convert backend %s returned a poll answer that is not a "
            "JSON object: request_id=%s", b_name, f_req["request_id"])
        raise aiohttp.web.HTTPBadGateway(
            text="File conversion backend returned invalid JSON")

    job = {"id": job_id, "object": OBJECT, "model": b_name}
    status = data.get("status")

    if status == "processing":
        return aiohttp.web.json_response({**job, "status": "in_progress"},
            headers={"Retry-After": RETRY_AFTER})

    if status == "failed":
        if data.get("error_code") == "JOB_NOT_FOUND":
            raise _not_found(f_req)
        message = data.get("error")
        return aiohttp.web.json_response({**job, "status": "failed",
            "error": {
                "message": message if isinstance(message, str)
                    else "Conversion failed.",
                "code": "conversion_failed",
            }})

    if status != "complete":
        app.logger.error(
            "File-convert backend %s returned unknown status %r for "
            "id=%s: request_id=%s", b_name, status,
            _log_ids(job_id, parsed.request_id)[0],
            f_req["request_id"])
        raise aiohttp.web.HTTPBadGateway(
            text="File conversion backend returned an unknown status")

    result = await _completed(f_req, user, b_name, b_cfg, product, parsed,
        job, data)
    _record_delivery(app, b_name, parsed)
    # Only the encoded result is needed from here on; the write can take a
    # while, so the decoded answer must not stay in memory for it.
    del data
    return await _send_in_slot(f_req, result, ai_headers)


async def _completed(f_req, user, b_name, b_cfg, product, parsed, job, data):
    """Check, claim and bill a completed result; return it encoded."""
    app = f_req.app

    # Every check that can refuse the result runs before the delivery claim,
    # so a refused result leaves the claim for the first pickup that works
    # (after the backend or [files] vision_models is fixed).
    try:
        resources = billed_resources(app["config"], product, data)
    except Unbillable as e:
        _refuse(f_req, user, b_name, e, data,
            *_log_ids(job["id"], parsed.request_id))

    output = data.get(_content_key(data))
    if not isinstance(output, str):
        app.logger.error(
            "File-convert backend %s returned no converted text for id=%s: "
            "request_id=%s", b_name,
            _log_ids(job["id"], parsed.request_id)[0], f_req["request_id"])
        raise aiohttp.web.HTTPBadGateway(
            text="File conversion backend returned no output")

    result = {**job, "status": "completed", "success": True,
        "output": output, "output_format": data.get("output_format"),
        "page_count": data.get("page_count"),
        "images": data.get("images", {})}
    for key in ("provenance", "ocr_engine", "vision_usage"):
        if key in data:
            result[key] = data[key]
    body = json.dumps(result).encode()

    claimed = await _claim(f_req, user, b_name, b_cfg, parsed, job["id"],
        resources)
    if claimed:
        await _bill(f_req, user, b_name, converted_pages(data), resources,
            job["id"], parsed.request_id)

    log_id, log_rid = _log_ids(job["id"], parsed.request_id)
    app.logger.info(
        "Background conversion delivered: id=%s request_id=%s "
        "backend_request_id=%s resources=%s billed=%s",
        log_id, f_req["request_id"], log_rid, resources, claimed)

    return body


async def _claim(f_req, user, b_name, b_cfg, parsed, job_id, resources):
    """Claim the delivery of a completed job; True for its first pickup only.

    Anything but a 200 with a boolean (409: not completed after all, 404: the
    job is gone or the backend has no claims) is a 502 without the result:
    without the claim the proxy cannot tell the first pickup from the tenth,
    and billing every poll overcharges while billing none gives it away.

    A claim that fails without an answer (timeout, lost connection) may have
    been granted all the same: then the first pickup is spent and the result
    is never billed. Logged with everything needed to bill it by hand.
    """
    app = f_req.app

    b_url = (yarl.URL(b_cfg["url"]) / MARKER_PATH / parsed.request_id
        / CLAIM_PATH)
    b_hdrs = {"Authorization": "Bearer %s" % b_cfg["token"]}
    ssl = None if b_cfg.get("verify_ssl", True) else False
    timeout = aiohttp.ClientTimeout(
        connect=app["config"]["timeout_connect"],
        sock_read=app["config"]["timeout_read"])

    try:
        with proxy.backend_errors(f_req, b_name) as b_start:
            async with app["client"].post(b_url, headers=b_hdrs, ssl=ssl,
                    timeout=timeout) as b_res:
                proxy.observe_backend_response(b_name, b_res, b_start)
                try:
                    body = await proxy.read_limited(b_res,
                        _MAX_CLAIM_RESPONSE_BYTES)
                except ValueError:
                    body = b""
                status = b_res.status
    except (aiohttp.web.HTTPException, asyncio.CancelledError):
        app.logger.error(
            "Delivery claim outcome unknown (if the backend granted it, this "
            "result was not billed): id=%s model=%s backend_request_id=%s "
            "resources=%s api_key_id=%s request_id=%s",
            job_id, b_name, parsed.request_id, resources, user["id"],
            f_req["request_id"])
        raise

    data = _decode_json(body) if status == 200 else None
    claimed = data.get("delivery_claimed") if isinstance(data, dict) else None
    if not isinstance(claimed, bool):
        app.logger.error(
            "File-convert backend %s did not confirm the delivery claim for "
            "id=%s (status %d, body_preview=%s; a backend without claims "
            "needs a file-processor update): request_id=%s",
            b_name, _log_ids(job_id, parsed.request_id)[0], status,
            body[:256].decode("utf-8", errors="replace"), f_req["request_id"])
        raise aiohttp.web.HTTPBadGateway(
            text="File conversion backend did not confirm the delivery")
    return claimed


async def _send_in_slot(f_req, body, headers):
    """Write the result out before the poll's slot is released.

    A Response returned by the handler is written after the handler -- and
    the slot -- is gone: a client that never reads would pile results up in
    memory while its slots stay free for more polls. Sending here keeps every
    result being written inside one of the key's slots, and _WRITE_CHUNK
    bounds how long a client that stopped reading keeps it.
    """
    app = f_req.app
    timeout = app["config"]["timeout_read"]
    f_res = aiohttp.web.StreamResponse(headers=headers)
    f_res.content_type = "application/json"
    f_res.charset = "utf-8"
    f_res.content_length = len(body)
    streaming.set_prepared_headers(f_req, f_res)
    view = memoryview(body)
    try:
        await asyncio.wait_for(f_res.prepare(f_req), timeout)
        for start in range(0, len(view), _WRITE_CHUNK):
            await asyncio.wait_for(
                f_res.write(view[start:start + _WRITE_CHUNK]), timeout)
        await asyncio.wait_for(f_res.write_eof(), timeout)
    # Before OSError: asyncio.TimeoutError is an OSError since Python 3.11.
    except asyncio.TimeoutError:
        app.logger.warning(
            "Client stopped reading a background conversion result for %ss; "
            "connection dropped: request_id=%s", timeout, f_req["request_id"])
        # abort, not close: close would keep flushing the buffered result.
        if (transport := f_req.transport) is not None:
            transport.abort()
    except OSError as e:
        app.logger.info("Client disconnected: %s", e)
    return f_res
