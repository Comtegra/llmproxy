"""OpenAI Responses API (`POST /v1/responses`) — stateless forward + usage.

Driver: Codex CLI (speaks only Responses, sends the full history in `input`,
`store:false`). We forward to vLLM's native `/v1/responses` and meter usage
ourselves. Usage is reported ONLY in the terminal `response.completed` /
`response.incomplete` event (streaming) or top-level `usage` (non-stream),
under `input_tokens`/`output_tokens` — NOT chat's `usage.prompt_tokens`. We map
those to the existing `model/device/prompt|completion` products (no new rate).

Stateful use (server-side `store` + `previous_response_id` / `conversation` /
`background`) needs a cross-replica conversation store we do not have, so it is
rejected fail-loud with a 400 rather than silently dropped (a stateful client
would otherwise get a context-less answer and only notice on the 2nd turn).
"""

import json
import math

import aiohttp
import aiohttp.web

from . import (
    auth, billing, budget, errors, metrics, provenance, proxy, streaming,
    urlguard,
)


# Terminal Responses events carrying final usage. `response.incomplete`
# (max_output_tokens / content filter) and `response.failed` (a run that
# generated billable output before failing) carry usage and are billed too.
RESPONSES_TERMINAL_EVENTS = ("response.completed", "response.incomplete",
    "response.failed")


def usage_from_event(obj):
    """Extract `response.usage` from a terminal Responses event, else None."""
    if not isinstance(obj, dict):
        return None
    if obj.get("type") not in RESPONSES_TERMINAL_EVENTS:
        return None

    response = obj.get("response")
    if not isinstance(response, dict):
        return None

    usage = response.get("usage")
    if not isinstance(usage, dict):
        return None

    return usage


def to_billing_tokens(usage):
    """Map a Responses usage object to (prompt_tokens, completion_tokens).

    `output_tokens` already includes reasoning tokens (they are a subset of
    `output_tokens_details.reasoning_tokens`), so completion = output_tokens
    with no addition; cached/reasoning are returned for information only.
    """
    in_details = usage.get("input_tokens_details") or {}
    out_details = usage.get("output_tokens_details") or {}
    return {
        # Required (fail loud on absence, like messages/chat); a present 0 is
        # legitimate (empty output / fully-cached input).
        "prompt_tokens": usage["input_tokens"],
        "completion_tokens": usage["output_tokens"],
        "cached_tokens": in_details.get("cached_tokens", 0),
        "reasoning_tokens": out_details.get("reasoning_tokens", 0),
    }


class StatefulNotSupported(ValueError):
    """Request relies on server-side state this stateless proxy has no store
    for. The handler maps this to 400 (not 500)."""


# Responses fields that require a server-side conversation store.
STATEFUL_FIELDS = ("previous_response_id", "conversation")


def force_stateless(body):
    """body_transform for /v1/responses (fail-loud).

    - `store:true` (OpenAI default) with no stateful field -> silently `false`
      (harmless: the client resends the history, only losing retrieval-by-id).
    - `previous_response_id` / `conversation` / `background:true` ->
      StatefulNotSupported (-> 400), NEVER a silent drop.
    """
    for field in STATEFUL_FIELDS:
        if body.get(field) is not None:
            raise StatefulNotSupported(
                "Stateful Responses ('%s') is not supported on this endpoint. "
                "Send the full conversation in 'input', or use a stateful "
                "backend." % field)
    if body.get("background"):
        raise StatefulNotSupported(
            "background:true (async Responses) is not supported: no server-side "
            "store to poll by id.")
    body["store"] = False


# Fields the backend copies back into every response object, so into the
# terminal event that carries the usage (vLLM ResponsesResponse.from_request).
# Unbounded, they let a client push that one event past max_sse_event_bytes
# while the earlier events -- the answer -- get through (LP3-03). The limits
# are the OpenAI API's for metadata, and generous ones for the strings.
METADATA_MAX_PAIRS = 16
METADATA_KEY_MAX = 64
METADATA_VALUE_MAX = 512
ECHOED_STRINGS = ("user", "prompt_cache_key", "safety_identifier")
ECHOED_STRING_MAX = 512


def check_echoed_fields(f_req, body):
    """body_transform part: refuse (400) oversized fields that the backend
    only echoes back. ``instructions`` and ``tools`` are part of the prompt
    and are not limited here; the stream cut-off is billed instead."""
    metadata = body.get("metadata")
    if metadata is not None:
        if not isinstance(metadata, dict) \
                or len(metadata) > METADATA_MAX_PAIRS \
                or any(len(k) > METADATA_KEY_MAX for k in metadata) \
                or any(not isinstance(v, str) or len(v) > METADATA_VALUE_MAX
                    for v in metadata.values()):
            raise errors.bad_request(f_req,
                "Invalid 'metadata': at most %d string values, keys up to %d "
                "and values up to %d characters." % (METADATA_MAX_PAIRS,
                    METADATA_KEY_MAX, METADATA_VALUE_MAX), param="metadata")
    for field in ECHOED_STRINGS:
        value = body.get(field)
        if isinstance(value, str) and len(value) > ECHOED_STRING_MAX:
            raise errors.bad_request(f_req,
                "Invalid %r: longer than %d characters."
                % (field, ECHOED_STRING_MAX), param=field)


# Bytes per token for the estimate billed when a stream is cut off before
# its usage: the usual rule of thumb for English text and code.
ESTIMATE_BYTES_PER_TOKEN = 4


class _ResponsesStreamUsage:
    """on_chunk accumulator: capture usage from the terminal Responses event.

    Keyed by event `type` (not stream position); the Responses stream has no
    `data: [DONE]` sentinel, the terminal event itself is the end.
    """

    def __init__(self):
        self._usage = None
        self.output_bytes = 0  # of the deltas, for estimate()

    def __call__(self, chunk):
        obj = streaming.parse_sse_event(chunk)
        found = usage_from_event(obj)
        if found is not None:
            self._usage = found
        elif isinstance(obj, dict) and isinstance(obj.get("delta"), str):
            # output_text, reasoning_text, refusal, function call arguments
            self.output_bytes += len(obj["delta"].encode())

    def estimate(self, request_bytes):
        """Usage for a stream cut off before its terminal event: the
        request body and the deltas sent so far at
        ESTIMATE_BYTES_PER_TOKEN."""
        if self._usage is not None:
            return self._usage
        return {
            "input_tokens": math.ceil(request_bytes / ESTIMATE_BYTES_PER_TOKEN),
            "output_tokens": math.ceil(
                self.output_bytes / ESTIMATE_BYTES_PER_TOKEN),
        }

    def usage(self):
        if self._usage is None:
            raise ValueError("no terminal usage event in Responses stream")
        return self._usage


def _bill_map(billed, b_name, device):
    return {
        "%s/%s/prompt" % (b_name, device): billed["prompt_tokens"],
        "%s/%s/completion" % (b_name, device): billed["completion_tokens"],
    }


async def _bill_cut_off(f_req, user, b_name, b_cfg, usage_acc):
    """Bill a stream that the event cap cut off after the answer went out.

    The terminal event repeats fields of the request, so a client could
    grow it alone past max_sse_event_bytes and get the answer unbilled
    (LP3-03). Bills an estimate (or the usage, if it was already seen)
    and logs it with the key, so it can be checked.
    """
    app = f_req.app
    try:
        usage = usage_acc.estimate(len(await f_req.read()))
        billed = to_billing_tokens(usage)
        await billing.record(f_req, user,
            _bill_map(billed, b_name, b_cfg["device"]))
        metrics.observe_text_tokens(b_name,
            billed["prompt_tokens"], billed["completion_tokens"])
    except Exception:
        app.logger.exception("Could not bill a cut-off Responses stream: "
            "request_id=%s key_id=%s model=%s", f_req["request_id"],
            user["id"], b_name)
        return
    app.logger.error("Responses stream cut off (SSE event too large), "
        "billed an estimate: request_id=%s key_id=%s model=%s P:%d C:%d",
        f_req["request_id"], user["id"], b_name, billed["prompt_tokens"],
        billed["completion_tokens"])


# Frontend related variables are prefixed with f_.
# Backend related variables are prefixed with b_.
async def responses(f_req):
    app = f_req.app

    user = await auth.require_auth(f_req)

    try:
        def transform(body):
            check_echoed_fields(f_req, body)
            force_stateless(body)

        async with proxy.request(f_req,
                urlguard.media_transform(f_req, transform), user=user,
                backend_type="chat") as (b_res, b_name, b_cfg):
            app.logger.debug("Backend request completed")

            await proxy.check_response(app, b_name, b_res,
                request_id=f_req["request_id"])

            is_stream = "text/event-stream" in b_res.headers.get("Content-Type", "")
            if is_stream:
                usage_acc = _ResponsesStreamUsage()
                try:
                    f_res = await streaming.stream_through(f_req, b_res,
                        budget.observer(f_req, usage_acc),
                        extra_headers={**provenance.headers(app["config"]),
                            **budget.headers(f_req, stream=True)})
                except streaming.EventTooLarge:
                    await _bill_cut_off(f_req, user, b_name, b_cfg,
                        usage_acc)
                    raise
                usage = usage_acc.usage()
            else:
                body = await proxy.read_body(f_req, b_name, b_res)
                data = proxy.parse_reply(body)
                f_hdrs = {"Content-Type":
                    b_res.headers.get("Content-Type",
                        "application/octet-stream")}
                body, p_hdrs = budget.mark(f_req, body, data, b_name)
                f_hdrs.update(p_hdrs)
                f_res = aiohttp.web.Response(body=body, headers=f_hdrs)
                usage = data["usage"]

            billed = to_billing_tokens(usage)
            await billing.record(f_req, user,
                _bill_map(billed, b_name, b_cfg["device"]))

            app.logger.info("Client used (responses): P:%d C:%d of %s",
                billed["prompt_tokens"], billed["completion_tokens"], b_name)

            metrics.observe_text_tokens(b_name,
                billed["prompt_tokens"], billed["completion_tokens"])
            budget.record(f_req, b_name, is_stream)

            return f_res
    except StatefulNotSupported as e:
        raise aiohttp.web.HTTPBadRequest(
            text=json.dumps({"error": {
                "message": str(e),
                "type": "invalid_request_error",
                "code": "stateful_not_supported",
            }}),
            content_type="application/json") from e
