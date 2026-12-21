"""Anthropic Messages API (`POST /v1/messages`) — native forward + usage.

Gateway to the agentic ecosystem (Claude Code, the Anthropic SDK). vLLM serves
`/v1/messages` natively; we forward and meter usage ourselves.

Anthropic SPLITS usage across streaming events: `input_tokens` (+ cache
creation/read) arrives in `message_start`, and the CUMULATIVE `output_tokens`
in the final `message_delta`. So we take input from `message_start` and output
from the LAST `message_delta` — never sum output (it is cumulative) and never
double-count input. Mapped to the existing `model/device/prompt|completion`
products (cache tokens folded into prompt); no new rate.
"""

import decimal
import json

import aiohttp
import aiohttp.web

from . import (
    auth, billing, budget, metrics, provenance, proxy, streaming, urlguard,
)


def _input_tokens(usage):
    """Anthropic input billed as prompt = input + cache creation + cache read.

    input_tokens is REQUIRED (fail loud on absence, like chat/responses; a
    present 0 is legitimate for a fully cache-read turn); cache_* are optional
    (may be absent, e.g. vLLM #45079).
    """
    return (usage["input_tokens"]
        + (usage.get("cache_creation_input_tokens") or 0)
        + (usage.get("cache_read_input_tokens") or 0))

# Z.ai-style clients (ZCode) send {"type": "enabled"} without budget_tokens,
# which their own endpoints accept but the Anthropic spec -- and vLLM serving
# /v1/messages -- reject with 400 (budget_tokens required, >= 1024, and
# strictly below max_tokens). Inject a default instead of failing their turn.
DEFAULT_THINKING_BUDGET_TOKENS = 16384


def _fill_thinking_budget(b_body):
    """Set a default thinking budget_tokens, keeping the client's own value.

    Clamped below max_tokens so the backend still accepts the request; left
    untouched when max_tokens cannot fit the 1024-token minimum, so the
    backend returns its own clear 400 rather than a silent thinking change.
    A client-supplied budget_tokens is never rewritten, even when an enforce
    contract later clamps max_tokens below it (the backend rejects that
    itself, mirroring the spec's "client values are authoritative").
    """
    thinking = b_body.get("thinking")
    if not isinstance(thinking, dict) or thinking.get("type") != "enabled":
        return
    if thinking.get("budget_tokens") is not None:
        return
    b = DEFAULT_THINKING_BUDGET_TOKENS
    max_tokens = b_body.get("max_tokens")
    if type(max_tokens) is int and b >= max_tokens:
        if max_tokens <= 1024:  # need budget >= 1024 and < max_tokens
            return
        b = max_tokens - 1
    thinking["budget_tokens"] = b


class _MessagesStreamUsage:
    """on_chunk accumulator for Anthropic streams: input from `message_start`,
    cumulative output from the last `message_delta`.

    Fail-loud: if a truncated stream never delivers either, usage() raises
    rather than silently billing 0 — matching chat/responses, which raise on
    missing usage instead of under-billing a paying customer.
    """

    def __init__(self):
        self._start_usage = None
        self._output = None

    def __call__(self, chunk):
        obj = streaming.parse_sse_event(chunk)
        if not isinstance(obj, dict):
            return
        event_type = obj.get("type")
        if event_type == "message_start":
            self._start_usage = (obj.get("message") or {}).get("usage") or {}
        elif event_type == "message_delta":
            usage = obj.get("usage") or {}
            if usage.get("output_tokens") is not None:
                self._output = usage["output_tokens"]  # cumulative; keep last

    def usage(self):
        if self._start_usage is None or self._output is None:
            raise ValueError("missing Anthropic usage in stream "
                "(no message_start or final message_delta)")
        # _input_tokens requires input_tokens -> fail loud (not silent 0) if a
        # present message_start usage omits it. Computed here (after the stream
        # forwards) rather than in __call__, so the client still gets the body.
        return {"prompt_tokens": _input_tokens(self._start_usage),
            "completion_tokens": self._output}


# Frontend related variables are prefixed with f_.
# Backend related variables are prefixed with b_.
async def messages(f_req):
    app = f_req.app

    user = await auth.require_auth(f_req)

    # Post-budget: an enforce contract may clamp or default max_tokens, and
    # budget_tokens must stay below the final value.
    async with proxy.request(f_req, urlguard.media_transform(f_req),
            post_budget_transform=_fill_thinking_budget, user=user,
            backend_type="chat") as (b_res, b_name, b_cfg):
        app.logger.debug("Backend request completed")

        await proxy.check_response(app, b_name, b_res,
            request_id=f_req["request_id"])

        is_stream = "text/event-stream" in b_res.headers.get("Content-Type", "")
        if is_stream:
            usage_acc = _MessagesStreamUsage()
            f_res = await streaming.stream_through(f_req, b_res,
                budget.observer(f_req, usage_acc),
                extra_headers={**provenance.headers(app["config"]),
                    **budget.headers(f_req, stream=True)})
            usage = usage_acc.usage()
        else:
            body = await proxy.read_body(f_req, b_name, b_res)
            data = json.loads(body, parse_float=decimal.Decimal)
            f_hdrs = {"Content-Type":
                b_res.headers.get("Content-Type", "application/octet-stream")}
            body, p_hdrs = budget.mark(f_req, body, data, b_name)
            f_hdrs.update(p_hdrs)
            f_res = aiohttp.web.Response(body=body, headers=f_hdrs)
            # Fail loud on a usage-less 200 (like chat.py's data["usage"]),
            # never silently under-bill to zero.
            u = data["usage"]
            usage = {"prompt_tokens": _input_tokens(u),
                "completion_tokens": u["output_tokens"]}

        await billing.record(f_req, user, {
            "%s/%s/prompt" % (b_name, b_cfg["device"]):
                usage["prompt_tokens"],
            "%s/%s/completion" % (b_name, b_cfg["device"]):
                usage["completion_tokens"],
        })

        app.logger.info("Client used (messages): P:%d C:%d of %s",
            usage["prompt_tokens"], usage["completion_tokens"], b_name)

        metrics.observe_text_tokens(b_name,
            usage["prompt_tokens"], usage["completion_tokens"])
        budget.record(f_req, b_name, is_stream)

        return f_res
