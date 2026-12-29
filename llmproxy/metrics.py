"""Prometheus metrics for llmproxy.

Exposes a ``/metrics`` endpoint (via app.py) suitable for scraping by
Prometheus.  The following metric families are provided:

  llmproxy_requests_total{method, path, status, model}
      Counter — total HTTP requests received by the proxy. ``model`` is the
      resolved backend name, or ``unknown`` when no backend was selected
      (auth failures, unmatched routes, non-model endpoints).

  llmproxy_request_duration_seconds{method, path, status, model}
      Histogram — end-to-end request latency in seconds (same ``model`` label).

  llmproxy_active_requests
      Gauge — number of in-flight requests.

  llmproxy_backend_requests_total{model, status}
      Counter — total requests forwarded to backends.

  llmproxy_backend_duration_seconds{model}
      Histogram — backend response latency (time to receive response
      headers, not full body transfer).

  llmproxy_backend_errors_total{model, error_type}
      Counter — backend errors by type (timeout, connection, client_error).

  llmproxy_tokens_total{model, type}
      Counter — tokens processed, labelled by type: prompt, completion,
      embedding.

  llmproxy_audio_seconds_total{model}
      Counter — seconds of audio transcribed.

  llmproxy_file_conversions_total{model}
      Counter — PDF pages converted to Markdown.

  llmproxy_user_requests_total{user, model}
      Counter — requests admitted to a backend, per user and model. The
      ``user`` label is the api-key comment (the human identity set with
      llmproxyctl), falling back to the key id when there is no comment.

  llmproxy_user_active_requests{user, model}
      Gauge — in-flight requests per user and model; non-zero series show
      who is connected to which model right now.

  llmproxy_auth_cache_hits_total / llmproxy_auth_cache_misses_total
      Counter — API-key lookups served from memory vs from the database.
      A hit rate near zero means auth_cache_ttl is too short to help.
"""

import contextlib
import hmac
import time

import aiohttp.web
import prometheus_client
import prometheus_client.core

# All metrics share the default global registry.
_REGISTRY = prometheus_client.core.REGISTRY

DECISION_ERRORS_TOTAL = prometheus_client.Counter(
    "llmproxy_decision_errors_total", "Invalid decision backend responses", ["model", "reason"])
DECISION_QUESTIONS_TOTAL = prometheus_client.Counter(
    "llmproxy_decision_questions_total", "Successfully billed decision questions", ["model"])
DECISION_BRANCHES_TOTAL = prometheus_client.Counter(
    "llmproxy_decision_branches_total", "Successfully billed logical decision branches", ["model"])

# ---------------------------------------------------------------------------
# HTTP request metrics (frontend)
# ---------------------------------------------------------------------------

REQUESTS_TOTAL = prometheus_client.Counter(
    "llmproxy_requests_total",
    "Total number of HTTP requests received by the proxy.",
    labelnames=("method", "path", "status", "model"),
    registry=_REGISTRY,
)

REQUEST_DURATION_SECONDS = prometheus_client.Histogram(
    "llmproxy_request_duration_seconds",
    "End-to-end HTTP request duration in seconds.",
    labelnames=("method", "path", "status", "model"),
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5,
             10, 30, 60, 120),
    registry=_REGISTRY,
)

ACTIVE_REQUESTS = prometheus_client.Gauge(
    "llmproxy_active_requests",
    "Number of active (in-flight) HTTP requests.",
    registry=_REGISTRY,
)

# ---------------------------------------------------------------------------
# Backend metrics
# ---------------------------------------------------------------------------

BACKEND_REQUESTS_TOTAL = prometheus_client.Counter(
    "llmproxy_backend_requests_total",
    "Total number of requests forwarded to backends.",
    labelnames=("model", "status"),
    registry=_REGISTRY,
)

BACKEND_DURATION_SECONDS = prometheus_client.Histogram(
    "llmproxy_backend_duration_seconds",
    "Backend response latency in seconds (time to response headers).",
    labelnames=("model",),
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5,
             10, 30, 60, 120),
    registry=_REGISTRY,
)

BACKEND_ERRORS_TOTAL = prometheus_client.Counter(
    "llmproxy_backend_errors_total",
    "Total number of backend errors by type.",
    labelnames=("model", "error_type"),
    registry=_REGISTRY,
)

# ---------------------------------------------------------------------------
# Token / usage metrics
# ---------------------------------------------------------------------------

TOKENS_TOTAL = prometheus_client.Counter(
    "llmproxy_tokens_total",
    "Total number of tokens processed.",
    labelnames=("model", "type"),
    registry=_REGISTRY,
)

AUDIO_SECONDS_TOTAL = prometheus_client.Counter(
    "llmproxy_audio_seconds_total",
    "Total seconds of audio transcribed.",
    labelnames=("model",),
    registry=_REGISTRY,
)

SPEECH_CHARACTERS_TOTAL = prometheus_client.Counter(
    "llmproxy_speech_characters_total",
    "Total characters of text synthesized to speech.",
    labelnames=("model",),
    registry=_REGISTRY,
)

WEB_PAGES_TOTAL = prometheus_client.Counter(
    "llmproxy_web_pages_total",
    "Total web pages billed (scrape, search results, crawl).",
    labelnames=("model",),
    registry=_REGISTRY,
)

WEB_QUERIES_TOTAL = prometheus_client.Counter(
    "llmproxy_web_queries_total",
    "Total web searches and maps billed.",
    labelnames=("model",),
    registry=_REGISTRY,
)

FILE_CONVERSIONS_TOTAL = prometheus_client.Counter(
    "llmproxy_file_conversions_total",
    "Total PDF pages converted to Markdown.",
    labelnames=("model",),
    registry=_REGISTRY,
)

# ---------------------------------------------------------------------------
# Auth cache
# ---------------------------------------------------------------------------

AUTH_CACHE_HITS_TOTAL = prometheus_client.Counter(
    "llmproxy_auth_cache_hits_total",
    "API-key lookups served from the in-process auth cache.",
    registry=_REGISTRY,
)

AUTH_CACHE_MISSES_TOTAL = prometheus_client.Counter(
    "llmproxy_auth_cache_misses_total",
    "API-key lookups that required a database query.",
    registry=_REGISTRY,
)

# ---------------------------------------------------------------------------
# Rate limiting
# ---------------------------------------------------------------------------

RATE_LIMIT_REJECTIONS_TOTAL = prometheus_client.Counter(
    "llmproxy_rate_limit_rejections_total",
    "Rate-limit rejections (429) by model and dimension.",
    labelnames=("model", "dimension"),
    registry=_REGISTRY,
)

# ---------------------------------------------------------------------------
# Per-user activity
#
# ``user`` label cardinality is bounded by the api_key table: the label
# value comes from the auth row, never from client input.
# ---------------------------------------------------------------------------

USER_REQUESTS_TOTAL = prometheus_client.Counter(
    "llmproxy_user_requests_total",
    "Requests admitted to a backend, per user and model.",
    labelnames=("user", "model"),
    registry=_REGISTRY,
)

USER_ACTIVE_REQUESTS = prometheus_client.Gauge(
    "llmproxy_user_active_requests",
    "In-flight requests per user and model.",
    labelnames=("user", "model"),
    registry=_REGISTRY,
)

# Methods kept as-is in the `method` label; anything else is "OTHER".
HTTP_METHODS = frozenset({"GET", "HEAD", "POST", "PUT", "PATCH", "DELETE",
    "OPTIONS"})

# Label value when no auth row is available (fixed string, so cardinality
# stays bounded even for unauthenticated paths).
ANONYMOUS_USER = "__anon__"

BUDGET_SOURCE_TOTAL = prometheus_client.Counter(
    "llmproxy_budget_source_total", "Observed forwarded output budget source.",
    ("model", "source", "clamped"), registry=_REGISTRY)
TRUNCATION_TOTAL = prometheus_client.Counter(
    "llmproxy_truncation_total", "Backend-reported output truncations.",
    ("model", "reason", "stream"), registry=_REGISTRY)
REASONING_TOKENS_TOTAL = prometheus_client.Counter(
    "llmproxy_reasoning_tokens_total", "Reported reasoning tokens (not added to billing).",
    ("model",), registry=_REGISTRY)
REASONING_DETAILS_TOTAL = prometheus_client.Counter(
    "llmproxy_reasoning_details_total", "Reasoning details: present, inconsistent or missing_or_invalid.",
    ("model", "availability"), registry=_REGISTRY)


def user_label(user):
    """Human identity of an auth row for metric labels.

    The comment is the owner's name as set at key creation (shown by
    ``llmproxyctl user list``); a key without one falls back to its unique
    id so the label is never empty.
    """
    if not user:
        return ANONYMOUS_USER
    return user.get("comment") or user["id"]


@contextlib.contextmanager
def track_user_request(user, model):
    """Count one admitted request per user+model, in-flight until it exits.

    The gauge is released in ``finally``, so it covers completion, handler
    exceptions, backend timeouts and mid-stream client disconnects — the
    same coverage as the rate-limit concurrency slot.
    """
    label = user_label(user)
    USER_REQUESTS_TOTAL.labels(label, model).inc()
    USER_ACTIVE_REQUESTS.labels(label, model).inc()
    try:
        yield
    finally:
        USER_ACTIVE_REQUESTS.labels(label, model).dec()

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _normalize_path(path, known_paths):
    """Map a request path to a low-cardinality label value.

    ``known_paths`` is the set of static routes the app actually serves, derived
    from the router in ``create_app`` (``app["known_paths"]``) rather than a
    hand-maintained list, so a newly registered endpoint is instrumented
    automatically and can never silently drift out of the metric. Anything not
    served — 404s, health probes, random paths — collapses to ``"unknown"`` so a
    malicious or buggy client cannot inflate the label space.
    """
    return path if path in known_paths else "unknown"


def observe_text_tokens(model, prompt_tokens, completion_tokens):
    """Record prompt/completion token usage for a text-generation endpoint.

    Shared by chat, messages and responses so that a text endpoint which bills
    tokens cannot silently omit them from ``llmproxy_tokens_total`` — the gap
    that previously left /v1/messages and /v1/responses uncounted.

    Separate from ``billing.record`` on purpose: the two have different failure
    policies (billing writes per-request rows and may abort the worker on a DB
    error; this counter is best-effort and process-global). Callers invoke it
    AFTER billing has committed, so a metrics error can never prevent the bill.
    Counts are coerced to int (token counts are integers) so a stray Decimal —
    billable as Decimal128 on Mongo — cannot raise inside ``.inc()`` and turn an
    already-billed request into a 500.
    """
    TOKENS_TOTAL.labels(model, "prompt").inc(int(prompt_tokens))
    TOKENS_TOTAL.labels(model, "completion").inc(int(completion_tokens))


# ---------------------------------------------------------------------------
# Middleware
# ---------------------------------------------------------------------------

@aiohttp.web.middleware
async def metrics_middleware(req, handler):
    """Record HTTP-level metrics for every request.

    Wrapped around the full middleware + handler chain so that errors
    raised by inner middlewares (auth, CORS, …) are also captured.
    """
    ACTIVE_REQUESTS.inc()
    start = time.monotonic()
    status = 500
    try:
        res = await handler(req)
        status = res.status
        return res
    except aiohttp.web.HTTPException as e:
        status = e.status
        raise
    except Exception:
        # Unhandled exception — aiohttp will turn this into a 500.
        status = 500
        raise
    finally:
        duration = time.monotonic() - start
        ACTIVE_REQUESTS.dec()
        resource = req.match_info.route.resource
        canonical = resource.canonical if resource is not None else req.rel_url.path
        path = _normalize_path(canonical,
            req.app.get("known_paths") or frozenset())
        # The method is client-supplied: an arbitrary token would mint a new
        # series per request, before auth (cardinality DoS on Prometheus).
        method = req.method if req.method in HTTP_METHODS else "OTHER"
        # Handlers set req["metric_model"] once a backend is selected; auth
        # failures and non-model routes stay "unknown" (bounded cardinality).
        model = req.get("metric_model") or "unknown"
        labels = (method, path, str(status), model)
        REQUESTS_TOTAL.labels(*labels).inc()
        REQUEST_DURATION_SECONDS.labels(*labels).observe(duration)


# ---------------------------------------------------------------------------
# Endpoint
# ---------------------------------------------------------------------------

def _authorized(req):
    """True when the scrape carries the configured bearer token, or when no
    token is configured. Compared in constant time."""
    token = req.app["config"].get("metrics", {}).get("token")
    if not token:
        return True
    scheme, _, given = req.headers.get("Authorization", "").partition(" ")
    return scheme == "Bearer" and hmac.compare_digest(
        given.encode(), token.encode())


async def metrics_handler(req):
    """Expose metrics in the Prometheus exposition format.

    The series name the proxy's customers and what they use right now, so
    they must not be public (LP-02): keep the path off the public ingress, or
    serve it only on a separate listener (``[metrics] port``). It never sends
    CORS headers. With ``[metrics] token`` a scrape without that token gets a
    plain 404, as if the endpoint did not exist."""
    if not _authorized(req):
        raise aiohttp.web.HTTPNotFound()
    data = prometheus_client.generate_latest(_REGISTRY)
    return aiohttp.web.Response(
        body=data,
        headers={"Content-Type": prometheus_client.CONTENT_TYPE_LATEST},
    )
