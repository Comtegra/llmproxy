import argparse
import asyncio
import functools
import logging
import pathlib
import signal
import ssl
import sys
import uuid

import aiohttp.web
import yarl

from . import (
    audio, auth, billing_buffer, budget, chat, config, decision_openai,
    decisions, embeddings, files, health, messages, metrics, ratelimit,
    realtime, responses, speech, web,
)
from .db import DatabaseError, shutdown_all


# Multipart upload routes: exempt from the JSON body cap and allowed to send
# multipart/form-data (other routes reject multipart with 415 to avoid OOM).
# Connections of the shared HTTP backend pool (option backend_max_connections),
# aiohttp's own default.
BACKEND_MAX_CONNECTIONS_DEFAULT = 100

UPLOAD_PATHS = frozenset({
    "/v1/audio/transcriptions",
    "/v1/files/convert",
})


def warn_backend_config(app):
    """Log configuration that works but is likely a mistake."""
    for name, cfg in app["config"].get("backends", {}).items():
        if cfg.get("type") in ("chat", "embedding", "transcription") \
                and not cfg.get("token"):
            logging.warning("Backend %s has no token: every request to it "
                "will fail", name)
        if cfg.get("verify_ssl") is False:
            logging.warning("Backend %s: TLS certificate verification is "
                "disabled (verify_ssl = false)", name)


# Limit for one backend check at startup, in seconds.
BACKEND_CHECK_TIMEOUT = 5


async def check_backend(client, name, cfg):
    try:
        ssl = None if cfg.get("verify_ssl", True) else False
        health_path = cfg.get("health_path", "health")
        # ClientTimeout would round the limit up to a whole second.
        async with asyncio.timeout(BACKEND_CHECK_TIMEOUT), \
                client.get(yarl.URL(cfg["url"]) / health_path, ssl=ssl):
            logging.info("Backend %s ready", name)
    except aiohttp.ClientError as e:
        logging.error("Backend %s not ready: %s", name, e)
    except TimeoutError:
        logging.error("Backend %s not ready: no answer in %s s", name,
            BACKEND_CHECK_TIMEOUT)
    except (KeyError, TypeError, ValueError) as e:
        # Not a failed request: the address cannot be used.
        raise config.ConfigError('Backend "%s" cannot be checked: %r' %
            (name, e)) from e


async def check_backends(app):
    warn_backend_config(app)
    try:
        # Not the shared session: its pool may be smaller than the number of
        # backends, and the checks would wait for each other.
        async with aiohttp.ClientSession(raise_for_status=True,
                cookie_jar=aiohttp.DummyCookieJar(),
                connector=aiohttp.TCPConnector(limit=0)) as client, \
                asyncio.TaskGroup() as tg:
            for name, cfg in app["config"].get("backends", {}).items():
                tg.create_task(check_backend(client, name, cfg))
    except ExceptionGroup as e:
        # main() reports a plain ConfigError.
        raise e.exceptions[0]


@aiohttp.web.middleware
async def assign_request_id(req, handler):
    req["request_id"] = uuid.uuid4()
    return await handler(req)


@aiohttp.web.middleware
async def add_request_id_header(req, handler):
    try:
        res = await handler(req)
    except aiohttp.web.HTTPException as e:
        e.headers["X-Request-ID"] = str(req["request_id"])
        raise

    if not res.prepared:
        res.headers["X-Request-ID"] = str(req["request_id"])
    return res


@aiohttp.web.middleware
async def add_cors_headers(req, handler):
    # The metrics endpoint is for a scraper, never for a browser: no CORS
    # headers, so a web page cannot read it cross-origin (LP-02).
    if req.match_info.handler is metrics.metrics_handler:
        return await handler(req)
    try:
        res = await handler(req)
    except aiohttp.web.HTTPMethodNotAllowed as e:
        if e.method != "OPTIONS":
            raise
        res = aiohttp.web.Response()
    res.headers["Access-Control-Allow-Headers"] = "Authorization, Content-Type"
    res.headers["Access-Control-Expose-Headers"] = budget.EXPOSE_HEADERS
    if o := req.app["config"].get("http_origin"):
        res.headers["Access-Control-Allow-Origin"] = o
    return res


@aiohttp.web.middleware
async def close_db(req, handler):
    try:
        res = await handler(req)
    finally:
        db = req.pop("db", None)
        if db is not None:
            await db.close()

    return res


JSON_BODY_LIMIT = 32 * 1024 * 1024  # default cap for non-upload endpoints


@aiohttp.web.middleware
async def reject_content_encoding(req, handler):
    # Request bodies are never decompressed (auto_decompress=False in
    # create_app): aiohttp would otherwise inflate a deflate/gzip/br body in
    # its parser, before any middleware, auth or size limit runs, so a few KB
    # without an API key became tens of MB in memory (LP-10). No supported
    # client compresses request bodies; refuse them explicitly instead of
    # forwarding bytes the handler would fail to parse.
    encoding = req.headers.get("Content-Encoding", "identity").strip().lower()
    if encoding not in ("", "identity"):
        raise aiohttp.web.HTTPUnsupportedMediaType(
            text="Content-Encoding %r is not supported for request bodies" %
                encoding[:32])
    return await handler(req)


@aiohttp.web.middleware
async def limit_request_body(req, handler):
    # client_max_size must be large enough for audio uploads, but that would let
    # a client buffer gigabytes of JSON on the text endpoints and OOM the
    # single-worker proxy. For non-audio routes: bound the bytes ACTUALLY read
    # (req._client_max_size is enforced during the read, so it also covers
    # chunked bodies with no Content-Length; aiohttp has no public per-route
    # limit), and reject early when the client declares an oversized body.
    # Only a multipart body on an upload route is exempt: the exemption
    # follows the content type, not just the path, so a JSON body sent to an
    # upload route gets the same cap as everywhere else instead of being read
    # and parsed whole up to client_max_size (audit run-3 #15).
    multipart = req.content_type == "multipart/form-data"
    if not (multipart and req.path in UPLOAD_PATHS):
        # Only upload routes consume multipart. On the JSON text endpoints a
        # multipart body would be parsed into memory field by field, bounded
        # only by client_max_size, which bypasses the byte-bounded read below
        # and lets an authenticated client OOM the single worker. Reject it
        # here, before any body is read.
        if multipart:
            raise aiohttp.web.HTTPUnsupportedMediaType(
                text="multipart/form-data is not supported on this endpoint")
        limit = req.app["config"].get("max_json_body", JSON_BODY_LIMIT)
        req._client_max_size = limit
        if req.content_length is not None and req.content_length > limit:
            raise aiohttp.web.HTTPRequestEntityTooLarge(
                limit, req.content_length)
    return await handler(req)


async def metrics_listener_ctx(app, *, host, port, path):
    """Serve the metrics endpoint on its own listener for the app's lifetime.

    A bare application: no CORS, no request metrics, no database gate --
    only the scrape route (still behind [metrics] token when one is set)."""
    m_app = aiohttp.web.Application()
    m_app["config"] = app["config"]
    m_app.add_routes([aiohttp.web.get(path, metrics.metrics_handler)])
    runner = aiohttp.web.AppRunner(m_app, access_log=None)
    await runner.setup()
    site = aiohttp.web.TCPSite(runner, host, port)
    await site.start()
    app["metrics_runner"] = runner
    logging.info("Metrics served on %s:%d%s", host, port, path)
    try:
        yield
    finally:
        await runner.cleanup()


def reload_config(app):
    try:
        cfg = config.load(app["config"]["_path"])
    except (OSError, config.ConfigError) as e:
        app.logger.error("Failed reloading config: %s", e)
        return

    # Only backends, rate limits (and the file-conversion poll limits),
    # provenance, budgets and auth cache/lookup settings are reloaded
    app["config"]["backends"] = cfg.get("backends", {})
    app["config"]["rate_limit"] = cfg.get("rate_limit", {})
    app["config"]["files"] = cfg.get("files", {})
    app["config"]["provenance"] = cfg.get("provenance", {})
    app["config"]["budget"] = cfg.get("budget", {})
    app["config"]["auth_cache_ttl"] = cfg.get("auth_cache_ttl",
        auth.DEFAULT_CACHE_TTL)
    app["config"]["auth_max_concurrent_lookups"] = cfg.get(
        "auth_max_concurrent_lookups", auth.DEFAULT_MAX_LOOKUPS)

    # auth_cache_ttl bounds how long a REVOKED key keeps working. Flushing here
    # makes SIGHUP the operator's instant-revocation lever, so a revocation
    # never has to wait out the TTL or require a restart. The rate-limit windows
    # are flushed too so new limits start from a clean slate.
    auth.flush_cache()
    ratelimit.flush_windows()

    app.logger.info("Config reloaded (auth cache + rate-limit windows "
        "flushed). Configured backends: %s",
        " ".join(app["config"]["backends"]) or "none")


async def create_app(cfg):
    config.validate(cfg)

    # client_max_size bounds the request body the proxy accepts. aiohttp's
    # default (1 MiB) would reject audio/PDF uploads with 413, so it is
    # configurable and defaults high enough for transcription and file
    # conversion (matches the whisper microservice's 2 GiB limit).
    app = aiohttp.web.Application(
        client_max_size=cfg.get("client_max_size", 2 * 1024 ** 3),
        # Never inflate request bodies in the HTTP parser; see
        # reject_content_encoding (LP-10).
        handler_args={"auto_decompress": False},
        middlewares=[
            metrics.metrics_middleware,
            assign_request_id,
            add_request_id_header,
            add_cors_headers,
            health.require_db,
            close_db,
            reject_content_encoding,
            limit_request_body,
        ])

    # A new GENERATIVE endpoint must add AI Act provenance marking itself
    # (there is no middleware for it -- see llmproxy/provenance.py):
    # provenance.mark() on the non-streaming branch, provenance.headers() via
    # stream_through(extra_headers=...) on streams.
    routes = [
        # Native decision routes and the OpenAI Decisions frontend.
        aiohttp.web.post("/v1/systemone", decisions.decide),
        aiohttp.web.post(decision_openai.PATH, decision_openai.decide),
        aiohttp.web.post("/v1/chat/completions", chat.chat),
        aiohttp.web.post("/v1/completions", chat.chat),
        aiohttp.web.get("/v1/models", chat.models),
        aiohttp.web.get("/v1/models/{id}", chat.model),
        aiohttp.web.post("/v1/embeddings", embeddings.embeddings),
        aiohttp.web.post("/v1/audio/transcriptions", audio.transcriptions),
        aiohttp.web.post("/v1/audio/speech", speech.speech),
        aiohttp.web.get("/v1/audio/voices", speech.voices),
        aiohttp.web.get("/v1/audio/voices/{id:[A-Za-z0-9]+}", speech.voices),
        aiohttp.web.get("/v1/audio/voices/{id:[A-Za-z0-9]+}/preview", speech.voices),
        aiohttp.web.get("/v1/realtime", realtime.realtime),
        aiohttp.web.post("/v1/files/convert", files.convert),
        # No HEAD: a poll may claim and bill the result, which a HEAD (no
        # body) must not do.
        aiohttp.web.get("/v1/files/convert/{id}", files.conversion,
            allow_head=False),
        aiohttp.web.post("/v1/web/{op:scrape|search|map|crawl}", web.operation),
        # No HEAD: a GET of a completed crawl may bill it (see web.crawl_job).
        aiohttp.web.get("/v1/web/crawl/{id}", web.crawl_job, allow_head=False),
        aiohttp.web.get("/v1/web/crawl/{id}/errors", web.crawl_job,
            allow_head=False),
        aiohttp.web.delete("/v1/web/crawl/{id}", web.crawl_job),
        aiohttp.web.post("/v1/messages", messages.messages),
        aiohttp.web.post("/v1/responses", responses.responses),
        # Readiness: 503 while the database is unreachable (see health.py).
        aiohttp.web.get(health.READYZ_PATH, health.readyz),
        aiohttp.web.get(health.LIVEZ_PATH, health.livez),
    ]

    # Prometheus metrics endpoint.  The series name customers and their live
    # activity (LP-02), so they must not reach API clients.  By default they
    # are served on the API port and the deployment keeps the path off the
    # public ingress; with [metrics] port they are served ONLY on that
    # separate listener instead.  The path defaults to "/metrics"; when
    # disabled the endpoint does not exist at all.
    metrics_cfg = cfg.get("metrics", {})
    metrics_path = metrics_cfg.get("path", "/metrics")
    metrics_enabled = metrics_cfg.get("enabled", True)
    if metrics_enabled and "port" not in metrics_cfg:
        routes.append(aiohttp.web.get(metrics_path, metrics.metrics_handler))

    app.add_routes(routes)

    # aiohttp announces its exact version in every response ("Python/3.12
    # aiohttp/3.10.9"), which tells a scanner which CVEs to try.
    async def hide_server_version(req, res):
        res.headers["Server"] = "llmproxy"
    app.on_response_prepare.append(hide_server_version)

    # The metrics middleware bounds its `path` label to the routes we actually
    # serve; derive that set from the router (not a hand-maintained list) so a
    # newly added endpoint is instrumented automatically and can never drift out
    # of the metric. The middleware uses resource.canonical for dynamic routes
    # (e.g. /v1/models/{id}), never the unbounded client-supplied path.
    app["known_paths"] = frozenset(
        resource.canonical
        for resource in app.router.resources()
    )

    app["config"] = cfg
    app["db_state"] = health.DbState()

    # Checked before waiting for the database: a missing or read-only buffer
    # volume is a deploy error and must fail fast, not after the DB wait.
    if bb_cfg := cfg.get("billing_buffer"):
        buffer = billing_buffer.BillingBuffer(bb_cfg["dir"])
        try:
            buffer.check()
        except OSError as e:
            raise config.ConfigError("billing_buffer.dir %r is not writable: "
                "%s" % (bb_cfg["dir"], e)) from e
        app["billing_buffer"] = buffer

    if metrics_enabled and "port" in metrics_cfg:
        app.cleanup_ctx.append(functools.partial(metrics_listener_ctx,
            host=metrics_cfg.get("host", "0.0.0.0"), port=metrics_cfg["port"],
            path=metrics_path))

    await health.check_db(app)
    app.cleanup_ctx.append(health.monitor_ctx)
    if "billing_buffer" in app and cfg["db"]["uri"].startswith("mongodb://"):
        app.cleanup_ctx.append(billing_buffer.replayer_ctx)

    # Before the sessions below are open: it raises on a broken config.
    await check_backends(app)

    timeout = aiohttp.ClientTimeout(
        connect=app["config"]["timeout_connect"],
        sock_read=app["config"]["timeout_read"],
    )
    # One session for all HTTP backends. A DummyCookieJar: a Set-Cookie from
    # one backend response must never ride along on another client's request.
    app["client"] = aiohttp.ClientSession(timeout=timeout,
        cookie_jar=aiohttp.DummyCookieJar(),
        connector=aiohttp.TCPConnector(limit=cfg.get(
            "backend_max_connections", BACKEND_MAX_CONNECTIONS_DEFAULT)))
    # Realtime WebSockets get their own pool (LP-11): a session holds its
    # connection for as long as the client keeps the socket, and idle
    # sessions of one key used to exhaust the shared 100-connection pool so
    # every other client's HTTP request timed out with 504.
    app["ws_client"] = aiohttp.ClientSession(timeout=timeout,
        cookie_jar=aiohttp.DummyCookieJar(),
        connector=aiohttp.TCPConnector(limit=cfg.get(
            "realtime_max_sessions", realtime.MAX_SESSIONS_DEFAULT)))
    async def client_close(app):
        await app["client"].close()
        await app["ws_client"].close()
    app.on_cleanup.append(client_close)

    # The Mongo client is process-global and its per-request close() is a no-op,
    # so shutdown is the only thing that actually tears the pool down.
    async def db_close(app):
        await shutdown_all()
    app.on_cleanup.append(db_close)

    return app


parser = argparse.ArgumentParser()
parser.add_argument("-c", "--config", type=pathlib.Path)
parser.add_argument("--create-config", action="store_true")


def main():
    args = parser.parse_args()

    try:
        cfg = config.load(args.config, args.create_config)
    except (OSError, config.ConfigError) as e:
        print("Failed loading config:", e, file=sys.stderr)
        sys.exit(1)

    log_fmt = "%(asctime)s %(levelname)s %(message)s"
    logging.basicConfig(format=log_fmt, level=cfg["log_level"])

    loop = asyncio.new_event_loop()

    try:
        app = loop.run_until_complete(create_app(cfg))
    except ImportError as e:
        logging.critical("Failed to import module \"%s\"", e.name)
        sys.exit(1)
    except config.ConfigError as e:
        logging.critical("Invalid config: %s", e)
        sys.exit(1)
    except DatabaseError:
        # check_db already logged why; exit non-zero so the restart is visible.
        sys.exit(1)

    if hasattr(signal, "SIGHUP"):
        loop.add_signal_handler(signal.SIGHUP,
            functools.partial(reload_config, app))

    ssl_ctx = None
    if (cert := app["config"].get("cert")) and (key := app["config"].get("key")):
        ssl_ctx = ssl.create_default_context(ssl.Purpose.CLIENT_AUTH)
        ssl_ctx.load_cert_chain(cert, key)

    aiohttp.web.run_app(
        app=app,
        host=app["config"]["host"],
        port=app["config"]["port"],
        ssl_context=ssl_ctx,
        access_log_format="%a \"%r\" %s %Tfs",
        loop=loop,
        # Billing-critical: on client disconnect the handler MUST run to
        # completion so the backend stream is drained and usage is billed.
        # This is aiohttp's default, pinned explicitly because it is a silent
        # revenue dependency (and aiohttp's own test harness forces it True).
        handler_cancellation=False,
    )
