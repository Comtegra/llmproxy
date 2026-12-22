"""Text-to-speech (POST /v1/audio/speech, OpenAI Audio Speech shape) and the
voices (GET /v1/audio/voices, /{id} and /{id}/preview, no API key: they cost
nothing and let documentation list the voices and play their samples).

Billed per character of the client's ``input`` as one ONEOFF event
``{backend}/{device}/speak``, recorded once the backend answers 200: the
backend sends its headers only after the whole synthesis, so the work is done
by then and a client that stops reading the audio is still billed. Each
write to the client must finish within ``timeout_read``, else the connection
is dropped (streaming.write_in_time), so such a client cannot keep the
backend connection and its slot.
"""
import json
import re

import aiohttp.web
import yarl

from . import auth, billing, errors, metrics, provenance, proxy, streaming

BACKEND_TYPE = "speech"
MAX_INPUT_CHARS = 4096
FORMATS = ("wav", "flac", "ogg")
DEFAULT_FORMAT = "wav"
CHUNK_BYTES = 64 * 1024
MAX_VOICES_BYTES = 8 * 1024 * 1024
FRONT_VOICES = "/v1/audio/voices"
BACKEND_VOICES = "/v1/voices"
PREVIEW_QUERY = ("lang", "format")
# A language tag (en, pl, pt-BR): what a sample is cached under, so an open
# route cannot make the backend synthesize one per arbitrary string.
PREVIEW_LANG = re.compile(r"[A-Za-z]{2,3}(-[A-Za-z0-9]{2,8})?")
# Voice requests in flight at once, all clients together (top-level option
# voices_max_in_flight, 0: no limit). The routes are open and each buffers
# up to MAX_VOICES_BYTES.
MAX_VOICES_IN_FLIGHT_DEFAULT = 16


def default_backend(app):
    """The only speech backend, or None when there is none or more than one."""
    names = [name for name, cfg in app["config"].get("backends", {}).items()
        if cfg["type"] == BACKEND_TYPE]
    return names[0] if len(names) == 1 else None


def validate(f_req, body):
    """Check ``body`` in place before it reaches the backend; return its input."""
    text = body.get("input")
    if not isinstance(text, str) or not text.strip():
        raise errors.bad_request(f_req,
            "'input' must be a non-empty string.", param="input")
    if len(text) > MAX_INPUT_CHARS:
        raise errors.bad_request(f_req,
            "'input' is %d characters long; the limit is %d." %
                (len(text), MAX_INPUT_CHARS), param="input")
    fmt = body.setdefault("response_format", DEFAULT_FORMAT)
    if fmt not in FORMATS:
        raise errors.bad_request(f_req,
            "Unsupported response_format %r; use one of: %s." %
                (fmt, ", ".join(FORMATS)), param="response_format")
    return text


async def speech(f_req):
    app = f_req.app
    user = await auth.require_auth(f_req)
    checked = {}

    def check(body):
        checked["input"] = validate(f_req, body)

    async with proxy.request(f_req, user=user, backend_type=BACKEND_TYPE,
            default_model=default_backend(app), body_transform=check) as (
                b_res, b_name, b_cfg):
        await proxy.check_response(app, b_name, b_res,
            request_id=f_req["request_id"])

        chars = len(checked["input"])
        await billing.record(f_req, user, {
            "%s/%s/speak" % (b_name, b_cfg["device"]): chars,
        })
        app.logger.info("Client used: %d characters of %s", chars, b_name)
        metrics.SPEECH_CHARACTERS_TOTAL.labels(b_name).inc(chars)

        f_res = aiohttp.web.StreamResponse(headers={
            "Content-Type": b_res.headers.get("Content-Type",
                "application/octet-stream"),
            **provenance.headers(app["config"]),
        })
        streaming.set_prepared_headers(f_req, f_res)
        # Billed already: the audio is synthesized before the 200.
        if await _write(f_req, f_res.prepare(f_req)):
            async for chunk in b_res.content.iter_chunked(CHUNK_BYTES):
                if not await _write(f_req, f_res.write(chunk)):
                    break
            else:
                await _write(f_req, f_res.write_eof())
        return f_res


async def _write(f_req, aw):
    """Write to the client; False once it is gone or stopped reading.

    Only around the writes: a backend error while reading the audio is an
    OSError too and must keep its own handling (proxy.backend_errors).
    """
    try:
        await streaming.write_in_time(f_req, aw)
    except OSError as e:
        f_req.app.logger.info("Client disconnected: %s", e)
        return False
    return True


def front_voice(voice):
    """Point a backend preview_url at the proxy's own route."""
    url = voice.get("preview_url") if isinstance(voice, dict) else None
    if isinstance(url, str) and url.startswith(BACKEND_VOICES + "/"):
        voice["preview_url"] = FRONT_VOICES + url[len(BACKEND_VOICES):]
    return voice


async def voices(f_req):
    """GET /v1/audio/voices[/{id}[/preview]] -> backend /v1/voices[...].

    No API key: the list, a voice and its cached sample cost nothing.
    """
    app = f_req.app
    b_name = default_backend(app)
    if b_name is None:
        raise errors.json_error(f_req, aiohttp.web.HTTPNotFound,
            "No speech model is configured.", openai_type="invalid_request_error",
            anthropic_type="not_found_error", code="model_not_found")
    b_cfg = app["config"]["backends"][b_name]
    path = BACKEND_VOICES + f_req.path[len(FRONT_VOICES):]
    query = {k: f_req.query[k] for k in PREVIEW_QUERY if k in f_req.query}
    if "format" in query and query["format"] not in FORMATS:
        raise errors.bad_request(f_req, "Unsupported format %r; use one of: "
            "%s." % (query["format"], ", ".join(FORMATS)), param="format")
    if "lang" in query and not PREVIEW_LANG.fullmatch(query["lang"]):
        raise errors.bad_request(f_req,
            "'lang' must be a language code such as 'en'.", param="lang")

    limit = app["config"].get("voices_max_in_flight",
        MAX_VOICES_IN_FLIGHT_DEFAULT)
    if limit and app.get("voices_in_flight", 0) >= limit:
        raise errors.json_error(f_req, aiohttp.web.HTTPServiceUnavailable,
            "Too many voice requests in progress, try again later.",
            openai_type="server_error", anthropic_type="overloaded_error",
            headers={"Retry-After": "1"})
    app["voices_in_flight"] = app.get("voices_in_flight", 0) + 1
    try:
        return await _voices(f_req, b_name, b_cfg, path, query)
    finally:
        app["voices_in_flight"] -= 1


async def _voices(f_req, b_name, b_cfg, path, query):
    app = f_req.app
    b_url = (yarl.URL(b_cfg["url"]) / path.lstrip("/")).with_query(query)
    ssl = None if b_cfg.get("verify_ssl", True) else False
    timeout = aiohttp.ClientTimeout(connect=app["config"]["timeout_connect"],
        sock_read=b_cfg.get("timeout", app["config"]["timeout_read"]))
    with proxy.backend_errors(f_req, b_name) as b_start:
        async with app["client"].get(b_url,
                headers={"Authorization": "Bearer %s" % b_cfg["token"]},
                ssl=ssl, timeout=timeout) as b_res:
            proxy.observe_backend_response(b_name, b_res, b_start)
            await proxy.check_response(app, b_name, b_res,
                request_id=f_req["request_id"], max_bytes=MAX_VOICES_BYTES)
            try:
                body = await proxy.read_limited(b_res, MAX_VOICES_BYTES)
            except ValueError:
                raise aiohttp.web.HTTPBadGateway(text="Voice answer too large")
            content_type = b_res.headers.get("Content-Type", "application/octet-stream")
    if f_req.path.endswith("/preview"):
        return aiohttp.web.Response(body=body, headers={"Content-Type": content_type,
            "Cache-Control": "public, max-age=86400"})
    try:
        data = json.loads(body)
    except ValueError:
        raise aiohttp.web.HTTPBadGateway(text="Speech backend returned invalid JSON")
    if isinstance(data, dict) and isinstance(data.get("voices"), list):
        data["voices"] = [front_voice(v) for v in data["voices"]]
    else:
        front_voice(data)
    return aiohttp.web.json_response(data)
