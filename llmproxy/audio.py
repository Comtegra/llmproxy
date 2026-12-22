import decimal
import json
import math

import aiohttp

from . import auth, billing, metrics, provenance, proxy


def force_verbose(body):
    if body.get("response_format") not in (None, "json", "verbose_json"):
        raise aiohttp.web.HTTPUnprocessableEntity(
            text="response_format must be one of: json, verbose_json")
    body["response_format"] = "verbose_json"
    # Billing reads `duration` from one JSON body; a backend asked to stream
    # (SSE) does the work and then fails to bill. Streaming is not offered.
    body.popall("stream", None)


# Frontend related variables are prefixed with f_.
# Backend related variables are prefixed with b_.
async def transcriptions(f_req):
    app = f_req.app

    user = await auth.require_auth(f_req)

    async with proxy.request(f_req, force_verbose, user=user,
            backend_type="transcription") as (b_res, b_name, b_cfg):
        app.logger.debug("Backend request completed")

        await proxy.check_response(app, b_name, b_res,
            request_id=f_req["request_id"])

        body = await proxy.read_body(f_req, b_name, b_res)
        data = json.loads(body, parse_float=decimal.Decimal)

        # Duration (seconds) is the only billable quantity for transcription. If
        # the backend omits it or reports <= 0 we cannot bill, so fail loud with
        # a 502 + log instead of a 500-after-response with the request unbilled.
        duration = data.get("duration")
        if (not isinstance(duration, (int, float, decimal.Decimal))
                or isinstance(duration, bool)
                or not math.isfinite(duration)
                or duration <= 0):
            app.logger.error(
                "Transcription backend %s returned no billable duration: "
                "request_id=%s", b_name, f_req["request_id"])
            raise aiohttp.web.HTTPBadGateway(
                text="Transcription backend returned no duration")

        f_hdrs = {"Content-Type":
            b_res.headers.get("Content-Type", "application/octet-stream")}
        # Header-only marking: a transcript's semantics come from the input
        # audio (the Art. 50(2) no-substantial-alteration carve-out), so the
        # verbose_json body is forwarded byte-for-byte, segment floats intact.
        f_hdrs.update(provenance.headers(app["config"]))
        f_res = aiohttp.web.Response(body=body, headers=f_hdrs)

        await billing.record(f_req, user, {
            "%s/%s/transcription" % (b_name, b_cfg["device"]): duration,
        })

        app.logger.info("Client used: %d s of %s", duration, b_name)

        metrics.AUDIO_SECONDS_TOTAL.labels(b_name).inc(float(duration))

        return f_res
