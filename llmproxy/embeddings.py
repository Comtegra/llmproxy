import decimal
import json

import aiohttp

from . import auth, billing, errors, metrics, proxy


def _is_empty(value):
    return value is None or value == "" or value == []


def require_input(f_req, body):
    inputs = body.get("input")
    if inputs is None:
        raise errors.bad_request(f_req,
            "Missing required parameter: 'input'.", param="input")
    if _is_empty(inputs) or (isinstance(inputs, list)
            and any(_is_empty(item) for item in inputs)):
        raise errors.bad_request(f_req,
            "'input' must not be empty.", param="input")


# Frontend related variables are prefixed with f_.
# Backend related variables are prefixed with b_.
async def embeddings(f_req):
    app = f_req.app

    user = await auth.require_auth(f_req)

    async with proxy.request(f_req, user=user, backend_type="embedding",
            body_transform=lambda body: require_input(f_req, body)) as (
                b_res, b_name, b_cfg):
        app.logger.debug("Backend request completed")

        await proxy.check_response(app, b_name, b_res,
            request_id=f_req["request_id"])

        body = await b_res.content.read()
        data = json.loads(body, parse_float=decimal.Decimal)
        f_hdrs = {"Content-Type":
            b_res.headers.get("Content-Type", "application/octet-stream")}
        f_res = aiohttp.web.Response(body=body, headers=f_hdrs)
        usage = data["usage"]

        await billing.record(f_req, user, {
            "%s/%s/embedding" % (b_name, b_cfg["device"]):
                usage["prompt_tokens"],
        })

        app.logger.info("Client used: P:%d C:%d tokens of %s",
            usage["prompt_tokens"], 0, b_name)

        metrics.TOKENS_TOTAL.labels(b_name, "embedding").inc(
            usage["prompt_tokens"])

        return f_res
