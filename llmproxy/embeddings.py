import aiohttp

from . import auth, billing, metrics, proxy, urlguard


# Frontend related variables are prefixed with f_.
# Backend related variables are prefixed with b_.
async def embeddings(f_req):
    app = f_req.app

    user = await auth.require_auth(f_req)

    # Multimodal embedding models (vLLM) take chat-style `messages` with
    # image URLs, which the backend downloads: same check as chat.
    async with proxy.request(f_req, urlguard.media_transform(f_req),
            user=user, backend_type="embedding") as (b_res, b_name, b_cfg):
        app.logger.debug("Backend request completed")

        await proxy.check_response(app, b_name, b_res,
            request_id=f_req["request_id"])

        body = await proxy.read_body(f_req, b_name, b_res)
        # Forwarded as the backend sent it: only usage is read.
        usage = proxy.reply_usage(body)
        f_hdrs = {"Content-Type":
            b_res.headers.get("Content-Type", "application/octet-stream")}
        f_res = aiohttp.web.Response(body=body, headers=f_hdrs)

        await billing.record(f_req, user, {
            "%s/%s/embedding" % (b_name, b_cfg["device"]):
                usage["prompt_tokens"],
        })

        app.logger.info("Client used: P:%d C:%d tokens of %s",
            usage["prompt_tokens"], 0, b_name)

        metrics.TOKENS_TOTAL.labels(b_name, "embedding").inc(
            usage["prompt_tokens"])

        return f_res
