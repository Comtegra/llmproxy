"""Web search, scrape, map and crawl through a Firecrawl gateway.

The backend is firecrawl-gateway in front of a self-hosted Firecrawl. The
gateway owns what the proxy would otherwise have to store: it keeps crawl jobs
per owner (the proxy sends the API key id as ``X-Owner-Id``, so another key's
job id is a 404) and says what to bill in ``X-Billable-Pages`` and
``X-Billable-Queries`` headers -- for a crawl only on the first pickup of its
completed result. The proxy bills exactly those headers and keeps no state.
"""
import json
import re

import aiohttp.web
import yarl

from . import auth, billing, errors, files, metrics, proxy, urlguard

BACKEND_TYPE = "web"
OWNER_HEADER = "X-Owner-Id"
FRONT_PREFIX = "/v1/web"
BACKEND_PREFIX = "/v2"
JOB_QUERY_PARAMS = ("skip", "limit")
MAX_RESPONSE_BYTES = 64 * 1024 * 1024
JOB_ID_RE = re.compile(
    r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
BILLABLE_HEADERS = (("X-Billable-Pages", "web_page"),
    ("X-Billable-Queries", "web_query"))
METRICS = {"web_page": metrics.WEB_PAGES_TOTAL,
    "web_query": metrics.WEB_QUERIES_TOTAL}


def default_backend(app):
    """The only web backend, or None when there is none or more than one."""
    names = [name for name, cfg in app["config"].get("backends", {}).items()
        if cfg["type"] == BACKEND_TYPE]
    return names[0] if len(names) == 1 else None


def billable_resources(app, b_name, b_cfg, headers):
    resources = {}
    for header, kind in BILLABLE_HEADERS:
        value = headers.get(header)
        if value is None:
            continue
        try:
            quantity = int(value)
        except ValueError:
            app.logger.error("Web backend %s sent an invalid %s: %r",
                b_name, header, value)
            continue
        if quantity > 0:
            resources["%s/%s/%s" % (b_name, b_cfg["device"], kind)] = quantity
    return resources


def front_link(value):
    """Point a gateway job link (url, next) at the proxy's own route."""
    if not isinstance(value, str):
        return value
    url = yarl.URL(value)
    if not url.path.startswith(BACKEND_PREFIX + "/crawl/"):
        return value
    path = FRONT_PREFIX + url.path[len(BACKEND_PREFIX):]
    return str(yarl.URL(path).with_query(url.query))


def response(body, rewrite_links):
    try:
        data = json.loads(body)
    except ValueError:
        raise aiohttp.web.HTTPBadGateway(text="Web backend returned invalid JSON")
    if rewrite_links and isinstance(data, dict):
        for key in ("url", "next"):
            if key in data:
                data[key] = front_link(data[key])
    return aiohttp.web.json_response(data)


async def read_body(f_req, b_name, b_res):
    try:
        return await proxy.read_limited(b_res, MAX_RESPONSE_BYTES)
    except ValueError:
        f_req.app.logger.error(
            "Web backend %s answer exceeds %d bytes: request_id=%s",
            b_name, MAX_RESPONSE_BYTES, f_req["request_id"])
        raise aiohttp.web.HTTPBadGateway(text="Web backend answer too large")


async def bill(f_req, user, b_name, resources):
    if resources:
        await billing.record(f_req, user, resources)
        f_req.app.logger.info("Client used: %s of %s", resources, b_name)
        for product, quantity in resources.items():
            METRICS[product.rsplit("/", 1)[1]].labels(b_name).inc(quantity)


def drop_model(body):
    body.pop("model", None)


def _fetched_urls(body):
    """Yield (param, url) for the URLs Firecrawl fetches or calls: the
    target ``url`` (``urls`` of a batch) and a crawl's ``webhook`` (a URL or
    an object with ``url``). A value of any other type is yielded as it is,
    so check_urls refuses it instead of passing it on unchecked."""
    if body.get("url") is not None:
        yield "url", body["url"]
    urls = body.get("urls")
    if isinstance(urls, list):
        for i, url in enumerate(urls):
            yield "urls[%d]" % i, url
    elif urls is not None:
        yield "urls", urls
    webhook = body.get("webhook")
    if isinstance(webhook, dict):
        if webhook.get("url") is not None:
            yield "webhook.url", webhook["url"]
    elif webhook is not None:
        yield "webhook", webhook


def check_urls(f_req, body):
    """Refuse (400) URLs to internal hosts before Firecrawl fetches them.

    Firecrawl reads a URL without a scheme as http://, so this does too.
    Names that resolve to internal addresses, redirects and links a crawl
    follows are left to the egress policy of the Firecrawl pods (see
    urlguard)."""
    if not urlguard.enabled(f_req.app):
        return
    internal = urlguard.internal_tlds(f_req.app)
    for count, (param, url) in enumerate(_fetched_urls(body), 1):
        if count > urlguard.MAX_URLS:
            raise errors.bad_request(f_req,
                "Too many URLs in the request (at most %d)."
                % urlguard.MAX_URLS, param="urls")
        if not isinstance(url, str):
            raise errors.bad_request(f_req,
                "%r must be a URL string." % param, param=param)
        try:
            urlguard.check_url(url, default_scheme="http",
                internal=internal)
        except urlguard.Refused as e:
            raise urlguard.refuse(f_req, param, e) from None


async def operation(f_req):
    """POST /v1/web/{scrape,search,map,crawl} -> gateway /v2/<op>."""
    app = f_req.app
    user = await auth.require_auth(f_req)
    op = f_req.match_info["op"]

    def transform(body):
        check_urls(f_req, body)
        drop_model(body)

    async with proxy.request(f_req, user=user, backend_type=BACKEND_TYPE,
            path="v2/" + op, default_model=default_backend(app),
            body_transform=transform,
            backend_headers={OWNER_HEADER: str(user["id"])}) as (
                b_res, b_name, b_cfg):
        await proxy.check_response(app, b_name, b_res,
            request_id=f_req["request_id"], max_bytes=MAX_RESPONSE_BYTES)
        body = await read_body(f_req, b_name, b_res)
        resources = billable_resources(app, b_name, b_cfg, b_res.headers)

    res = response(body, rewrite_links=(op == "crawl"))
    await bill(f_req, user, b_name, resources)
    return res


async def crawl_job(f_req):
    """GET/DELETE /v1/web/crawl/{id}, GET /v1/web/crawl/{id}/errors.

    Only the API key that started the crawl reaches it (the gateway answers
    404 to any other owner). A GET of a completed crawl may carry the
    billing claim, so these routes have no HEAD.
    """
    app = f_req.app
    user = await auth.require_auth(f_req)
    job_id = f_req.match_info["id"]
    b_name = default_backend(app)
    if b_name is None or not JOB_ID_RE.fullmatch(job_id):
        raise errors.json_error(f_req, aiohttp.web.HTTPNotFound,
            "Crawl job not found.", openai_type="invalid_request_error",
            anthropic_type="not_found_error", code="not_found")
    b_cfg = app["config"]["backends"][b_name]

    path = "v2/crawl/" + job_id
    if f_req.path.endswith("/errors"):
        path += "/errors"
    query = {k: f_req.query[k] for k in JOB_QUERY_PARAMS if k in f_req.query}
    b_url = (yarl.URL(b_cfg["url"]) / path).with_query(query)
    b_hdrs = {"Authorization": "Bearer %s" % b_cfg["token"],
        OWNER_HEADER: str(user["id"])}
    ssl = None if b_cfg.get("verify_ssl", True) else False
    timeout = aiohttp.ClientTimeout(
        connect=app["config"]["timeout_connect"],
        sock_read=app["config"]["timeout_read"])

    with files.poll_slot(f_req, user, b_name):
        with proxy.backend_errors(f_req, b_name) as b_start:
            async with app["client"].request(f_req.method, b_url,
                    headers=b_hdrs, ssl=ssl, timeout=timeout) as b_res:
                proxy.observe_backend_response(b_name, b_res, b_start)
                await proxy.check_response(app, b_name, b_res,
                    request_id=f_req["request_id"],
                    max_bytes=MAX_RESPONSE_BYTES)
                body = await read_body(f_req, b_name, b_res)
                resources = billable_resources(app, b_name, b_cfg,
                    b_res.headers) if f_req.method == "GET" else {}

    res = response(body, rewrite_links=True)
    await bill(f_req, user, b_name, resources)
    return res
