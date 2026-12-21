from llmproxy import config

from .test_proxy import LLMProxyAppTestCase, _parse_metrics
from . import mockbackend

AUTH = {"Authorization": "Bearer mytoken"}
JOB = mockbackend.WEB_JOB


class TestWeb(LLMProxyAppTestCase):
    async def get_application(self):
        app = await super().get_application()
        url = "http://%s:%d" % (self.backend.host, self.backend.port)
        app["config"]["backends"]["myweb"] = {
            "url": url, "token": "webtoken", "device": "cpu", "type": "web"}
        return app

    def web_calls(self):
        return self.backend.app["web_calls"]

    @staticmethod
    async def payload(res):
        if res.content_type == "application/json":
            return await res.json()
        return await res.text()

    async def post(self, op, body, headers=AUTH):
        async with self.client.post("/v1/web/" + op, json=body,
                headers=headers) as res:
            return res.status, await self.payload(res)

    async def get(self, path, headers=AUTH):
        async with self.client.get(path, headers=headers) as res:
            return res.status, await self.payload(res)

    async def test_scrape_bills_the_page_and_sends_owner_and_token(self):
        status, data = await self.post("scrape",
            {"url": "https://a.example.com", "model": "myweb"})
        self.assertEqual(status, 200)
        self.assertEqual(data["data"]["markdown"], "# page")
        method, path, body, headers = self.web_calls()[-1]
        self.assertEqual(path, "/v2/scrape")
        self.assertNotIn("model", body)
        self.assertEqual(headers["X-Owner-Id"], "myuser")
        self.assertEqual(headers["Authorization"], "Bearer webtoken")
        self.assertListEqual(await self.get_events(), [
            {"product": "myweb/cpu/web_page", "quantity": 1}])

    async def test_search_bills_query_and_scraped_pages(self):
        status, _ = await self.post("search", {"query": "x"})
        self.assertEqual(status, 200)
        events = sorted(await self.get_events(), key=lambda e: e["product"])
        self.assertListEqual(events, [
            {"product": "myweb/cpu/web_page", "quantity": 2},
            {"product": "myweb/cpu/web_query", "quantity": 1}])

    async def metric(self, name):
        async with self.metrics_get() as res:
            parsed = _parse_metrics(await res.text())
        for line in parsed.get(name, []):
            if 'model="myweb"' in line:
                return float(line.rsplit(" ", 1)[1])
        return 0.0

    async def test_billed_units_are_counted_in_metrics(self):
        pages = await self.metric("llmproxy_web_pages_total")
        queries = await self.metric("llmproxy_web_queries_total")
        await self.post("search", {"query": "x"})
        await self.post("scrape", {"url": "https://a.example.com"})
        self.assertEqual(await self.metric("llmproxy_web_pages_total") - pages, 3)
        self.assertEqual(await self.metric("llmproxy_web_queries_total") - queries, 1)

    async def test_map_bills_a_query(self):
        status, _ = await self.post("map", {"url": "https://a.example.com"})
        self.assertEqual(status, 200)
        self.assertListEqual(await self.get_events(), [
            {"product": "myweb/cpu/web_query", "quantity": 1}])

    async def test_client_cannot_choose_the_owner(self):
        await self.post("scrape", {"url": "https://a.example.com"},
            headers={**AUTH, "X-Owner-Id": "someone-else"})
        self.assertEqual(self.web_calls()[-1][3]["X-Owner-Id"], "myuser")

    async def test_requires_auth_and_reaches_no_backend(self):
        status, _ = await self.post("scrape", {"url": "https://a.example.com"},
            headers={})
        self.assertEqual(status, 401)
        status, _ = await self.get("/v1/web/crawl/" + JOB, headers={})
        self.assertEqual(status, 401)
        self.assertEqual(self.web_calls(), [])

    async def test_unknown_operation_is_not_routed(self):
        async with self.client.post("/v1/web/batch/scrape", json={},
                headers=AUTH) as res:
            self.assertEqual(res.status, 404)
        self.assertEqual(self.web_calls(), [])

    async def test_backend_client_error_is_forwarded_unbilled(self):
        self.backend.app["web_control"]["status"] = 400
        status, data = await self.post("scrape", {"url": "https://a.example.com"})
        self.assertEqual(status, 400)
        self.assertEqual(data["error"], "boom")
        self.assertListEqual(await self.get_events(), [])

    async def test_internal_urls_never_reach_the_gateway(self):
        cases = [
            ("scrape", {"url": "http://169.254.169.254/latest/meta-data/"},
                "url"),
            ("scrape", {"url": "localhost:8080"}, "url"),
            ("map", {"url": "http://0x7f.1/"}, "url"),
            ("crawl", {"url": "https://api.default.svc.cluster.local"}, "url"),
            ("crawl", {"url": "https://a.example.com",
                "webhook": "http://10.0.0.1/hook"}, "webhook"),
            ("crawl", {"url": "https://a.example.com",
                "webhook": {"url": "http://[::ffff:127.0.0.1]/"}},
                "webhook.url"),
            ("scrape", {"url": "file:///etc/passwd"}, "url"),
        ]
        for op, body, param in cases:
            with self.subTest(op=op, body=body):
                status, data = await self.post(op, body)
                self.assertEqual(status, 400)
                self.assertEqual(data["error"]["type"],
                    "invalid_request_error")
                self.assertEqual(data["error"]["param"], param)
        self.assertEqual(self.web_calls(), [])
        self.assertListEqual(await self.get_events(), [])

    async def test_non_string_urls_are_refused(self):
        # The guard only reads strings; any other shape must not slip past it.
        cases = [
            ("scrape", {"url": {"url": "http://10.0.0.1/"}}, "url"),
            ("scrape", {"url": ["http://10.0.0.1/"]}, "url"),
            ("scrape", {"url": 2130706433}, "url"),
            ("scrape", {"urls": [{"url": "http://10.0.0.1/"}]}, "urls[0]"),
            ("scrape", {"urls": "http://10.0.0.1/"}, "urls"),
            ("crawl", {"url": "https://a.example.com",
                "webhook": {"url": ["http://10.0.0.1/"]}}, "webhook.url"),
            ("crawl", {"url": "https://a.example.com",
                "webhook": ["http://10.0.0.1/"]}, "webhook"),
        ]
        for op, body, param in cases:
            with self.subTest(op=op, body=body):
                status, data = await self.post(op, body)
                self.assertEqual(status, 400)
                self.assertEqual(data["error"]["type"],
                    "invalid_request_error")
                self.assertEqual(data["error"]["param"], param)
        self.assertEqual(self.web_calls(), [])
        self.assertListEqual(await self.get_events(), [])

    async def test_public_urls_and_webhooks_pass(self):
        status, _ = await self.post("crawl", {"url": "a.example.com/docs",
            "webhook": {"url": "https://hooks.example.org/x"}})
        self.assertEqual(status, 200)
        self.assertEqual(self.web_calls()[-1][2]["url"], "a.example.com/docs")

    async def test_internal_url_check_can_be_turned_off(self):
        self.app["config"]["security"] = {"block_internal_urls": False}
        status, _ = await self.post("scrape", {"url": "http://localhost/"})
        self.assertEqual(status, 200)

    async def test_backend_server_error_is_502_unbilled(self):
        self.backend.app["web_control"]["status"] = 500
        status, _ = await self.post("scrape", {"url": "https://a.example.com"})
        self.assertEqual(status, 502)
        self.assertListEqual(await self.get_events(), [])

    async def test_invalid_billing_header_bills_nothing(self):
        self.backend.app["web_control"]["pages"] = "many"
        status, _ = await self.post("scrape", {"url": "https://a.example.com"})
        self.assertEqual(status, 200)
        self.assertListEqual(await self.get_events(), [])

    async def test_crawl_links_point_at_the_proxy(self):
        status, data = await self.post("crawl", {"url": "https://a.example.com"})
        self.assertEqual(status, 200)
        self.assertEqual(data["id"], JOB)
        self.assertEqual(data["url"], "/v1/web/crawl/" + JOB)
        status, data = await self.get("/v1/web/crawl/" + JOB)
        self.assertEqual(data["next"], "/v1/web/crawl/%s?skip=1" % JOB)
        self.assertListEqual(await self.get_events(), [])

    async def test_completed_crawl_is_billed_on_first_pickup_only(self):
        await self.post("crawl", {"url": "https://a.example.com"})
        self.backend.app["web_jobs"][JOB]["status"] = "completed"
        status, data = await self.get("/v1/web/crawl/" + JOB + "?skip=0&foo=1")
        self.assertEqual(status, 200)
        self.assertEqual(self.web_calls()[-1][1], "/v2/crawl/%s?skip=0" % JOB)
        status, _ = await self.get("/v1/web/crawl/" + JOB)
        status, _ = await self.get("/v1/web/crawl/" + JOB + "/errors")
        self.assertEqual(status, 200)
        self.assertListEqual(await self.get_events(), [
            {"product": "myweb/cpu/web_page", "quantity": 3}])

    async def test_other_key_cannot_read_or_cancel_a_crawl(self):
        await self.post("crawl", {"url": "https://a.example.com"})
        self.backend.app["web_jobs"][JOB]["status"] = "completed"
        await self.insert_key("othertoken", "otheruser")
        other = {"Authorization": "Bearer othertoken"}
        status, _ = await self.get("/v1/web/crawl/" + JOB, headers=other)
        self.assertEqual(status, 404)
        async with self.client.delete("/v1/web/crawl/" + JOB,
                headers=other) as res:
            self.assertEqual(res.status, 404)
        self.assertListEqual(await self.get_events(), [])
        async with self.client.delete("/v1/web/crawl/" + JOB,
                headers=AUTH) as res:
            self.assertEqual(res.status, 200)

    async def test_malformed_job_id_never_reaches_backend(self):
        status, _ = await self.get("/v1/web/crawl/..%2Fscrape")
        self.assertEqual(status, 404)
        self.assertEqual(self.web_calls(), [])

    async def test_head_is_not_allowed_on_job_routes(self):
        async with self.client.head("/v1/web/crawl/" + JOB,
                headers=AUTH) as res:
            self.assertEqual(res.status, 405)


class TestWebConfig(LLMProxyAppTestCase):
    def test_web_backend_needs_token_and_device(self):
        for missing in ("token", "device"):
            backend = {"url": "http://x", "token": "t", "device": "cpu",
                "type": "web"}
            del backend[missing]
            with self.subTest(missing=missing):
                with self.assertRaises(config.ConfigError):
                    config.validate({"backends": {"w": backend}})
