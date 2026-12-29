"""Tests for llmproxy.urlguard: client URLs to internal hosts are refused."""

import time
import tracemalloc
import unittest

from llmproxy import config, urlguard

from .test_proxy import LLMProxyAppTestCase


class TestCheckUrl(unittest.TestCase):
    PUBLIC = (
        "https://example.com/a?b=c#d",
        "http://example.com:8080/",
        "HTTPS://Example.COM",
        "https://user:pw@example.com/",
        "https://8.8.8.8/",
        "https://[2606:4700:4700::1111]/",
        "https://[::ffff:8.8.8.8]/",
        "https://bücher.de/",
        "https://a.example.com.",
        "https://xn--e1afmkfd.xn--p1ai/", "https://пример.рф/",
        "https://api.example.dev/",
    )
    INTERNAL = (
        "http://127.0.0.1/", "http://127.1/", "http://2130706433/",
        "http://0x7f.0.0.1/", "http://0x7f000001/", "http://017700000001/",
        "http://0177.0.0.1/", "http://0/", "http://0.0.0.0/",
        "http://10.1.2.3/", "http://172.16.0.1/", "http://192.168.1.1/",
        "http://100.64.0.1/", "http://169.254.169.254/latest/meta-data/",
        "http://224.0.0.1/", "http://255.255.255.255/", "http://240.0.0.1/",
        "http://198.18.0.1/",
        "http://[::1]/", "http://[::]/", "http://[::ffff:127.0.0.1]/",
        "http://[::ffff:7f00:1]/", "http://[fe80::1%25eth0]/",
        "http://[fd00::1]/", "http://[ff02::1]/", "http://[64:ff9b::a00:1]/",
        "http://[2002:7f00:1::]/",
        "http://localhost/", "http://LOCALHOST:8080/", "http://localhost./",
        "http://foo.localhost/", "http://printer.local/",
        "http://metadata.google.internal/", "http://api.default.svc/",
        "http://api.default.svc.cluster.local/", "http://llmproxy/",
        "http://%31%32%37.0.0.1/", "http://１２７.０.０.１/",
        "http://127。0。0。1/",
        # Node reads a backslash as a slash, urllib does not: both readings
        # are checked.
        "http://127.0.0.1\\@example.com/", "http://example.com\\@127.0.0.1/",
        "http://example.com@127.0.0.1/", "http:/\\127.0.0.1/",
        " \thttp://127.0.0.1/", "http://127.0.0.1\n/",
        "http://1.2.3.4.5/", "http://256.0.0.1/", "http://1.2.3.09/",
        "http://ex ample.com/", "http:///", "http://[::1/",
        # UTS 46 drops these, so the fetcher connects to the IP address.
        "http://127.0.0.\u00ad1/", "http://169.254.169.\u200b254/",
        "http://127.0.0.1\u200d/",
        # Kubernetes short names the pods' DNS search list completes.
        "http://kubernetes.default/", "http://kubernetes.default:443/api",
        "http://mongo.cgc/", "http://llmproxy.cgc-system:9090/metrics",
        "http://a.b.notatld/",
    )
    BAD_SCHEMES = ("file:///etc/passwd", "ftp://example.com/",
        "gopher://example.com/", "javascript:alert(1)", "example.com",
        "data:image/png;base64,AAAA")

    def test_public_urls_pass(self):
        for url in self.PUBLIC:
            with self.subTest(url=url):
                urlguard.check_url(url)

    def test_internal_hosts_refused(self):
        for url in self.INTERNAL:
            with self.subTest(url=url):
                with self.assertRaises(urlguard.Refused):
                    urlguard.check_url(url)

    def test_other_schemes_refused(self):
        for url in self.BAD_SCHEMES:
            with self.subTest(url=url):
                with self.assertRaises(urlguard.Refused):
                    urlguard.check_url(url)

    def test_default_scheme(self):
        urlguard.check_url("example.com/x", default_scheme="http")
        for url in ("localhost:8080", "127.0.0.1", "10.0.0.1/x",
                "//127.0.0.1/"):
            with self.subTest(url=url):
                with self.assertRaises(urlguard.Refused):
                    urlguard.check_url(url, default_scheme="http")

    def test_data_urls_only_when_allowed(self):
        urlguard.check_url("data:image/png;base64,AAAA", allow_data=True)
        urlguard.check_url("DATA:audio/wav;base64,AAAA", allow_data=True)


class TestLongHosts(unittest.TestCase):
    """idna 3.11 (Alpine 3.23) takes time quadratic in the length of a
    non-ASCII label; a long host must be refused before it gets there (run
    this in the image the Dockerfile builds: newer idna is fast anyway)."""

    def assert_refused_fast(self, url):
        start = time.monotonic()
        with self.assertRaises(urlguard.Refused):
            urlguard.check_url(url)
        self.assertLess(time.monotonic() - start, 0.1)

    def test_long_non_ascii_label_is_refused_fast(self):
        label = "".join(chr(0x4e00 + i) for i in range(5000))
        self.assert_refused_fast("http://example." + label + "/")
        self.assert_refused_fast("http://" + label + "/")
        self.assert_refused_fast("http://a." + "é" * 1000 + "/")

    def test_long_hosts_are_refused(self):
        for host in ("a" * 64 + "." + "b" * 64, "a." * 130 + "com",
                "x" * 2000, "%61" * 2000 + ".com", "a." + "é" * 64):
            with self.subTest(host=host[:20]):
                self.assert_refused_fast("http://%s/" % host)

    def test_normal_idn_hosts_pass(self):
        for url in ("https://bücher.de/", "https://пример.рф/",
                "https://例え.テスト.jp/", "https://" + "a" * 63 + ".com/",
                "https://" + "a." * 120 + "com/"):
            with self.subTest(url=url):
                urlguard.check_url(url)


class TestMediaUrlPaths(unittest.TestCase):
    def test_long_field_names_cost_no_memory_per_element(self):
        # One 20 000-character field name over 6500 empty elements: when
        # every element carried its own copy of the path, this took about
        # 1 GB.
        body = {"messages": [{"k" * 20000: [{} for _ in range(6500)]}]}
        tracemalloc.start()
        try:
            self.assertEqual(list(urlguard._media_urls(body)), [])
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        self.assertLess(peak, 10 * 1024 * 1024)

    def test_param_is_cut(self):
        path = (((((None, "messages"), 0), "k" * 20000), 3), "image_url")
        param = urlguard._param(path)
        self.assertLessEqual(len(param), 210)
        self.assertTrue(param.startswith("messages[0]." + "k" * 64 + "..."))
        self.assertEqual(urlguard._param(((None, "input"), 2)), "input[2]")


class TestSecurityConfig(unittest.TestCase):
    def test_block_internal_urls_must_be_bool(self):
        config.validate({"security": {"block_internal_urls": False}})
        for security in ({"block_internal_urls": "no"},
                {"block_internal_urls": 0}, {"other": True}, True):
            with self.subTest(security=security):
                with self.assertRaises(config.ConfigError):
                    config.validate({"security": security})


    def test_internal_tlds(self):
        cfg = {"security": {"internal_tlds": ["Prod", "dev"]}}
        config.validate(cfg)
        self.assertEqual(cfg["security"]["internal_tlds"], ["prod", "dev"])
        for names in ("prod", ["a.b"], [""], [1]):
            with self.subTest(names=names):
                with self.assertRaises(config.ConfigError):
                    config.validate({"security": {"internal_tlds": names}})


class TestInternalTlds(unittest.TestCase):
    def test_listed_tlds_are_refused(self):
        # A namespace named like a public TLD: the short name passes the
        # TLD rule, so it has to be listed.
        urlguard.check_url("http://api.prod/")
        internal = frozenset({"prod"})
        for url in ("http://api.prod/", "http://api.PROD:80/x",
                "http://api.prod./", "api.prod/x"):
            with self.subTest(url=url):
                with self.assertRaises(urlguard.Refused):
                    urlguard.check_url(url, default_scheme="http",
                        internal=internal)
        urlguard.check_url("https://example.com/", internal=internal)


class TestMediaUrls(LLMProxyAppTestCase):
    """Chat-type endpoints refuse media URLs the backend would fetch from an
    internal host (vLLM downloads image_url/audio_url/video_url)."""

    AUTH = {"Authorization": "Bearer mytoken"}
    BAD = "http://169.254.169.254/latest/meta-data/"

    async def post(self, path, body):
        async with self.client.post(path, json=body,
                headers=self.AUTH) as res:
            return res.status, await res.json()

    def chat(self, part):
        return {"model": "mymodel", "messages": [{"role": "user",
            "content": [{"type": "text", "text": "what is it?"}, part]}]}

    async def test_internal_media_urls_never_reach_the_backend(self):
        cases = [
            ("/v1/chat/completions", self.chat({"type": "image_url",
                "image_url": {"url": self.BAD}}),
                "messages[0].content[1].image_url.url"),
            ("/v1/chat/completions", self.chat({"type": "audio_url",
                "audio_url": {"url": "http://localhost:8000/a.wav"}}),
                "messages[0].content[1].audio_url.url"),
            ("/v1/chat/completions", self.chat({"type": "video_url",
                "video_url": {"url": "http://[::1]/v.mp4"}}),
                "messages[0].content[1].video_url.url"),
            ("/v1/chat/completions", self.chat({"type": "image_url",
                "image_url": "file:///etc/passwd"}),
                "messages[0].content[1].image_url"),
            ("/v1/responses", {"model": "mymodel", "input": [{"role": "user",
                "content": [{"type": "input_image", "image_url": self.BAD}]}]},
                "input[0].content[0].image_url"),
            ("/v1/responses", {"model": "mymodel", "input": [{"role": "user",
                "content": [{"type": "input_file",
                    "file_url": "http://10.0.0.1/x.pdf"}]}]},
                "input[0].content[0].file_url"),
            ("/v1/messages", {"model": "mymodel", "max_tokens": 10,
                "messages": [{"role": "user", "content": [{"type": "image",
                    "source": {"type": "url", "url": self.BAD}}]}]}, None),
            ("/v1/messages", {"model": "mymodel", "max_tokens": 10,
                "messages": [{"role": "user", "content": [{
                    "type": "tool_result", "tool_use_id": "t", "content": [{
                        "type": "image", "source": {"type": "url",
                            "url": "http://api.default.svc/"}}]}]}]}, None),
        ]
        for path, body, param in cases:
            with self.subTest(path=path, param=param):
                status, data = await self.post(path, body)
                self.assertEqual(status, 400)
                if path == "/v1/messages":
                    self.assertEqual(data["type"], "error")
                    self.assertEqual(data["error"]["type"],
                        "invalid_request_error")
                else:
                    self.assertEqual(data["error"]["param"], param)
        self.assertNotIn("/v1/chat/completions", self.backend.app["paths"])
        self.assertNotIn("/v1/responses", self.backend.app["paths"])
        self.assertNotIn("/v1/messages", self.backend.app["paths"])
        self.assertListEqual(await self.get_events(), [])

    async def test_refusal_under_a_long_field_has_a_short_param(self):
        body = {"model": "mymodel", "messages": [{"role": "user",
            "content": [{"type": "text", "text": "x"}],
            "k" * 20000: [{"image_url": self.BAD}]}]}
        status, data = await self.post("/v1/chat/completions", body)
        self.assertEqual(status, 400)
        self.assertLessEqual(len(data["error"]["param"]), 210)
        self.assertTrue(data["error"]["param"].startswith("messages[0].kkk"))

    async def test_too_many_urls_are_refused(self):
        part = {"type": "image_url", "image_url": {"url": "data:,x"}}
        body = {"model": "mymodel", "messages": [{"role": "user",
            "content": [part] * (urlguard.MAX_URLS + 1)}]}
        status, _ = await self.post("/v1/chat/completions", body)
        self.assertEqual(status, 400)
        self.assertNotIn("/v1/chat/completions", self.backend.app["paths"])

    async def test_internal_tlds_from_config(self):
        self.app["config"]["security"] = {"internal_tlds": ["prod"]}
        status, data = await self.post("/v1/chat/completions",
            self.chat({"type": "image_url",
                "image_url": {"url": "http://api.prod/x.png"}}))
        self.assertEqual(status, 400)
        self.assertIn("internal name", data["error"]["message"])

    async def test_embeddings_messages_are_checked(self):
        # vLLM multimodal embeddings take chat-style messages with images.
        body = {"model": "myembedding", "messages": [{"role": "user",
            "content": [{"type": "image_url",
                "image_url": {"url": self.BAD}}]}]}
        status, data = await self.post("/v1/embeddings", body)
        self.assertEqual(status, 400)
        self.assertEqual(data["error"]["param"],
            "messages[0].content[0].image_url.url")
        self.assertNotIn("/v1/embeddings", self.backend.app["paths"])
        self.assertListEqual(await self.get_events(), [])

        status, _ = await self.post("/v1/embeddings",
            {"model": "myembedding", "input": "hello"})
        self.assertEqual(status, 200)

    async def test_public_and_data_urls_pass(self):
        for url in ("data:image/png;base64,iVBORw0KGgo=",
                "https://upload.example.org/cat.png"):
            with self.subTest(url=url):
                status, _ = await self.post("/v1/chat/completions",
                    self.chat({"type": "image_url", "image_url": {"url": url}}))
                self.assertEqual(status, 200)
        sent = self.backend.app["chat_bodies"][-1]
        self.assertEqual(sent["messages"][0]["content"][1]["image_url"]["url"],
            "https://upload.example.org/cat.png")

    async def test_check_can_be_turned_off(self):
        self.app["config"]["security"] = {"block_internal_urls": False}
        status, _ = await self.post("/v1/chat/completions",
            self.chat({"type": "image_url", "image_url": {"url": self.BAD}}))
        self.assertEqual(status, 200)
