"""Tests for llmproxy.urlguard: client URLs to internal hosts are refused."""

import unittest

from llmproxy import config, urlguard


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
        "https://a.example.",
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


class TestSecurityConfig(unittest.TestCase):
    def test_block_internal_urls_must_be_bool(self):
        config.validate({"security": {"block_internal_urls": False}})
        for security in ({"block_internal_urls": "no"},
                {"block_internal_urls": 0}, {"other": True}, True):
            with self.subTest(security=security):
                with self.assertRaises(config.ConfigError):
                    config.validate({"security": security})
