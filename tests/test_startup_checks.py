"""The backend checks at startup: parallel, each with its own limit."""

import asyncio
import contextlib
import os
import socket
import tempfile
import unittest
import warnings
from unittest import mock

import aiohttp.test_utils
import aiohttp.web

from llmproxy import app as app_module
from llmproxy import config

from tests import mockbackend


class TestStartupChecks(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        warnings.simplefilter("ignore", category=aiohttp.web.NotAppKeyWarning)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.db_path = os.path.join(tmp.name, "db.sqlite")

    async def serve(self, app):
        server = aiohttp.test_utils.TestServer(app)
        await server.start_server()
        self.addAsyncCleanup(server.close)
        return "http://%s:%d" % (server.host, server.port)

    def silent(self):
        """A port that accepts connections and never answers."""
        sock = socket.create_server(("127.0.0.1", 0))
        self.addCleanup(sock.close)
        return "http://127.0.0.1:%d" % sock.getsockname()[1]

    async def create_app(self, urls):
        async with asyncio.timeout(5):
            return await app_module.create_app({
                "timeout_connect": 5,
                "timeout_read": 60,
                # Smaller than the number of backends.
                "backend_max_connections": 1,
                "db": {"uri": "sqlite://%s" % self.db_path},
                "backends": {name: {"url": url, "token": "t",
                    "device": "none", "type": "chat"}
                    for name, url in urls.items()},
            })

    async def test_backends_are_checked_in_parallel(self):
        # Each backend answers only once both have been asked.
        both_asked = asyncio.Barrier(2)
        connections = []

        async def health(req):
            connections.append(req.transport)
            await both_asked.wait()
            return aiohttp.web.Response()

        backend = aiohttp.web.Application()
        backend.add_routes([aiohttp.web.get("/health", health)])
        url = await self.serve(backend)

        with self.assertLogs(level="INFO") as logs:
            await self.serve(await self.create_app(
                {"first": url, "second": url}))

        self.assertIn("INFO:root:Backend first ready", logs.output)
        self.assertIn("INFO:root:Backend second ready", logs.output)
        # The checks leave no connection open.
        self.assertTrue(all(c.is_closing() for c in connections))

    async def test_failed_checks_are_only_logged(self):
        async def trickle(reader, writer):
            # Keeps sending, so only a limit on the whole check ends it.
            with contextlib.suppress(ConnectionError):
                writer.write(b"HTTP/1.1 200 OK\r\nX-Slow: ")
                for _ in range(100):
                    writer.write(b"x")
                    await writer.drain()
                    await asyncio.sleep(0.1)
            writer.close()

        slow = await asyncio.start_server(trickle, "127.0.0.1", 0)
        self.addCleanup(slow.close)
        healthy = await self.serve(mockbackend.create_app())

        with mock.patch.object(app_module, "BACKEND_CHECK_TIMEOUT", 0.5), \
                self.assertLogs(level="INFO") as logs:
            app = await self.create_app({
                "slow": "http://127.0.0.1:%d" %
                    slow.sockets[0].getsockname()[1],
                "missing": healthy + "/nope",
                "healthy": healthy,
            })
            url = await self.serve(app)

        self.assertIn("INFO:root:Backend healthy ready", logs.output)
        for name in ("slow", "missing"):
            self.assertEqual(len([line for line in logs.output
                if line.startswith("ERROR:root:Backend %s not ready: " %
                    name)]), 1, logs.output)
        async with aiohttp.ClientSession() as s, s.get(url + "/livez") as res:
            self.assertEqual(res.status, 200)

    async def test_invalid_backend_url_is_a_config_error(self):
        urls = {"first": self.silent(),
            "invalid": "http://127.0.0.1:99999",
            "last": self.silent()}
        tasks = asyncio.all_tasks()

        with self.assertRaisesRegex(config.ConfigError,
                '"invalid".*Port out of range'):
            await self.create_app(urls)

        # The other checks were cancelled and awaited, not left running.
        self.assertEqual(asyncio.all_tasks(), tasks)
