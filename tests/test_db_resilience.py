"""A database outage must not kill the proxy (stage 1 of the Mongo-outage fix).

Covers the startup retry (check_db), the Mongo client hygiene it relies on,
the readiness endpoint, the 503 gate in front of the API and the auth path.
"""

import asyncio
import json
import os
import tempfile
import unittest
import warnings
from unittest import mock

import aiohttp.test_utils
import aiohttp.web
import pymongo.errors

from llmproxy import auth, config, db, health
from llmproxy.app import create_app
from llmproxy.db import DatabaseError


def _app(**db_cfg):
    return {"config": {"db": {"uri": "mongodb://unused/", **db_cfg}},
        "db_state": health.DbState()}


class TestCheckDb(unittest.IsolatedAsyncioTestCase):
    async def test_retries_until_database_answers(self):
        ping = mock.AsyncMock(side_effect=[DatabaseError("down"),
            DatabaseError("down"), None])
        sleep = mock.AsyncMock()
        app = _app(startup_timeout=60)

        with mock.patch.object(health, "_ping", ping), \
                mock.patch.object(health.asyncio, "sleep", sleep):
            await health.check_db(app)

        self.assertEqual(ping.await_count, 3)
        self.assertTrue(app["db_state"].healthy)
        # Exponential backoff: 1 s, then 2 s.
        self.assertEqual([c.args[0] for c in sleep.await_args_list], [1, 2])

    async def test_backoff_is_capped(self):
        ping = mock.AsyncMock(side_effect=[DatabaseError("down")] * 7 + [None])
        sleep = mock.AsyncMock()

        with mock.patch.object(health, "_ping", ping), \
                mock.patch.object(health.asyncio, "sleep", sleep):
            await health.check_db(_app(startup_timeout=3600))

        self.assertEqual([c.args[0] for c in sleep.await_args_list],
            [1, 2, 4, 8, 16, 30, 30])

    async def test_gives_up_after_budget(self):
        ping = mock.AsyncMock(side_effect=DatabaseError("down"))
        clock = iter([0, 10, 20, 31])  # deadline = 0 + 30

        with mock.patch.object(health, "_ping", ping), \
                mock.patch.object(health.asyncio, "sleep", mock.AsyncMock()), \
                mock.patch.object(health.time, "monotonic",
                    lambda: next(clock)):
            with self.assertRaises(DatabaseError):
                await health.check_db(_app(startup_timeout=30))

        self.assertEqual(ping.await_count, 3)

    async def test_last_sleep_does_not_overshoot_budget(self):
        ping = mock.AsyncMock(side_effect=[DatabaseError("down"), None])
        sleep = mock.AsyncMock()
        clock = iter([0, 9.5])  # deadline = 10, 0.5 s left after attempt 1

        with mock.patch.object(health, "_ping", ping), \
                mock.patch.object(health.asyncio, "sleep", sleep), \
                mock.patch.object(health.time, "monotonic",
                    lambda: next(clock)):
            await health.check_db(_app(startup_timeout=10))

        self.assertEqual(sleep.await_args.args[0], 0.5)


class TestMonitor(unittest.IsolatedAsyncioTestCase):
    async def test_flag_follows_ping(self):
        app = _app(health_interval=0.01)
        app["db_state"].healthy = True
        results = [DatabaseError("down"), DatabaseError("down"), None]
        seen = []

        async def ping(uri):
            r = results.pop(0)
            if r is not None:
                raise r

        async def sleep(_):
            seen.append(app["db_state"].healthy)
            if not results:
                raise asyncio.CancelledError

        with mock.patch.object(health, "_ping", ping), \
                mock.patch.object(health.asyncio, "sleep", sleep):
            with self.assertRaises(asyncio.CancelledError):
                await health._monitor(app)

        # Before each sleep: healthy, then down twice, then back up.
        self.assertEqual(seen, [True, False, False, True])

    async def test_unexpected_error_does_not_kill_monitor(self):
        app = _app()
        app["db_state"].healthy = True
        results = [RuntimeError("boom"), None]
        seen = []

        async def ping(uri):
            r = results.pop(0)
            if r is not None:
                raise r

        async def sleep(_):
            seen.append(app["db_state"].healthy)
            if not results:
                raise asyncio.CancelledError

        with mock.patch.object(health, "_ping", ping), \
                mock.patch.object(health.asyncio, "sleep", sleep):
            with self.assertRaises(asyncio.CancelledError):
                await health._monitor(app)

        self.assertEqual(seen, [True, False, True])


class TestMongoConnect(unittest.IsolatedAsyncioTestCase):
    def _client(self, ping_error=None):
        client = mock.MagicMock()
        client.admin.command = mock.AsyncMock(side_effect=ping_error)
        return client

    async def test_failed_ping_closes_client_and_raises_database_error(self):
        client = self._client(pymongo.errors.ServerSelectionTimeoutError("x"))
        with mock.patch("motor.motor_asyncio.AsyncIOMotorClient",
                return_value=client):
            with self.assertRaises(DatabaseError):
                await db.MongoDatabase._connect("mongodb://h/")
        client.close.assert_called_once()

    async def test_default_server_selection_timeout(self):
        client = self._client()
        with mock.patch("motor.motor_asyncio.AsyncIOMotorClient",
                return_value=client) as ctor:
            await db.MongoDatabase._connect("mongodb://h/")
        self.assertEqual(ctor.call_args.kwargs["serverSelectionTimeoutMS"],
            db.SERVER_SELECTION_TIMEOUT_MS)
        client.close.assert_not_called()

    async def test_default_socket_timeout(self):
        client = self._client()
        with mock.patch("motor.motor_asyncio.AsyncIOMotorClient",
                return_value=client) as ctor:
            await db.MongoDatabase._connect("mongodb://h/")
        self.assertEqual(ctor.call_args.kwargs["socketTimeoutMS"],
            db.SOCKET_TIMEOUT_MS)

    async def test_uri_socket_timeout_wins(self):
        client = self._client()
        with mock.patch("motor.motor_asyncio.AsyncIOMotorClient",
                return_value=client) as ctor:
            await db.MongoDatabase._connect("mongodb://h/?socketTimeoutMS=1234")
        self.assertNotIn("socketTimeoutMS", ctor.call_args.kwargs)

    async def test_uri_server_selection_timeout_wins(self):
        client = self._client()
        with mock.patch("motor.motor_asyncio.AsyncIOMotorClient",
                return_value=client) as ctor:
            await db.MongoDatabase._connect(
                "mongodb://h/?serverSelectionTimeoutMS=1234")
        self.assertNotIn("serverSelectionTimeoutMS", ctor.call_args.kwargs)

    async def test_ping_wraps_pymongo_errors(self):
        self_ = db.MongoDatabase()
        self_.db = self._client(pymongo.errors.AutoReconnect("x"))
        with self.assertRaises(DatabaseError):
            await self_.ping()


class TestConfig(unittest.TestCase):
    def test_db_timeouts_must_be_positive_numbers(self):
        for key in ("startup_timeout", "health_interval"):
            for bad in (0, -1, "5", True, float("inf")):
                with self.subTest(key=key, value=bad):
                    with self.assertRaises(config.ConfigError):
                        config.validate({"db": {"uri": "x", key: bad}})
            config.validate({"db": {"uri": "x", key: 2.5}})


class TestGate(aiohttp.test_utils.AioHTTPTestCase):
    async def asyncSetUp(self):
        warnings.simplefilter("ignore", category=aiohttp.web.NotAppKeyWarning)
        auth.flush_cache()
        await super().asyncSetUp()

    async def asyncTearDown(self):
        await super().asyncTearDown()
        os.close(self.db_fd)
        os.unlink(self.db_path)

    async def get_application(self):
        self.db_fd, self.db_path = tempfile.mkstemp()
        self.metrics_port = aiohttp.test_utils.unused_port()
        return await create_app({
            "timeout_connect": 1,
            "timeout_read": 1,
            "db": {"uri": "sqlite://%s" % self.db_path},
            "backends": {},
            "metrics": {"host": "127.0.0.1", "port": self.metrics_port},
        })

    async def test_readyz_ok_when_healthy(self):
        res = await self.client.get("/readyz")
        self.assertEqual(res.status, 200)

    async def test_down_database_gates_api_but_not_probes(self):
        self.app["db_state"].healthy = False

        res = await self.client.get("/readyz")
        self.assertEqual(res.status, 503)

        res = await self.client.get("/livez")
        self.assertEqual(res.status, 200)

        async with aiohttp.ClientSession() as s:
            async with s.get("http://127.0.0.1:%d/metrics"
                    % self.metrics_port) as res:
                self.assertEqual(res.status, 200)

        res = await self.client.post("/v1/chat/completions",
            json={"model": "x", "messages": []},
            headers={"Authorization": "Bearer whatever"})
        self.assertEqual(res.status, 503)
        self.assertEqual(res.headers["Retry-After"], str(health.RETRY_AFTER))
        self.assertIn("X-Request-ID", res.headers)
        body = await res.json()
        self.assertEqual(body["error"]["type"], "server_error")

    async def test_gate_speaks_anthropic_on_messages(self):
        self.app["db_state"].healthy = False
        res = await self.client.post("/v1/messages", json={},
            headers={"Authorization": "Bearer whatever"})
        self.assertEqual(res.status, 503)
        body = await res.json()
        self.assertEqual(body["type"], "error")
        self.assertEqual(body["error"]["type"], "api_error")

    async def test_auth_database_error_is_503_not_exit(self):
        failing = mock.Mock(
            user_list=mock.AsyncMock(side_effect=DatabaseError("down")),
            close=mock.AsyncMock())
        with mock.patch("llmproxy.auth.get_db",
                mock.AsyncMock(return_value=failing)):
            res = await self.client.get("/v1/models",
                headers={"Authorization": "Bearer whatever"})
        self.assertEqual(res.status, 503)
        self.assertEqual(res.headers["Retry-After"], str(health.RETRY_AFTER))
        json.loads(await res.text())

    async def test_auth_connect_error_is_503(self):
        with mock.patch("llmproxy.auth.get_db",
                mock.AsyncMock(side_effect=DatabaseError("down"))):
            res = await self.client.get("/v1/models",
                headers={"Authorization": "Bearer whatever"})
        self.assertEqual(res.status, 503)
