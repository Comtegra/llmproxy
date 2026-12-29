"""RE-02: auth database lookups run before a key is known to be valid, so
they are bounded (a global cap on concurrent lookups, 503 when no slot frees
up) and concurrent misses for the same key share one lookup (single-flight).
"""

import asyncio
import unittest
import unittest.mock

import aiohttp.web
import yarl

from llmproxy import auth, config
from llmproxy.db import DatabaseError


class _BlockingDb:
    """user_list blocks until ``release`` is set, so a test can hold lookups
    in flight and count how many reached the database."""

    def __init__(self, rows, error=None):
        self.rows = rows
        self.error = error
        self.calls = 0
        self.release = asyncio.Event()

    async def user_list(self, digest, include_expired=False, exact=False):
        self.calls += 1
        await self.release.wait()
        if self.error is not None:
            raise self.error
        return list(self.rows)

    async def close(self):
        pass


class _App(dict):
    logger = unittest.mock.MagicMock()


class _Req(dict):
    def __init__(self, app, token):
        super().__init__()
        self.app = app
        self.headers = {"Authorization": "Bearer %s" % token}
        self.rel_url = yarl.URL("/v1/chat/completions")


def _row():
    return {"id": "u1", "secret": "abc", "expires": None,
        "status": "active", "comment": ""}


class TestAuthLookups(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        auth.flush_cache()

    def tearDown(self):
        auth.flush_cache()

    def _app(self, ttl=5, limit=None):
        cfg = {"db": {"uri": "sqlite://:memory:"}, "auth_cache_ttl": ttl}
        if limit is not None:
            cfg["auth_max_concurrent_lookups"] = limit
        return _App(config=cfg)

    def _patch(self, fake):
        return unittest.mock.patch.object(auth, "get_db",
            unittest.mock.AsyncMock(return_value=fake))

    async def _settle(self):
        for _ in range(5):
            await asyncio.sleep(0)

    async def test_concurrent_misses_share_one_lookup(self):
        fake = _BlockingDb([_row()])
        app = self._app(ttl=0)  # no cache: only single-flight can dedupe
        with self._patch(fake):
            tasks = [asyncio.create_task(auth.require_auth(_Req(app, "k")))
                for _ in range(20)]
            await self._settle()
            fake.release.set()
            users = await asyncio.gather(*tasks)

        self.assertEqual(fake.calls, 1)
        self.assertEqual({u["id"] for u in users}, {"u1"})
        # Each request gets its own dict.
        users[0]["id"] = "tampered"
        self.assertEqual(users[1]["id"], "u1")
        self.assertEqual(auth._inflight, {})

    async def test_unknown_key_flood_shares_one_lookup(self):
        fake = _BlockingDb([])
        app = self._app()
        with self._patch(fake):
            tasks = [asyncio.create_task(auth.require_auth(_Req(app, "bad")))
                for _ in range(20)]
            await self._settle()
            fake.release.set()
            results = await asyncio.gather(*tasks, return_exceptions=True)

        self.assertEqual(fake.calls, 1)
        self.assertTrue(all(isinstance(r, aiohttp.web.HTTPUnauthorized)
            for r in results))

    async def test_database_error_reaches_every_waiter_as_503(self):
        fake = _BlockingDb([], error=DatabaseError("down"))
        app = self._app()
        with self._patch(fake):
            tasks = [asyncio.create_task(auth.require_auth(_Req(app, "k")))
                for _ in range(5)]
            await self._settle()
            fake.release.set()
            results = await asyncio.gather(*tasks, return_exceptions=True)

        self.assertEqual(fake.calls, 1)
        for r in results:
            self.assertIsInstance(r, aiohttp.web.HTTPServiceUnavailable)
            self.assertIn("Retry-After", r.headers)

    async def test_cancelled_waiter_does_not_cancel_the_lookup(self):
        fake = _BlockingDb([_row()])
        app = self._app()
        with self._patch(fake):
            leader = asyncio.create_task(auth.require_auth(_Req(app, "k")))
            waiter = asyncio.create_task(auth.require_auth(_Req(app, "k")))
            await self._settle()
            waiter.cancel()
            await self._settle()
            fake.release.set()
            user = await leader

        self.assertEqual(user["id"], "u1")
        self.assertTrue(waiter.cancelled())

    async def test_cancelled_leader_lets_waiter_retry(self):
        fake = _BlockingDb([_row()])
        app = self._app()
        with self._patch(fake):
            leader = asyncio.create_task(auth.require_auth(_Req(app, "k")))
            await self._settle()
            waiter = asyncio.create_task(auth.require_auth(_Req(app, "k")))
            await self._settle()
            leader.cancel()
            await self._settle()
            fake.release.set()
            user = await waiter

        self.assertEqual(user["id"], "u1")
        self.assertEqual(fake.calls, 2)
        self.assertEqual(auth._inflight, {})

    async def test_lookups_over_the_cap_get_503(self):
        fake = _BlockingDb([])
        app = self._app(limit=2)
        with self._patch(fake), \
                unittest.mock.patch.object(auth, "LOOKUP_SLOT_WAIT", 0.05):
            held = [asyncio.create_task(
                auth.require_auth(_Req(app, "bad-%d" % i))) for i in range(2)]
            await self._settle()
            with self.assertRaises(aiohttp.web.HTTPServiceUnavailable) as cm:
                await auth.require_auth(_Req(app, "bad-x"))
            self.assertIn("Retry-After", cm.exception.headers)
            self.assertEqual(fake.calls, 2)

            fake.release.set()
            await asyncio.gather(*held, return_exceptions=True)
            # Slots are released: a new lookup goes through.
            with self.assertRaises(aiohttp.web.HTTPUnauthorized):
                await auth.require_auth(_Req(app, "bad-y"))

    async def test_revalidate_skips_the_slots(self):
        # LP3-05: a flood of failing logins holding every slot must not keep
        # a revoked key's realtime session alive (no slot used to read as a
        # database outage, which keeps the session).
        fake = _BlockingDb([])
        app = self._app(ttl=0, limit=1)
        user = {"id": "u1", "secret": "revoked-digest"}
        with self._patch(fake), \
                unittest.mock.patch.object(auth, "LOOKUP_SLOT_WAIT", 0.05):
            held = asyncio.create_task(auth.require_auth(_Req(app, "bad")))
            await self._settle()
            check = asyncio.create_task(auth.revalidate(_Req(app, "x"), user))
            await self._settle()
            self.assertEqual(fake.calls, 2)  # went past the full slots
            fake.release.set()
            self.assertIsNone(await check)
            await asyncio.gather(held, return_exceptions=True)

    async def test_waiting_lookup_gets_a_freed_slot(self):
        fake = _BlockingDb([_row()])
        app = self._app(limit=1)
        with self._patch(fake):
            first = asyncio.create_task(auth.require_auth(_Req(app, "a")))
            await self._settle()
            second = asyncio.create_task(auth.require_auth(_Req(app, "b")))
            await self._settle()
            self.assertEqual(fake.calls, 1)
            fake.release.set()
            await asyncio.gather(first, second)

        self.assertEqual(fake.calls, 2)

    async def test_zero_disables_the_cap(self):
        fake = _BlockingDb([])
        app = self._app(limit=0)
        with self._patch(fake), \
                unittest.mock.patch.object(auth, "LOOKUP_SLOT_WAIT", 0.05):
            tasks = [asyncio.create_task(
                auth.require_auth(_Req(app, "bad-%d" % i))) for i in range(100)]
            await asyncio.sleep(0.1)
            self.assertEqual(fake.calls, 100)
            fake.release.set()
            results = await asyncio.gather(*tasks, return_exceptions=True)

        self.assertTrue(all(isinstance(r, aiohttp.web.HTTPUnauthorized)
            for r in results))


class TestConfig(unittest.TestCase):
    def test_max_concurrent_lookups_must_be_non_negative_int(self):
        for value in (-1, 1.5, "8", True):
            with self.subTest(value=value):
                with self.assertRaises(config.ConfigError):
                    config.validate({"auth_max_concurrent_lookups": value})
        config.validate({"auth_max_concurrent_lookups": 0})
        config.validate({"auth_max_concurrent_lookups": 8})


if __name__ == "__main__":
    unittest.main()
