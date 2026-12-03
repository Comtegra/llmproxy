"""Stage 2 of the Mongo-outage fix: billing records survive a failed write.

A failed Mongo billing write goes to a durable buffer (one fsync'ed file per
record, client-assigned _id) and is replayed once Mongo is back, instead of
killing the worker. Without a configured buffer the old fail-loud behavior
(GracefulExit) is kept.
"""

import datetime
import decimal
import shutil
import tempfile
import unittest
import uuid
from unittest import mock

import aiohttp.web
import bson
import pymongo.errors

from llmproxy import billing, billing_buffer, config, db, health
from llmproxy.db import DatabaseError

URI = "mongodb://unused/"


def _user():
    return {"id": bson.ObjectId(), "_user_id": bson.ObjectId(),
        "_namespace": "ns", "_org_id": "org", "_tier": "pro"}


def _doc():
    return db.billing_document_mongo(_user(),
        datetime.datetime(2026, 11, 27, 0, 0, 1, 123000,
            tzinfo=datetime.UTC),
        {"m/a100/prompt": 880, "whisper/a5000/transcription":
            decimal.Decimal("1.250")},
        uuid.uuid4())


class _App(dict):
    logger = mock.Mock()


def _req(buffer=None, healthy=True):
    state = health.DbState()
    state.healthy = healthy
    app = _App(config={"db": {"uri": URI}}, db_state=state)
    if buffer is not None:
        app["billing_buffer"] = buffer
    req = {"request_id": uuid.uuid4()}
    req = type("Request", (dict,), {"app": app})(req)
    return req


class _TmpDir(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.buffer = billing_buffer.BillingBuffer(self.dir)
        self.buffer.check()

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)


class TestDocument(unittest.TestCase):
    def test_client_side_id_and_bson_resources(self):
        doc = _doc()
        self.assertIsInstance(doc["_id"], bson.ObjectId)
        self.assertEqual(doc["resources"]["m/a100/prompt"], 880)
        self.assertEqual(doc["resources"]["whisper/a5000/transcription"],
            bson.Decimal128("1.250"))

    def test_each_record_gets_its_own_id(self):
        # Realtime bills many segments under ONE request_id: dedup must be
        # per record, never per request.
        a, b = _doc(), _doc()
        self.assertNotEqual(a["_id"], b["_id"])


class TestBufferFiles(_TmpDir):
    def test_round_trip_is_exact(self):
        doc = _doc()
        path = self.buffer.put_sync(doc)
        self.assertEqual(path.name, "%s.json" % doc["_id"])
        self.assertEqual(self.buffer.load(path), doc)

    def test_no_temp_files_left_behind(self):
        self.buffer.put_sync(_doc())
        names = [p.name for p in self.buffer.path.iterdir()]
        self.assertEqual(len(names), 1)
        self.assertTrue(names[0].endswith(".json"))

    def test_check_fails_on_unwritable_dir(self):
        blocker = self.buffer.path / "file"
        blocker.write_text("x")
        with self.assertRaises(OSError):
            billing_buffer.BillingBuffer(blocker / "sub").check()


class TestRecord(_TmpDir):
    def _db(self, side_effect):
        return mock.Mock(billing_document_insert=mock.AsyncMock(
            side_effect=side_effect))

    async def test_success_writes_once(self):
        fake = self._db([True])
        with mock.patch("llmproxy.billing.get_db",
                mock.AsyncMock(return_value=fake)):
            await billing.record(_req(self.buffer), _user(), {"x": 1})
        self.assertEqual(fake.billing_document_insert.await_count, 1)
        self.assertEqual(self.buffer.pending(), [])

    async def test_transient_error_retried_with_same_id(self):
        fake = self._db([DatabaseError("blip"), True])
        with mock.patch("llmproxy.billing.get_db",
                mock.AsyncMock(return_value=fake)), \
                mock.patch("llmproxy.billing.asyncio.sleep", mock.AsyncMock()):
            await billing.record(_req(self.buffer), _user(), {"x": 1})
        first, second = fake.billing_document_insert.await_args_list
        self.assertIs(first.args[0], second.args[0])
        self.assertEqual(self.buffer.pending(), [])

    async def test_failure_is_buffered_not_fatal(self):
        fake = self._db(DatabaseError("down"))
        before = billing_buffer.BILLING_WRITES_FAILED_TOTAL._value.get()
        with mock.patch("llmproxy.billing.get_db",
                mock.AsyncMock(return_value=fake)), \
                mock.patch("llmproxy.billing.asyncio.sleep", mock.AsyncMock()):
            await billing.record(_req(self.buffer), _user(), {"x": 7})

        pending = self.buffer.pending()
        self.assertEqual(len(pending), 1)
        self.assertEqual(self.buffer.load(pending[0])["resources"], {"x": 7})
        self.assertEqual(
            billing_buffer.BILLING_WRITES_FAILED_TOTAL._value.get(), before + 1)

    async def test_known_down_database_goes_straight_to_buffer(self):
        # No write attempt at all: it would only stall the handler for
        # serverSelectionTimeoutMS before buffering anyway.
        fake = self._db(DatabaseError("down"))
        before = billing_buffer.BILLING_WRITES_FAILED_TOTAL._value.get()
        with mock.patch("llmproxy.billing.get_db",
                mock.AsyncMock(return_value=fake)) as get_db:
            await billing.record(_req(self.buffer, healthy=False), _user(),
                {"x": 1})
        get_db.assert_not_awaited()
        fake.billing_document_insert.assert_not_awaited()
        self.assertEqual(len(self.buffer.pending()), 1)
        self.assertEqual(
            billing_buffer.BILLING_WRITES_FAILED_TOTAL._value.get(), before + 1)

    async def test_connect_error_is_buffered(self):
        # Monitor still says healthy, so the write is attempted (and retried)
        # and the connect error itself must lead to the buffer.
        get_db = mock.AsyncMock(side_effect=DatabaseError("no client"))
        with mock.patch("llmproxy.billing.get_db", get_db),                 mock.patch("llmproxy.billing.asyncio.sleep", mock.AsyncMock()):
            await billing.record(_req(self.buffer, healthy=True), _user(),
                {"x": 1})
        self.assertEqual(get_db.await_count, 2)
        self.assertEqual(len(self.buffer.pending()), 1)

    async def test_buffer_failure_is_fatal(self):
        fake = self._db(DatabaseError("down"))
        broken = mock.Mock(put=mock.AsyncMock(side_effect=OSError("full")))
        with mock.patch("llmproxy.billing.get_db",
                mock.AsyncMock(return_value=fake)):
            with self.assertRaises(aiohttp.web.GracefulExit):
                await billing.record(_req(broken, healthy=False), _user(),
                    {"x": 1})

    async def test_without_buffer_keeps_fail_loud(self):
        fake = self._db(DatabaseError("down"))
        with mock.patch("llmproxy.billing.get_db",
                mock.AsyncMock(return_value=fake)):
            with self.assertRaises(aiohttp.web.GracefulExit):
                await billing.record(_req(None, healthy=False), _user(),
                    {"x": 1})
        # Without a buffer the only alternative is exiting, so the write is
        # still attempted even when the monitor says the database is down.
        self.assertEqual(fake.billing_document_insert.await_count, 1)


class TestReplay(_TmpDir):
    def _app(self, insert, healthy=True):
        state = health.DbState()
        state.healthy = healthy
        self.fake = mock.Mock(
            billing_document_insert=mock.AsyncMock(side_effect=insert))
        return {"config": {"db": {"uri": URI}, "billing_buffer": {}},
            "db_state": state, "billing_buffer": self.buffer}

    async def _replay(self, app):
        with mock.patch("llmproxy.billing_buffer.get_db",
                mock.AsyncMock(return_value=self.fake)):
            return await billing_buffer.replay_once(app)

    async def test_replays_and_clears(self):
        docs = [_doc(), _doc()]
        for d in docs:
            self.buffer.put_sync(d)
        app = self._app([True, True])

        self.assertEqual(await self._replay(app), 2)
        self.assertEqual(self.buffer.pending(), [])
        inserted = [c.args[0] for c in
            self.fake.billing_document_insert.await_args_list]
        self.assertEqual(sorted(d["_id"] for d in inserted),
            sorted(d["_id"] for d in docs))
        self.assertEqual(billing_buffer.BILLING_BUFFER_SIZE._value.get(), 0)

    async def test_already_stored_counts_as_done(self):
        self.buffer.put_sync(_doc())
        self.assertEqual(await self._replay(self._app([False])), 1)
        self.assertEqual(self.buffer.pending(), [])

    async def test_stops_at_db_error_and_keeps_files(self):
        for _ in range(3):
            self.buffer.put_sync(_doc())
        app = self._app([True, DatabaseError("down again")])

        self.assertEqual(await self._replay(app), 1)
        self.assertEqual(len(self.buffer.pending()), 2)
        self.assertEqual(billing_buffer.BILLING_BUFFER_SIZE._value.get(), 2)

    async def test_waits_while_database_down(self):
        self.buffer.put_sync(_doc())
        app = self._app([], healthy=False)
        self.assertEqual(await self._replay(app), 0)
        self.fake.billing_document_insert.assert_not_awaited()
        self.assertEqual(billing_buffer.BILLING_BUFFER_SIZE._value.get(), 1)

    async def test_corrupt_file_is_set_aside(self):
        (self.buffer.path / "broken.json").write_text("{not json")
        self.buffer.put_sync(_doc())

        self.assertEqual(await self._replay(self._app([True])), 1)
        self.assertEqual(self.buffer.pending(), [])
        self.assertTrue((self.buffer.path / "broken.json.corrupt").exists())

    async def test_file_taken_by_another_replica_is_skipped(self):
        path = self.buffer.put_sync(_doc())
        real_load = self.buffer.load

        def load(p):
            p.unlink()  # another replica replayed it between list and read
            return real_load(p)

        app = self._app([])
        with mock.patch.object(self.buffer, "load", load):
            self.assertEqual(await self._replay(app), 0)
        self.assertFalse(path.exists())


class TestMongoInsert(unittest.IsolatedAsyncioTestCase):
    def _mongo(self, error=None):
        m = db.MongoDatabase()
        col = mock.Mock(insert_one=mock.AsyncMock(side_effect=error))
        m.db = {"cgc": mock.Mock(get_collection=mock.Mock(return_value=col))}
        m.copt = None
        return m

    async def test_insert(self):
        self.assertTrue(await self._mongo().billing_document_insert(_doc()))

    async def test_duplicate_id_means_already_stored(self):
        err = pymongo.errors.DuplicateKeyError("E11000 duplicate key error "
            "collection: cgc.billing_record index: _id_ dup key", 11000,
            {"keyPattern": {"_id": 1}})
        self.assertFalse(
            await self._mongo(err).billing_document_insert(_doc()))

    async def test_other_unique_index_is_an_error(self):
        err = pymongo.errors.DuplicateKeyError("E11000 duplicate key error "
            "index: other_1", 11000, {"keyPattern": {"other": 1}})
        with self.assertRaises(DatabaseError):
            await self._mongo(err).billing_document_insert(_doc())

    async def test_other_errors_wrapped(self):
        with self.assertRaises(DatabaseError):
            await self._mongo(pymongo.errors.AutoReconnect("x")) \
                .billing_document_insert(_doc())


class TestConfig(unittest.TestCase):
    def test_valid(self):
        config.validate({"billing_buffer": {"dir": "/x", "replay_interval": 5}})

    def test_invalid(self):
        for bad in ({"dir": ""}, {}, {"dir": "/x", "replay_interval": 0},
                {"dir": "/x", "typo": 1}, "x"):
            with self.subTest(bad=bad):
                with self.assertRaises(config.ConfigError):
                    config.validate({"billing_buffer": bad})


class TestStartup(_TmpDir):
    def _cfg(self, bb_dir):
        return {"timeout_connect": 1, "timeout_read": 1, "backends": {},
            "db": {"uri": "sqlite://%s/db.sqlite" % self.dir},
            "billing_buffer": {"dir": bb_dir}}

    async def test_unwritable_buffer_dir_fails_startup(self):
        from llmproxy.app import create_app

        blocker = self.buffer.path / "file"
        blocker.write_text("x")
        with self.assertRaises(config.ConfigError):
            await create_app(self._cfg(str(blocker / "sub")))

    async def test_buffer_is_wired(self):
        from llmproxy.app import create_app

        app = await create_app(self._cfg(str(self.buffer.path / "bb")))
        self.assertIsInstance(app["billing_buffer"],
            billing_buffer.BillingBuffer)
        self.assertTrue((self.buffer.path / "bb").is_dir())
        await app["client"].close()
