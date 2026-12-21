import importlib.resources
import os
import sqlite3
import tempfile
import unittest

from llmproxy.db import SQLITE_SCHEMA_VERSION, SqliteDatabase


def _user_version(path):
    conn = sqlite3.connect(path)
    try:
        return conn.execute("PRAGMA user_version").fetchone()[0]
    finally:
        conn.close()


def _schema_sql():
    return importlib.resources.files("llmproxy") \
        .joinpath("schema.sql").read_text()


class TestSqliteInit(unittest.IsolatedAsyncioTestCase):
    """SqliteDatabase.create() must initialize idempotently.

    The schema is applied on a version-0 database, but a database can already
    have the tables while its user_version is still 0 -- exactly what the
    documented `sqlite3 db.sqlite < schema.sql` setup produces (the sqlite CLI
    does not stamp user_version). Re-applying the schema must not crash, so the
    schema is idempotent (CREATE TABLE IF NOT EXISTS) and the initializer heals
    the version marker.
    """

    def setUp(self):
        fd, self.path = tempfile.mkstemp()
        os.close(fd)

    def tearDown(self):
        os.unlink(self.path)

    async def test_empty_db_is_initialized_to_current_version(self):
        self.assertEqual(_user_version(self.path), 0)  # precondition

        db = await SqliteDatabase.create("sqlite://%s" % self.path)
        try:
            # Schema is usable (query does not raise on a missing table).
            self.assertEqual(await db.user_list("deadbeef"), [])
        finally:
            await db.close()

        self.assertEqual(_user_version(self.path), SQLITE_SCHEMA_VERSION)

    async def test_preexisting_schema_does_not_crash(self):
        # Simulate `sqlite3 db.sqlite < schema.sql`: tables exist, version 0.
        conn = sqlite3.connect(self.path)
        conn.executescript(_schema_sql())
        conn.close()
        self.assertEqual(_user_version(self.path), 0)  # precondition

        db = await SqliteDatabase.create("sqlite://%s" % self.path)
        try:
            self.assertEqual(await db.user_list("deadbeef"), [])
        finally:
            await db.close()

        # Version healed so subsequent boots skip re-initialization.
        self.assertEqual(_user_version(self.path), SQLITE_SCHEMA_VERSION)

    async def test_reopen_at_current_version_is_noop(self):
        # First create() initializes; a second create() must take the skip
        # path (user_version already current) without error and preserve data.
        db = await SqliteDatabase.create("sqlite://%s" % self.path)
        await db.db.execute(
            "INSERT INTO api_key (id, secret, type) VALUES ('u', 'abc', 'LLM')")
        await db.db.commit()
        await db.close()
        self.assertEqual(_user_version(self.path), SQLITE_SCHEMA_VERSION)

        db = await SqliteDatabase.create("sqlite://%s" % self.path)
        try:
            rows = await db.user_list("abc")
        finally:
            await db.close()

        self.assertEqual(len(rows), 1)

    async def test_partial_schema_is_healed(self):
        # Only one of the two tables exists at version 0 (e.g. an interrupted
        # manual setup). create() must add the missing table, not crash.
        conn = sqlite3.connect(self.path)
        conn.execute(
            "CREATE TABLE event_oneoff (id INTEGER PRIMARY KEY, created TEXT, "
            "api_key TEXT, product TEXT, quantity INTEGER, rid TEXT)")
        conn.close()
        self.assertEqual(_user_version(self.path), 0)

        db = await SqliteDatabase.create("sqlite://%s" % self.path)
        try:
            # The previously-missing api_key table is now queryable.
            self.assertEqual(await db.user_list("deadbeef"), [])
        finally:
            await db.close()

        self.assertEqual(_user_version(self.path), SQLITE_SCHEMA_VERSION)

    async def test_preexisting_data_is_preserved(self):
        # Healing an un-versioned database must never drop existing rows.
        conn = sqlite3.connect(self.path)
        conn.executescript(_schema_sql())
        conn.execute(
            "INSERT INTO api_key (id, secret, type) VALUES ('u', 'abc', 'LLM')")
        conn.commit()
        conn.close()

        db = await SqliteDatabase.create("sqlite://%s" % self.path)
        try:
            rows = await db.user_list("abc")
        finally:
            await db.close()

        self.assertEqual(len(rows), 1)
        self.assertEqual(_user_version(self.path), SQLITE_SCHEMA_VERSION)

    async def test_version_1_database_gains_secret_index(self):
        # A database initialized by an older proxy (user_version 1, no index):
        # every unknown key on the auth path was a full table scan (RE-02).
        conn = sqlite3.connect(self.path)
        conn.executescript("""
            CREATE TABLE event_oneoff (id INTEGER PRIMARY KEY, created TEXT,
                api_key TEXT, product TEXT, quantity INTEGER, rid TEXT);
            CREATE TABLE api_key (id TEXT PRIMARY KEY, secret BLOB, type TEXT,
                expires TEXT, comment TEXT);
            INSERT INTO api_key (id, secret, type) VALUES ('u', 'abc', 'LLM');
            PRAGMA user_version = 1;
            """)
        conn.close()

        db = await SqliteDatabase.create("sqlite://%s" % self.path)
        try:
            self.assertEqual(len(await db.user_list("abc", exact=True)), 1)
        finally:
            await db.close()

        self.assertEqual(_user_version(self.path), SQLITE_SCHEMA_VERSION)
        conn = sqlite3.connect(self.path)
        try:
            plan = " ".join(r[-1] for r in conn.execute(
                "EXPLAIN QUERY PLAN SELECT id FROM api_key "
                "WHERE type = 'LLM' AND secret = ?", ("abc",)))
        finally:
            conn.close()
        self.assertIn("api_key_secret", plan)
        self.assertNotIn("SCAN api_key", plan)


class TestSqliteExpiry(unittest.IsolatedAsyncioTestCase):
    """LP-01: a key revoked with ``llmproxyctl user update <hash> -e now``
    must stop matching immediately, not at midnight UTC.

    ctl stores ``expires`` through the isoformat adapter
    ("2026-11-30T08:50:54.125255+00:00"); the query used to compare that as
    text with datetime() ("2026-11-30 08:50:55"), where 'T' sorts after ' ',
    so a key expired earlier the same day still matched.
    """

    async def asyncSetUp(self):
        fd, self.path = tempfile.mkstemp()
        os.close(fd)
        self.db = await SqliteDatabase.create("sqlite://" + self.path)

    async def asyncTearDown(self):
        await self.db.close()
        os.unlink(self.path)

    async def _create(self, expires):
        await self.db.user_create("ab" * 32, expires, "c")
        return {"id": (await self.db.user_list("ab" * 32,
            include_expired=True))[0]["id"]}

    async def test_revoked_now_is_expired(self):
        import datetime
        from llmproxy import ctl

        user = await self._create(None)
        self.assertEqual(len(await self.db.user_list("ab" * 32, exact=True)), 1)

        # Revoke exactly like ctl does, a moment in the past (same UTC day).
        await self.db.user_update(user, expires=ctl.isodatetime("now")
            - datetime.timedelta(seconds=1))

        self.assertEqual(await self.db.user_list("ab" * 32, exact=True), [])
        rows = await self.db.user_list("ab" * 32, include_expired=True)
        self.assertEqual(rows[0]["status"], "expired")

    async def test_future_expiry_is_active(self):
        import datetime
        from llmproxy import ctl

        await self._create(ctl.isodatetime("now")
            + datetime.timedelta(minutes=5))
        rows = await self.db.user_list("ab" * 32, exact=True)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["status"], "active")

    async def test_offset_is_honoured(self):
        import datetime

        # 30 minutes ago, written with a +05:00 offset: text comparison would
        # see a wall clock 5 h in the future.
        tz = datetime.timezone(datetime.timedelta(hours=5))
        past = (datetime.datetime.now(datetime.UTC)
            - datetime.timedelta(minutes=30)).astimezone(tz)
        await self._create(past)
        self.assertEqual(await self.db.user_list("ab" * 32, exact=True), [])

    async def test_exact_does_not_prefix_match(self):
        await self._create(None)
        self.assertEqual(await self.db.user_list("ab" * 16, exact=True), [])
        self.assertEqual(len(await self.db.user_list("ab" * 16)), 1)


class TestSqliteCommitFailure(unittest.IsolatedAsyncioTestCase):
    """A failed COMMIT must raise DatabaseError (billing fails loud) rather
    than an untranslated sqlite3 error that drops the record."""

    async def asyncSetUp(self):
        fd, self.path = tempfile.mkstemp()
        os.close(fd)
        self.db = await SqliteDatabase.create("sqlite://" + self.path)

    async def asyncTearDown(self):
        await self.db.close()
        os.unlink(self.path)

    async def test_commit_error_is_database_error(self):
        import datetime
        from unittest import mock
        from llmproxy.db import DatabaseError

        failing = mock.AsyncMock(
            side_effect=sqlite3.OperationalError("database or disk is full"))
        with mock.patch.object(self.db.db, "commit", failing):
            with self.assertRaises(DatabaseError):
                await self.db.billing_record_add({"id": "u"},
                    datetime.datetime.now(datetime.UTC), {"p": 1}, "rid")
            with self.assertRaises(DatabaseError):
                await self.db.user_create("cd" * 32)
            with self.assertRaises(DatabaseError):
                await self.db.user_update({"id": "x"}, comment="c")


if __name__ == "__main__":
    unittest.main()
