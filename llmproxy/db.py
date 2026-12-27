import asyncio
import datetime
import decimal
import hashlib
import importlib.resources
import logging
import sqlite3
import uuid

logger = logging.getLogger(__name__)

# Process-global Mongo clients, keyed by URI. A Motor client owns a connection
# pool and a topology monitor and is meant to live for the life of the process;
# building one per request (which is what get_db + the close_db middleware used
# to do) defeats pooling entirely and pays a TCP + TLS + auth handshake and a
# ping before every request does any work. SQLite is deliberately NOT pooled
# here: an aiosqlite connection is a thread that serializes every query through
# itself, so a shared connection would serialize the whole proxy.
_mongo_clients = {}
_mongo_lock = asyncio.Lock()

# SQLite schema version stamped in PRAGMA user_version. 2 added the index on
# api_key.secret.
SQLITE_SCHEMA_VERSION = 2

# Default serverSelectionTimeoutMS for Mongo clients (see MongoDatabase._connect).
SERVER_SELECTION_TIMEOUT_MS = 5000

# Default socketTimeoutMS: pymongo's own default is no timeout at all, so a
# Mongo that stops answering on an open connection (frozen pod, lost node,
# network partition -- no RST) made every operation on it wait forever.
SOCKET_TIMEOUT_MS = 10000


async def shutdown_all():
    """Close every process-global database client.

    Called from the app's on_cleanup and at the end of a ctl command, because
    MongoDatabase.close() is a no-op (see there) and something has to actually
    tear the pool down."""
    async with _mongo_lock:
        while _mongo_clients:
            _, db = _mongo_clients.popitem()
            db.db.close()
            logger.debug("Closed shared Mongo client")

sqlite3.register_adapter(datetime.datetime, lambda d: d.isoformat())
sqlite3.register_adapter(decimal.Decimal, float)


def _decimal_to_bson(value):
    """Map a Decimal to the type stored in Mongo: an int when the value is an
    exact integer, otherwise a bson Decimal128. Token counts stay ints; audio
    seconds may be fractional and become Decimal128."""
    import bson

    with decimal.localcontext() as ctx:
        ctx.clear_flags()
        i = value.to_integral_exact(context=ctx)
        if not ctx.flags[decimal.Inexact]:
            return int(i)

    return bson.decimal128.Decimal128(value)


def _billing_document(user, time, resources, request_id):
    """Build the cgc.billing_record document for one successful request.

    Pure (no I/O) so the exact stored shape is unit-testable. ``request_id`` is
    persisted for traceability/reconciliation (it was previously dropped on the
    Mongo path)."""
    return {
        "cluster_id": None,
        "namespace": user["_namespace"],
        "name": "",
        "revision": 1,
        "created_at": time,
        "deleted_at": None,
        "resources": resources,
        "type": "oneoff",
        "k8s_uid": None,
        "user_id": user["_user_id"],
        "api_key_id": user["id"],
        "org_id": user["_org_id"],
        "tier": user["_tier"],
        "request_id": str(request_id),
        "revision_synced": None,
    }


def billing_document_mongo(user, time, resources, request_id):
    """The billing document exactly as inserted into Mongo, with its _id.

    The _id is assigned here, once, by the client (an ObjectId, the same type
    the driver would generate itself) so that every later attempt to insert
    the SAME record -- an in-request retry, or a replay from the billing
    buffer, possibly by another replica -- is idempotent: a duplicate _id
    means the record is already stored.

    Decimal resources are converted to their stored BSON form up front (the
    same conversion DecimalCodec applies on insert) so the document is plain
    BSON and survives a JSON round trip through the buffer unchanged."""
    import bson

    doc = _billing_document(user, time, resources, request_id)
    doc["resources"] = {
        k: _decimal_to_bson(v) if isinstance(v, decimal.Decimal) else v
        for k, v in resources.items()}
    return {"_id": bson.ObjectId(), **doc}


async def get_db(uri, req=None):
    if req is not None and "db" in req:
        return req["db"]

    if uri.startswith("mongodb://"):
        db = await MongoDatabase.create(uri)
    elif uri.startswith("sqlite://"):
        db = await SqliteDatabase.create(uri)
    else:
        raise ValueError("Unrecognized URI scheme: \"%s\"" % uri)

    if req is not None:
        req["db"] = db

    return db


class DatabaseError(Exception):
    pass


class MongoDatabase:
    @classmethod
    async def create(cls, uri):
        # Fast path: a client for this URI already exists. Checked before the
        # lock so the steady state costs one dict lookup and never awaits.
        db = _mongo_clients.get(uri)
        if db is not None:
            return db

        async with _mongo_lock:
            # Re-check: several requests can miss the fast path concurrently on
            # a cold start and queue here; only the first may build a client.
            db = _mongo_clients.get(uri)
            if db is not None:
                return db

            db = await cls._connect(uri)
            _mongo_clients[uri] = db
            return db

    @classmethod
    async def _connect(cls, uri):
        import bson
        import motor.motor_asyncio
        import pymongo.errors
        import pymongo.server_api

        class DecimalCodec(bson.codec_options.TypeCodec):
            python_type = decimal.Decimal
            bson_type = bson.decimal128.Decimal128

            def transform_python(self, value):
                return _decimal_to_bson(value)

            def transform_bson(self, value):
                return value.to_decimal()

        self = cls()

        # pymongo's default server selection timeout is 30 s: during a Mongo
        # outage every auth lookup, billing write and health ping would hang
        # that long. Its default socket timeout is infinite: when Mongo stops
        # answering on an already open connection, the billing write held the
        # client's request forever (never buffered) and the health ping never
        # returned, so /readyz stayed 200 and llmproxy_db_up stayed 1.
        # A URI that sets either option itself wins.
        opts = {}
        if "serverselectiontimeoutms" not in uri.lower():
            opts["serverSelectionTimeoutMS"] = SERVER_SELECTION_TIMEOUT_MS
        if "sockettimeoutms" not in uri.lower():
            opts["socketTimeoutMS"] = SOCKET_TIMEOUT_MS

        self.db = motor.motor_asyncio.AsyncIOMotorClient(uri,
            tz_aware=True, connect=True,
            server_api=pymongo.server_api.ServerApi('1'), **opts)

        treg = bson.codec_options.TypeRegistry([DecimalCodec()])
        self.copt = bson.codec_options.CodecOptions(type_registry=treg)

        try:
            await self.db.admin.command("ping")
        except pymongo.errors.PyMongoError as e:
            # The client was never published to _mongo_clients, so nothing
            # else would ever close it: without this every failed attempt (the
            # startup retry loop makes many) leaks a pool and monitor threads.
            self.db.close()
            raise DatabaseError(e) from e
        logger.debug("Connected to database")

        return self

    async def ping(self):
        import pymongo.errors

        try:
            await self.db.admin.command("ping")
        except pymongo.errors.PyMongoError as e:
            raise DatabaseError(e) from e

    async def close(self):
        # Deliberately a no-op. The close_db middleware calls close() after
        # every request; the Mongo client is process-global and must survive
        # that. Motor does its own topology monitoring and reconnection, so a
        # long-lived client rides out a Mongo blip better than a fresh one per
        # request would. shutdown_all() does the real teardown.
        pass

    async def user_create(self, secret_hash, expires=None, comment=None):
        raise NotImplementedError("not implemented for MongoDB")

    # The fields user_list() reads; the queries fetch only these (plus _id,
    # which Mongo always returns). A field used below but missing here reads
    # as absent, with no error, so add any new one to its list.
    KEY_FIELDS = ("user_id", "secret", "date_expiry", "comment")
    ACCOUNT_FIELDS = ("namespace", "org_id", "subscription_level")

    async def user_list(self, secret_hash="", include_expired=False,
            exact=False):
        # Mongo always matches the full digest; `exact` is accepted for
        # interface parity with SQLite.
        import bson.errors
        import pymongo.errors

        if secret_hash == "":
            raise NotImplementedError("not implemented for MongoDB")
        if include_expired:
            raise NotImplementedError("not implemented for MongoDB")

        try:
            key = await self.db["cgc"]["api_keys"].find_one({
                "access_level": "LLM",
                "secret": secret_hash,
                "$or": [
                    {"date_expiry": None},
                    {"date_expiry": {"$gt": datetime.datetime.now(datetime.UTC)}},
                ],
            }, self.KEY_FIELDS)
            if key is None:
                return []

            user_id = key.get("user_id")
            if user_id is None:
                logger.warning("LLM API key %s has no user_id; rejecting it",
                    key.get("_id"))
                return []

            # The platform disables an account by setting rest_users.disabled
            # (cgc-server disable_user) without touching its API keys, so the
            # flag has to be checked here or a disabled account keeps using
            # every LLM endpoint. Same filter the platform uses itself.
            user = await self.db["cgc"]["rest_users"].find_one(
                {"_id": user_id, "disabled": {"$ne": True}},
                self.ACCOUNT_FIELDS)
            if user is None:
                return []
        except (pymongo.errors.PyMongoError, bson.errors.BSONError) as e:
            raise DatabaseError(e) from e

        namespace = user.get("namespace")
        if not isinstance(namespace, str) or not namespace:
            # Billing needs the namespace; an incomplete account is not a
            # valid principal (it used to crash with KeyError -> 500).
            logger.warning("Account %s of LLM API key %s has no namespace; "
                "rejecting the key", user_id, key.get("_id"))
            return []

        org_id = user.get("org_id")
        tier = user.get("subscription_level")

        return [{
            "id": key["_id"],
            "_user_id": user_id,
            "_namespace": namespace,
            # Never str(None): a null org_id must not be billed to "None".
            "_org_id": "" if org_id is None else str(org_id),
            "_tier": "" if tier is None else tier,
            "secret": key["secret"],
            "expires": key.get("date_expiry", None),
            "comment": key.get("comment"),
        }]

    async def user_update(self, user, **kwargs):
        raise NotImplementedError("not implemented for MongoDB")

    async def billing_record_add(self, user, time, resources, request_id):
        await self.billing_document_insert(
            billing_document_mongo(user, time, resources, request_id))

    async def billing_document_insert(self, doc):
        """Insert a document built by billing_document_mongo(), idempotently.

        Returns True if it was inserted, False if a record with the same _id
        already exists (an earlier attempt reached the server, or another
        replica replayed it first). Only needs the insert action, which is
        all the llmproxy Mongo role grants."""
        import pymongo.errors

        col = self.db["cgc"].get_collection("billing_record",
            codec_options=self.copt)

        try:
            await col.insert_one(doc)
        except pymongo.errors.DuplicateKeyError as e:
            # Only a duplicate _id means "already stored"; any other unique
            # index violation is a real error and must not be swallowed.
            key = (e.details or {}).get("keyPattern") or {}
            if "_id" in key or "_id_" in str(e):
                return False
            raise DatabaseError(e) from e
        except pymongo.errors.PyMongoError as e:
            raise DatabaseError(e) from e
        return True


class SqliteDatabase:
    @classmethod
    async def create(cls, uri):
        import aiosqlite

        path = uri.removeprefix("sqlite://")
        assert path != uri

        self = cls()
        self.db = await aiosqlite.connect(path)
        logger.debug("Connected to database")

        # user_version is the schema marker (0 = uninitialized). schema.sql is
        # idempotent (CREATE ... IF NOT EXISTS), so re-applying it to any older
        # version is safe: a version-0 database that already has the tables
        # (e.g. one made with `sqlite3 db.sqlite < schema.sql`, which does not
        # stamp user_version) simply heals the marker, and a version-1 database
        # gains what was added since (the api_key.secret index). NOTE: this
        # only supports additive changes; a schema that alters existing
        # tables needs real migrations here, and a divergent table is accepted
        # as-is (surfacing only at query time) rather than failing at startup.
        cur = await self.db.execute("PRAGMA user_version")
        ver, = await cur.fetchone()
        if ver < SQLITE_SCHEMA_VERSION:
            schema = importlib.resources.files("llmproxy") \
                .joinpath("schema.sql").read_text()
            await self.db.executescript(schema)
            await self.db.execute(
                "PRAGMA user_version = %d" % SQLITE_SCHEMA_VERSION)
            logger.info("Initialized database to version %d",
                SQLITE_SCHEMA_VERSION)

        self.db.row_factory = self.dict_factory

        return self

    @staticmethod
    def dict_factory(cursor, row):
        fields = [column[0] for column in cursor.description]
        return {key: value for key, value in zip(fields, row)}

    async def close(self):
        await self.db.close()
        logger.debug("Closed database connection")

    async def user_create(self, secret_hash, expires=None, comment=None):
        id_ = str(uuid.uuid4())

        try:
            await self.db.execute("""
                INSERT INTO api_key (id, secret, type, expires, comment)
                VALUES (?, ?, 'LLM', ?, ?)
                """, (id_, secret_hash, expires, comment))
            # Inside the try: a failed commit (disk full, I/O error, lock
            # timeout) must surface as DatabaseError like a failed INSERT,
            # so callers (billing above all) fail loud instead of losing it.
            await self.db.commit()
        except sqlite3.DatabaseError as e:
            raise DatabaseError(e) from e

        return id_

    async def user_list(self, secret_hash="", include_expired=False,
            exact=False):
        # expires is stored as an ISO 8601 string ("2026-11-30T08:50:54+00:00",
        # see the adapter above). Comparing it as TEXT with datetime()
        # ("2026-11-30 08:50:55") is wrong within the same day ('T' sorts after
        # ' '), which kept a revoked key working until midnight UTC. julianday()
        # parses both forms, honours the UTC offset, and yields NULL for a value
        # it cannot parse, so such a key fails closed.
        #
        # exact: the auth path matches the full digest. The prefix match (LIKE)
        # is only for `llmproxyctl user list <hash-prefix>`.
        secret_cond = "secret = ?" if exact else "secret LIKE ? || '%'"
        try:
            cur = await self.db.execute("""
                SELECT id, secret, expires,
                    CASE WHEN expires IS NULL
                            OR julianday(expires) > julianday('now')
                        THEN 'active' ELSE 'expired' END AS status,
                    IFNULL(comment, '') AS comment
                FROM api_key
                WHERE type = 'LLM' AND %s
                    AND (? OR expires IS NULL
                        OR julianday(expires) > julianday('now'))
                """ % secret_cond, (secret_hash, include_expired))
        except sqlite3.DatabaseError as e:
            raise DatabaseError(e) from e

        rows = await cur.fetchall()
        await cur.close()

        return rows

    async def user_update(self, user, **kwargs):
        assert kwargs.keys() <= {"expires", "comment"}
        try:
            if "expires" in kwargs:
                await self.db.execute("""
                    UPDATE api_key SET expires = ? WHERE id = ?
                    """, (kwargs["expires"], user["id"]))
            if "comment" in kwargs:
                await self.db.execute("""
                    UPDATE api_key SET comment = ? WHERE id = ?
                    """, (kwargs["comment"], user["id"]))
            # Inside the try: a failed commit (disk full, I/O error, lock
            # timeout) must surface as DatabaseError like a failed INSERT,
            # so callers (billing above all) fail loud instead of losing it.
            await self.db.commit()
        except sqlite3.DatabaseError as e:
            raise DatabaseError(e) from e

    async def billing_record_add(self, user, time, resources, request_id):
        try:
            for name, quant in resources.items():
                await self.db.execute("""
                    INSERT INTO event_oneoff
                        (created, api_key, product, quantity, rid)
                    VALUES (?, ?, ?, ?, ?)
                    """, (time, user["id"], name, quant, str(request_id)))
            # Inside the try: a failed commit (disk full, I/O error, lock
            # timeout) must surface as DatabaseError like a failed INSERT,
            # so callers (billing above all) fail loud instead of losing it.
            await self.db.commit()
        except sqlite3.DatabaseError as e:
            raise DatabaseError(e) from e
