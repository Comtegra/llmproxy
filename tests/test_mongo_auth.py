"""MongoDatabase.user_list: the joined platform account must be usable.

The CGC platform disables an account by setting rest_users.disabled = True
(cgc-server MongoClient.disable_user) and leaves its api_keys alone, so the
proxy must honour the flag. Incomplete account data must reject the key (401)
instead of crashing the request with a KeyError (500).
"""

import unittest
import unittest.mock

import bson.errors

from llmproxy import db


class _Collection:
    def __init__(self, docs, error=None):
        self.docs = docs
        self.error = error
        self.queries = []

    async def find_one(self, query):
        self.queries.append(query)
        if self.error is not None:
            raise self.error
        for doc in self.docs:
            if _matches(doc, query):
                return doc
        return None


def _matches(doc, query):
    for field, cond in query.items():
        if field == "$or":
            continue  # expiry, not under test here
        if isinstance(cond, dict):
            if "$ne" in cond and doc.get(field) == cond["$ne"]:
                return False
        elif doc.get(field) != cond:
            return False
    return True


def _mongo(keys, users, users_error=None):
    inst = db.MongoDatabase()
    inst.db = {"cgc": {
        "api_keys": _Collection(keys),
        "rest_users": _Collection(users, users_error),
    }}
    return inst


def _key(**kw):
    doc = {"_id": "k1", "access_level": "LLM", "secret": "abc",
        "user_id": "u1", "date_expiry": None, "comment": "c"}
    doc.update(kw)
    return doc


def _user(**kw):
    doc = {"_id": "u1", "namespace": "ns", "org_id": "o1",
        "subscription_level": "basic", "disabled": False}
    doc.update(kw)
    return doc


class TestMongoUserList(unittest.IsolatedAsyncioTestCase):
    async def test_active_account(self):
        rows = await _mongo([_key()], [_user()]).user_list("abc", exact=True)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["_namespace"], "ns")
        self.assertEqual(rows[0]["_org_id"], "o1")
        self.assertEqual(rows[0]["_user_id"], "u1")

    async def test_account_without_disabled_field_is_active(self):
        user = _user()
        del user["disabled"]
        rows = await _mongo([_key()], [user]).user_list("abc", exact=True)
        self.assertEqual(len(rows), 1)

    async def test_disabled_account_is_rejected(self):
        mongo = _mongo([_key()], [_user(disabled=True)])
        self.assertEqual(await mongo.user_list("abc", exact=True), [])
        query = mongo.db["cgc"]["rest_users"].queries[0]
        self.assertEqual(query["disabled"], {"$ne": True})

    async def test_key_without_user_id_is_rejected(self):
        key = _key()
        del key["user_id"]
        with self.assertLogs("llmproxy.db", "WARNING"):
            rows = await _mongo([key], [_user()]).user_list("abc")
        self.assertEqual(rows, [])

    async def test_account_without_namespace_is_rejected(self):
        for namespace in (None, "", 5):
            with self.subTest(namespace=namespace):
                user = _user(namespace=namespace)
                with self.assertLogs("llmproxy.db", "WARNING"):
                    rows = await _mongo([_key()], [user]).user_list("abc")
                self.assertEqual(rows, [])

        user = _user()
        del user["namespace"]
        with self.assertLogs("llmproxy.db", "WARNING"):
            self.assertEqual(await _mongo([_key()], [user]).user_list("abc"),
                [])

    async def test_null_org_id_is_not_the_string_none(self):
        rows = await _mongo([_key()], [_user(org_id=None)]).user_list("abc")
        self.assertEqual(rows[0]["_org_id"], "")
        user = _user()
        del user["org_id"]
        rows = await _mongo([_key()], [user]).user_list("abc")
        self.assertEqual(rows[0]["_org_id"], "")

    async def test_bson_error_is_database_error(self):
        mongo = _mongo([_key()], [], users_error=bson.errors.InvalidBSON("x"))
        with self.assertRaises(db.DatabaseError):
            await mongo.user_list("abc")


if __name__ == "__main__":
    unittest.main()
