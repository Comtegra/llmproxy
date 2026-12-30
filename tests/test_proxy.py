import asyncio
import contextlib
import decimal
import gc
import hashlib
import importlib
import importlib.resources
import json
import os
import sqlite3
import sys
import tempfile
import time
import unittest
import warnings
import weakref
from unittest import mock

import aiohttp
import aiohttp.test_utils
import prometheus_client

from llmproxy import auth, config, files, provenance, proxy, ratelimit
from llmproxy import app as app_module
from llmproxy.app import create_app, reload_config
from llmproxy.db import get_db

from . import mockbackend


class LLMProxyAppTestCase(aiohttp.test_utils.AioHTTPTestCase):
    async def asyncSetUp(self):
        # Don't care about type checkers
        warnings.simplefilter("ignore", category=aiohttp.web.NotAppKeyWarning)

        # The auth cache is process-global and every test builds a fresh
        # database, so it has to be dropped between cases or one test's key
        # lookup satisfies the next test's request.
        auth.flush_cache()

        # The mock marker takes test controls as extra form fields.
        patcher = mock.patch.object(files, "FORM_FIELDS",
            files.FORM_FIELDS | mockbackend.CONTROL_FIELDS)
        patcher.start()
        self.addCleanup(patcher.stop)
        # Most conversion tests poll a delivered result again; the cooldown
        # has tests of its own. Its state is process-global.
        patcher = mock.patch.object(files, "DEFAULT_REDELIVERY_INTERVAL", 0)
        patcher.start()
        self.addCleanup(patcher.stop)
        files._delivered.clear()

        self.backend = aiohttp.test_utils.TestServer(mockbackend.create_app())
        await self.backend.start_server()

        await super().asyncSetUp()

    async def asyncTearDown(self):
        # Close the client (and with it the server) BEFORE unlinking the
        # database file: the server's graceful shutdown waits out in-flight
        # handlers (handler_cancellation=False -- a billing-critical pin),
        # and a handler that still holds its request-scoped db connection
        # would otherwise keep the file locked while the test unlinks it.
        await super().asyncTearDown()
        os.close(self.db_fd)
        os.unlink(self.db_path)

    @contextlib.asynccontextmanager
    async def metrics_get(self, **kwargs):
        """GET the metrics endpoint on its own listener ([metrics] port)."""
        async with aiohttp.ClientSession() as s:
            async with s.get("http://127.0.0.1:%d/metrics" % self.metrics_port,
                    **kwargs) as res:
                yield res

    async def get_application(self):
        self.db_fd, self.db_path = tempfile.mkstemp()
        self.metrics_port = aiohttp.test_utils.unused_port()

        url = "http://%s:%d" % (self.backend.host, self.backend.port)
        app = await create_app({
            "timeout_connect": 1,
            "timeout_read": 1,
            "max_json_body": 1024 * 1024,
            "metrics": {"host": "127.0.0.1", "port": self.metrics_port},
            "db": {"uri": "sqlite://%s" % self.db_path},
            # All backends point at the one mock server; each non-chat type
            # gets its own alias so the endpoint/type check lets it through.
            "backends": {
                "mymodel": {
                    "url": url,
                    "token": "mybackendtoken",
                    "device": "none",
                    "type": "chat",
                    "max_model_len": 12345,
                },
                "nolimit": {
                    "url": url,
                    "token": "secret-backend-token",
                    "device": "none",
                    "type": "chat",
                    "model": "mymodel",
                    "verify_ssl": False,
                },
                "slowok": {
                    "url": url,
                    "token": "mybackendtoken",
                    "device": "none",
                    "type": "chat",
                    "model": "mymodel",
                    "timeout": 5,
                },
                "myembedding": {
                    "url": url,
                    "token": "mybackendtoken",
                    "device": "none",
                    "type": "embedding",
                    "model": "mymodel",
                },
                "mywhisper": {
                    "url": url,
                    "token": "mybackendtoken",
                    "device": "none",
                    "type": "transcription",
                },
                "mymarker": {
                    "url": url,
                    "token": "mybackendtoken",
                    "device": "none",
                    "type": "conversion",
                },
            },
        })

        # Insert test user
        secret = hashlib.sha256("mytoken".encode()).hexdigest()
        db = await get_db(app["config"]["db"]["uri"])
        await db.db.execute("""
            INSERT INTO api_key (id, secret, type) VALUES ('myuser', ?, 'LLM')
            """, (secret,))
        await db.db.commit()
        await db.close()

        return app

    async def insert_key(self, token, id_, comment=None):
        """Insert an api_key row straight into the test database."""
        secret = hashlib.sha256(token.encode()).hexdigest()
        db = await get_db(self.app["config"]["db"]["uri"])
        await db.db.execute(
            "INSERT INTO api_key (id, secret, type, comment) "
            "VALUES (?, ?, 'LLM', ?)", (id_, secret, comment))
        await db.db.commit()
        await db.close()

    async def stalled_client(self, path, body):
        """Send a POST from a raw socket that then never reads the answer;
        return (reader, writer)."""
        raw = json.dumps(body).encode()
        reader, writer = await asyncio.open_connection(self.server.host,
            self.server.port)
        writer.write(("POST %s HTTP/1.1\r\nHost: test\r\n"
            "Authorization: Bearer mytoken\r\n"
            "Content-Type: application/json\r\nContent-Length: %d\r\n\r\n"
            % (path, len(raw))).encode() + raw)
        await writer.drain()
        return reader, writer

    async def assert_cut_off(self, reader):
        """The proxy drops a client that stopped reading (timeout_read, 1 s
        in tests) and frees its concurrency slot."""
        with self.assertLogs(self.app.logger, level="WARNING") as logs:
            for held in (True, False):
                for _ in range(800):
                    if bool(ratelimit._concurrency) == held:
                        break
                    await asyncio.sleep(0.01)
                self.assertEqual(bool(ratelimit._concurrency), held)
        self.assertIn("stopped reading", "\n".join(logs.output))
        # The connection is gone, though this client never closed it.
        await asyncio.wait_for(reader.read(), 5)
        self.assertTrue(reader.at_eof())

    async def get_events(self, expect=None, timeout=5.0):
        """Read the billed events.

        A STREAMING handler bills after ``write_eof()``, so the client can have
        the complete response in hand while the server is still running its
        billing tail -- reading immediately races the write. Pass ``expect=N``
        to poll until N rows land (or the timeout elapses, so a genuine billing
        failure still fails the assertion rather than hanging).

        Non-streaming handlers bill before responding, and the "must not be
        billed" assertions want the current state, so the default does not
        poll."""
        deadline = time.monotonic() + timeout

        while True:
            db = await get_db(self.app["config"]["db"]["uri"])
            cur = await db.db.execute(
                "SELECT product, quantity FROM event_oneoff")
            rows = await cur.fetchall()
            await db.close()

            if expect is None or len(rows) >= expect \
                    or time.monotonic() >= deadline:
                return rows

            await asyncio.sleep(0.01)


class TestChat(LLMProxyAppTestCase):
    async def test_models_include_public_metadata_only(self):
        req = self.client.request("GET", "/v1/models",
            headers={"Authorization": "Bearer mytoken"})

        async with req as res:
            self.assertEqual(res.status, 200)
            data = await res.json()

        models = {m["id"]: m for m in data["data"]}
        self.assertEqual(models["mymodel"]["max_model_len"], 12345)
        self.assertNotIn("max_model_len", models["nolimit"])
        # model_repo carries the backend's optional real model id (repo name);
        # backends without it expose null.
        self.assertEqual(models["nolimit"]["model_repo"], "mymodel")
        self.assertEqual(models["slowok"]["model_repo"], "mymodel")
        self.assertIsNone(models["mymodel"]["model_repo"])
        # type tells clients which endpoints each model is served on.
        self.assertEqual({name: m["type"] for name, m in models.items()}, {
            "mymodel": "chat", "nolimit": "chat", "slowok": "chat",
            "myembedding": "embedding", "mywhisper": "transcription",
            "mymarker": "conversion"})
        for model in models.values():
            self.assertLessEqual(
                set(model),
                {"id", "object", "created", "owned_by", "type", "device",
                    "model_repo", "max_model_len"},
            )

    async def test_simple(self):
        body = {"model": "mymodel", "messages": [{"role": "user", "content": "hi"}]}
        req = self.client.request("POST", "/v1/chat/completions",
            headers={"Authorization": "Bearer mytoken"}, json=body)

        async with req as res:
            self.assertEqual(res.status, 200)
            self.assertIn("X-Request-ID", res.headers)
            data = await res.json()

        self.assertEqual(data["choices"][0]["message"]["content"], "you said: hi")

        self.assertListEqual(await self.get_events(), [
            {"product": "mymodel/none/prompt", "quantity": 1},
            {"product": "mymodel/none/completion", "quantity": 2},
        ])

    async def test_post_with_query_string_succeeds(self):
        # Claude Code sends every request as POST /v1/messages?beta=true.
        # Joining the raw rel_url drags the query into the backend path
        # ("?" -> %3F), which 404s; the forward must use the path alone.
        cases = [
            ("/v1/messages?beta=true",
                {"model": "mymodel", "max_tokens": 4,
                    "messages": [{"role": "user", "content": "hi"}]}),
            ("/v1/chat/completions?foo=1",
                {"model": "mymodel",
                    "messages": [{"role": "user", "content": "hi"}]}),
        ]
        for path, body in cases:
            with self.subTest(path=path):
                req = self.client.request("POST", path,
                    headers={"Authorization": "Bearer mytoken"}, json=body)

                async with req as res:
                    self.assertEqual(res.status, 200)
                    await res.read()

    async def test_unknown_token(self):
        body = {"model": "mymodel", "messages": [{"role": "user", "content": "hi"}]}
        req = self.client.request("POST", "/v1/chat/completions",
            headers={"Authorization": "Bearer badtoken"}, json=body)

        async with req as res:
            self.assertEqual(res.status, 401)

        self.assertListEqual(await self.get_events(), [])

    async def test_blank_token(self):
        body = {"model": "mymodel", "messages": [{"role": "user", "content": "hi"}]}
        req = self.client.request("POST", "/v1/chat/completions",
            headers={"Authorization": "Bearer "}, json=body)

        async with req as res:
            self.assertEqual(res.status, 401)

        self.assertListEqual(await self.get_events(), [])

    async def test_4xx_forwarded(self):
        body = {"model": "mymodel", "_trigger_error": 400,
            "messages": [{"role": "user", "content": "hi"}]}
        req = self.client.request("POST", "/v1/chat/completions",
            headers={"Authorization": "Bearer mytoken"}, json=body)

        async with req as res:
            self.assertEqual(res.status, 400)
            data = await res.json()
            self.assertEqual(data["error"]["message"], "Input too long")

        self.assertListEqual(await self.get_events(), [])

    async def test_backend_error_body_is_not_logged(self):
        # Backends quote the prompt in their errors. The client still gets
        # the error; the log gets its status and size only.
        body = {"model": "mymodel", "_trigger_error": "echo400",
            "messages": [{"role": "user", "content": "private prompt text"}]}
        req = self.client.request("POST", "/v1/chat/completions",
            headers={"Authorization": "Bearer mytoken"}, json=body)

        with self.assertLogs(self.app.logger, level="ERROR") as logs:
            async with req as res:
                self.assertEqual(res.status, 400)
                data = await res.json()
        self.assertIn("private prompt text", data["error"]["message"])
        self.assertIn("status=400", logs.output[0])
        self.assertNotIn("private prompt text", "\n".join(logs.output))

    async def test_422_forwarded(self):
        body = {"model": "mymodel", "_trigger_error": 422,
            "messages": [{"role": "user", "content": "hi"}]}
        req = self.client.request("POST", "/v1/chat/completions",
            headers={"Authorization": "Bearer mytoken"}, json=body)

        async with req as res:
            self.assertEqual(res.status, 422)
            self.assertIn("X-Request-ID", res.headers)
            data = await res.json()
            self.assertEqual(data["error"]["message"], "Context length exceeded")

        self.assertListEqual(await self.get_events(), [])

    async def test_unexpected_2xx_masked(self):
        body = {"model": "mymodel", "_trigger_error": 201,
            "messages": [{"role": "user", "content": "hi"}]}
        req = self.client.request("POST", "/v1/chat/completions",
            headers={"Authorization": "Bearer mytoken"}, json=body)

        async with req as res:
            self.assertEqual(res.status, 502)

        self.assertListEqual(await self.get_events(), [])

    async def test_5xx_masked(self):
        body = {"model": "mymodel", "_trigger_error": 500,
            "messages": [{"role": "user", "content": "hi"}]}
        req = self.client.request("POST", "/v1/chat/completions",
            headers={"Authorization": "Bearer mytoken"}, json=body)

        async with req as res:
            self.assertEqual(res.status, 502)
            self.assertIn("X-Request-ID", res.headers)

        self.assertListEqual(await self.get_events(), [])

    async def test_context_length_5xx_mapped_to_422(self):
        body = {"model": "mymodel", "_trigger_error": "context500",
            "messages": [{"role": "user", "content": "hi"}]}
        req = self.client.request("POST", "/v1/chat/completions",
            headers={"Authorization": "Bearer mytoken"}, json=body)

        async with req as res:
            self.assertEqual(res.status, 422)
            self.assertIn("X-Request-ID", res.headers)
            data = await res.json()
            self.assertEqual(data["error"]["code"], "context_length_exceeded")

        self.assertListEqual(await self.get_events(), [])

    async def test_slow_backend_returns_504(self):
        body = {"model": "mymodel", "_trigger_error": "slow",
            "messages": [{"role": "user", "content": "hi"}]}
        req = self.client.request("POST", "/v1/chat/completions",
            headers={"Authorization": "Bearer mytoken"}, json=body)

        async with req as res:
            self.assertEqual(res.status, 504)
            self.assertIn("X-Request-ID", res.headers)

        self.assertListEqual(await self.get_events(), [])

    async def test_oversized_stream_event_cuts_the_stream(self):
        # Run-3 #12 / RE-04: one SSE event is read whole, so it has a cap
        # (max_sse_event_bytes). Over it the stream is cut off -- the
        # headers are out, so no error status can follow -- and, like a
        # backend that dies mid-stream, it is not billed.
        self.app["config"]["max_sse_event_bytes"] = 2 ** 20
        body = {"model": "mymodel", "stream": True,
            "_stream_mode": "huge_event",
            "messages": [{"role": "user", "content": "hi"}]}
        with self.assertLogs(self.app.logger, level="ERROR") as logs:
            async with self.client.post("/v1/chat/completions", json=body,
                    headers={"Authorization": "Bearer mytoken"}) as res:
                self.assertEqual(res.status, 200)
                with self.assertRaises(aiohttp.ClientPayloadError):
                    await res.read()
        self.assertIn("SSE event larger than 1048576 bytes",
            "\n".join(logs.output))
        self.assertListEqual(await self.get_events(), [])

    async def test_streaming_response_includes_request_id(self):
        body = {"model": "mymodel", "stream": True,
            "messages": [{"role": "user", "content": "hi"}]}
        req = self.client.request("POST", "/v1/chat/completions",
            headers={"Authorization": "Bearer mytoken"}, json=body)

        async with req as res:
            self.assertEqual(res.status, 200)
            self.assertIn("X-Request-ID", res.headers)
            body = await res.text()
            self.assertIn("data: [DONE]", body)

        self.assertListEqual(await self.get_events(expect=2), [
            {"product": "mymodel/none/prompt", "quantity": 1},
            {"product": "mymodel/none/completion", "quantity": 2},
        ])

    async def test_embeddings_billing(self):
        body = {"model": "myembedding", "input": "hello"}
        req = self.client.request("POST", "/v1/embeddings",
            headers={"Authorization": "Bearer mytoken"}, json=body)

        async with req as res:
            self.assertEqual(res.status, 200)
            data = await res.json()

        self.assertEqual(data["usage"]["prompt_tokens"], 7)
        self.assertListEqual(await self.get_events(), [
            {"product": "myembedding/none/embedding", "quantity": 7},
        ])

    async def test_audio_transcription_billing(self):
        form = aiohttp.FormData()
        form.add_field("model", "mywhisper")
        form.add_field("file", b"RIFFfake-audio", filename="a.wav",
            content_type="audio/wav")
        req = self.client.request("POST", "/v1/audio/transcriptions",
            headers={"Authorization": "Bearer mytoken"}, data=form)

        async with req as res:
            self.assertEqual(res.status, 200)
            data = await res.json()

        # Billed per second of audio; fractional durations must survive.
        self.assertEqual(data["duration"], 12.5)
        self.assertListEqual(await self.get_events(), [
            {"product": "mywhisper/none/transcription", "quantity": 12.5},
        ])

    async def test_repeated_multipart_fields_rejected(self):
        # LP-05: model=cheap&model=other routed and billed by the first copy
        # while the backend received both.
        cases = (
            ("/v1/audio/transcriptions", "model", ["mywhisper", "mymarker"]),
            ("/v1/audio/transcriptions", "file", None),
            ("/v1/files/convert", "model", ["mymarker", "mymarker"]),
            ("/v1/files/convert", "file", None),
        )
        for path, key, values in cases:
            with self.subTest(path=path, key=key):
                model = "mywhisper" if "audio" in path else "mymarker"
                form = aiohttp.FormData()
                for v in values or [model]:
                    form.add_field("model", v)
                for _ in range(2 if key == "file" else 1):
                    form.add_field("file", b"RIFFfake", filename="a.wav",
                        content_type="audio/wav")
                before = len(self.backend.app["paths"])
                async with self.client.post(path, data=form,
                        headers={"Authorization": "Bearer mytoken"}) as res:
                    self.assertEqual(res.status, 400)
                    self.assertEqual((await res.json())["error"]["param"],
                        key)
                self.assertEqual(len(self.backend.app["paths"]), before)
        self.assertListEqual(await self.get_events(), [])

    async def test_transcription_stream_is_not_forwarded(self):
        form = aiohttp.FormData()
        form.add_field("model", "mywhisper")
        form.add_field("stream", "true")
        form.add_field("file", b"RIFFfake", filename="a.wav",
            content_type="audio/wav")
        async with self.client.post("/v1/audio/transcriptions", data=form,
                headers={"Authorization": "Bearer mytoken"}) as res:
            self.assertEqual(res.status, 200)
        sent = self.backend.app["transcription_forms"][-1]
        self.assertNotIn("stream", sent)
        self.assertEqual(sent["model"], ["mywhisper"])

    async def test_file_convert_billing(self):
        form = aiohttp.FormData()
        form.add_field("model", "mymarker")
        form.add_field("_pages", "5")
        form.add_field("file", b"%PDF-1.4 fake", filename="doc.pdf",
            content_type="application/pdf")
        req = self.client.request("POST", "/v1/files/convert",
            headers={"Authorization": "Bearer mytoken"}, data=form)

        async with req as res:
            self.assertEqual(res.status, 200)
            self.assertIn("X-Request-ID", res.headers)
            data = await res.json()

        self.assertTrue(data["success"])
        self.assertEqual(data["output"], "# Converted\n\nhello")
        self.assertEqual(data["page_count"], 5)
        # Billed per page; quantity = page_count).
        self.assertListEqual(await self.get_events(), [
            {"product": "mymarker/none/conversion", "quantity": 5},
        ])

    async def test_file_convert_missing_page_count_fails_loud(self):
        form = aiohttp.FormData()
        form.add_field("model", "mymarker")
        form.add_field("_omit_page_count", "1")
        form.add_field("file", b"%PDF-1.4 fake", filename="doc.pdf",
            content_type="application/pdf")
        req = self.client.request("POST", "/v1/files/convert",
            headers={"Authorization": "Bearer mytoken"}, data=form)

        async with req as res:
            self.assertEqual(res.status, 502)

        self.assertListEqual(await self.get_events(), [])

    async def test_file_convert_failure_not_billed(self):
        form = aiohttp.FormData()
        form.add_field("model", "mymarker")
        form.add_field("_fail", "1")
        form.add_field("file", b"%PDF-1.4 fake", filename="doc.pdf",
            content_type="application/pdf")
        req = self.client.request("POST", "/v1/files/convert",
            headers={"Authorization": "Bearer mytoken"}, data=form)

        async with req as res:
            self.assertEqual(res.status, 422)
            data = await res.json()

        self.assertEqual(data["error"]["code"], "conversion_failed")
        self.assertListEqual(await self.get_events(), [])

    async def test_file_convert_requires_file(self):
        # Plain string-only FormData is urlencoded (415); include a file field
        # under the wrong name so we still hit multipart + the handler guard.
        form = aiohttp.FormData()
        form.add_field("model", "mymarker")
        form.add_field("not_file", b"%PDF-1.4", filename="doc.pdf",
            content_type="application/pdf")
        req = self.client.request("POST", "/v1/files/convert",
            headers={"Authorization": "Bearer mytoken"}, data=form)

        async with req as res:
            self.assertEqual(res.status, 422)

        self.assertListEqual(await self.get_events(), [])

    async def test_streaming_usage_in_trailing_chunk(self):
        # Realistic vLLM: usage arrives in a separate trailing chunk, not the
        # content chunk. The proxy must keep the last non-[DONE] chunk.
        body = {"model": "mymodel", "stream": True,
            "_stream_mode": "split_usage",
            "messages": [{"role": "user", "content": "hi"}]}
        req = self.client.request("POST", "/v1/chat/completions",
            headers={"Authorization": "Bearer mytoken"}, json=body)

        async with req as res:
            self.assertEqual(res.status, 200)
            text = await res.text()
            self.assertIn("data: [DONE]", text)

        self.assertListEqual(await self.get_events(expect=2), [
            {"product": "mymodel/none/prompt", "quantity": 1},
            {"product": "mymodel/none/completion", "quantity": 2},
        ])

    async def test_per_backend_timeout_allows_slow_backend(self):
        # Global sock_read=1 would 504 a 2s backend; a backend with a long
        # per-backend timeout waits and still bills.
        body = {"model": "slowok", "_trigger_error": "slow",
            "messages": [{"role": "user", "content": "hi"}]}
        req = self.client.request("POST", "/v1/chat/completions",
            headers={"Authorization": "Bearer mytoken"}, json=body)

        async with req as res:
            self.assertEqual(res.status, 200)

        self.assertListEqual(await self.get_events(), [
            {"product": "slowok/none/prompt", "quantity": 1},
            {"product": "slowok/none/completion", "quantity": 2},
        ])

    async def test_large_audio_upload_accepted(self):
        # A >1 MiB upload must not be rejected: aiohttp's default client_max_size
        # is 1 MiB, and the app raises it so audio works.
        big = b"\x00" * (2 * 1024 * 1024)
        form = aiohttp.FormData()
        form.add_field("model", "mywhisper")
        form.add_field("file", big, filename="a.wav",
            content_type="audio/wav")
        req = self.client.request("POST", "/v1/audio/transcriptions",
            headers={"Authorization": "Bearer mytoken"}, data=form)

        async with req as res:
            self.assertEqual(res.status, 200)

        self.assertListEqual(await self.get_events(), [
            {"product": "mywhisper/none/transcription", "quantity": 12.5},
        ])

    async def _transcribe(self, *fields, file=b"RIFFfake"):
        form = aiohttp.FormData()
        form.add_field("model", "mywhisper")
        for name, value in fields:
            form.add_field(name, value)
        form.add_field("file", file, filename="a.wav",
            content_type="audio/wav")
        seen = len(self.backend.app["transcription_forms"])
        req = self.client.request("POST", "/v1/audio/transcriptions",
            headers={"Authorization": "Bearer mytoken"}, data=form)
        async with req as res:
            data = await res.json()
            return (res.status, data,
                self.backend.app["transcription_forms"][seen:])

    async def test_large_form_field_rejected(self):
        # Run-3 #10: a non-file form field used to be buffered whole, up to
        # client_max_size (2 GiB). It is capped at max_form_field (64 KiB by
        # default) and refused with 413 before the backend is called; a file
        # part above that size is still accepted.
        status, _, forms = await self._transcribe(
            ("prompt", "p" * (64 * 1024)), file=b"\x00" * (256 * 1024))
        self.assertEqual(status, 200)
        self.assertEqual(forms[0]["prompt"], ["p" * (64 * 1024)])

        status, data, forms = await self._transcribe(
            ("prompt", "p" * (64 * 1024 + 1)))
        self.assertEqual(status, 413)
        self.assertEqual(data["error"]["type"], "invalid_request_error")
        self.assertIn("'prompt' is too large", data["error"]["message"])
        self.assertEqual(forms, [])

        # A non-text field (kept as bytes), sent chunked, is capped too.
        async def body():
            yield (b'--xyz\r\nContent-Disposition: form-data; name="model"'
                b'\r\n\r\nmywhisper\r\n--xyz\r\nContent-Disposition: '
                b'form-data; name="prompt"\r\nContent-Type: '
                b"application/octet-stream\r\n\r\n")
            for _ in range(1024):
                yield b"p" * 1024
            yield b"\r\n--xyz--\r\n"
        req = self.client.request("POST", "/v1/audio/transcriptions",
            data=body(), headers={"Authorization": "Bearer mytoken",
                "Content-Type": "multipart/form-data; boundary=xyz"})
        async with req as res:
            self.assertEqual(res.status, 413)
        self.assertEqual(len(self.backend.app["transcription_forms"]), 1)

        self.app["config"]["max_form_field"] = 16
        status, _, forms = await self._transcribe(("prompt", "p" * 17))
        self.assertEqual(status, 413)
        self.assertEqual(forms, [])

        self.assertListEqual(await self.get_events(), [
            {"product": "mywhisper/none/transcription", "quantity": 12.5},
        ])

    async def test_too_many_form_fields_rejected(self):
        # Run-3 #10: the number of parts is bounded too (max_form_fields,
        # 100 by default, file parts included).
        status, _, forms = await self._transcribe(
            *(("x%d" % i, "v") for i in range(98)))
        self.assertEqual(status, 200)
        self.assertEqual(forms[0]["x97"], ["v"])

        status, data, forms = await self._transcribe(
            *(("x%d" % i, "v") for i in range(99)))
        self.assertEqual(status, 413)
        self.assertIn("Too many", data["error"]["message"])
        self.assertEqual(forms, [])

        self.app["config"]["max_form_fields"] = 2
        status, _, forms = await self._transcribe(("x", "v"))
        self.assertEqual(status, 413)
        self.assertEqual(forms, [])

    async def test_unbillable_duration_fails_loud(self):
        # Missing, zero, negative, NaN and Infinity durations are all
        # unbillable -> 502 + no billing (never a corrupt or zero billing row).
        cases = [("_omit_duration", "1"), ("_duration", "zero"),
            ("_duration", "neg"), ("_duration", "nan"), ("_duration", "inf"),
            ("_duration", "true")]
        for field, value in cases:
            with self.subTest(case=value):
                form = aiohttp.FormData()
                form.add_field("model", "mywhisper")
                form.add_field(field, value)
                form.add_field("file", b"RIFFfake", filename="a.wav",
                    content_type="audio/wav")
                req = self.client.request("POST", "/v1/audio/transcriptions",
                    headers={"Authorization": "Bearer mytoken"}, data=form)

                async with req as res:
                    self.assertEqual(res.status, 502)

                self.assertListEqual(await self.get_events(), [])

    async def test_oversized_json_body_rejected(self):
        # A JSON body over max_json_body is rejected with 413 before it is
        # buffered, protecting the text endpoints from a memory-exhaustion DoS.
        big = {"model": "mymodel",
            "messages": [{"role": "user", "content": "x" * (2 * 1024 * 1024)}]}
        req = self.client.request("POST", "/v1/chat/completions",
            headers={"Authorization": "Bearer mytoken"}, json=big)

        async with req as res:
            self.assertEqual(res.status, 413)

        self.assertListEqual(await self.get_events(), [])

    async def test_oversized_json_body_on_upload_route_rejected(self):
        # Run-3 #15: only multipart bodies are exempt from max_json_body on
        # the upload routes. A JSON body there is capped like on any other
        # route, whether it declares its length or is sent chunked.
        big = json.dumps({"model": "mywhisper",
            "x": "x" * (2 * 1024 * 1024)}).encode()

        async def gen():
            for i in range(0, len(big), 1024):
                yield big[i:i + 1024]

        for path in ("/v1/audio/transcriptions", "/v1/files/convert"):
            for name, data in (("content-length", big), ("chunked", gen)):
                with self.subTest(path=path, body=name):
                    seen = len(self.backend.app["paths"])
                    req = self.client.request("POST", path, data=(
                            data() if callable(data) else data),
                        headers={"Authorization": "Bearer mytoken",
                            "Content-Type": "application/json"})
                    async with req as res:
                        self.assertEqual(res.status, 413)
                    self.assertEqual(self.backend.app["paths"][seen:], [])

        self.assertListEqual(await self.get_events(), [])

    async def test_oversized_chunked_body_rejected(self):
        # The cap must also hold for a chunked body (no Content-Length), which
        # would slip past a Content-Length-only check.
        async def gen():
            for _ in range(2 * 1024):  # ~2 MiB in 1 KiB chunks
                yield b"x" * 1024

        req = self.client.request("POST", "/v1/chat/completions",
            headers={"Authorization": "Bearer mytoken",
                "Content-Type": "application/json"}, data=gen())

        async with req as res:
            self.assertEqual(res.status, 413)

        self.assertListEqual(await self.get_events(), [])

    async def test_compressed_body_rejected_before_auth(self):
        # LP-10: a small deflate body used to be inflated in full by the HTTP
        # parser before auth or any size limit ran. Now the body is not
        # decompressed at all and the request is refused with 415, also
        # without an API key and on the upload routes.
        import zlib
        bomb = zlib.compress(b"{" + b" " * (8 * 1024 * 1024) + b"}", 9)
        self.assertLess(len(bomb), 64 * 1024)
        for path, token in (("/v1/chat/completions", "badtoken"),
                ("/v1/chat/completions", "mytoken"),
                ("/v1/audio/transcriptions", "mytoken")):
            for encoding in ("deflate", "gzip", "br", "x-unknown"):
                with self.subTest(path=path, token=token, encoding=encoding):
                    req = self.client.request("POST", path,
                        headers={"Authorization": "Bearer %s" % token,
                            "Content-Type": "application/json",
                            "Content-Encoding": encoding}, data=bomb)
                    async with req as res:
                        self.assertEqual(res.status, 415)

        self.assertListEqual(await self.get_events(), [])

    async def test_request_bodies_are_not_auto_decompressed(self):
        self.assertIs(self.app._handler_args.get("auto_decompress"), False)

    async def test_identity_encoding_accepted(self):
        req = self.client.request("POST", "/v1/chat/completions",
            headers={"Authorization": "Bearer mytoken",
                "Content-Encoding": "identity"},
            json={"model": "mymodel",
                "messages": [{"role": "user", "content": "hi"}]})
        async with req as res:
            self.assertEqual(res.status, 200)

    @staticmethod
    def _multipart_form():
        # A file field (filename set) forces real multipart/form-data encoding;
        # a form of plain string fields would be sent as urlencoded, which
        # proxy.request already rejects on a different path.
        form = aiohttp.FormData()
        form.add_field("model", "mymodel")
        form.add_field("payload", b"x" * 4096, filename="p.bin",
            content_type="application/octet-stream")
        return form

    async def test_multipart_rejected_on_text_endpoints(self):
        # multipart on a JSON endpoint is rejected with 415 in the middleware,
        # BEFORE proxy.request would call post() and buffer the whole body into
        # memory (aiohttp's post() reads each non-file field WHOLE before the
        # size cap is checked -> an authenticated client could OOM the single
        # worker). Without the guard these reach post()+the backend and 502;
        # the 415 (not 502) proves the body was never read and bills nothing.
        for path in ("/v1/chat/completions", "/v1/completions",
                "/v1/embeddings", "/v1/messages", "/v1/responses"):
            with self.subTest(path=path):
                req = self.client.request("POST", path,
                    headers={"Authorization": "Bearer mytoken"},
                    data=self._multipart_form())

                async with req as res:
                    self.assertEqual(res.status, 415)
                    self.assertIn("X-Request-ID", res.headers)

                self.assertListEqual(await self.get_events(), [])

    async def test_multipart_rejected_before_auth(self):
        # The guard lives in limit_request_body, ahead of the handler's auth,
        # so the DoS vector is dropped without even a DB auth lookup: an INVALID
        # token still yields 415, not 401 (which is what it would be if the
        # multipart body reached the handler's auth+post()).
        req = self.client.request("POST", "/v1/chat/completions",
            headers={"Authorization": "Bearer badtoken"},
            data=self._multipart_form())

        async with req as res:
            self.assertEqual(res.status, 415)

        self.assertListEqual(await self.get_events(), [])

    async def test_chunked_nonstream_billed_via_nonstream_path(self):
        # Streaming is detected by Content-Type, not Transfer-Encoding: a
        # non-stream JSON body arriving chunked (buffering proxy / HTTP-2)
        # must still be billed via the non-stream path, not silently dropped.
        body = {"model": "mymodel", "_chunked_nonstream": True,
            "messages": [{"role": "user", "content": "hi"}]}
        req = self.client.request("POST", "/v1/chat/completions",
            headers={"Authorization": "Bearer mytoken"}, json=body)

        async with req as res:
            self.assertEqual(res.status, 200)

        self.assertListEqual(await self.get_events(), [
            {"product": "mymodel/none/prompt", "quantity": 1},
            {"product": "mymodel/none/completion", "quantity": 2},
        ])


class TestModelRouting(LLMProxyAppTestCase):
    """A backend's ``type`` decides which endpoints may reach it."""

    AUTH = {"Authorization": "Bearer mytoken"}

    # One backend alias per type (see get_application).
    MODEL_BY_TYPE = {"chat": "mymodel", "embedding": "myembedding",
        "transcription": "mywhisper", "conversion": "mymarker"}

    # Every model-routed endpoint and the backend type it serves.
    ENDPOINT_TYPES = {
        "/v1/chat/completions": "chat",
        "/v1/completions": "chat",
        "/v1/messages": "chat",
        "/v1/responses": "chat",
        "/v1/embeddings": "embedding",
        "/v1/audio/transcriptions": "transcription",
        "/v1/files/convert": "conversion",
    }

    def _post(self, path, model):
        if path in ("/v1/audio/transcriptions", "/v1/files/convert"):
            form = aiohttp.FormData()
            form.add_field("model", model)
            form.add_field("file", b"payload", filename="f.bin",
                content_type="application/octet-stream")
            return self.client.request("POST", path, headers=self.AUTH,
                data=form)
        body = {"model": model, "max_tokens": 4, "input": "hi",
            "messages": [{"role": "user", "content": "hi"}]}
        return self.client.request("POST", path, headers=self.AUTH, json=body)

    async def test_model_of_another_type_rejected_before_backend(self):
        # Every endpoint x every other type. E.g. chat completions on an
        # embedding model used to be forwarded, answered with generated text
        # and billed as prompt/completion tokens the model has no price for.
        backend_paths = self.backend.app["paths"]
        for path, served in self.ENDPOINT_TYPES.items():
            for model_type, model in self.MODEL_BY_TYPE.items():
                if model_type == served:
                    continue
                with self.subTest(path=path, model=model):
                    seen = len(backend_paths)
                    async with self._post(path, model) as res:
                        self.assertEqual(res.status, 404)
                        self.assertIn("X-Request-ID", res.headers)
                        data = await res.json()

                    if path == "/v1/messages":
                        self.assertEqual(data["type"], "error")
                        self.assertEqual(data["error"]["type"],
                            "not_found_error")
                    else:
                        self.assertEqual(data["error"]["type"],
                            "invalid_request_error")
                        self.assertEqual(data["error"]["code"],
                            "model_not_supported")
                        self.assertEqual(data["error"]["param"], "model")
                    self.assertIn(model, data["error"]["message"])
                    self.assertIn(model_type, data["error"]["message"])
                    self.assertIn(path, data["error"]["message"])

                    self.assertEqual(backend_paths[seen:], [])
                    self.assertListEqual(await self.get_events(), [])

    async def test_type_checked_before_endpoint_body_validation(self):
        # The client is told the model is wrong for this endpoint, not what
        # the endpoint's own body validation would say about the payload.
        form = aiohttp.FormData()
        form.add_field("model", "mywhisper")
        form.add_field("not_file", b"%PDF-1.4", filename="doc.pdf",
            content_type="application/pdf")
        cases = [
            # else 400 stateful_not_supported (responses.force_stateless)
            ("/v1/responses", {"json": {"model": "myembedding", "input": "hi",
                "previous_response_id": "resp_1"}}),
            # else 422 "file is required" (files.prepare_marker_body)
            ("/v1/files/convert", {"data": form}),
        ]
        for path, kwargs in cases:
            with self.subTest(path=path):
                req = self.client.request("POST", path, headers=self.AUTH,
                    **kwargs)
                async with req as res:
                    self.assertEqual(res.status, 404)
                    data = await res.json()
                self.assertEqual(data["error"]["code"], "model_not_supported")

    async def test_unknown_model_is_404_json(self):
        # Was 401 "Incorrect model" (plain text), which clients read as a bad
        # API key (some keep retrying it).
        for path in ("/v1/chat/completions", "/v1/messages",
                "/v1/files/convert"):
            with self.subTest(path=path):
                async with self._post(path, "nosuchmodel") as res:
                    self.assertEqual(res.status, 404)
                    data = await res.json()

                if path == "/v1/messages":
                    self.assertEqual(data["error"]["type"], "not_found_error")
                else:
                    self.assertEqual(data["error"]["code"], "model_not_found")
                    self.assertEqual(data["error"]["param"], "model")
                self.assertIn("'nosuchmodel'", data["error"]["message"])

        self.assertListEqual(await self.get_events(), [])

    async def test_missing_model_is_400_json(self):
        # As in the OpenAI API: a request without a model is malformed, not a
        # request for a model named None.
        req = self.client.request("POST", "/v1/chat/completions",
            headers=self.AUTH,
            json={"messages": [{"role": "user", "content": "hi"}]})
        async with req as res:
            self.assertEqual(res.status, 400)
            data = await res.json()

        self.assertEqual(data["error"]["type"], "invalid_request_error")
        self.assertEqual(data["error"]["param"], "model")
        self.assertEqual(data["error"]["message"],
            "Missing required parameter: 'model'.")
        self.assertListEqual(await self.get_events(), [])

    async def test_rejected_model_does_not_consume_rate_limit(self):
        # The type check runs before ratelimit.slot, so a rejected request
        # must not use up the caller's rpm budget.
        ratelimit.flush()
        self.addCleanup(ratelimit.flush)
        self.app["config"]["rate_limit"] = {"rpm": 1}

        async with self._post("/v1/chat/completions", "myembedding") as res:
            self.assertEqual(res.status, 404)
        async with self._post("/v1/chat/completions", "mymodel") as res:
            self.assertEqual(res.status, 200)


class TestMalformedBody(LLMProxyAppTestCase):
    """A request body the proxy cannot parse or route is the client's fault:
    400 in the client's error format, never a 500 and never forwarded."""

    AUTH = {"Authorization": "Bearer mytoken"}

    # Upload endpoints parse JSON bodies too (only multipart is route-limited).
    PATHS = ("/v1/chat/completions", "/v1/completions", "/v1/messages",
        "/v1/responses", "/v1/embeddings", "/v1/audio/transcriptions",
        "/v1/files/convert")
    UPLOAD_PATHS = ("/v1/audio/transcriptions", "/v1/files/convert")

    def _raw(self, path, body, content_type="application/json"):
        return self.client.request("POST", path, data=body,
            headers={**self.AUTH, "Content-Type": content_type})

    async def _assert_400(self, req, path, param=None):
        seen = len(self.backend.app["paths"])
        async with req as res:
            self.assertEqual(res.status, 400)
            self.assertIn("X-Request-ID", res.headers)
            data = await res.json()

        if path == "/v1/messages":
            self.assertEqual(data["type"], "error")
            self.assertEqual(data["error"]["type"], "invalid_request_error")
        else:
            self.assertEqual(data["error"]["type"], "invalid_request_error")
            self.assertEqual(data["error"]["param"], param)
        self.assertEqual(self.backend.app["paths"][seen:], [])
        self.assertListEqual(await self.get_events(), [])
        return data["error"]["message"]

    async def test_non_object_json_body_is_400(self):
        # Valid JSON, but there is no "model" to route on. Used to be a 500
        # (AttributeError: 'list' object has no attribute 'get').
        for body in (b"[]", b'[{"model": "mymodel"}]', b'"mymodel"', b"null",
                b"5", b"1.5", b"true"):
            for path in self.PATHS:
                with self.subTest(body=body, path=path):
                    msg = await self._assert_400(self._raw(path, body), path)
                    self.assertEqual(msg,
                        "The request body must be a JSON object.")

    async def test_non_string_model_is_400(self):
        # Lists and objects used to be a 500 (unhashable dict key); numbers
        # and booleans a misleading 404 "The model True does not exist.".
        for model in (["mymodel"], {"id": "mymodel"}, [], {}, 123, 1.5,
                True):
            for path in self.PATHS:
                with self.subTest(model=model, path=path):
                    body = json.dumps({"model": model, "input": "hi",
                        "messages": [{"role": "user", "content": "hi"}]})
                    msg = await self._assert_400(self._raw(path, body), path,
                        param="model")
                    self.assertEqual(msg,
                        "Invalid type for 'model': expected a string.")

    async def test_non_string_multipart_model_is_400(self):
        # A "model" part sent as a file becomes a FileField, one with a
        # non-text Content-Type a bytearray. Both are unhashable: used to be
        # a 500.
        file_part = (b'--xyz\r\nContent-Disposition: form-data; name="file"; '
            b'filename="f.bin"\r\n\r\npayload\r\n--xyz--\r\n')
        parts = {
            "file": b'--xyz\r\nContent-Disposition: form-data; name="model"; '
                b'filename="model.txt"\r\n\r\nmywhisper\r\n',
            "bytes": b'--xyz\r\nContent-Disposition: form-data; name="model"'
                b"\r\nContent-Type: application/octet-stream\r\n\r\n"
                b"mywhisper\r\n",
        }
        for path in self.UPLOAD_PATHS:
            for kind, part in parts.items():
                with self.subTest(path=path, model_part=kind):
                    req = self._raw(path, part + file_part,
                        "multipart/form-data; boundary=xyz")
                    await self._assert_400(req, path, param="model")

    async def test_null_model_is_400_like_a_missing_one(self):
        async with self._raw("/v1/chat/completions", b'{"model": null}') as res:
            self.assertEqual(res.status, 400)
            data = await res.json()
        self.assertEqual(data["error"]["param"], "model")

    async def test_undecodable_json_body_is_400(self):
        # Only JSONDecodeError used to be caught; everything else was a 500.
        # Only a JSON syntax error is described to the client; the rest would
        # be Python's own wording.
        undecodable = "Could not decode the request body."
        cases = [
            ("syntax error", b'{"model": ', "application/json", None),
            ("empty body", b"", "application/json", None),
            ("invalid utf-8", b'{"model": "\xff"}', "application/json",
                undecodable),
            ("unknown charset", b'{"model": "mymodel"}',
                "application/json; charset=no-such-charset", undecodable),
            ("charset that isn't text", b'{"model": "mymodel"}',
                "application/json; charset=base64", undecodable),
            ("deep nesting", b"[" * 100000 + b"]" * 100000,
                "application/json", undecodable),
        ]
        # Only while the interpreter keeps its int digit limit (on by default).
        if sys.get_int_max_str_digits():
            cases.append(("int over digit limit",
                b'{"model": ' + b"9" * 5000 + b"}", "application/json",
                undecodable))
        for name, body, content_type, expected in cases:
            for path in ("/v1/chat/completions", "/v1/messages"):
                with self.subTest(case=name, path=path):
                    msg = await self._assert_400(
                        self._raw(path, body, content_type), path)
                    if expected is None:
                        self.assertTrue(
                            msg.startswith("JSON decode error: "), msg)
                    else:
                        self.assertEqual(msg, expected)

    async def test_json_body_in_declared_charset_still_parsed(self):
        # The fix must not break a body that is valid in its declared charset.
        body = json.dumps({"model": "mymodel",
            "messages": [{"role": "user", "content": "zażółć"}]})
        req = self._raw("/v1/chat/completions", body.encode("utf-16"),
            "application/json; charset=utf-16")
        async with req as res:
            self.assertEqual(res.status, 200)

    async def test_malformed_multipart_is_400(self):
        part = (b'--xyz\r\nContent-Disposition: form-data; name="model"\r\n'
            b'\r\nmywhisper\r\n')
        file_part = (b'--xyz\r\nContent-Disposition: form-data; name="file"; '
            b'filename="a.wav"\r\n')
        cases = [
            ("no boundary", b"garbage", "multipart/form-data"),
            ("garbage body", b"garbage", "multipart/form-data; boundary=xyz"),
            # aiohttp's reader asserts here (AssertionError: Reading after EOF)
            ("truncated", part[:-2], "multipart/form-data; boundary=xyz"),
            # ...and here (assert field.name is not None)
            ("part without name",
                b'--xyz\r\nContent-Disposition: form-data\r\n\r\nx\r\n'
                b"--xyz--\r\n", "multipart/form-data; boundary=xyz"),
            ("unknown transfer encoding", part + file_part
                + b"Content-Transfer-Encoding: rot13\r\n\r\nabc\r\n--xyz--\r\n",
                "multipart/form-data; boundary=xyz"),
            ("bad base64", part + file_part
                + b"Content-Transfer-Encoding: base64\r\n\r\na\r\n--xyz--\r\n",
                "multipart/form-data; boundary=xyz"),
            ("unknown part charset",
                b'--xyz\r\nContent-Disposition: form-data; name="model"\r\n'
                b"Content-Type: text/plain; charset=no-such-charset\r\n\r\n"
                b"mywhisper\r\n--xyz--\r\n",
                "multipart/form-data; boundary=xyz"),
            ("invalid utf-8 field",
                b'--xyz\r\nContent-Disposition: form-data; name="model"\r\n'
                b"\r\n\xff\xfe\r\n--xyz--\r\n",
                "multipart/form-data; boundary=xyz"),
            # http_exceptions.InvalidHeader
            ("part header without colon",
                b'--xyz\r\nContent-Disposition: form-data; name="model"\r\n'
                b"NoColonHere\r\n\r\nmywhisper\r\n--xyz--\r\n",
                "multipart/form-data; boundary=xyz"),
            # http_exceptions.LineTooLong
            ("part header too long",
                b'--xyz\r\nContent-Disposition: form-data; name="model"\r\n'
                b"X-Pad: " + b"a" * 20000 + b"\r\n\r\nmywhisper\r\n--xyz--\r\n",
                "multipart/form-data; boundary=xyz"),
            ("nested multipart",
                b'--xyz\r\nContent-Disposition: form-data; name="model"\r\n'
                b"Content-Type: multipart/mixed; boundary=abc\r\n\r\n"
                b"--abc\r\n\r\nx\r\n--abc--\r\n--xyz--\r\n",
                "multipart/form-data; boundary=xyz"),
            ("boundary over 70 chars", b"--" + b"b" * 80 + b"\r\n",
                "multipart/form-data; boundary=" + "b" * 80),
        ]
        for name, body, content_type in cases:
            for path in self.UPLOAD_PATHS:
                with self.subTest(case=name, path=path):
                    msg = await self._assert_400(
                        self._raw(path, body, content_type), path)
                    self.assertEqual(msg,
                        "Malformed multipart/form-data body.")

    async def test_compressed_body_is_415_not_decoded(self):
        # Request bodies are never decompressed (LP-10), so a Content-Encoding
        # other than identity is refused up front with 415, whether or not
        # the body really is compressed.
        form = (b'--xyz\r\nContent-Disposition: form-data; name="model"\r\n'
            b"\r\nmywhisper\r\n--xyz--\r\n")
        cases = [
            ("/v1/chat/completions", b'{"model": "mymodel"}',
                "application/json"),
            ("/v1/messages", b'{"model": "mymodel"}', "application/json"),
            ("/v1/audio/transcriptions", form,
                "multipart/form-data; boundary=xyz"),
            ("/v1/files/convert", form, "multipart/form-data; boundary=xyz"),
        ]
        for encoding in ("gzip", "deflate"):
            for path, body, content_type in cases:
                with self.subTest(encoding=encoding, path=path):
                    req = self.client.request("POST", path, data=body,
                        headers={**self.AUTH, "Content-Type": content_type,
                            "Content-Encoding": encoding})
                    async with req as res:
                        self.assertEqual(res.status, 415)

    async def test_failed_multipart_releases_spooled_files(self):
        # The file part is spooled to a temp file before a later part fails
        # the parse. That file must be released (and so closed) right away,
        # not stay open with its disk space until the cyclic GC runs, so GC
        # is off here and only refcounting can free it. Covers a plain error,
        # one with a chained exception, an assert, and a 413 that is passed
        # on rather than turned into a 400.
        file_part = (b'--xyz\r\nContent-Disposition: form-data; name="file"; '
            b'filename="a.wav"\r\n\r\n' + b"a" * 10000 + b"\r\n")
        model_part = (b'--xyz\r\nContent-Disposition: form-data; '
            b'name="model"\r\n')
        cases = [
            ("unknown transfer encoding", 400, model_part
                + b"Content-Transfer-Encoding: rot13\r\n\r\nmywhisper\r\n"
                b"--xyz--\r\n"),
            # InvalidHeader, raised with a ValueError as its context
            ("part header without colon", 400, model_part
                + b"NoColonHere\r\n\r\nmywhisper\r\n--xyz--\r\n"),
            ("truncated", 400, model_part + b"\r\nmywhi"),
            ("field over client_max_size", 413, model_part + b"\r\n"
                + b"m" * 60000 + b"\r\n--xyz--\r\n"),
        ]
        temporary_file = tempfile.TemporaryFile
        gc.disable()
        self.addCleanup(gc.enable)

        for name, status, rest in cases:
            with self.subTest(case=name):
                spooled = []

                def tracked_temporary_file(*args, **kwargs):
                    f = temporary_file(*args, **kwargs)
                    spooled.append(weakref.ref(f))
                    return f

                with mock.patch("tempfile.TemporaryFile",
                            tracked_temporary_file), \
                        mock.patch.object(self.app, "_client_max_size",
                            50000), \
                        warnings.catch_warnings():
                    # Closed by its finalizer, which warns about it.
                    warnings.simplefilter("ignore", ResourceWarning)
                    req = self._raw("/v1/audio/transcriptions",
                        file_part + rest, "multipart/form-data; boundary=xyz")
                    async with req as res:
                        self.assertEqual(res.status, status)

                self.assertEqual(len(spooled), 1)
                self.assertIsNone(spooled[0]())

    async def test_malformed_body_log_is_bounded(self):
        # aiohttp's error can quote a whole line of the body (up to 128 KiB,
        # and a repr of it is up to 4x that); the log line must not grow
        # with it. It still says where the parse failed.
        body = (b'--xyz\r\nContent-Disposition: form-data; name="model"\r\n'
            b"\r\nmywhisper\r\n--xyz" + b"\x01" * 100000 + b"\r\n")
        with self.assertLogs("aiohttp.web", level="INFO") as logs:
            req = self._raw("/v1/audio/transcriptions", body,
                "multipart/form-data; boundary=xyz")
            await self._assert_400(req, "/v1/audio/transcriptions")

        [line] = [l for l in logs.output if "Malformed request body" in l]
        self.assertLess(len(line), 500)
        self.assertRegex(line, r" at multipart\.py:\d+ _read_boundary$")

    async def test_malformed_body_log_has_no_body_content(self):
        # aiohttp quotes the offending line of the body in its error; that
        # line is the client's data, so only the error type is logged. The
        # same on every path, not only the decision ones.
        body = (b'--xyz\r\nContent-Disposition: form-data; name="model"\r\n'
            b"\r\nmywhisper\r\n--xyzprivate prompt text\r\n")
        with self.assertLogs("aiohttp.web", level="INFO") as logs:
            req = self._raw("/v1/audio/transcriptions", body,
                "multipart/form-data; boundary=xyz")
            await self._assert_400(req, "/v1/audio/transcriptions")

        [line] = [l for l in logs.output if "Malformed request body" in l]
        self.assertIn("error_type=", line)
        self.assertNotIn("private prompt text", line)

    async def test_parser_bug_is_not_a_400(self):
        # KeyError and IndexError are LookupErrors, but from aiohttp or json
        # they would be a bug, not bad input: a 500 with a logged traceback.
        async def fail(self, *args, **kwargs):
            raise KeyError("bug")

        cases = [
            ("multipart", "/v1/audio/transcriptions", b"--xyz--\r\n",
                "multipart/form-data; boundary=xyz"),
            ("json", "/v1/chat/completions", b"{}", "application/json"),
        ]
        for method, path, body, content_type in cases:
            with self.subTest(path=path):
                with mock.patch.object(aiohttp.web.BaseRequest, method,
                            fail), \
                        self.assertLogs("aiohttp.server", level="ERROR"):
                    async with self._raw(path, body, content_type) as res:
                        self.assertEqual(res.status, 500)


class TestConfigValidation(unittest.IsolatedAsyncioTestCase):
    def test_validate_requires_known_backend_type(self):
        # Required: a backend without a type would let any endpoint reach it
        # (e.g. chat completions on an embedding model).
        for meta in ({}, {"type": "completion"}, {"type": "Chat"},
                {"type": ""}, {"type": ["chat"]}, {"type": True}):
            with self.subTest(meta=meta):
                with self.assertRaisesRegex(config.ConfigError,
                        'Backend "m" type must be one of'):
                    config.validate({"backends": {"m": meta}})

    def test_validate_accepts_every_backend_type(self):
        for backend_type in config.BACKEND_TYPES:
            with self.subTest(type=backend_type):
                meta = {"type": backend_type}
                if backend_type == "decision":
                    meta.update(url="https://example.org", model="basal", device="a5000")
                if backend_type in ("conversion", "realtime", "web", "speech"):
                    meta.update(token="APP_TOKEN", device="a5000")
                config.validate({"backends": {"m": meta}})

    def test_validate_conversion_requires_token(self):
        # The token keys the signature of background conversion ids; an empty
        # one would let anybody mint an id for any job.
        for meta in ({}, {"token": ""}, {"token": "  "}, {"token": None},
                {"token": 123}):
            with self.subTest(meta=meta):
                with self.assertRaisesRegex(config.ConfigError,
                        'Backend "m" token must be a non-empty string'):
                    config.validate({"backends": {"m":
                        {"type": "conversion", "device": "a5000", **meta}}})

    def test_validate_conversion_requires_device(self):
        # The device names the billed product of a conversion.
        for meta in ({}, {"device": ""}, {"device": " "}, {"device": None},
                {"device": 5000}):
            with self.subTest(meta=meta):
                with self.assertRaisesRegex(config.ConfigError,
                        'Backend "m" device must be a non-empty string'):
                    config.validate({"backends": {"m":
                        {"type": "conversion", "token": "t", **meta}}})

    def test_validate_accepts_positive_integer_max_model_len(self):
        config.validate({"backends": {"mymodel": {"type": "chat",
            "max_model_len": 131072}}})

    def test_validate_rejects_invalid_max_model_len(self):
        for value in (0, -1, "131072", True):
            with self.subTest(value=value):
                with self.assertRaises(config.ConfigError):
                    config.validate({
                        "backends": {"mymodel": {"type": "chat",
                            "max_model_len": value}},
                    })

    def test_validate_rejects_invalid_body_limits(self):
        for key in ("client_max_size", "max_json_body", "max_form_field",
                "max_form_fields"):
            for value in (0, -1, "100", True):
                with self.subTest(key=key, value=value):
                    with self.assertRaises(config.ConfigError):
                        config.validate({key: value})

    def test_validate_rejects_invalid_backend_timeout(self):
        for value in (0, -1, "5", True):
            with self.subTest(value=value):
                with self.assertRaises(config.ConfigError):
                    config.validate({"backends": {"m": {"type": "chat",
                        "timeout": value}}})

    def test_validate_accepts_valid_timeout_and_client_max_size(self):
        config.validate({
            "client_max_size": 2147483648,
            "backends": {"m": {"type": "chat", "timeout": 1800},
                "n": {"type": "chat", "timeout": 0.5}},
        })

    def test_validate_rejects_invalid_provenance(self):
        for cfg in (
                {"provenance": 5},
                {"provenance": True},
                {"provenance": {"enabled": "true"}},
                {"provenance": {"enabled": 1}},
                {"provenance": {"enabled": None}},
                {"provenance": {"generator": ""}},
                {"provenance": {"generator": "   "}},
                {"provenance": {"generator": 5}},
                {"provenance": {"generator": True}}):
            with self.subTest(cfg=cfg):
                with self.assertRaises(config.ConfigError):
                    config.validate(cfg)

    def test_validate_accepts_valid_provenance(self):
        config.validate({"provenance": {}})
        config.validate({"provenance": {"enabled": False, "generator": "x"}})

    def test_load_invalid_toml_raises_config_error(self):
        fd, path = tempfile.mkstemp(suffix=".toml")
        with os.fdopen(fd, "w") as f:
            f.write("[backends\n")
        try:
            with self.assertRaises(config.ConfigError):
                config.load(path)
        finally:
            os.unlink(path)

    async def test_create_app_validates_in_memory_config(self):
        fd, path = tempfile.mkstemp()
        os.close(fd)
        try:
            with self.assertRaises(config.ConfigError):
                await create_app({
                    "timeout_connect": 1,
                    "timeout_read": 1,
                    "db": {"uri": "sqlite://%s" % path},
                    "backends": {"mymodel": {"type": "chat",
                        "max_model_len": 0}},
                })
        finally:
            os.unlink(path)

    def test_reload_config_keeps_previous_backends_on_invalid_config(self):
        app = aiohttp.web.Application()
        app["config"] = {"_path": "dummy.toml", "backends": {"old": {}}}

        old_load = config.load

        def load_invalid(path):
            raise config.ConfigError("bad config")

        config.load = load_invalid
        try:
            reload_config(app)
        finally:
            config.load = old_load

        self.assertEqual(app["config"]["backends"], {"old": {}})

    def test_reload_config_updates_provenance(self):
        # SIGHUP is the operational kill switch: [provenance] from the
        # re-read file must replace the live table without a restart.
        app = aiohttp.web.Application()
        app["config"] = {"_path": "dummy.toml", "backends": {},
            "provenance": {}}

        old_load = config.load

        def load_disabled(path):
            return {"backends": {}, "provenance": {"enabled": False}}

        config.load = load_disabled
        try:
            reload_config(app)
        finally:
            config.load = old_load

        self.assertEqual(app["config"]["provenance"], {"enabled": False})

    def test_reload_config_updates_auth_lookup_cap(self):
        app = aiohttp.web.Application()
        app["config"] = {"_path": "dummy.toml", "backends": {},
            "auth_max_concurrent_lookups": 64}

        old_load = config.load
        config.load = lambda path: {"backends": {},
            "auth_max_concurrent_lookups": 4}
        try:
            reload_config(app)
        finally:
            config.load = old_load

        self.assertEqual(app["config"]["auth_max_concurrent_lookups"], 4)


def _parse_metrics(text):
    """Parse Prometheus exposition format into {metric_name: [lines]}."""
    metrics = {}
    for line in text.splitlines():
        if line.startswith("#") or not line.strip():
            continue
        name = line.split("{", 1)[0].split(" ", 1)[0]
        metrics.setdefault(name, []).append(line)
    return metrics


class TestMetrics(LLMProxyAppTestCase):
    async def test_metrics_endpoint_exists(self):
        """The /metrics endpoint returns 200 and Prometheus content type."""
        async with self.metrics_get() as res:
            self.assertEqual(res.status, 200)
            self.assertIn("text/plain", res.headers.get("Content-Type", ""))

    async def test_metrics_contain_request_counter(self):
        """After a request the metrics expose llmproxy_requests_total."""
        # Make a chat request first.
        body = {"model": "mymodel",
            "messages": [{"role": "user", "content": "hi"}]}
        async with self.client.request("POST", "/v1/chat/completions",
                headers={"Authorization": "Bearer mytoken"}, json=body) as res:
            self.assertEqual(res.status, 200)

        # Scrape metrics.
        async with self.metrics_get() as res:
            self.assertEqual(res.status, 200)
            text = await res.text()

        parsed = _parse_metrics(text)
        self.assertIn("llmproxy_requests_total", parsed)

        # There should be a series for the POST /v1/chat/completions 200.
        found = any(
            'method="POST"' in line
            and 'path="/v1/chat/completions"' in line
            and 'status="200"' in line
            and 'model="mymodel"' in line
            for line in parsed["llmproxy_requests_total"]
        )
        self.assertTrue(found,
            "llmproxy_requests_total missing POST /v1/chat/completions 200 model=mymodel")

    async def test_metrics_contain_error_counter_on_401(self):
        """A 401 request is counted with status=401."""
        body = {"model": "mymodel",
            "messages": [{"role": "user", "content": "hi"}]}
        async with self.client.request("POST", "/v1/chat/completions",
                headers={"Authorization": "Bearer badtoken"}, json=body) as res:
            self.assertEqual(res.status, 401)

        async with self.metrics_get() as res:
            text = await res.text()

        parsed = _parse_metrics(text)
        self.assertIn("llmproxy_requests_total", parsed)
        found = any(
            'status="401"' in line and 'model="unknown"' in line
            for line in parsed["llmproxy_requests_total"]
        )
        self.assertTrue(found, "llmproxy_requests_total missing status=401 model=unknown")

    async def test_metrics_contain_backend_counter(self):
        """Backend metrics are exposed after a successful request."""
        body = {"model": "mymodel",
            "messages": [{"role": "user", "content": "hi"}]}
        async with self.client.request("POST", "/v1/chat/completions",
                headers={"Authorization": "Bearer mytoken"}, json=body) as res:
            self.assertEqual(res.status, 200)

        async with self.metrics_get() as res:
            text = await res.text()

        parsed = _parse_metrics(text)
        self.assertIn("llmproxy_backend_requests_total", parsed)
        found = any(
            'model="mymodel"' in line
            and 'status="200"' in line
            for line in parsed["llmproxy_backend_requests_total"]
        )
        self.assertTrue(found,
            "llmproxy_backend_requests_total missing mymodel 200")

    async def test_metrics_contain_token_counter(self):
        """Token metrics are exposed after a successful chat request."""
        body = {"model": "mymodel",
            "messages": [{"role": "user", "content": "hi"}]}
        async with self.client.request("POST", "/v1/chat/completions",
                headers={"Authorization": "Bearer mytoken"}, json=body) as res:
            self.assertEqual(res.status, 200)

        async with self.metrics_get() as res:
            text = await res.text()

        parsed = _parse_metrics(text)
        self.assertIn("llmproxy_tokens_total", parsed)
        found_prompt = any(
            'model="mymodel"' in line
            and 'type="prompt"' in line
            for line in parsed["llmproxy_tokens_total"]
        )
        found_completion = any(
            'model="mymodel"' in line
            and 'type="completion"' in line
            for line in parsed["llmproxy_tokens_total"]
        )
        self.assertTrue(found_prompt, "missing prompt token metric")
        self.assertTrue(found_completion, "missing completion token metric")

    async def test_metrics_contain_duration_histogram(self):
        """Request duration histogram is exposed."""
        body = {"model": "mymodel",
            "messages": [{"role": "user", "content": "hi"}]}
        async with self.client.request("POST", "/v1/chat/completions",
                headers={"Authorization": "Bearer mytoken"}, json=body) as res:
            self.assertEqual(res.status, 200)

        async with self.metrics_get() as res:
            text = await res.text()

        # Histograms produce _bucket, _sum, and _count series.
        self.assertIn("llmproxy_request_duration_seconds_bucket", text)
        self.assertIn("llmproxy_request_duration_seconds_count", text)
        self.assertIn("llmproxy_backend_duration_seconds_count", text)

    async def test_metrics_contain_active_requests_gauge(self):
        """The active requests gauge is present (value 0 when idle)."""
        async with self.metrics_get() as res:
            text = await res.text()

        self.assertIn("llmproxy_active_requests", text)


    async def test_user_metrics_label_is_key_comment(self):
        """Per-user metrics are labelled by the api-key comment."""
        await self.insert_key("alicetoken", "aliceid", comment="Alice")
        body = {"model": "mymodel",
            "messages": [{"role": "user", "content": "hi"}]}
        async with self.client.request("POST", "/v1/chat/completions",
                headers={"Authorization": "Bearer alicetoken"}, json=body) as res:
            self.assertEqual(res.status, 200)

        async with self.metrics_get() as res:
            parsed = _parse_metrics(await res.text())

        # Unique user+model combination for this test, so the exact value
        # is assertable despite the process-global counter.
        lines = [line for line in parsed["llmproxy_user_requests_total"]
            if 'user="Alice"' in line and 'model="mymodel"' in line]
        self.assertEqual(len(lines), 1)
        self.assertEqual(float(lines[0].rsplit(" ", 1)[1]), 1.0)

    async def test_user_metrics_label_falls_back_to_key_id(self):
        """A key without a comment is labelled by its unique id."""
        body = {"model": "mymodel",
            "messages": [{"role": "user", "content": "hi"}]}
        async with self.client.request("POST", "/v1/chat/completions",
                headers={"Authorization": "Bearer mytoken"}, json=body) as res:
            self.assertEqual(res.status, 200)

        async with self.metrics_get() as res:
            parsed = _parse_metrics(await res.text())

        found = any('user="myuser"' in line and 'model="mymodel"' in line
            for line in parsed["llmproxy_user_requests_total"])
        self.assertTrue(found,
            "llmproxy_user_requests_total missing myuser/mymodel")

    async def test_user_active_requests_gauge_tracks_inflight(self):
        """The per-user gauge is 1 while in flight, back to 0 after."""
        body = {"model": "slowok", "_trigger_error": "slow",
            "messages": [{"role": "user", "content": "hi"}]}

        async def one():
            async with self.client.request("POST", "/v1/chat/completions",
                    headers={"Authorization": "Bearer mytoken"},
                    json=body) as res:
                await res.read()
                return res.status

        task = asyncio.ensure_future(one())
        await asyncio.sleep(0.3)  # the request is in flight (slow backend)

        async with self.metrics_get() as res:
            parsed = _parse_metrics(await res.text())
        mid = [line for line in parsed["llmproxy_user_active_requests"]
            if 'user="myuser"' in line and 'model="slowok"' in line]
        self.assertEqual(len(mid), 1)
        self.assertEqual(float(mid[0].rsplit(" ", 1)[1]), 1.0)

        self.assertEqual(await task, 200)
        async with self.metrics_get() as res:
            parsed = _parse_metrics(await res.text())
        after = [line for line in parsed["llmproxy_user_active_requests"]
            if 'user="myuser"' in line and 'model="slowok"' in line]
        self.assertEqual(len(after), 1)
        self.assertEqual(float(after[0].rsplit(" ", 1)[1]), 0.0)

    async def test_rate_limited_request_not_counted_as_user_usage(self):
        """A 429 is rejected before the backend call: no per-user count."""
        self.app["config"]["rate_limit"] = {"rpm": 1}
        self.app["config"]["backends"]["mymodel"]["rate_limit"] = {}
        ratelimit.flush()

        async def user_count():
            async with self.metrics_get() as res:
                parsed = _parse_metrics(await res.text())
            line = next((line for line
                    in parsed["llmproxy_user_requests_total"]
                    if 'user="myuser"' in line and 'model="mymodel"' in line),
                None)
            return float(line.rsplit(" ", 1)[1]) if line else 0.0

        before = await user_count()
        statuses = []
        body = {"model": "mymodel",
            "messages": [{"role": "user", "content": "hi"}]}
        for _ in range(2):
            async with self.client.request("POST", "/v1/chat/completions",
                    headers={"Authorization": "Bearer mytoken"},
                    json=body) as res:
                statuses.append(res.status)
                await res.read()
        self.assertEqual(statuses, [200, 429])
        self.assertEqual(await user_count(), before + 1)

    async def test_scrape_is_not_counted_as_api_traffic(self):
        """The scrape runs on its own listener, outside the API middleware."""
        async with self.metrics_get() as res:
            self.assertEqual(res.status, 200)

        async with self.metrics_get() as res:
            text = await res.text()

        parsed = _parse_metrics(text)
        self.assertFalse(any('path="/metrics"' in line
            for line in parsed.get("llmproxy_requests_total", [])))

    async def test_new_endpoints_get_their_own_path_label(self):
        """/v1/messages and /v1/responses are registered routes, so they must be
        labelled by their real path, not collapsed to "unknown"."""
        for path, body in (
            ("/v1/messages", {"model": "mymodel", "max_tokens": 4,
                "messages": [{"role": "user", "content": "hi"}]}),
            ("/v1/responses", {"model": "mymodel", "input": "hi"}),
        ):
            async with self.client.request("POST", path,
                    headers={"Authorization": "Bearer mytoken"},
                    json=body) as res:
                self.assertEqual(res.status, 200)

        async with self.metrics_get() as res:
            parsed = _parse_metrics(await res.text())

        lines = parsed.get("llmproxy_requests_total", [])
        for path in ("/v1/messages", "/v1/responses"):
            with self.subTest(path=path):
                self.assertTrue(
                    any('path="%s"' % path in line for line in lines),
                    "requests_total missing path=%s (collapsed to unknown?)"
                        % path)

    async def test_text_endpoints_increment_token_counter(self):
        """chat, messages and responses must each add their billed prompt/
        completion token counts to llmproxy_tokens_total, for both streaming and
        non-streaming responses (previously only chat/embeddings did). The
        registry is process-global, so assert on the delta measured around each
        individual call."""
        def token_value(parsed, type_):
            for line in parsed.get("llmproxy_tokens_total", []):
                if 'model="mymodel"' in line and 'type="%s"' % type_ in line:
                    return float(line.rsplit(" ", 1)[1])
            return 0.0

        async def scrape():
            async with self.metrics_get() as res:
                return _parse_metrics(await res.text())

        # Mock backend usage is identical stream and non-stream:
        # chat 1/2, messages 3/5, responses 7/9.
        cases = [
            ("/v1/chat/completions",
                {"messages": [{"role": "user", "content": "hi"}]}, 1, 2),
            ("/v1/messages",
                {"max_tokens": 4,
                    "messages": [{"role": "user", "content": "hi"}]}, 3, 5),
            ("/v1/responses", {"input": "hi"}, 7, 9),
        ]
        for path, extra, exp_prompt, exp_completion in cases:
            for stream in (False, True):
                with self.subTest(path=path, stream=stream):
                    before = await scrape()
                    p0 = token_value(before, "prompt")
                    c0 = token_value(before, "completion")

                    body = {"model": "mymodel", "stream": stream, **extra}
                    async with self.client.request("POST", path,
                            headers={"Authorization": "Bearer mytoken"},
                            json=body) as res:
                        self.assertEqual(res.status, 200)
                        await res.read()  # drain streaming body so billing runs

                    # The billing tail (and with it the token counters)
                    # can finish just after the response; the scrape is a
                    # separate connection, so wait for it.
                    want = (exp_prompt, exp_completion)
                    for _ in range(100):
                        after = await scrape()
                        got = (token_value(after, "prompt") - p0,
                            token_value(after, "completion") - c0)
                        if got == want:
                            break
                        await asyncio.sleep(0.02)
                    self.assertEqual(got, want)

    async def test_unknown_path_collapses_to_unknown_label(self):
        """An unregistered path must collapse to path="unknown" so a client
        hammering random paths cannot inflate the label cardinality."""
        async with self.client.request("GET", "/no/such/route",
                headers={"Authorization": "Bearer mytoken"}) as res:
            self.assertEqual(res.status, 404)

        async with self.metrics_get() as res:
            parsed = _parse_metrics(await res.text())

        lines = parsed.get("llmproxy_requests_total", [])
        self.assertTrue(any('path="unknown"' in line for line in lines),
            "unregistered path should be counted under path=unknown")
        self.assertFalse(
            any('path="/no/such/route"' in line for line in lines),
            "raw unknown path must not get its own series")


class TestResponseBodyCap(LLMProxyAppTestCase):
    """Audit run-2: non-streaming replies are read with a cap, not whole."""

    AUTH = {"Authorization": "Bearer mytoken"}

    async def test_oversized_replies_are_502_and_unbilled(self):
        self.app["config"]["max_response_body"] = 16
        chat = {"model": "mymodel",
            "messages": [{"role": "user", "content": "hi"}]}
        for path, body in (("/v1/chat/completions", chat),
                ("/v1/embeddings", {"model": "myembedding", "input": "x"})):
            with self.subTest(path=path):
                async with self.client.post(path, json=body,
                        headers=self.AUTH) as res:
                    self.assertEqual(res.status, 502)
        self.assertListEqual(await self.get_events(), [])

    async def test_oversized_error_replies_are_502(self):
        # An error reply is buffered too, on every route.
        self.app["config"]["max_response_body"] = 16
        chat = {"model": "mymodel",
            "messages": [{"role": "user", "content": "hi"}]}
        for name, path, body in (
                ("embeddings 400", "/v1/embeddings",
                    {"model": "myembedding", "input": "x",
                        "_trigger_error": 400}),
                ("chat 400", "/v1/chat/completions",
                    chat | {"_trigger_error": 400}),
                ("chat 500", "/v1/chat/completions",
                    chat | {"_trigger_error": "context500"})):
            with self.subTest(name), self.assertLogs(self.app.logger,
                    "ERROR") as logs:
                async with self.client.post(path, json=body,
                        headers=self.AUTH) as res:
                    self.assertEqual(res.status, 502)
                    self.assertEqual(await res.text(),
                        "Backend response too large")
                log = "\n".join(logs.output)
                self.assertIn("exceeds 16 bytes", log)
                # The backend quotes the client's input in its errors.
                self.assertNotIn("too long", log)
                self.assertNotIn("context length", log)
        self.assertListEqual(await self.get_events(), [])

    async def test_default_cap_forwards_normal_errors(self):
        async with self.client.post("/v1/embeddings", headers=self.AUTH,
                json={"model": "myembedding", "input": "x",
                    "_trigger_error": 400}) as res:
            self.assertEqual(res.status, 400)
            self.assertEqual((await res.json())["error"]["message"],
                "Input too long")

    async def test_default_cap_allows_normal_replies(self):
        async with self.client.post("/v1/chat/completions", headers=self.AUTH,
                json={"model": "mymodel",
                    "messages": [{"role": "user", "content": "hi"}]}) as res:
            self.assertEqual(res.status, 200)

    async def test_sync_conversion_uses_the_poll_cap(self):
        self.app["config"]["files"] = {"max_poll_response_bytes": 16}
        form = aiohttp.FormData()
        form.add_field("model", "mymarker")
        form.add_field("file", b"%PDF-1.4 fake", filename="a.pdf",
            content_type="application/pdf")
        async with self.client.post("/v1/files/convert", data=form,
                headers=self.AUTH) as res:
            self.assertEqual(res.status, 502)
        self.assertListEqual(await self.get_events(), [])

    def test_config(self):
        for bad in (0, -1, "1", 1.5):
            with self.subTest(bad=bad), self.assertRaises(config.ConfigError):
                config.validate({"max_response_body": bad})

    async def test_embeddings_reply_is_not_parsed_whole(self):
        # Run-3 #8: an embeddings reply is forwarded as-is; only its trailing
        # usage is decoded, the vectors are never turned into objects.
        with mock.patch.object(proxy, "parse_reply",
                side_effect=AssertionError("parsed whole")):
            async with self.client.post("/v1/embeddings", headers=self.AUTH,
                    json={"model": "myembedding", "input": "x"}) as res:
                self.assertEqual(res.status, 200)
                data = await res.json()
        self.assertEqual(data["data"][0]["embedding"], [0.1, 0.2, 0.3])
        self.assertListEqual(await self.get_events(), [
            {"product": "myembedding/none/embedding", "quantity": 7},
        ])

    async def test_generative_replies_parsed_without_decimals(self):
        # Run-3 #6, #25: chat and responses replies go through parse_reply
        # (floats, not Decimals) and are still marked and billed.
        for path, body in (
                ("/v1/chat/completions", {"model": "mymodel",
                    "messages": [{"role": "user", "content": "hi"}]}),
                ("/v1/responses", {"model": "mymodel", "input": "hi"})):
            with self.subTest(path=path), mock.patch.object(proxy,
                    "parse_reply", wraps=proxy.parse_reply) as parse:
                async with self.client.post(path, headers=self.AUTH,
                        json=body) as res:
                    self.assertEqual(res.status, 200)
                    data = await res.json()
                self.assertEqual(parse.call_count, 1)
                self.assertIn(provenance.FIELD, data)
        self.assertEqual(len(await self.get_events(expect=4)), 4)


class TestReplyParsing(unittest.TestCase):
    """Run-3 #6, #8, #25: non-streaming replies parsed cheaply."""

    def test_numbers_are_floats(self):
        data = proxy.parse_reply(
            b'{"lp":[-0.1,1e-5,-1.5E+3],"usage":{"prompt_tokens":3}}')
        self.assertEqual([type(v) for v in data["lp"]], [float] * 3)
        self.assertIs(type(data["usage"]["prompt_tokens"]), int)

    def test_out_of_range_number_still_forwards_unmarked_body(self):
        # Kept exact (Decimal) so provenance.mark still falls back to the
        # upstream bytes instead of emitting a bare Infinity.
        body = b'{"x": 1e400, "y": -Infinity, "usage": {}}'
        data = proxy.parse_reply(body)
        self.assertIsInstance(data["x"], decimal.Decimal)
        self.assertEqual(data["y"], float("-inf"))
        out, _ = provenance.mark({}, body, data, "m", "r")
        self.assertIs(out, body)

    def test_marked_body_unchanged_by_float_parsing(self):
        # Same bytes as the Decimal parse produced before.
        body = (b'{"lp":[0.1,-2.5e-7,0.30000000000000004,1.0,'
            b'123456789.123456789],"usage":{"prompt_tokens":1}}')
        old = json.loads(body, parse_float=decimal.Decimal)
        new = proxy.parse_reply(body)
        fields = {"request_id": "r", "timestamp": "t"}
        with mock.patch.object(provenance, "build", return_value=fields):
            self.assertEqual(provenance.mark({}, body, new, "m", "r"),
                provenance.mark({}, body, old, "m", "r"))

    def test_trailing_usage_read_from_the_tail(self):
        cases = [
            b'{"data":[{"embedding":[0.1]}],"usage":{"prompt_tokens":7}}',
            b'{"data": [], "usage" : {"prompt_tokens": 7} }\n',
            b'{\n  "usage":\n  {"prompt_tokens": 7}\n}',
        ]
        for body in cases:
            with self.subTest(body=body):
                with mock.patch.object(proxy, "parse_reply",
                        side_effect=AssertionError):
                    usage = proxy.reply_usage(body)
                self.assertEqual(usage, {"prompt_tokens": 7})
                self.assertEqual(usage, json.loads(body)["usage"])

    def test_other_layouts_fall_back_to_a_full_parse(self):
        cases = [
            # usage not last
            b'{"usage":{"prompt_tokens":7},"data":[]}',
            # a nested usage at the end
            b'{"usage":{"prompt_tokens":7},"x":{"usage":{"prompt_tokens":9}}}',
            b'{"usage":{"prompt_tokens":7},"x":[{"usage":{}}]}',
            # a usage value that is not an object
            b'{"usage":{"prompt_tokens":7},"x":{"y":1,"usage":5}}',
            # "usage" escaped inside a string is never taken for a key
            b'{"usage":{"prompt_tokens":7},"m":"\\",\\"usage\\":{}}"}',
            b'{"usage":{"prompt_tokens":7},"m":"{\\"usage\\":{}}"}',
        ]
        for body in cases:
            with self.subTest(body=body):
                self.assertEqual(proxy.reply_usage(body),
                    {"prompt_tokens": 7})
        with self.assertRaises(KeyError):
            proxy.reply_usage(b'{"data":[]}')


class TestCacheSalt(LLMProxyAppTestCase):
    """LP-06: per-key prefix-cache isolation via vLLM's cache_salt."""

    async def _chat(self, token, extra=None):
        body = {"model": "mymodel",
            "messages": [{"role": "user", "content": "hi"}], **(extra or {})}
        async with self.client.post("/v1/chat/completions", json=body,
                headers={"Authorization": "Bearer %s" % token}) as res:
            self.assertEqual(res.status, 200)
        return self.backend.app["chat_bodies"][-1]

    async def test_salt_per_key_and_not_client_controlled(self):
        self.app["config"]["backends"]["mymodel"]["cache_salt"] = True
        await self.insert_key("other", "otheruser")
        a = await self._chat("mytoken", {"cache_salt": "victim-salt"})
        b = await self._chat("other")
        a2 = await self._chat("mytoken")
        self.assertNotEqual(a["cache_salt"], "victim-salt")
        self.assertNotEqual(a["cache_salt"], b["cache_salt"])
        self.assertEqual(a["cache_salt"], a2["cache_salt"])
        self.assertEqual(len(a["cache_salt"]), 64)

    async def test_off_by_default(self):
        self.assertNotIn("cache_salt", await self._chat("mytoken"))

    def test_config(self):
        base = {"url": "http://x", "token": "t", "type": "chat"}
        config.validate({"backends": {"m": {**base, "cache_salt": True}}})
        for bad in ({"cache_salt": "yes"},
                {"cache_salt": True, "type": "embedding"},
                {"cache_salt": True, "token": ""}):
            with self.subTest(bad=bad), self.assertRaises(config.ConfigError):
                config.validate({"backends": {"m": {**base, **bad}}})


class TestMetricsExposure(LLMProxyAppTestCase):
    """LP-02: /metrics names customers and their live activity."""

    TOKEN = "scrape-secret"

    async def get_application(self):
        app = await super().get_application()
        app["config"]["metrics"] = {"token": self.TOKEN}
        return app

    async def test_metrics_require_token(self):
        for headers in ({}, {"Authorization": "Bearer wrong"},
                {"Authorization": "Basic %s" % self.TOKEN},
                {"Authorization": "Bearer mytoken"}):
            with self.subTest(headers=headers):
                async with self.metrics_get(headers=headers) as res:
                    self.assertEqual(res.status, 404)
                    self.assertNotIn("llmproxy_", await res.text())

        async with self.metrics_get(headers={
                "Authorization": "Bearer %s" % self.TOKEN}) as res:
            self.assertEqual(res.status, 200)
            self.assertIn("llmproxy_", await res.text())

    async def test_metrics_have_no_cors(self):
        async with self.metrics_get(headers={
                "Authorization": "Bearer %s" % self.TOKEN,
                "Origin": "https://evil.example"}) as res:
            self.assertEqual(res.status, 200)
            self.assertNotIn("Access-Control-Allow-Origin", res.headers)

    async def test_api_still_has_cors(self):
        self.app["config"]["http_origin"] = "*"
        async with self.client.get("/v1/models",
                headers={"Authorization": "Bearer mytoken"}) as res:
            self.assertEqual(res.headers.get("Access-Control-Allow-Origin"),
                "*")

    async def test_unknown_method_label_is_bounded(self):
        async with self.client.request("PROPFIND", "/v1/models") as res:
            pass
        async with self.metrics_get(headers={
                "Authorization": "Bearer %s" % self.TOKEN}) as res:
            text = await res.text()
        self.assertNotIn('method="PROPFIND"', text)
        self.assertIn('method="OTHER"', text)


class TestMetricsSeparateListener(LLMProxyAppTestCase):
    """With [metrics] port the API listener does not serve the metrics."""

    async def test_metrics_only_on_separate_port(self):
        async with self.client.get("/metrics") as res:
            self.assertEqual(res.status, 404)

        async with self.metrics_get(headers={
                "Origin": "https://evil.example"}) as res:
            self.assertEqual(res.status, 200)
            self.assertIn("llmproxy_", await res.text())
            self.assertNotIn("Access-Control-Allow-Origin", res.headers)

    async def test_livez_on_api_port(self):
        self.app["db_state"].healthy = False
        async with self.client.get("/livez") as res:
            self.assertEqual(res.status, 200)


class TestMetricsDefaultPlacement(unittest.IsolatedAsyncioTestCase):
    """Without [metrics] port the endpoint is on the API port (the deployment
    keeps it off the public ingress) and there is no separate listener."""

    async def asyncSetUp(self):
        self.db_fd, self.db_path = tempfile.mkstemp()

    async def asyncTearDown(self):
        os.close(self.db_fd)
        os.unlink(self.db_path)

    async def _app(self, metrics_cfg):
        app = await create_app({"timeout_connect": 1, "timeout_read": 1,
            "db": {"uri": "sqlite://%s" % self.db_path},
            "backends": {}, "metrics": metrics_cfg})
        await app["client"].close()
        await app["ws_client"].close()
        listeners = [c for c in app.cleanup_ctx if getattr(c, "func", None)
            is app_module.metrics_listener_ctx]
        return {r.canonical for r in app.router.resources()}, listeners

    async def test_default_on_api_port(self):
        paths, listeners = await self._app({"path": "/m"})
        self.assertIn("/m", paths)
        self.assertEqual(listeners, [])

    async def test_port_moves_it_off_the_api_port(self):
        paths, (ctx,) = await self._app({"port": 9091, "path": "/m"})
        self.assertNotIn("/m", paths)
        self.assertEqual(ctx.keywords,
            {"host": "0.0.0.0", "port": 9091, "path": "/m"})

    async def test_disabled_means_no_endpoint(self):
        paths, listeners = await self._app({"enabled": False})
        self.assertNotIn("/metrics", paths)
        self.assertEqual(listeners, [])


class TestMetricsOnApiPort(LLMProxyAppTestCase):
    """The default placement: no CORS, token honoured, not behind the DB gate."""

    TOKEN = "scrape-secret"

    async def test_served_without_cors_and_with_token(self):
        app = await create_app({"timeout_connect": 1, "timeout_read": 1,
            "http_origin": "*", "db": {"uri": "sqlite://%s" % self.db_path},
            "backends": {}, "metrics": {"token": self.TOKEN}})
        async with aiohttp.test_utils.TestClient(
                aiohttp.test_utils.TestServer(app)) as client:
            async with client.get("/metrics") as res:
                self.assertEqual(res.status, 404)
            async with client.get("/metrics", headers={
                    "Authorization": "Bearer %s" % self.TOKEN,
                    "Origin": "https://evil.example"}) as res:
                self.assertEqual(res.status, 200)
                self.assertIn("llmproxy_", await res.text())
                self.assertNotIn("Access-Control-Allow-Origin", res.headers)
            app["db_state"].healthy = False
            async with client.get("/metrics", headers={
                    "Authorization": "Bearer %s" % self.TOKEN}) as res:
                self.assertEqual(res.status, 200)


class TestSlowStreamReader(LLMProxyAppTestCase):
    async def get_server(self, app):
        # As deployed (app.main): handler_cancellation=False, so the handler
        # outlives a client that goes away and drains the backend for usage.
        class Server(aiohttp.test_utils.TestServer):
            async def _make_runner(self, **kwargs):
                kwargs["handler_cancellation"] = False
                return await super()._make_runner(**kwargs)
        return Server(app)

    async def test_stream_reader_that_stops_is_cut_off_and_billed(self):
        # Run-3 #11 / RE-03: a client that stops reading a stream held the
        # backend connection (shared pool) and its slot for good. It is cut
        # off after timeout_read; the backend is still drained, so the
        # usage is billed as on any disconnect.
        ratelimit.flush()
        self.addCleanup(ratelimit.flush)
        reader, writer = await self.stalled_client("/v1/chat/completions",
            {"model": "mymodel", "stream": True, "_stream_mode": "big",
                "messages": [{"role": "user", "content": "hi"}]})
        try:
            await self.assert_cut_off(reader)
        finally:
            writer.close()
        self.assertListEqual(await self.get_events(expect=2), [
            {"product": "mymodel/none/prompt", "quantity": 1},
            {"product": "mymodel/none/completion", "quantity": 2},
        ])


class TestBackendPool(unittest.IsolatedAsyncioTestCase):
    """The shared HTTP backend pool size is configurable (#519 W3)."""

    async def asyncSetUp(self):
        self.db_fd, self.db_path = tempfile.mkstemp()

    async def asyncTearDown(self):
        os.close(self.db_fd)
        os.unlink(self.db_path)

    async def _limit(self, **extra):
        app = await create_app({"timeout_connect": 1, "timeout_read": 1,
            "db": {"uri": "sqlite://%s" % self.db_path}, "backends": {},
            "metrics": {"enabled": False}, **extra})
        limit = app["client"].connector.limit
        await app["client"].close()
        await app["ws_client"].close()
        return limit

    async def test_limit(self):
        self.assertEqual(await self._limit(), 100)
        self.assertEqual(await self._limit(backend_max_connections=7), 7)

    def test_validation(self):
        for bad in (0, -1, "5", 1.5, True):
            with self.subTest(bad=bad), self.assertRaises(config.ConfigError):
                config.validate({"backend_max_connections": bad})


class TestServerHeader(LLMProxyAppTestCase):
    async def test_no_version_in_server_header(self):
        for path in ("/v1/models", "/nope", "/metrics"):
            with self.subTest(path=path):
                async with self.client.get(path) as res:
                    self.assertEqual(res.headers["Server"], "llmproxy")


class TestHardeningConfig(unittest.TestCase):
    def test_tls_needs_cert_and_key(self):
        for cfg in ({"cert": "c.pem"}, {"key": "k.pem"}):
            with self.subTest(cfg=cfg), self.assertRaises(config.ConfigError):
                config.validate(cfg)
        config.validate({"cert": "c.pem", "key": "k.pem"})


class TestMetricsConfig(unittest.TestCase):
    def test_validation(self):
        for bad in ({"port": 0}, {"port": "9090"}, {"host": ""},
                {"token": ""}, {"token": 1}, {"path": "metrics"},
                {"enabled": "yes"}, {"tokne": "x"}):
            with self.subTest(bad=bad), self.assertRaises(config.ConfigError):
                config.validate({"metrics": bad})
        config.validate({"metrics": {"token": "t", "host": "::", "port": 9090,
            "path": "/m", "enabled": True}})
        with self.assertRaises(config.ConfigError):
            config.validate({"metrics": {"host": "10.0.0.1"}})

    def test_token_from_env(self):
        with tempfile.NamedTemporaryFile("w", suffix=".toml") as f:
            f.write("[metrics]\n")
            f.flush()
            with mock.patch.dict(os.environ,
                    {"LLMPROXY_METRICS_TOKEN": "envtok"}):
                cfg = config.load(f.name)
        self.assertEqual(cfg["metrics"]["token"], "envtok")


class TestRateLimit(LLMProxyAppTestCase):
    """Phase 1 rpm + concurrency: global + per-model, in-memory."""

    async def asyncSetUp(self):
        # Counters are module-global; clear between cases.
        ratelimit.flush()
        await super().asyncSetUp()

    async def get_application(self):
        app = await super().get_application()
        app["config"]["rate_limit"] = {"rpm": 2, "concurrency": 1}
        return app

    async def _chat(self, model="mymodel", **extra):
        body = {"model": model,
            "messages": [{"role": "user", "content": "hi"}], **extra}
        return self.client.request("POST", "/v1/chat/completions",
            headers={"Authorization": "Bearer mytoken"}, json=body)

    async def test_rpm_rejects_excess_with_retry_after(self):
        statuses = []
        retry_after = None
        data = None
        for _ in range(3):
            async with await self._chat() as res:
                statuses.append(res.status)
                if res.status == 429:
                    retry_after = res.headers.get("Retry-After")
                    data = await res.json()
                else:
                    await res.read()
        self.assertEqual(statuses, [200, 200, 429])
        self.assertIsNotNone(retry_after)
        self.assertEqual(data["error"]["type"], "rate_limit_exceeded")
        self.assertIn("mymodel", data["error"]["message"])

    async def test_concurrency_rejects_second_no_retry_after(self):
        body = {"model": "slowok", "_trigger_error": "slow",
            "messages": [{"role": "user", "content": "hi"}]}

        async def one():
            async with self.client.request("POST", "/v1/chat/completions",
                    headers={"Authorization": "Bearer mytoken"},
                    json=body) as res:
                return res.status, res.headers.get("Retry-After")

        task_a = asyncio.ensure_future(one())
        await asyncio.sleep(0.3)  # let A acquire the slot + open the backend
        task_b = asyncio.ensure_future(one())
        sa, _ = await task_a
        sb, ra_b = await task_b
        self.assertEqual(sa, 200)
        self.assertEqual(sb, 429)
        self.assertIsNone(ra_b)

    async def test_per_model_limit_scoped_to_that_model(self):
        # Per-model limit on mymodel only; nolimit (same backend, no sub-table)
        # is unaffected.
        self.app["config"]["rate_limit"] = {}
        self.app["config"]["backends"]["mymodel"]["rate_limit"] = {"rpm": 1}
        ratelimit.flush()

        statuses = []
        for _ in range(2):
            async with await self._chat() as res:
                statuses.append(res.status)
                if res.status == 429:
                    await res.json()
                else:
                    await res.read()
        self.assertEqual(statuses, [200, 429])

        # nolimit has no limit -> succeeds despite mymodel being capped.
        async with await self._chat(model="nolimit") as res:
            self.assertEqual(res.status, 200)
            await res.read()

    async def test_zero_means_unlimited(self):
        # Global rpm=1 but per-model rpm=0 exempts mymodel.
        self.app["config"]["rate_limit"] = {"rpm": 1}
        self.app["config"]["backends"]["mymodel"]["rate_limit"] = {"rpm": 0}
        ratelimit.flush()
        for _ in range(3):
            async with await self._chat() as res:
                self.assertEqual(res.status, 200)
                await res.read()

    async def test_messages_429_is_anthropic_flavour(self):
        self.app["config"]["rate_limit"] = {"rpm": 1}
        self.app["config"]["backends"]["mymodel"]["rate_limit"] = {}
        ratelimit.flush()
        body = {"model": "mymodel", "max_tokens": 4,
            "messages": [{"role": "user", "content": "hi"}]}

        async with self.client.request("POST", "/v1/messages",
                headers={"Authorization": "Bearer mytoken"}, json=body) as res:
            self.assertEqual(res.status, 200)
            await res.read()
        async with self.client.request("POST", "/v1/messages",
                headers={"Authorization": "Bearer mytoken"}, json=body) as res:
            self.assertEqual(res.status, 429)
            data = await res.json()
        self.assertEqual(data["type"], "error")
        self.assertEqual(data["error"]["type"], "rate_limit_error")
