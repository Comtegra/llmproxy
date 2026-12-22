"""Tests for the /v1/realtime WebSocket endpoint."""

import asyncio
import datetime
import hashlib
import json
import time
import unittest
from unittest import mock

import aiohttp
import aiohttp.test_utils
import aiohttp.web

from llmproxy import config
from llmproxy.db import get_db

from . import mockbackend
from .test_proxy import LLMProxyAppTestCase, _parse_metrics


class TestRealtimeConfig(unittest.TestCase):
    def _backends(self, **meta):
        base = {"url": "https://example.test", "token": "t",
            "device": "none", "type": "realtime"}
        base.update(meta)
        return {"myrealtime": base}

    def _validate(self, **meta):
        config.validate({"backends": self._backends(**meta)})

    def test_accepts_realtime_backend(self):
        self._validate()

    def test_accepts_heartbeat(self):
        self._validate(heartbeat=30)

    def test_token_required(self):
        for token in (None, "", "  "):
            with self.subTest(token=token):
                with self.assertRaises(config.ConfigError):
                    self._validate(token=token)

    def test_device_required(self):
        with self.assertRaises(config.ConfigError):
            self._validate(device=None)

    def test_heartbeat_positive_number(self):
        for value in (0, -5, "x", True):
            with self.subTest(value=value):
                with self.assertRaises(config.ConfigError):
                    self._validate(heartbeat=value)


class MockBackendRealtimeTest(unittest.IsolatedAsyncioTestCase):
    """The mock WS backend itself: the proxy-level tests sit on top of it.

    The mock speaks the OpenAI Realtime transcription subset the real
    backend speaks: token check first (error event + close 1008), scripted
    completed events with usage seconds on commit, everything else echoed."""

    async def asyncSetUp(self):
        self.app = mockbackend.create_app()
        self.server = aiohttp.test_utils.TestServer(self.app)
        await self.server.start_server()
        self.session = aiohttp.ClientSession()
        self.url = "http://%s:%d" % (self.server.host, self.server.port)

    async def asyncTearDown(self):
        await self.session.close()
        await self.server.close()

    async def connect(self, token="mybackendtoken", **kwargs):
        headers = {"Authorization": "Bearer %s" % token} if token else {}
        return await self.session.ws_connect(self.url + "/v1/realtime",
            headers=headers, **kwargs)

    async def test_commit_answers_completed_with_usage(self):
        ws = await self.connect()
        await ws.send_str(json.dumps({"type": "input_audio_buffer.commit"}))
        evt = json.loads((await ws.receive()).data)
        self.assertEqual(evt["type"],
            "conversation.item.input_audio_transcription.completed")
        self.assertEqual(evt["usage"], {"type": "duration", "seconds": 3.7})
        await ws.close()

    async def test_other_frames_are_echoed(self):
        ws = await self.connect()
        await ws.send_str(json.dumps(
            {"type": "session.update", "session": {}}))
        evt = json.loads((await ws.receive()).data)
        self.assertEqual(evt["type"], "session.update")
        await ws.close()

    async def test_wrong_token_is_error_then_1008(self):
        ws = await self.connect(token="nope")
        evt = json.loads((await ws.receive()).data)
        self.assertEqual(evt["type"], "error")
        msg = await ws.receive()
        self.assertEqual(msg.type, aiohttp.WSMsgType.CLOSE)
        self.assertEqual(msg.data, 1008)

    async def test_max_sessions_closes_1013(self):
        self.app["ws_control"]["max_sessions"] = True
        ws = await self.connect()
        msg = await ws.receive()
        self.assertEqual(msg.type, aiohttp.WSMsgType.CLOSE)
        self.assertEqual(msg.data, 1013)

    async def test_close_code_ends_the_session(self):
        self.app["ws_control"]["close_code"] = 1000
        self.app["ws_control"]["echo"] = False
        ws = await self.connect()
        await ws.send_str(json.dumps(
            {"type": "input_audio_buffer.append", "audio": "QQ=="}))
        msg = await ws.receive()
        self.assertEqual(msg.type, aiohttp.WSMsgType.CLOSE)
        self.assertEqual(msg.data, 1000)

    async def test_records_headers_and_model(self):
        self.app["ws_control"]["usage_seconds"] = 2.5
        ws = await self.connect(params={"model": "mymodel"})
        await ws.send_str(json.dumps({"type": "input_audio_buffer.commit"}))
        await ws.receive()
        await ws.close()
        rec = self.app["ws_records"][0]
        self.assertEqual(rec["headers"]["Authorization"],
            "Bearer mybackendtoken")
        self.assertEqual(rec["model"], "mymodel")


class _NoCancellationTestServer(aiohttp.test_utils.TestServer):
    """The proxy's real server runs with handler_cancellation=False (a
    billing-critical pin in app.py), so a client disconnect never kills the
    handler mid-drain. aiohttp's test harness forces the opposite; this
    server restores production behavior."""

    async def _make_runner(self, **kwargs):
        kwargs["handler_cancellation"] = False
        return aiohttp.web.AppRunner(self.app, **kwargs)


class RealtimeTestCase(LLMProxyAppTestCase):
    """Proxy-level tests: one realtime backend pointing at the mock.

    Pre-upgrade failures (auth, model routing) are asserted with a plain GET:
    those paths raise before the WebSocket is prepared, so the GET response
    carries exactly the JSON body a failed handshake would."""

    AUTH = {"Authorization": "Bearer mytoken"}

    async def get_server(self, app):
        return _NoCancellationTestServer(app)

    async def get_application(self):
        app = await super().get_application()
        app["config"]["backends"]["myrealtime"] = {
            "url": "http://%s:%d" % (self.backend.host, self.backend.port),
            "token": "mybackendtoken",
            "device": "none",
            "type": "realtime",
        }
        return app

    async def error_body(self, **kwargs):
        resp = await self.client.get("/v1/realtime", **kwargs)
        return resp.status, await resp.json()


class TestRealtimeHandshake(RealtimeTestCase):
    async def test_no_credentials_is_401(self):
        status, body = await self.error_body()
        self.assertEqual(status, 401)
        self.assertEqual(body["error"]["type"], "authentication_error")

    async def test_bad_key_is_401(self):
        status, body = await self.error_body(
            headers={"Authorization": "Bearer nope"})
        self.assertEqual(status, 401)
        self.assertEqual(body["error"]["type"], "authentication_error")

    async def test_bad_key_fails_the_handshake_itself(self):
        with self.assertRaises(aiohttp.WSServerHandshakeError) as caught:
            await self.client.ws_connect("/v1/realtime")
        self.assertEqual(caught.exception.status, 401)

    async def test_unknown_model_is_404(self):
        status, body = await self.error_body(headers=self.AUTH,
            params={"model": "doesnotexist"})
        self.assertEqual(status, 404)
        self.assertEqual(body["error"]["code"], "model_not_found")

    async def test_model_of_another_type_is_404(self):
        # A chat model must never reach a backend over the realtime endpoint.
        status, body = await self.error_body(headers=self.AUTH,
            params={"model": "mymodel"})
        self.assertEqual(status, 404)
        self.assertEqual(body["error"]["code"], "model_not_supported")

    async def test_missing_model_with_two_backends_is_400(self):
        self.app["config"]["backends"]["myrealtime2"] = {
            "url": "http://%s:%d" % (self.backend.host, self.backend.port),
            "token": "mybackendtoken",
            "device": "none",
            "type": "realtime",
        }
        status, body = await self.error_body(headers=self.AUTH)
        self.assertEqual(status, 400)
        self.assertEqual(body["error"]["param"], "model")

    async def test_no_realtime_backends_is_404(self):
        del self.app["config"]["backends"]["myrealtime"]
        status, body = await self.error_body(headers=self.AUTH)
        self.assertEqual(status, 404)
        self.assertEqual(body["error"]["code"], "model_not_found")
        self.assertIn("No realtime model", body["error"]["message"])

    async def test_backend_unreachable_is_gateway_error(self):
        self.app["config"]["backends"]["myrealtime"]["url"] = \
            "http://127.0.0.1:1"
        with self.assertRaises(aiohttp.WSServerHandshakeError) as caught:
            await self.client.ws_connect("/v1/realtime", headers=self.AUTH)
        # 502 = refused (Linux), 504 = the same refusal surfacing as a
        # connect timeout (Windows): either way the session never opens.
        self.assertIn(caught.exception.status, (502, 504))

    async def test_bearer_header_auth_connects(self):
        ws = await self.client.ws_connect("/v1/realtime", headers=self.AUTH)
        try:
            await ws.send_str(json.dumps(
                {"type": "session.update", "session": {}}))
            msg = await ws.receive()
            self.assertEqual(json.loads(msg.data)["type"], "session.update")
        finally:
            await ws.close()


class TestRealtimeSession(RealtimeTestCase):
    async def audio_seconds(self):
        async with self.metrics_get() as res:
            parsed = _parse_metrics(await res.text())
        for line in parsed.get("llmproxy_audio_seconds_total", []):
            if 'model="myrealtime"' in line:
                return float(line.rsplit(" ", 1)[1])
        return 0.0

    async def test_commit_is_answered_and_metered(self):
        before = await self.audio_seconds()
        ws = await self.client.ws_connect("/v1/realtime", headers=self.AUTH)
        await ws.send_str(json.dumps({"type": "input_audio_buffer.commit"}))
        evt = json.loads((await ws.receive()).data)
        self.assertEqual(evt["type"],
            "conversation.item.input_audio_transcription.completed")
        self.assertEqual(evt["usage"]["seconds"], 3.7)
        await ws.close()
        self.assertAlmostEqual(await self.audio_seconds() - before, 3.7)

    async def test_non_completed_frames_are_not_metered(self):
        before = await self.audio_seconds()
        ws = await self.client.ws_connect("/v1/realtime", headers=self.AUTH)
        await ws.send_str(json.dumps(
            {"type": "session.update", "session": {}}))
        self.assertEqual(json.loads((await ws.receive()).data)["type"],
            "session.update")
        await ws.close()
        self.assertAlmostEqual(await self.audio_seconds(), before)

    async def test_idle_session_survives_the_http_read_timeout(self):
        # The global timeout_read bounds HTTP response reads, not WebSocket
        # sessions: a realtime session idles whenever the client pauses
        # audio (the backend enforces its own idle limits), so it must
        # outlive the HTTP timeout of this harness (1 s) without a ping.
        ws = await self.client.ws_connect("/v1/realtime", headers=self.AUTH)
        try:
            await asyncio.sleep(1.5)
            await ws.send_str(json.dumps(
                {"type": "session.update", "session": {}}))
            msg = await ws.receive()
            self.assertEqual(json.loads(msg.data)["type"], "session.update")
        finally:
            await ws.close()

    async def test_garbage_text_frame_is_still_forwarded(self):
        before = await self.audio_seconds()
        ws = await self.client.ws_connect("/v1/realtime", headers=self.AUTH)
        await ws.send_str("not json at all")
        msg = await ws.receive()
        self.assertEqual(msg.data, "not json at all")
        await ws.close()
        self.assertAlmostEqual(await self.audio_seconds(), before)

    async def test_backend_sees_only_its_token_and_rewritten_model(self):
        # The public alias maps to the backend's real model id; the client's
        # key must never reach the backend.
        self.app["config"]["backends"]["myrealtime"]["model"] = \
            "nvidia/parakeet-tdt-0.6b-v3"
        ws = await self.client.ws_connect("/v1/realtime", headers=self.AUTH)
        await ws.send_str(json.dumps(
            {"type": "input_audio_buffer.append", "audio": "QQ=="}))
        await ws.receive()  # the echo
        await ws.close()
        rec = self.backend.app["ws_records"][0]
        self.assertEqual(rec["headers"]["Authorization"],
            "Bearer mybackendtoken")
        self.assertNotIn("Sec-WebSocket-Protocol", rec["headers"])
        self.assertEqual(rec["model"], "nvidia/parakeet-tdt-0.6b-v3")
        self.assertEqual(json.loads(rec["frames"][0])["type"],
            "input_audio_buffer.append")

    async def test_session_update_cannot_pick_another_model(self):
        # The proxy routes and bills the model in the backend URL; a
        # session configuration naming another one is pinned to it.
        self.app["config"]["backends"]["myrealtime"]["model"] = "stt-cheap"
        frames = [
            {"type": "session.update", "session": {"model": "stt-costly"}},
            {"type": "transcription_session.update", "session": {
                "input_audio_transcription": {"model": "stt-costly",
                    "language": "pl"}}},
            {"type": "session.update", "session": {"type": "transcription",
                "audio": {"input": {"transcription": {
                    "model": "stt-costly"}}}}},
        ]
        ws = await self.client.ws_connect("/v1/realtime", headers=self.AUTH)
        for frame in frames:
            await ws.send_str(json.dumps(frame))
            await ws.receive()  # the echo
        # Duplicate keys: the proxy reads the last "session", another parser
        # could read the first; the backend gets one, pinned.
        await ws.send_str('{"type": "session.update", "session": '
            '{"model": "stt-costly"}, "session": {"model": "stt-costly"}}')
        await ws.receive()
        # vLLM's shape: the model at the top level, no session object.
        await ws.send_str('{"type": "session.update", "model": "stt-costly"}')
        await ws.receive()
        await ws.send_str('{"type": "session.update"}')
        await ws.receive()
        await ws.close()
        sent = [json.loads(f) for f in
            self.backend.app["ws_records"][0]["frames"]]
        self.assertEqual(sent[0]["session"]["model"], "stt-cheap")
        self.assertEqual(sent[1]["session"]["input_audio_transcription"],
            {"model": "stt-cheap", "language": "pl"})
        self.assertEqual(sent[2]["session"]["audio"]["input"]["transcription"]
            ["model"], "stt-cheap")
        self.assertEqual(self.backend.app["ws_records"][0]["frames"][3],
            '{"type": "session.update", "session": {"model": "stt-cheap"}}')
        self.assertEqual(sent[4], {"type": "session.update",
            "model": "stt-cheap"})
        self.assertEqual(sent[5], {"type": "session.update"})

    async def test_backend_auth_rejection_is_masked_as_1011(self):
        # A backend that rejects the proxy's token is a CONFIGURATION fault:
        # the client sees a generic 1011 and a CRITICAL names the backend,
        # never the backend's own reason.
        self.backend.app["ws_control"]["reject_auth"] = True
        with mock.patch.object(self.app.logger, "critical") as critical:
            ws = await self.client.ws_connect("/v1/realtime",
                headers=self.AUTH)
            self.assertEqual(json.loads((await ws.receive()).data)["type"],
                "error")
            msg = await ws.receive()
            self.assertEqual(msg.type, aiohttp.WSMsgType.CLOSE)
            self.assertEqual(msg.data, 1011)
            critical.assert_called_once()
            self.assertIn("myrealtime", critical.call_args[0][0] %
                critical.call_args[0][1:]
                if critical.call_args[0][1:] else critical.call_args[0][0])

    async def test_session_limit_is_1013_passthrough(self):
        self.backend.app["ws_control"]["max_sessions"] = True
        ws = await self.client.ws_connect("/v1/realtime", headers=self.AUTH)
        msg = await ws.receive()
        self.assertEqual(msg.type, aiohttp.WSMsgType.CLOSE)
        self.assertEqual(msg.data, 1013)

    async def test_backend_close_code_propagates(self):
        self.backend.app["ws_control"]["close_code"] = 1000
        self.backend.app["ws_control"]["echo"] = False
        ws = await self.client.ws_connect("/v1/realtime", headers=self.AUTH)
        await ws.send_str(json.dumps(
            {"type": "input_audio_buffer.append", "audio": "QQ=="}))
        msg = await ws.receive()
        self.assertEqual(msg.type, aiohttp.WSMsgType.CLOSE)
        self.assertEqual(msg.data, 1000)

    async def test_client_disconnect_still_meters_inflight_usage(self):
        # The client hangs up right after committing: the completed event is
        # in flight and the drain must still meter its seconds (billing
        # later plugs into the same hook).
        before = await self.audio_seconds()
        ws = await self.client.ws_connect("/v1/realtime", headers=self.AUTH)
        await ws.send_str(json.dumps({"type": "input_audio_buffer.commit"}))
        await ws.close()
        async def metered():
            # The counter accumulates float seconds across the suite
            # (process-global by Prometheus nature), so the delta is
            # compared with a rounding tolerance, never exactly.
            while round(await self.audio_seconds() - before, 6) < 3.7:
                await asyncio.sleep(0.05)
        await asyncio.wait_for(metered(), 5)

    async def test_two_inflight_events_are_both_metered_after_disconnect(self):
        # Every in-flight completed event must be metered, not just the
        # first: a send to the gone client must never kill the drain pump.
        before = await self.audio_seconds()
        ws = await self.client.ws_connect("/v1/realtime", headers=self.AUTH)
        await ws.send_str(json.dumps({"type": "input_audio_buffer.commit"}))
        await ws.send_str(json.dumps({"type": "input_audio_buffer.commit"}))
        await ws.close()
        async def metered():
            # Float accumulation across the suite: compare with tolerance.
            while round(await self.audio_seconds() - before, 6) < 7.4:
                await asyncio.sleep(0.05)
        await asyncio.wait_for(metered(), 5)


class TestRealtimeBilling(RealtimeTestCase):
    """Per-segment ONEOFF billing on the usage hook: each completed segment
    is billed the moment it lands (never a lump at session end), with the
    same product shape as offline transcription."""

    async def test_completed_segments_are_billed_incrementally(self):
        ws = await self.client.ws_connect("/v1/realtime", headers=self.AUTH)
        await ws.send_str(json.dumps({"type": "input_audio_buffer.commit"}))
        evt = json.loads((await ws.receive()).data)
        self.assertEqual(evt["type"],
            "conversation.item.input_audio_transcription.completed")
        # The first segment is billed while the session is still live:
        # a per-session lump at disconnect would never show up here.
        self.assertListEqual(await self.get_events(expect=1), [
            {"product": "myrealtime/none/transcription", "quantity": 3.7},
        ])
        await ws.send_str(json.dumps({"type": "input_audio_buffer.commit"}))
        evt = json.loads((await ws.receive()).data)
        self.assertEqual(evt["usage"]["seconds"], 3.7)
        await ws.close()
        # One event per segment (2 x 3.7), never one event per session (7.4).
        self.assertListEqual(await self.get_events(expect=2), [
            {"product": "myrealtime/none/transcription", "quantity": 3.7},
            {"product": "myrealtime/none/transcription", "quantity": 3.7},
        ])

    async def test_inflight_segment_is_billed_after_client_disconnect(self):
        # The client hangs up right after committing: the completed event
        # is in flight and the drain grace must bill it, like it meters it.
        ws = await self.client.ws_connect("/v1/realtime", headers=self.AUTH)
        await ws.send_str(json.dumps({"type": "input_audio_buffer.commit"}))
        await ws.close()
        self.assertListEqual(await self.get_events(expect=1), [
            {"product": "myrealtime/none/transcription", "quantity": 3.7},
        ])

    async def test_non_completed_frames_are_not_billed(self):
        # Echoed frames carry no usage: billing, like metering, only ever
        # touches completed events.
        ws = await self.client.ws_connect("/v1/realtime", headers=self.AUTH)
        await ws.send_str(json.dumps(
            {"type": "session.update", "session": {}}))
        self.assertEqual(json.loads((await ws.receive()).data)["type"],
            "session.update")
        await ws.close()
        self.assertListEqual(await self.get_events(), [])


    async def test_unbillable_completed_segment_ends_the_session(self):
        for seconds in (None, 0, -1.5, float("inf"), True, "3.7"):
            with self.subTest(seconds=seconds):
                self.backend.app["ws_control"]["usage_seconds"] = seconds
                ws = await self.client.ws_connect("/v1/realtime",
                    headers=self.AUTH)
                await ws.send_str(json.dumps(
                    {"type": "input_audio_buffer.commit"}))
                msg = await ws.receive()
                self.assertEqual(msg.type, aiohttp.WSMsgType.CLOSE)
                self.assertEqual(msg.data, 1011)
                await ws.close()
        self.assertListEqual(await self.get_events(), [])


class TestRealtimeKeyExpiry(RealtimeTestCase):
    async def test_session_stops_forwarding_after_key_expiry(self):
        expires = datetime.datetime.now(datetime.UTC) \
            + datetime.timedelta(seconds=1)
        secret = hashlib.sha256(b"shortlived").hexdigest()
        db = await get_db(self.app["config"]["db"]["uri"])
        await db.db.execute("INSERT INTO api_key (id, secret, type, expires) "
            "VALUES ('shortuser', ?, 'LLM', ?)", (secret, expires))
        await db.db.commit()
        await db.close()

        ws = await self.client.ws_connect("/v1/realtime",
            headers={"Authorization": "Bearer shortlived"})
        await ws.send_str(json.dumps({"type": "input_audio_buffer.commit"}))
        evt = json.loads((await ws.receive()).data)
        self.assertEqual(evt["type"],
            "conversation.item.input_audio_transcription.completed")

        # The session ends on its own once the key expires, without the
        # client sending anything (a receive-only session expires too).
        msg = await asyncio.wait_for(ws.receive(), timeout=5)
        self.assertEqual(msg.type, aiohttp.WSMsgType.CLOSE)
        self.assertEqual(msg.data, 1008)
        self.assertGreaterEqual(datetime.datetime.now(datetime.UTC), expires)
        await ws.close()

        self.assertEqual(len(self.backend.app["ws_records"][-1]["frames"]), 1)
        self.assertListEqual(await self.get_events(), [
            {"product": "myrealtime/none/transcription", "quantity": 3.7},
        ])

class TestRealtimeRateLimits(RealtimeTestCase):
    async def test_concurrency_bounds_parallel_sessions(self):
        self.app["config"]["backends"]["myrealtime"]["rate_limit"] = \
            {"concurrency": 1}
        first = await self.client.ws_connect("/v1/realtime",
            headers=self.AUTH)
        try:
            with self.assertRaises(aiohttp.WSServerHandshakeError) as caught:
                await self.client.ws_connect("/v1/realtime",
                    headers=self.AUTH)
            self.assertEqual(caught.exception.status, 429)
            # The rejected handshake never opened a backend session.
            self.assertEqual(len(self.backend.app["ws_records"]), 1)
        finally:
            await first.close()
        # The slot outlives the client close by the drain grace (the backend
        # session is still alive), so poll until the handler released it.
        deadline = time.monotonic() + 10
        while True:
            try:
                second = await self.client.ws_connect("/v1/realtime",
                    headers=self.AUTH)
                break
            except aiohttp.WSServerHandshakeError as exc:
                if time.monotonic() > deadline or exc.status != 429:
                    raise
                await asyncio.sleep(0.25)
        await second.close()

    async def test_rpm_bounds_handshakes(self):
        self.app["config"]["backends"]["myrealtime"]["rate_limit"] = \
            {"rpm": 1}
        ws = await self.client.ws_connect("/v1/realtime", headers=self.AUTH)
        await ws.close()
        # The window is per (user, model): a second handshake within 60 s
        # of the admitted one is rejected before any backend connection.
        async with self.client.get("/v1/realtime", headers=self.AUTH) as resp:
            self.assertEqual(resp.status, 429)
            self.assertEqual(resp.headers["Retry-After"], "60")
            body = await resp.json()
            self.assertEqual(body["error"]["code"], "rate_limit_exceeded")
        self.assertEqual(len(self.backend.app["ws_records"]), 1)


class TestRealtimeRevocation(RealtimeTestCase):
    """LP-03: a key revoked while a session is open ends that session."""

    async def _revoke(self, key_id):
        from llmproxy import auth, ctl
        db = await get_db(self.app["config"]["db"]["uri"])
        await db.user_update({"id": key_id}, expires=ctl.isodatetime("now")
            - datetime.timedelta(seconds=1))
        await db.close()
        # What SIGHUP does (reload_config): drop the cached lookups.
        auth.flush_cache()

    async def test_revoked_key_closes_live_session(self):
        await self.insert_key("revokeme", "revuser")
        ws = await self.client.ws_connect("/v1/realtime",
            headers={"Authorization": "Bearer revokeme"})
        await ws.send_str(json.dumps({"type": "input_audio_buffer.commit"}))
        self.assertEqual(json.loads((await ws.receive()).data)["type"],
            "conversation.item.input_audio_transcription.completed")

        await self._revoke("revuser")

        # Closed by the proxy within the re-auth interval, without the
        # client sending anything.
        msg = await asyncio.wait_for(ws.receive(), timeout=5)
        self.assertEqual(msg.type, aiohttp.WSMsgType.CLOSE)
        self.assertEqual(msg.data, 1008)
        await ws.close()

        # Exactly the segment from before the revocation is billed.
        self.assertListEqual(await self.get_events(), [
            {"product": "myrealtime/none/transcription", "quantity": 3.7},
        ])
        # New handshakes are refused as well.
        status, _ = await self.error_body(
            headers={"Authorization": "Bearer revokeme"})
        self.assertEqual(status, 401)

    async def test_database_outage_keeps_live_session(self):
        from llmproxy import auth
        await self.insert_key("dbdown", "dbuser")
        ws = await self.client.ws_connect("/v1/realtime",
            headers={"Authorization": "Bearer dbdown"})
        try:
            auth.flush_cache()
            with mock.patch.object(auth, "_lookup", mock.AsyncMock(
                    side_effect=aiohttp.web.HTTPServiceUnavailable())):
                await asyncio.sleep(1.5)
                await ws.send_str(json.dumps(
                    {"type": "session.update", "session": {}}))
                msg = await asyncio.wait_for(ws.receive(), timeout=5)
                self.assertEqual(json.loads(msg.data)["type"],
                    "session.update")
        finally:
            await ws.close()


class TestRealtimeResourceLimits(RealtimeTestCase):
    """LP-11: idle sessions must not exhaust shared resources."""

    async def test_plain_get_does_not_open_a_backend_session(self):
        async with self.client.get("/v1/realtime", headers=self.AUTH) as res:
            self.assertEqual(res.status, 400)
        self.assertEqual(self.backend.app["ws_records"], [])

    async def test_idle_client_is_disconnected(self):
        self.app["config"]["backends"]["myrealtime"]["idle_timeout"] = 0.5
        ws = await self.client.ws_connect("/v1/realtime", headers=self.AUTH)
        msg = await asyncio.wait_for(ws.receive(), timeout=5)
        self.assertEqual(msg.type, aiohttp.WSMsgType.CLOSE)
        self.assertEqual(msg.data, 1000)
        await ws.close()

    async def test_session_limit_is_503_and_http_is_unaffected(self):
        self.app["config"]["realtime_max_sessions"] = 2
        sessions = [await self.client.ws_connect("/v1/realtime",
            headers=self.AUTH) for _ in range(2)]
        try:
            async with self.client.get("/v1/realtime",
                    headers={**self.AUTH, "Connection": "Upgrade",
                        "Upgrade": "websocket", "Sec-WebSocket-Version": "13",
                        "Sec-WebSocket-Key": "dGhlIHNhbXBsZSBub25jZQ=="}
                    ) as res:
                self.assertEqual(res.status, 503)
                self.assertEqual(res.headers["Retry-After"], "5")
            self.assertEqual(len(self.backend.app["ws_records"]), 2)

            # Chat goes through a different connection pool.
            async with self.client.post("/v1/chat/completions",
                    headers=self.AUTH, json={"model": "mymodel",
                        "messages": [{"role": "user", "content": "hi"}]}
                    ) as res:
                self.assertEqual(res.status, 200)
        finally:
            for ws in sessions:
                await ws.close()

    async def test_per_key_session_limit_is_429(self):
        self.app["config"]["realtime_max_sessions_per_key"] = 1
        await self.insert_key("otherkey", "otheruser")
        first = await self.client.ws_connect("/v1/realtime",
            headers=self.AUTH)
        try:
            with self.assertRaises(aiohttp.WSServerHandshakeError) as caught:
                await self.client.ws_connect("/v1/realtime",
                    headers=self.AUTH)
            self.assertEqual(caught.exception.status, 429)
            # Another key is not affected.
            other = await self.client.ws_connect("/v1/realtime",
                headers={"Authorization": "Bearer otherkey"})
            await other.close()
        finally:
            await first.close()

    async def test_realtime_uses_its_own_pool(self):
        self.assertIsNot(self.app["ws_client"], self.app["client"])
        self.assertIsInstance(self.app["client"].cookie_jar,
            aiohttp.DummyCookieJar)


class TestRealtimeLimitConfig(unittest.TestCase):
    def test_validation(self):
        backend = {"url": "https://x", "token": "t", "device": "d",
            "type": "realtime"}
        for bad in (0, -1, "5", float("inf")):
            with self.subTest(idle_timeout=bad), \
                    self.assertRaises(config.ConfigError):
                config.validate({"backends": {"r": {**backend,
                    "idle_timeout": bad}}})
        for key in ("realtime_max_sessions", "realtime_max_sessions_per_key"):
            for bad in (0, -1, "5", 1.5, True):
                with self.subTest(key=key, bad=bad), \
                        self.assertRaises(config.ConfigError):
                    config.validate({key: bad})
        config.validate({"realtime_max_sessions": 10,
            "backends": {"r": {**backend, "idle_timeout": 60}}})
