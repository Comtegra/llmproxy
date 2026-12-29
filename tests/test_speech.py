import unittest.mock

from llmproxy import config, ratelimit, speech

from .test_proxy import LLMProxyAppTestCase, _parse_metrics
from . import mockbackend

AUTH = {"Authorization": "Bearer mytoken"}


class TestSpeech(LLMProxyAppTestCase):
    async def get_application(self):
        app = await super().get_application()
        url = "http://%s:%d" % (self.backend.host, self.backend.port)
        app["config"]["backends"]["mytts"] = {
            "url": url, "token": "ttstoken", "device": "a5000",
            "type": "speech", "model": "tts-model-1"}
        app["config"]["http_origin"] = "*"
        return app

    def calls(self):
        return self.backend.app["speech_calls"]

    async def speak(self, body, headers=AUTH):
        async with self.client.post("/v1/audio/speech", json=body,
                headers=headers) as res:
            return res.status, res.headers, await res.read()

    async def characters(self):
        async with self.metrics_get() as res:
            parsed = _parse_metrics(await res.text())
        for line in parsed.get("llmproxy_speech_characters_total", []):
            if 'model="mytts"' in line:
                return float(line.rsplit(" ", 1)[1])
        return 0.0

    async def test_audio_is_streamed_and_billed_per_character(self):
        before = await self.characters()
        text = "Dzień dobry, świecie."
        status, headers, body = await self.speak(
            {"input": text, "voice": "M1", "lang": "pl", "speed": 1.2})
        self.assertEqual(status, 200)
        self.assertEqual(body, mockbackend.SPEECH_AUDIO)
        self.assertEqual(headers["Content-Type"], "audio/wav")
        self.assertEqual(headers["X-AI-Generated"], "true")
        self.assertIn("X-Request-ID", headers)
        self.assertEqual(headers["Access-Control-Allow-Origin"], "*")
        sent, sent_headers = self.calls()[-1]
        self.assertEqual(sent, {"input": text, "voice": "M1", "lang": "pl",
            "speed": 1.2, "model": "tts-model-1", "response_format": "wav"})
        self.assertEqual(sent_headers["Authorization"], "Bearer ttstoken")
        self.assertListEqual(await self.get_events(), [
            {"product": "mytts/a5000/speak", "quantity": len(text)}])
        self.assertEqual(await self.characters() - before, len(text))

    async def test_reader_that_stops_is_cut_off(self):
        # Run-3 #11: a client that stops reading the audio held the backend
        # connection (shared pool) and its slot for good. It is cut off
        # after timeout_read, billed once, like any client that goes away.
        ratelimit.flush()
        self.addCleanup(ratelimit.flush)
        self.backend.app["speech_control"]["size"] = 32 * 1024 ** 2
        reader, writer = await self.stalled_client("/v1/audio/speech",
            {"input": "abc"})
        try:
            await self.assert_cut_off(reader)
        finally:
            writer.close()
        self.assertListEqual(await self.get_events(), [
            {"product": "mytts/a5000/speak", "quantity": 3}])

    async def test_named_model_and_formats(self):
        for fmt in ("wav", "flac", "ogg"):
            status, headers, _ = await self.speak(
                {"model": "mytts", "input": "abc", "response_format": fmt})
            self.assertEqual(status, 200)
            self.assertEqual(headers["Content-Type"], "audio/" + fmt)
        self.assertEqual(len(await self.get_events(expect=3)), 3)

    async def test_invalid_requests_never_reach_the_backend(self):
        cases = [{}, {"input": ""}, {"input": "   "}, {"input": 5},
            {"input": "x" * 4097}, {"input": "abc", "response_format": "mp3"}]
        for body in cases:
            with self.subTest(body=body):
                status, _, payload = await self.speak(body)
                self.assertEqual(status, 400)
                self.assertIn(b"invalid_request_error", payload)
        status, _, _ = await self.speak({"input": "x" * 4096})
        self.assertEqual(status, 200)
        self.assertEqual(len(self.calls()), 1)

    async def test_other_model_types_are_rejected(self):
        status, _, _ = await self.speak({"model": "mymodel", "input": "abc"})
        self.assertEqual(status, 404)
        self.assertEqual(self.calls(), [])

    async def test_requires_auth(self):
        status, _, _ = await self.speak({"input": "abc"}, headers={})
        self.assertEqual(status, 401)
        self.assertEqual(self.calls(), [])

    async def test_backend_errors_are_not_billed(self):
        for code, expected in ((422, 422), (500, 502)):
            self.backend.app["speech_control"]["status"] = code
            status, _, _ = await self.speak({"input": "abc"})
            self.assertEqual(status, expected)
        self.assertListEqual(await self.get_events(), [])


    async def test_voices_are_public_and_point_previews_at_the_proxy(self):
        front = "/v1/audio/voices/abc123/preview"
        async with self.client.get("/v1/audio/voices") as res:
            self.assertEqual(res.status, 200)
            self.assertEqual((await res.json())["voices"][0]["preview_url"], front)
        async with self.client.get("/v1/audio/voices/abc123") as res:
            self.assertEqual((await res.json())["preview_url"], front)
        async with self.client.get("/v1/audio/voices/nope") as res:
            self.assertEqual(res.status, 404)
        async with self.client.get(front + "?lang=en&format=ogg&x=1") as res:
            self.assertEqual(res.status, 200)
            self.assertEqual(res.headers["Content-Type"], "audio/ogg")
            self.assertTrue((await res.read()).startswith(b"OggS"))
        query, headers = self.calls()[-1]
        self.assertEqual(query, {"lang": "en", "format": "ogg"})
        self.assertEqual(headers["Authorization"], "Bearer ttstoken")
        self.assertListEqual(await self.get_events(), [])


    async def test_preview_lang_and_format_are_checked(self):
        front = "/v1/audio/voices/abc123/preview"
        for query, param in (("format=mp3", "format"), ("format=", "format"),
                ("lang=" + "x" * 100, "lang"), ("lang=en/../x", "lang"),
                ("lang=", "lang")):
            with self.subTest(query=query):
                async with self.client.get(front + "?" + query) as res:
                    self.assertEqual(res.status, 400)
                    data = await res.json()
                self.assertEqual(data["error"]["param"], param)
        self.assertEqual(self.calls(), [])
        async with self.client.get(front + "?lang=pt-BR&format=wav") as res:
            self.assertEqual(res.status, 200)

    async def test_preview_lang_from_backend_languages(self):
        # LP3-06: with the backend's languages listed, only those pass.
        b_cfg = next(c for c in self.app["config"]["backends"].values()
            if c["type"] == "speech")
        b_cfg["languages"] = ["en", "pl"]
        front = "/v1/audio/voices/abc123/preview"
        for lang, status in (("pl", 200), ("en", 200), ("xx", 400),
                ("pt-BR", 400), ("PL", 400)):
            with self.subTest(lang=lang):
                async with self.client.get(front + "?lang=" + lang) as res:
                    self.assertEqual(res.status, status)

    async def test_voice_list_is_cached_outside_the_slots(self):
        # LP3-07: a client holding every slot cannot take the list away.
        async with self.client.get("/v1/audio/voices") as res:
            first = await res.json()
        async with self.client.get("/v1/audio/voices/abc123") as res:
            voice = await res.json()
        calls = len(self.calls())
        self.app["voices_in_flight"] = 16
        async with self.client.get("/v1/audio/voices") as res:
            self.assertEqual(res.status, 200)
            self.assertEqual(await res.json(), first)
        async with self.client.get("/v1/audio/voices/abc123") as res:
            self.assertEqual(await res.json(), voice)
        self.assertEqual(len(self.calls()), calls)
        # Samples are not cached: they still need a slot.
        async with self.client.get(
                "/v1/audio/voices/abc123/preview") as res:
            self.assertEqual(res.status, 503)
        self.app["voices_in_flight"] = 0
        with unittest.mock.patch.object(speech, "VOICES_CACHE_TTL", 0):
            self.app["voices_cache"].clear()
            async with self.client.get("/v1/audio/voices") as res:
                self.assertEqual(res.status, 200)
            async with self.client.get("/v1/audio/voices") as res:
                self.assertEqual(res.status, 200)
        self.assertEqual(len(self.calls()), calls + 2)

    async def test_sample_is_sent_inside_the_slot(self):
        # LP3-08: the slot is released only after the sample went out.
        seen = []
        send = speech._send_sample

        async def spy(f_req, body, content_type):
            seen.append(self.app["voices_in_flight"])
            return await send(f_req, body, content_type)

        with unittest.mock.patch.object(speech, "_send_sample", spy):
            async with self.client.get(
                    "/v1/audio/voices/abc123/preview") as res:
                self.assertEqual(res.status, 200)
                self.assertTrue((await res.read()).startswith(b"OggS"))
        self.assertEqual(seen, [1])
        self.assertEqual(self.app["voices_in_flight"], 0)

    async def test_voice_requests_in_flight_are_bounded(self):
        # The routes are open: a global cap bounds the backend calls (and
        # the up to 8 MiB each buffers) all clients can have in flight.
        self.app["voices_in_flight"] = 16
        async with self.client.get("/v1/audio/voices") as res:
            self.assertEqual(res.status, 503)
            self.assertEqual(res.headers["Retry-After"], "1")
        self.assertEqual(self.calls(), [])
        self.app["voices_in_flight"] = 0
        self.app["config"]["voices_max_in_flight"] = 1
        for path in ("/v1/audio/voices", "/v1/audio/voices/nope"):
            async with self.client.get(path) as res:
                self.assertIn(res.status, (200, 404))
        self.assertEqual(self.app["voices_in_flight"], 0)
        self.app["voices_in_flight"] = 1
        self.app["voices_cache"].clear()  # a cached list needs no slot
        async with self.client.get("/v1/audio/voices") as res:
            self.assertEqual(res.status, 503)
        self.app["config"]["voices_max_in_flight"] = 0
        async with self.client.get("/v1/audio/voices") as res:
            self.assertEqual(res.status, 200)


class TestSpeechWithoutBackend(LLMProxyAppTestCase):
    async def test_voices_404_without_a_speech_backend(self):
        async with self.client.get("/v1/audio/voices") as res:
            self.assertEqual(res.status, 404)


class TestSpeechConfig(LLMProxyAppTestCase):
    def test_speech_backend_needs_token_and_device(self):
        for missing in ("token", "device"):
            meta = {"url": "http://x", "token": "t", "device": "a5000",
                "type": "speech"}
            del meta[missing]
            with self.assertRaises(config.ConfigError):
                config.validate({"backends": {"tts": meta}})

    def test_speech_languages(self):
        meta = {"url": "http://x", "token": "t", "device": "a5000",
            "type": "speech"}
        config.validate({"backends": {"tts": {**meta, "languages": ["pl"]}}})
        for bad in ("pl", [], [""], [1]):
            with self.subTest(languages=bad), \
                    self.assertRaises(config.ConfigError):
                config.validate({"backends": {"tts": {**meta,
                    "languages": bad}}})

    def test_voices_max_in_flight(self):
        for value in (0, 16):
            config.validate({"voices_max_in_flight": value})
        for value in (-1, 1.5, True, "16"):
            with self.subTest(value=value), \
                    self.assertRaises(config.ConfigError):
                config.validate({"voices_max_in_flight": value})
