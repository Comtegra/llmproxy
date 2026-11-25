import unittest

from llmproxy.messages import _MessagesStreamUsage, _input_tokens

from tests.test_proxy import LLMProxyAppTestCase


class TestMessagesUsage(unittest.TestCase):
    def test_input_from_start_output_from_last_delta(self):
        acc = _MessagesStreamUsage()
        for c in [
            b'event: message_start\ndata: {"type":"message_start",'
            b'"message":{"usage":{"input_tokens":10,'
            b'"cache_read_input_tokens":2,"output_tokens":1}}}\n\n',
            b'event: message_delta\ndata: {"type":"message_delta",'
            b'"usage":{"output_tokens":4}}\n\n',
            b'event: message_delta\ndata: {"type":"message_delta",'
            b'"usage":{"output_tokens":7}}\n\n',
            b'event: message_stop\ndata: {"type":"message_stop"}\n\n',
        ]:
            acc(c)
        # input(+cache) = 12 prompt; output = LAST delta 7 (not 4+7 summed)
        self.assertEqual(acc.usage(),
            {"prompt_tokens": 12, "completion_tokens": 7})

    def test_input_tokens_folds_cache(self):
        self.assertEqual(_input_tokens(
            {"input_tokens": 5, "cache_creation_input_tokens": 3,
             "cache_read_input_tokens": 2}), 10)
        self.assertEqual(_input_tokens({"input_tokens": 5}), 5)

    def test_input_tokens_requires_input_tokens(self):
        # Absent input_tokens -> fail loud (not silent 0); a present 0 is legit
        # (fully cache-read turn).
        with self.assertRaises(KeyError):
            _input_tokens({"output_tokens": 5})
        self.assertEqual(
            _input_tokens({"input_tokens": 0, "cache_read_input_tokens": 50}),
            50)

    def test_stream_start_without_input_tokens_fails_loud(self):
        acc = _MessagesStreamUsage()
        acc(b'event: message_start\ndata: {"type":"message_start",'
            b'"message":{"usage":{"output_tokens":1}}}\n\n')  # no input_tokens
        acc(b'event: message_delta\ndata: {"type":"message_delta",'
            b'"usage":{"output_tokens":5}}\n\n')
        with self.assertRaises(KeyError):
            acc.usage()

    def test_missing_events_fail_loud(self):
        # A truncated stream (message_start but no final message_delta) must
        # raise, never silently bill completion=0.
        acc = _MessagesStreamUsage()
        acc(b'event: message_start\ndata: {"type":"message_start",'
            b'"message":{"usage":{"input_tokens":10,"output_tokens":1}}}\n\n')
        with self.assertRaises(ValueError):
            acc.usage()


class TestMessagesRoute(LLMProxyAppTestCase):
    async def test_streaming_billing(self):
        body = {"model": "mymodel", "stream": True,
            "messages": [{"role": "user", "content": "hi"}]}
        req = self.client.request("POST", "/v1/messages",
            headers={"Authorization": "Bearer mytoken"}, json=body)
        async with req as res:
            self.assertEqual(res.status, 200)
            text = await res.text()
            self.assertIn("message_start", text)  # backend stream forwarded
        self.assertListEqual(await self.get_events(expect=2), [
            {"product": "mymodel/none/prompt", "quantity": 3},
            {"product": "mymodel/none/completion", "quantity": 5},
        ])

    async def test_nonstream_billing(self):
        body = {"model": "mymodel",
            "messages": [{"role": "user", "content": "hi"}]}
        req = self.client.request("POST", "/v1/messages",
            headers={"Authorization": "Bearer mytoken"}, json=body)
        async with req as res:
            self.assertEqual(res.status, 200)
        self.assertListEqual(await self.get_events(), [
            {"product": "mymodel/none/prompt", "quantity": 3},
            {"product": "mymodel/none/completion", "quantity": 5},
        ])

    async def test_missing_usage_fails_loud(self):
        # A 200 with no usage object must 500 (fail loud), never bill 0.
        body = {"model": "mymodel", "_no_usage": True,
            "messages": [{"role": "user", "content": "hi"}]}
        req = self.client.request("POST", "/v1/messages",
            headers={"Authorization": "Bearer mytoken"}, json=body)
        async with req as res:
            self.assertEqual(res.status, 500)
        self.assertListEqual(await self.get_events(), [])

    async def test_missing_input_tokens_fails_loud(self):
        # usage present but no input_tokens must 500, never bill prompt=0.
        body = {"model": "mymodel", "_no_input": True,
            "messages": [{"role": "user", "content": "hi"}]}
        req = self.client.request("POST", "/v1/messages",
            headers={"Authorization": "Bearer mytoken"}, json=body)
        async with req as res:
            self.assertEqual(res.status, 500)
        self.assertListEqual(await self.get_events(), [])


class TestThinkingBudgetFill(LLMProxyAppTestCase):
    """ZCode sends Anthropic-style thinking without the spec-required
    budget_tokens (accepted by Z.ai endpoints, 400 on vLLM): the proxy
    must inject a default, never silently change the client's own values.
    """

    async def _echo(self, body):
        req = self.client.request("POST", "/v1/messages",
            headers={"Authorization": "Bearer mytoken"}, json=body)
        async with req as res:
            self.assertEqual(res.status, 200)
            return await res.json()

    async def test_enabled_without_budget_gets_default(self):
        echoed = await self._echo({"model": "mymodel", "max_tokens": 32000,
            "thinking": {"type": "enabled"}, "_echo": True,
            "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(echoed["thinking"],
            {"type": "enabled", "budget_tokens": 16384})

    async def test_default_clamped_below_max_tokens(self):
        echoed = await self._echo({"model": "mymodel", "max_tokens": 2048,
            "thinking": {"type": "enabled"}, "_echo": True,
            "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(echoed["thinking"]["budget_tokens"], 2047)

    async def test_max_tokens_without_room_for_budget_untouched(self):
        # 1024 max_tokens cannot fit budget_tokens >= 1024 < max_tokens;
        # leave the backend's own clear 400 instead of a silent change.
        echoed = await self._echo({"model": "mymodel", "max_tokens": 1024,
            "thinking": {"type": "enabled"}, "_echo": True,
            "messages": [{"role": "user", "content": "hi"}]})
        self.assertNotIn("budget_tokens", echoed["thinking"])


    async def test_fill_runs_after_enforced_budget_clamp(self):
        # An enforce contract clamps/defaults max_tokens AFTER body transforms;
        # the fill must run post-budget or the proxy itself would emit
        # budget_tokens >= max_tokens and recreate the 400 it removes.
        self.app["config"]["budget"] = {"enabled": True}
        self.app["config"]["backends"]["mymodel"]["output_budget"] = {
            "mode": "enforce", "ceiling": 8192, "clamp": True,
            "apply_default": True, "default_max_tokens": 4096}
        echoed = await self._echo({"model": "mymodel", "max_tokens": 32000,
            "thinking": {"type": "enabled"}, "_echo": True,
            "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(echoed["max_tokens"], 8192)
        self.assertEqual(echoed["thinking"]["budget_tokens"], 8191)

    async def test_fill_uses_defaulted_max_tokens(self):
        # No client max_tokens: the enforce contract defaults it, and the
        # fill must clamp to that default, not to the raw absent value.
        self.app["config"]["budget"] = {"enabled": True}
        self.app["config"]["backends"]["mymodel"]["output_budget"] = {
            "mode": "enforce", "apply_default": True,
            "default_max_tokens": 4096}
        echoed = await self._echo({"model": "mymodel",
            "thinking": {"type": "enabled"}, "_echo": True,
            "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(echoed["max_tokens"], 4096)
        self.assertEqual(echoed["thinking"]["budget_tokens"], 4095)

    async def test_client_budget_untouched(self):
        echoed = await self._echo({"model": "mymodel", "max_tokens": 32000,
            "thinking": {"type": "enabled", "budget_tokens": 4096},
            "_echo": True,
            "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(echoed["thinking"]["budget_tokens"], 4096)

    async def test_disabled_and_adaptive_untouched(self):
        for thinking in ({"type": "disabled"}, {"type": "adaptive"}):
            with self.subTest(thinking=thinking):
                echoed = await self._echo({"model": "mymodel",
                    "max_tokens": 32000, "thinking": thinking, "_echo": True,
                    "messages": [{"role": "user", "content": "hi"}]})
                self.assertEqual(echoed["thinking"], thinking)
