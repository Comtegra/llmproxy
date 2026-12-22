import unittest

import aiohttp
import aiohttp.test_utils

from llmproxy import config
from llmproxy.streaming import EventReader, EventTooLarge


class TestEventReader(aiohttp.test_utils.AioHTTPTestCase):
    CASES = {
        "/1": [b"chunk1\n\n", b"chunk2\n\n"],
        "/2": [b"chunk1\n", b"\nchunk2\n\n"],
        "/3": [b"chunk1", b"\n\nchunk2\n\n"],
        "/4": [b"chunk1\n", b"\n", b"chunk2\n\n"],
        "/5": [b"chunk1", b"\n\n", b"chunk2\n\n"],
        "/6": [b"chunk1", b"\n", b"\nchunk2\n\n"],
        # Several events in one network chunk.
        "/7": [b"chunk1\n\nchunk2\n\n"],
    }

    async def get_application(self):
        app = aiohttp.web.Application()
        for path, chunks in self.CASES.items():
            app.router.add_get(path, self.create_chunk_handler(chunks))
        for path, chunks in {
            "/crlf": [b"chunk1\r\n", b"\r", b"\nchunk2\r\n\r\n"],
            "/cr": [b"chunk1\r", b"\rchunk2\r\r"],
            "/tail": [b"chunk1\n\npartial"],
            "/big": [b"data: ", b"x" * 100, b"\n\n"],
        }.items():
            app.router.add_get(path, self.create_chunk_handler(chunks))
        return app

    @staticmethod
    def create_chunk_handler(chunks):
        async def handler(req):
            res = aiohttp.web.StreamResponse()
            res.enable_chunked_encoding()
            await res.prepare(req)
            for chunk in chunks:
                await res.write(chunk)
            return res

        return handler

    async def read_all(self, path, **kwargs):
        async with self.client.request("GET", path) as res:
            read = EventReader(res.content, **kwargs)
            events = []
            while event := await read():
                events.append(event)
            return events

    async def test_events_split_on_blank_lines(self):
        for path in self.CASES:
            with self.subTest(path=path):
                self.assertEqual(await self.read_all(path),
                    [b"chunk1\n\n", b"chunk2\n\n"])

    async def test_crlf_and_cr_line_ends(self):
        self.assertEqual(await self.read_all("/crlf"),
            [b"chunk1\r\n\r\n", b"chunk2\r\n\r\n"])
        self.assertEqual(await self.read_all("/cr"),
            [b"chunk1\r\r", b"chunk2\r\r"])

    async def test_unterminated_tail_is_returned(self):
        self.assertEqual(await self.read_all("/tail"),
            [b"chunk1\n\n", b"partial"])

    async def test_event_size_is_capped(self):
        self.assertEqual(await self.read_all("/big", max_bytes=108),
            [b"data: " + b"x" * 100 + b"\n\n"])
        with self.assertRaises(EventTooLarge):
            await self.read_all("/big", max_bytes=50)


class TestEventCapConfig(unittest.TestCase):
    def test_validation(self):
        for bad in (0, -1, "5", 1.5, True):
            with self.subTest(bad=bad), self.assertRaises(config.ConfigError):
                config.validate({"max_sse_event_bytes": bad})
        config.validate({"max_sse_event_bytes": 1024})


if __name__ == '__main__':
    unittest.main()
