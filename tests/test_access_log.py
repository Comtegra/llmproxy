"""The access log leaves out successful health probes and nothing else."""

import os
import tempfile
import unittest
import warnings
from unittest import mock

import aiohttp.test_utils
import aiohttp.web

from llmproxy import app as app_module
from llmproxy import metrics

PROXIED = {"X-Forwarded-For": "192.0.2.1"}


class TestAccessLog(unittest.TestCase):
    def setUp(self):
        warnings.simplefilter("ignore", category=aiohttp.web.NotAppKeyWarning)
        # The registry is process-global and this app serves /metrics on the
        # API port, which another test asserts never gets counted.
        self.addCleanup(metrics.REQUESTS_TOTAL.clear)
        self.addCleanup(metrics.REQUEST_DURATION_SECONDS.clear)

    def serve(self, scenario):
        """Run main() with scenario(client) in place of serving forever.

        Returns the access log lines, without the request times."""
        async def serve(app, **kwargs):
            server = aiohttp.test_utils.TestServer(app)
            await server.start_server(**kwargs)
            async with aiohttp.test_utils.TestClient(server) as client:
                await scenario(client)

        def run_app(app, *, loop, **kwargs):
            loop.run_until_complete(serve(app, **{k: v
                for k, v in kwargs.items() if k.startswith("access_log")}))
            loop.close()

        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "config.toml")
            with open(path, "w") as f:
                f.write('log_level = "INFO"\n'
                    'host = "127.0.0.1"\n'
                    'port = 0\n'
                    'timeout_connect = 1\n'
                    'timeout_read = 1\n'
                    '[db]\n'
                    'uri = "sqlite://%s/db.sqlite"\n' % tmp)
            with mock.patch("sys.argv", ["llmproxy", "-c", path]), \
                    mock.patch("logging.basicConfig"), \
                    mock.patch("aiohttp.web.run_app", run_app), \
                    self.assertLogs("aiohttp.access", "INFO") as logs:
                app_module.main()
        return [record.getMessage().rpartition(" ")[0]
            for record in logs.records]

    def test_only_successful_probes_are_left_out(self):
        async def scenario(client):
            async def send(path, status, headers=None, method="GET"):
                async with client.request(method, path,
                        headers=headers) as res:
                    self.assertEqual(res.status, status)

            await send("/readyz", 200)
            await send("/livez", 200)
            await send("/readyz?proxied", 200, PROXIED)
            await send("/livez?proxied", 200, {"X-Forwarded-For": ""})
            await send("/metrics", 200)
            await send("/metrics?proxied", 200, PROXIED)
            await send("/v1/models", 401)
            await send("/readyz", 405, method="POST")
            await send("/readyz/x", 404)
            client.app["db_state"].healthy = False
            await send("/readyz", 503)
            await send("/livez", 200)

        self.assertEqual(self.serve(scenario), [
            '127.0.0.1 "GET /readyz?proxied HTTP/1.1" 200',
            '127.0.0.1 "GET /livez?proxied HTTP/1.1" 200',
            '127.0.0.1 "GET /metrics HTTP/1.1" 200',
            '127.0.0.1 "GET /metrics?proxied HTTP/1.1" 200',
            '127.0.0.1 "GET /v1/models HTTP/1.1" 401',
            '127.0.0.1 "POST /readyz HTTP/1.1" 405',
            '127.0.0.1 "GET /readyz/x HTTP/1.1" 404',
            '127.0.0.1 "GET /readyz HTTP/1.1" 503',
        ])


if __name__ == "__main__":
    unittest.main()
