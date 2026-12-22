"""Vision OCR through /v1/files/convert: the OCR options a client orders and
the one billing record per delivered result (conversion pages and/or the
vision model's chat tokens, from the backend's answer only)."""

import asyncio
import copy
import json
import logging
import unittest
from unittest import mock

import aiohttp
import aiohttp.web

from llmproxy import billing, conversion_id, files, metrics
from llmproxy.app import reload_config
from llmproxy.db import DatabaseError, get_db

from . import mockbackend
from .test_conversion import ConversionTestCase


VISION_CFG = {"files": {"vision_models": ["myvision", "mymodel"]},
    "backends": {"myvision": {"type": "chat", "device": "gpu1"},
        "mymodel": {"type": "chat", "device": "none"},
        "nolimit": {"type": "chat", "device": "none"},
        "myembedding": {"type": "embedding", "device": "none"}}}

PRODUCT = "mymarker/none/conversion"


def usage(**kw):
    return {"model": "myvision", "prompt_tokens": 1200,
        "completion_tokens": 300, "requests": 3, "unmetered_requests": 0,
        **kw}


# ocr_engine=vision: the vision model's chat products.
TOKENS = {"myvision/gpu1/prompt": 1200, "myvision/gpu1/completion": 300}

# read_images with images read: one per-page product with the conversion
# included, and the tokens under names of their own (never the chat's).
IMAGES_PRODUCT = "mymarker/none/conversion-images-myvision"
OCR_TOKENS = {"myvision/gpu1/prompt-ocr": 1200,
    "myvision/gpu1/completion-ocr": 300}


class TestBilledResources(unittest.TestCase):
    """The rules for what a delivered result is billed for."""

    def resources(self, data, order=None):
        return files.billed_resources(VISION_CFG, PRODUCT, data, order)

    def assertUnbillable(self, data, order=None):
        with self.assertRaises(files.Unbillable):
            self.resources(data, order)

    def test_marker_pages_only(self):
        for data in ({"page_count": 4}, {"page_count": 4,
                "ocr_engine": "marker", "vision_usage": None},
                {"page_count": 4, "ocr_engine": "marker",
                    "vision_usage": usage(prompt_tokens=0,
                        completion_tokens=0, requests=0)}):
            with self.subTest(data=data):
                self.assertEqual(self.resources(data), {PRODUCT: 4})

    def test_marker_with_images_billed_per_page_with_ocr_tokens(self):
        self.assertEqual(self.resources({"page_count": 4,
            "ocr_engine": "marker", "vision_usage": usage()}),
            {IMAGES_PRODUCT: 4, **OCR_TOKENS})

    def test_vision_tokens_only(self):
        # No page_count needed: the vision engine is billed by tokens alone.
        for pages in ({"page_count": 4}, {}, {"page_count": 0}):
            with self.subTest(pages=pages):
                self.assertEqual(self.resources({**pages,
                    "ocr_engine": "vision", "vision_usage": usage()}), TOKENS)

    def test_unmetered_requests_is_required(self):
        # The file-processor always sends it: a usage without it is a broken
        # contract, not zero calls without usage.
        u = usage()
        del u["unmetered_requests"]
        for data in ({"ocr_engine": "vision", "vision_usage": u},
                {"ocr_engine": "marker", "page_count": 2,
                    "vision_usage": u}):
            with self.subTest(data=data):
                self.assertUnbillable(data)

    def test_completion_may_be_zero(self):
        self.assertEqual(self.resources({"ocr_engine": "vision",
            "vision_usage": usage(completion_tokens=0)}),
            {"myvision/gpu1/prompt": 1200, "myvision/gpu1/completion": 0})

    def test_unbillable_answers(self):
        vision = {"ocr_engine": "vision"}
        marker = {"ocr_engine": "marker", "page_count": 4}
        cases = {
            "model outside the allowlist": {**vision,
                "vision_usage": usage(model="nolimit")},
            "unknown model": {**vision, "vision_usage": usage(model="nope")},
            "unmetered requests": {**vision,
                "vision_usage": usage(unmetered_requests=1)},
            "unmetered requests with images": {**marker,
                "vision_usage": usage(unmetered_requests=2)},
            "zero tokens": {**vision, "vision_usage": usage(
                prompt_tokens=0, completion_tokens=0)},
            "no requests": {**vision, "vision_usage": usage(
                prompt_tokens=0, completion_tokens=0, requests=0)},
            "tokens without requests": {**marker, "vision_usage": usage(
                requests=0)},
            "vision without usage": {**vision, "vision_usage": None},
            "vision without usage key": vision,
            "marker without usage key": marker,
            "unknown engine": {**marker, "ocr_engine": "paddle"},
            "engine not a string": {**marker, "ocr_engine": 1},
            "engine null": {**marker, "ocr_engine": None},
            "usage without engine": {"page_count": 4,
                "vision_usage": usage()},
            "marker without pages": {"ocr_engine": "marker",
                "vision_usage": usage()},
            "usage not an object": {**vision, "vision_usage": "1200"},
            "usage list": {**vision, "vision_usage": [usage()]},
            "model missing": {**vision, "vision_usage": usage(model=None)},
            "model not a string": {**vision, "vision_usage": usage(model=1)},
            "bool count": {**vision, "vision_usage": usage(requests=True)},
            "float count": {**vision,
                "vision_usage": usage(prompt_tokens=1200.0)},
            "string count": {**vision,
                "vision_usage": usage(completion_tokens="300")},
            "negative count": {**vision,
                "vision_usage": usage(completion_tokens=-1)},
            "negative unmetered": {**vision,
                "vision_usage": usage(unmetered_requests=-1)},
            "null unmetered": {**vision,
                "vision_usage": usage(unmetered_requests=None)},
        }
        u = usage()
        del u["requests"]
        cases["requests missing"] = {**vision, "vision_usage": u}
        for name, data in cases.items():
            with self.subTest(name):
                self.assertUnbillable(data)

    def test_quantities_are_bounded(self):
        # A quantity the database cannot store must be refused before the
        # claim, not fail after it.
        top = files.MAX_QUANTITY
        self.assertEqual(top, 2 ** 53)
        self.assertEqual(self.resources({"page_count": top}), {PRODUCT: top})
        self.assertEqual(self.resources({"ocr_engine": "vision",
            "vision_usage": usage(prompt_tokens=top, completion_tokens=top,
                requests=top)}),
            {"myvision/gpu1/prompt": top, "myvision/gpu1/completion": top})
        for huge in (top + 1, 2 ** 63, 10 ** 30):
            for data in ({"page_count": huge},
                    {"ocr_engine": "vision",
                        "vision_usage": usage(prompt_tokens=huge)},
                    {"ocr_engine": "vision",
                        "vision_usage": usage(completion_tokens=huge)},
                    {"ocr_engine": "vision",
                        "vision_usage": usage(requests=huge)},
                    {"ocr_engine": "marker", "page_count": 2,
                        "vision_usage": usage(unmetered_requests=huge)}):
                with self.subTest(data=data):
                    self.assertUnbillable(data)
                    self.assertIsNone(files.page_count_from_response(
                        {"page_count": huge}))

    def test_sync_answer_checked_against_the_order(self):
        def order(engine="marker", images=False, model=None):
            return files.Order(False, engine, images, model)

        # Matches.
        self.assertEqual(self.resources({"page_count": 2}, order()),
            {PRODUCT: 2})
        self.assertEqual(self.resources({"ocr_engine": "vision",
            "vision_usage": usage()}, order("vision", model="myvision")),
            TOKENS)
        # A document without images reads none, even when asked to.
        self.assertEqual(self.resources({"page_count": 2,
            "ocr_engine": "marker", "vision_usage": None},
            order(images=True, model="myvision")), {PRODUCT: 2})

        for name, data, o in (
                ("old backend, vision ordered", {"page_count": 2},
                    order("vision", model="myvision")),
                ("old backend, images ordered", {"page_count": 2},
                    order(images=True, model="myvision")),
                ("engine differs", {"page_count": 2, "ocr_engine": "marker",
                    "vision_usage": None}, order("vision", model="myvision")),
                ("vision not ordered", {"ocr_engine": "vision",
                    "vision_usage": usage()}, order()),
                ("images not ordered", {"page_count": 2,
                    "ocr_engine": "marker", "vision_usage": usage()},
                    order()),
                ("other model", {"ocr_engine": "vision",
                    "vision_usage": usage(model="mymodel")},
                    order("vision", model="myvision"))):
            with self.subTest(name):
                self.assertUnbillable(data, o)

    # (pages P, images read N, pages billed B = max(P, ceil(N / 10)))
    IMAGE_BOUNDS = ((1, 1, 1), (1, 10, 1), (1, 11, 2), (200, 10, 200),
        (3, 45, 5))

    def test_pages_with_images(self):
        top = files.MAX_QUANTITY
        for pages, images, billed in self.IMAGE_BOUNDS + ((3, 30, 3),
                (3, 31, 4), (1, 0, 1), (top, top, top),
                (1, top, 900719925474100)):
            with self.subTest(pages=pages, images=images):
                self.assertEqual(files.pages_with_images(pages, images),
                    billed)

    def test_images_read_billed_per_page_with_ocr_tokens(self):
        # Exactly the per-page product and the two token statistics: no
        # plain conversion, no chat products.
        order = files.Order(False, "marker", True, "myvision")
        for pages, images, billed in self.IMAGE_BOUNDS:
            data = {"page_count": pages, "ocr_engine": "marker",
                "vision_usage": usage(requests=images)}
            for o in (None, order):
                with self.subTest(pages=pages, images=images, order=o):
                    self.assertEqual(self.resources(data, o),
                        {IMAGES_PRODUCT: billed, **OCR_TOKENS})

    # (pages P, pages with images I, images read N, billed at the image
    # price = max(I, ceil(N / 10)), billed as plain pages = P - I)
    SPLIT = ((10, 1, 1, 1, 9), (100, 30, 30, 30, 70), (100, 100, 400, 100, 0),
        (1, 1, 17, 2, 0), (10, 1, 10, 1, 9), (10, 1, 11, 2, 9),
        (3, 2, 45, 5, 1), (2, 1, 1, 1, 1))

    def test_only_pages_with_images_billed_at_the_image_price(self):
        order = files.Order(False, "marker", True, "myvision")
        for pages, image_pages, images, billed, plain in self.SPLIT:
            data = {"page_count": pages, "ocr_engine": "marker",
                "vision_usage": usage(requests=images,
                    image_pages=image_pages)}
            expected = {IMAGES_PRODUCT: billed, **OCR_TOKENS}
            if plain:  # never a record of zero pages
                expected[PRODUCT] = plain
            for o in (None, order):
                with self.subTest(pages=pages, image_pages=image_pages,
                        images=images, order=o):
                    self.assertEqual(self.resources(data, o), expected)

    def test_broken_image_pages_is_unbillable(self):
        # Present but not 1..min(P, N): guessing would bill a wrong price.
        for value in (0, -1, None, True, 1.0, "1", [1], 5, 4,
                files.MAX_QUANTITY + 1):
            with self.subTest(image_pages=value):
                # P = 4 and N = 3: 4 is above the images read
                self.assertUnbillable({"page_count": 4,
                    "ocr_engine": "marker",
                    "vision_usage": usage(image_pages=value)})
        # ... and 3 is above the pages
        self.assertUnbillable({"page_count": 2, "ocr_engine": "marker",
            "vision_usage": usage(image_pages=3)})

    def test_image_pages_does_not_matter_without_images_read(self):
        self.assertEqual(self.resources({"page_count": 4,
            "ocr_engine": "marker", "vision_usage": usage(prompt_tokens=0,
                completion_tokens=0, requests=0, image_pages=0)}),
            {PRODUCT: 4})

    def test_images_read_named_after_the_model_that_read_them(self):
        # The model from vision_usage, the device from its chat backend.
        self.assertEqual(self.resources({"page_count": 2,
            "ocr_engine": "marker",
            "vision_usage": usage(model="mymodel", completion_tokens=0)}), {
                "mymarker/none/conversion-images-mymodel": 2,
                "mymodel/none/prompt-ocr": 1200,
                "mymodel/none/completion-ocr": 0})

    def test_images_read_quantities_are_bounded(self):
        top = files.MAX_QUANTITY
        self.assertEqual(self.resources({"page_count": top,
            "ocr_engine": "marker", "vision_usage": usage(prompt_tokens=top,
                completion_tokens=top, requests=top)}), {
                    IMAGES_PRODUCT: top, "myvision/gpu1/prompt-ocr": top,
                    "myvision/gpu1/completion-ocr": top})
        for key in ("prompt_tokens", "completion_tokens", "requests"):
            with self.subTest(key=key):
                self.assertUnbillable({"page_count": 2,
                    "ocr_engine": "marker",
                    "vision_usage": usage(**{key: top + 1})})


class TestBillFailure(unittest.IsolatedAsyncioTestCase):
    async def bill_failing(self, error, expect, job_id="fc_job",
            b_request_id="0123abcd" * 4):
        """_bill with the database insert raising ``error``; the log line."""
        logger = logging.getLogger("test.vision.bill")
        app = type("App", (dict,), {"logger": logger})(
            config={"db": {"uri": "unused"}})
        req = type("Request", (dict,), {"app": app})(request_id="req-1")
        db = mock.Mock(billing_record_add=mock.AsyncMock(side_effect=error))

        with mock.patch("llmproxy.billing.get_db",
                    mock.AsyncMock(return_value=db)), \
                self.assertLogs(logger, level="CRITICAL") as logs, \
                self.assertRaises(expect):
            await files._bill(req, {"id": "key-1"}, "mymarker", 4,
                {IMAGES_PRODUCT: 4, **OCR_TOKENS}, job_id, b_request_id)

        line = next(line for line in logs.output if "Billing record" in line)
        for part in ("api_key_id=key-1", "request_id=req-1",
                "'myvision/gpu1/prompt-ocr': 1200",
                "'%s': 4" % IMAGES_PRODUCT):
            self.assertIn(part, line)
        return line

    async def test_database_error_after_the_claim_logs_what_to_bill(self):
        line = await self.bill_failing(DatabaseError("synthetic"),
            aiohttp.web.GracefulExit)
        self.assertIn("Billing record not written; bill by hand", line)
        for part in ("id=fc_job", "backend_request_id=%s" % ("0123abcd" * 4)):
            self.assertIn(part, line)

    async def test_other_errors_after_the_claim_ask_to_look_first(self):
        # A cancellation or timeout can come after the insert was sent.
        for error in (asyncio.CancelledError(), TimeoutError()):
            with self.subTest(error=type(error).__name__):
                line = await self.bill_failing(error, type(error))
                self.assertIn("Billing record may not have been written; "
                    "check billing_record for request_id=req-1 before "
                    "billing by hand", line)

    async def test_sync_path_never_asks_to_bill(self):
        line = await self.bill_failing(DatabaseError("synthetic"),
            aiohttp.web.GracefulExit, job_id=None, b_request_id=None)
        self.assertIn("Billing record not written; result not delivered "
            "(do not bill)", line)
        line = await self.bill_failing(asyncio.CancelledError(),
            asyncio.CancelledError, job_id=None, b_request_id=None)
        self.assertIn("may not have been written; result not delivered "
            "(do not bill; check billing_record for request_id=req-1", line)
        self.assertNotIn("by hand", line)


class VisionTestCase(ConversionTestCase):
    async def asyncSetUp(self):
        await super().asyncSetUp()
        cfg = self.app["config"]
        url = cfg["backends"]["mymodel"]["url"]
        cfg["backends"]["myvision"] = {"url": url, "token": "mybackendtoken",
            "device": "gpu1", "type": "chat"}
        cfg["files"] = {"vision_models": ["myvision", "mymodel"],
            "vision_engine": True}
        # A file-processor that reports ocr_engine and vision_usage.
        self.backend.app["marker_control"]["vision"] = True

    async def submit_fields(self, fields, background="false"):
        """POST with repeated or file-valued fields (submit() takes kwargs)."""
        form = aiohttp.FormData()
        form.add_field("model", "mymarker")
        form.add_field("background", background)
        for key, value in fields:
            if isinstance(value, bytes):
                form.add_field(key, value, filename="x.txt")
            else:
                form.add_field(key, value)
        form.add_field("file", b"%PDF-1.4 synthetic", filename="doc.pdf",
            content_type="application/pdf")
        async with self.client.post("/v1/files/convert", headers=self.AUTH,
                data=form) as res:
            return res.status, await res.json()

    async def records(self):
        """Billed rows by request id: one id is one billing record."""
        db = await get_db(self.app["config"]["db"]["uri"])
        cur = await db.db.execute(
            "SELECT rid, product, quantity FROM event_oneoff")
        rows = await cur.fetchall()
        await db.close()
        records = {}
        for row in rows:
            records.setdefault(row["rid"], {})[row["product"]] = \
                row["quantity"]
        return list(records.values())

    async def clear_records(self):
        db = await get_db(self.app["config"]["db"]["uri"])
        await db.db.execute("DELETE FROM event_oneoff")
        await db.db.commit()
        await db.close()

    def marker_calls(self):
        return [p for p in self.backend_calls() if p.startswith("/api/")]

    def last_form(self):
        return self.backend.app["marker_forms"][-1]


class TestVisionOrder(VisionTestCase):
    async def test_marker_sends_explicit_options_and_bills_pages(self):
        status, _, data = await self.submit(background=None, _pages="3")

        self.assertEqual(status, 200, data)
        form = self.last_form()
        self.assertEqual((form["ocr_engine"], form["read_images"]),
            ("marker", "false"))
        self.assertNotIn("vision_model", form)
        self.assertEqual(data["ocr_engine"], "marker")
        self.assertIsNone(data["vision_usage"])
        self.assertEqual(await self.records(), [{PRODUCT: 3}])

    async def test_vision_engine_bills_tokens_only(self):
        with mock.patch.object(billing, "record",
                wraps=billing.record) as record:
            status, _, data = await self.submit(background=None,
                _pages="5", ocr_engine="vision", vision_model="myvision")

        self.assertEqual(status, 200, data)
        self.assertEqual(self.last_form()["vision_model"], "myvision")
        self.assertEqual(data["vision_usage"]["prompt_tokens"], 1200)
        self.assertEqual(record.call_count, 1)
        self.assertEqual(await self.records(), [TOKENS])

    async def test_read_images_billed_per_page_with_ocr_tokens(self):
        with mock.patch.object(billing, "record",
                wraps=billing.record) as record:
            status, _, data = await self.submit(background=None,
                _pages="4", read_images="true", vision_model="myvision")

        self.assertEqual(status, 200, data)
        self.assertEqual(self.last_form()["read_images"], "true")
        self.assertEqual(record.call_count, 1)
        self.assertEqual(await self.records(),
            [{IMAGES_PRODUCT: 4, **OCR_TOKENS}])

    async def test_default_model_is_sent_explicitly(self):
        for fields in ({"ocr_engine": "vision"}, {"read_images": "1"},
                {"ocr_engine": "VISION "}):
            with self.subTest(fields=fields):
                status, _, data = await self.submit(background=None,
                    **fields)
                self.assertEqual(status, 200, data)
                self.assertEqual(self.last_form()["vision_model"],
                    "myvision")

    async def test_second_allowed_model_billed_as_that_model(self):
        status, _, data = await self.submit(background=None,
            ocr_engine="vision", vision_model="mymodel")

        self.assertEqual(status, 200, data)
        self.assertEqual(await self.records(), [{
            "mymodel/none/prompt": 1200, "mymodel/none/completion": 300}])

    async def test_model_not_allowed_is_400_before_the_backend(self):
        cfg = self.app["config"]
        # In the allowlist but not usable as a chat model (a reload can get
        # here without the config check): same 400.
        cfg["files"]["vision_models"] += ["myembedding", "gone"]
        for fields in (
                {"ocr_engine": "vision", "vision_model": "nolimit"},
                {"ocr_engine": "vision", "vision_model": "nope"},
                {"ocr_engine": "vision", "vision_model": "myembedding"},
                {"ocr_engine": "vision", "vision_model": "gone"},
                {"ocr_engine": "vision", "vision_model": ""},
                {"read_images": "true", "vision_model": "nolimit"},
                # Checked even when no vision model runs.
                {"vision_model": "nolimit"}):
            for background in ("true", "false"):
                with self.subTest(fields=fields, background=background):
                    status, _, data = await self.submit(
                        background=background, **fields)
                    self.assertEqual(status, 400, data)
                    self.assertEqual(data["error"]["param"], "vision_model")
        self.assertEqual(self.marker_calls(), [])
        self.assertEqual(await self.records(), [])

    async def test_unused_model_is_not_forwarded(self):
        status, _, data = await self.submit(background=None,
            vision_model="mymodel")

        self.assertEqual(status, 200, data)
        self.assertNotIn("vision_model", self.last_form())
        self.assertEqual(await self.records(), [{PRODUCT: 1}])

    async def test_vision_not_configured_is_400(self):
        self.app["config"]["files"] = {}
        for fields, param in (({"ocr_engine": "vision"}, "ocr_engine"),
                ({"read_images": "true"}, "read_images"),
                ({"vision_model": "myvision"}, "vision_model")):
            with self.subTest(fields=fields):
                status, _, data = await self.submit(background=None,
                    **fields)
                self.assertEqual(status, 400, data)
                self.assertEqual(data["error"]["param"], param)
        self.assertEqual(self.marker_calls(), [])

        # Marker alone still works.
        status, _, _ = await self.submit(background=None)
        self.assertEqual(status, 200)

    async def test_invalid_options_are_400_before_the_backend(self):
        for fields, param in (
                ([("ocr_engine", "paddle")], "ocr_engine"),
                ([("ocr_engine", "")], "ocr_engine"),
                ([("read_images", "yes")], "read_images"),
                ([("read_images", "true"), ("ocr_engine", "vision")],
                    "read_images"),
                ([("ocr_engine", "marker"), ("ocr_engine", "vision")],
                    "ocr_engine"),
                ([("read_images", "false"), ("read_images", "true")],
                    "read_images"),
                ([("vision_model", "myvision"), ("vision_model", "mymodel"),
                    ("ocr_engine", "vision")], "vision_model"),
                ([("ocr_engine", b"vision")], "ocr_engine")):
            with self.subTest(fields=fields):
                status, data = await self.submit_fields(fields)
                self.assertEqual(status, 400, data)
                self.assertEqual(data["error"]["param"], param)
        self.assertEqual(self.marker_calls(), [])
        self.assertEqual(await self.records(), [])

    async def test_client_cannot_forge_the_billed_quantities(self):
        forged = json.dumps(usage(prompt_tokens=1, completion_tokens=1))
        fields = [("ocr_engine", "vision"), ("vision_usage", forged),
            ("page_count", "1"), ("delivery_claimed", "true")]

        status, data = await self.submit_fields(fields)
        self.assertEqual(status, 200, data)
        job_id = (await self.submit_fields(fields, background="true"))[1]["id"]
        status, _, data = await self.poll(job_id)
        self.assertEqual(status, 200, data)

        for form in self.backend.app["marker_forms"]:
            self.assertFalse({"vision_usage", "page_count",
                "delivery_claimed"} & set(form))
        self.assertEqual(await self.records(), [TOKENS, TOKENS])


class TestVisionEngineSwitch(VisionTestCase):
    """[files] vision_engine: vision_models alone turns on read_images only;
    ocr_engine=vision needs the switch as well."""

    NOT_AVAILABLE = "Vision OCR is not available on this server."

    async def test_vision_engine_off_refuses_vision_orders(self):
        for files_cfg in ({"vision_models": ["myvision", "mymodel"]},
                {"vision_models": ["myvision", "mymodel"],
                    "vision_engine": False}):
            self.app["config"]["files"] = files_cfg
            for fields in ({"ocr_engine": "vision"},
                    {"ocr_engine": "VISION "},
                    {"ocr_engine": "vision", "vision_model": "myvision"},
                    # The engine is what is not available, not the model.
                    {"ocr_engine": "vision", "vision_model": "nope"}):
                for background in ("false", "true"):
                    with self.subTest(files=files_cfg, fields=fields,
                            background=background):
                        status, _, data = await self.submit(
                            background=background, **fields)
                        self.assertEqual(status, 400, data)
                        self.assertEqual(data["error"]["message"],
                            self.NOT_AVAILABLE)
                        self.assertEqual(data["error"]["param"],
                            "ocr_engine")
        self.assertEqual(self.marker_calls(), [])
        self.assertEqual(await self.records(), [])

    async def test_same_answer_as_without_vision_models(self):
        # The refusal a client gets today from a server without vision OCR.
        self.app["config"]["files"] = {}
        _, _, before = await self.submit(background=None,
            ocr_engine="vision")
        self.app["config"]["files"] = {"vision_models": ["myvision"]}
        _, _, after = await self.submit(background=None, ocr_engine="vision")
        self.assertEqual(after, before)
        self.assertEqual(before["error"]["param"], "ocr_engine")
        self.assertEqual(self.marker_calls(), [])

    async def test_vision_engine_off_still_reads_images(self):
        # Without the key (the production config) and with it set to false.
        for files_cfg in ({"vision_models": ["myvision"]},
                {"vision_models": ["myvision"], "vision_engine": False}):
            with self.subTest(files=files_cfg):
                self.app["config"]["files"] = files_cfg
                self.backend.app["marker_forms"].clear()

                status, _, data = await self.submit(background=None,
                    read_images="true", _pages="2")
                self.assertEqual(status, 200, data)
                job_id = await self.queued(read_images="true", _pages="2")
                status, _, data = await self.poll(job_id)
                self.assertEqual(status, 200, data)

                self.assertEqual([f["read_images"] for f in
                    self.backend.app["marker_forms"]], ["true", "true"])
                self.assertEqual(await self.records(),
                    [{IMAGES_PRODUCT: 2, **OCR_TOKENS}] * 2)
                await self.clear_records()

    async def test_vision_engine_on_takes_vision_orders(self):
        self.app["config"]["files"] = {"vision_models": ["myvision"],
            "vision_engine": True}

        status, _, data = await self.submit(background=None,
            ocr_engine="vision")
        self.assertEqual(status, 200, data)
        job_id = await self.queued(ocr_engine="vision")
        status, _, data = await self.poll(job_id)
        self.assertEqual(status, 200, data)

        self.assertEqual([f["ocr_engine"] for f in
            self.backend.app["marker_forms"]], ["vision", "vision"])
        self.assertEqual(await self.records(), [TOKENS, TOKENS])

    async def test_switch_alone_turns_nothing_on(self):
        # Without vision_models the vision options are refused as before.
        self.app["config"]["files"] = {"vision_engine": True}
        for fields, param in (({"ocr_engine": "vision"}, "ocr_engine"),
                ({"read_images": "true"}, "read_images"),
                ({"ocr_engine": "vision", "vision_model": "myvision"},
                    "vision_model")):
            with self.subTest(fields=fields):
                status, _, data = await self.submit(background=None,
                    **fields)
                self.assertEqual(status, 400, data)
                self.assertEqual(data["error"]["message"],
                    self.NOT_AVAILABLE)
                self.assertEqual(data["error"]["param"], param)
        self.assertEqual(self.marker_calls(), [])

    async def test_switch_reloads_on_sighup(self):
        self.app["config"]["_path"] = "unused-test-path"

        def reload(vision_engine):
            cfg = copy.deepcopy(self.app["config"])
            cfg["files"] = {"vision_models": ["myvision"]}
            if vision_engine is not None:
                cfg["files"]["vision_engine"] = vision_engine
            with mock.patch("llmproxy.config.load", return_value=cfg):
                reload_config(self.app)

        for vision_engine, expected in ((True, 200), (None, 400),
                (True, 200), (False, 400)):
            with self.subTest(vision_engine=vision_engine):
                reload(vision_engine)
                status, _, data = await self.submit(background=None,
                    ocr_engine="vision")
                self.assertEqual(status, expected, data)


class TestVisionDelivery(VisionTestCase):
    async def test_poll_bills_vision_tokens_once(self):
        job_id = await self.queued(ocr_engine="vision", _pages="6")
        self.assertEqual(self.last_form()["vision_model"], "myvision")

        status, _, data = await self.poll(job_id)
        self.assertEqual(status, 200, data)
        self.assertEqual(data["ocr_engine"], "vision")
        # Reported as the backend sent it, though not billed.
        self.assertEqual(data["page_count"], 6)
        self.assertEqual(data["vision_usage"],
            {"model": "myvision", **mockbackend.VISION_USAGE})
        self.assertEqual(await self.records(), [TOKENS])

        status, _, again = await self.poll(job_id)
        self.assertEqual(again, data)
        self.assertEqual(await self.records(), [TOKENS])

    async def test_poll_bills_read_images_per_page_with_ocr_tokens(self):
        job_id = await self.queued(read_images="true", _pages="6")

        with mock.patch.object(billing, "record",
                wraps=billing.record) as record:
            status, _, data = await self.poll(job_id)

        self.assertEqual(status, 200, data)
        self.assertEqual(record.call_count, 1)
        self.assertEqual(await self.records(),
            [{IMAGES_PRODUCT: 6, **OCR_TOKENS}])

    async def test_document_without_images_bills_pages_only(self):
        for raw in ("null", json.dumps(usage(prompt_tokens=0,
                completion_tokens=0, requests=0))):
            with self.subTest(usage=raw):
                status, _, data = await self.submit(background=None,
                    read_images="true", _pages="2", _usage_raw=raw)
                self.assertEqual(status, 200, data)
        self.assertEqual(await self.records(), [{PRODUCT: 2}, {PRODUCT: 2}])

    async def test_unbillable_sync_results_are_not_delivered(self):
        vision = {"ocr_engine": "vision"}
        cases = (
            ("not in [files] vision_models", {**vision,
                "_usage_raw": json.dumps(usage(model="nolimit"))}),
            ("answered without usage", {**vision,
                "_usage_raw": json.dumps(usage(unmetered_requests=1))}),
            ("reported no tokens", {**vision, "_usage_raw": json.dumps(
                usage(prompt_tokens=0, completion_tokens=0))}),
            ("malformed vision_usage", {**vision, "_usage_raw": json.dumps(
                usage(prompt_tokens="many"))}),
            ("malformed vision_usage", {**vision, "_usage_raw": json.dumps(
                {"model": "myvision", "prompt_tokens": 1200,
                    "completion_tokens": 300, "requests": 3})}),
            ("without vision_usage", {**vision, "_usage_raw": "null"}),
            ("without vision_usage", {**vision, "_usage_absent": "1"}),
            ("unknown ocr_engine", {**vision, "_engine_raw": '"paddle"'}),
            ("ordered", {**vision, "_engine_raw": '"marker"'}),
            ("the order was", {**vision, "_usage_raw": json.dumps(
                usage(model="mymodel"))}),
            ("the order was", {"_usage_raw": json.dumps(usage())}),
            ("no billable page_count", {"read_images": "true",
                "_omit_page_count": "1"}),
        )
        for reason, fields in cases:
            with self.subTest(reason=reason, fields=fields), \
                    self.assertLogs(self.app.logger, level="ERROR") as logs:
                status, _, data = await self.submit(background=None,
                    **fields)
                self.assertEqual(status, 502, data)
                self.assertNotIn("hello", str(data))
                line = logs.output[-1]
                for part in ("cannot bill it", reason, "api_key_id=myuser",
                        "model=mymarker", "request_id="):
                    self.assertIn(part, line)
        self.assertEqual(await self.records(), [])

    async def test_old_backend_with_vision_ordered_is_not_delivered(self):
        # An older file-processor ignores the OCR fields and converts with
        # marker: what was ordered was not done, so nothing is delivered.
        self.backend.app["marker_control"]["vision"] = False
        for fields in ({"ocr_engine": "vision"}, {"read_images": "true"}):
            with self.subTest(fields=fields), \
                    self.assertLogs(self.app.logger, level="ERROR") as logs:
                status, _, _ = await self.submit(background=None, **fields)
                self.assertEqual(status, 502)
                self.assertIn("update the file-processor", logs.output[-1])
        self.assertEqual(await self.records(), [])

    async def test_old_backend_billed_as_before(self):
        self.backend.app["marker_control"]["vision"] = False

        status, _, data = await self.submit(background=None, _pages="3")
        self.assertEqual(status, 200, data)
        self.assertNotIn("ocr_engine", data)
        job_id = await self.queued(_pages="4")
        status, _, data = await self.poll(job_id)
        self.assertEqual(status, 200, data)
        self.assertNotIn("vision_usage", data)

        self.assertEqual(await self.records(), [{PRODUCT: 3}, {PRODUCT: 4}])

    async def test_old_backend_poll_cannot_know_the_order(self):
        # A poll checks the answer, not the order: an older file-processor
        # that ignored read_images is billed the pages it converted.
        self.backend.app["marker_control"]["vision"] = False
        job_id = await self.queued(read_images="true", _pages="4")

        status, _, data = await self.poll(job_id)

        self.assertEqual(status, 200, data)
        self.assertEqual(await self.records(), [{PRODUCT: 4}])

    async def test_unbillable_poll_leaves_the_claim_for_later(self):
        job_id = await self.queued(ocr_engine="vision",
            _usage_raw=json.dumps(usage(unmetered_requests=1)))
        rid = conversion_id.parse(job_id).request_id

        for _ in range(2):
            with self.assertLogs(self.app.logger, level="ERROR") as logs:
                status, _, data = await self.poll(job_id)
            self.assertEqual(status, 502)
            self.assertNotIn("hello", str(data))
            self.assertIn("answered without usage", logs.output[-1])
            self.assertIn("api_key_id=myuser", logs.output[-1])
            self.assertIn("backend_request_id=%s" % rid[:8], logs.output[-1])
            self.assertNotIn(rid, logs.output[-1])
        self.assertEqual(self.backend.app["marker_claims"], [])
        self.assertEqual(await self.records(), [])

        # Fixed on the backend: the first pickup that works bills, once.
        self.backend.app["marker_jobs"][rid]["vision"]["vision_usage"] = \
            usage()
        status, _, data = await self.poll(job_id)
        self.assertEqual(status, 200, data)
        self.assertEqual(await self.records(), [TOKENS])

    async def test_missing_vision_usage_key_is_not_delivered(self):
        # Not the same as null: with read_images the images may have been
        # read and their tokens not reported.
        with self.assertLogs(self.app.logger, level="ERROR") as logs:
            status, _, data = await self.submit(background=None,
                read_images="true", _usage_absent="1")
        self.assertEqual(status, 502, data)
        self.assertIn("without vision_usage", logs.output[-1])

        job_id = await self.queued(read_images="true", _usage_absent="1")
        with self.assertLogs(self.app.logger, level="ERROR") as logs:
            status, _, data = await self.poll(job_id)
        self.assertEqual(status, 502, data)
        self.assertIn("without vision_usage", logs.output[-1])
        self.assertEqual(self.backend.app["marker_claims"], [])
        self.assertEqual(await self.records(), [])

    async def test_refusal_log_line_is_bounded(self):
        huge = "m" * 1024 ** 2
        # The mock backend echoes these test-only form fields back, so they
        # must get past the proxy's cap on non-file form fields.
        self.app["config"]["max_form_field"] = 4 * 1024 ** 2
        for fields in ({"ocr_engine": "vision",
                    "_usage_raw": json.dumps(usage(model=huge))},
                {"ocr_engine": "vision", "_engine_raw": json.dumps(huge)}):
            with self.subTest(field=next(iter(fields.values()))[:20]):
                with self.assertLogs(self.app.logger, level="ERROR") as logs:
                    status, _, _ = await self.submit(background=None,
                        **fields)
                self.assertEqual(status, 502)
                self.assertLess(len(logs.output[-1]), 2048)

                job_id = await self.queued(**fields)
                with self.assertLogs(self.app.logger, level="ERROR") as logs:
                    status, _, _ = await self.poll(job_id)
                self.assertEqual(status, 502)
                self.assertLess(len(logs.output[-1]), 2048)

        # The poll takes page_count as the backend sent it.
        job_id = await self.queued(_pages=json.dumps(huge))
        with self.assertLogs(self.app.logger, level="ERROR") as logs:
            status, _, _ = await self.poll(job_id)
        self.assertEqual(status, 502)
        self.assertLess(len(logs.output[-1]), 2048)
        self.assertEqual(await self.records(), [])

    async def test_huge_quantities_are_refused_before_the_claim(self):
        cases = (
            {"_pages": str(2 ** 63)},
            {"ocr_engine": "vision",
                "_usage_raw": json.dumps(usage(prompt_tokens=2 ** 63))},
            {"read_images": "true",
                "_usage_raw": json.dumps(usage(completion_tokens=10 ** 30))},
        )
        for fields in cases:
            with self.subTest(fields=fields):
                with self.assertLogs(self.app.logger, level="ERROR") as logs:
                    status, _, data = await self.submit(background=None,
                        **fields)
                self.assertEqual(status, 502, data)
                self.assertIn("cannot bill it", logs.output[-1])

                job_id = await self.queued(**fields)
                rid = conversion_id.parse(job_id).request_id
                with self.assertLogs(self.app.logger, level="ERROR") as logs:
                    status, _, data = await self.poll(job_id)
                self.assertEqual(status, 502, data)
                self.assertNotIn("hello", str(data))
                self.assertIn("cannot bill it", logs.output[-1])
                self.assertEqual(self.backend.app["marker_claims"], [])
                self.assertEqual(await self.records(), [])

                # Fixed on the backend: the first pickup bills, once.
                job = self.backend.app["marker_jobs"][rid]
                job["pages"] = 3
                if job["vision"].get("vision_usage") is not None:
                    job["vision"]["vision_usage"] = usage()
                status, _, _ = await self.poll(job_id)
                self.assertEqual(status, 200)
                status, _, _ = await self.poll(job_id)
                self.assertEqual(status, 200)
                self.assertEqual(len(await self.records()), 1)
                await self.clear_records()
                self.backend.app["marker_claims"].clear()

    async def test_billing_failure_after_the_claim_logs_what_to_bill(self):
        job_id = await self.queued(read_images="true", _pages="4")
        rid = conversion_id.parse(job_id).request_id

        with mock.patch("llmproxy.billing.record",
                    mock.AsyncMock(side_effect=RuntimeError("synthetic"))), \
                self.assertLogs(self.app.logger, level="CRITICAL") as logs, \
                self.assertLogs("aiohttp.server", level="ERROR"):
            status, _, data = await self.poll(job_id)

        self.assertEqual(status, 500)
        self.assertNotIn("hello", str(data))
        self.assertEqual(len(self.backend.app["marker_claims"]), 1)
        line = next(line for line in logs.output if "Billing record" in line)
        self.assertIn("may not have been written; check billing_record for "
            "request_id=", line)
        for part in ("RuntimeError", "api_key_id=myuser", "request_id=",
                "id=%s" % job_id, "backend_request_id=%s" % rid,
                "'%s': 4" % IMAGES_PRODUCT,
                "'myvision/gpu1/prompt-ocr': 1200",
                "'myvision/gpu1/completion-ocr': 300"):
            self.assertIn(part, line)

    async def test_billing_failure_on_the_sync_path_says_do_not_bill(self):
        # The client gets a 500, not the result: billing it by hand would
        # charge for nothing (and twice after a retry).
        with mock.patch("llmproxy.billing.record",
                    mock.AsyncMock(side_effect=RuntimeError("synthetic"))), \
                self.assertLogs(self.app.logger, level="CRITICAL") as logs, \
                self.assertLogs("aiohttp.server", level="ERROR"):
            status, _, data = await self.submit(background=None,
                read_images="true", _pages="4")

        self.assertEqual(status, 500)
        self.assertNotIn("hello", str(data))
        line = next(line for line in logs.output
            if "Billing record" in line)
        self.assertIn("result not delivered (do not bill", line)
        self.assertNotIn("by hand", line)
        for part in ("api_key_id=myuser", "request_id=", "model=mymarker",
                "'%s': 4" % IMAGES_PRODUCT,
                "'myvision/gpu1/prompt-ocr': 1200"):
            self.assertIn(part, line)

    async def test_poll_checks_the_allowlist_at_delivery(self):
        job_id = await self.queued(ocr_engine="vision", vision_model="mymodel")
        files_cfg = self.app["config"]["files"]
        files_cfg["vision_models"] = ["myvision"]

        with self.assertLogs(self.app.logger, level="ERROR") as logs:
            status, _, _ = await self.poll(job_id)
        self.assertEqual(status, 502)
        self.assertIn("not in [files] vision_models", logs.output[-1])
        self.assertEqual(self.backend.app["marker_claims"], [])

        files_cfg["vision_models"] = ["myvision", "mymodel"]
        status, _, _ = await self.poll(job_id)
        self.assertEqual(status, 200)
        self.assertEqual(await self.records(), [{
            "mymodel/none/prompt": 1200, "mymodel/none/completion": 300}])

    async def test_claim_without_answer_logs_the_tokens(self):
        job_id = await self.queued(read_images="true", _pages="7")
        self.backend.app["marker_control"]["claim_delay"] = 1.5

        with self.assertLogs(self.app.logger, level="ERROR") as logs:
            status, _, _ = await self.poll(job_id)

        self.assertEqual(status, 504)
        line = next(line for line in logs.output
            if "Delivery claim outcome unknown" in line)
        for part in ("'%s': 7" % IMAGES_PRODUCT,
                "'myvision/gpu1/prompt-ocr': 1200",
                "'myvision/gpu1/completion-ocr': 300"):
            self.assertIn(part, line)
        self.assertEqual(await self.records(), [])


class TestImagesBilling(VisionTestCase):
    """read_images through the handler and into the database: a result whose
    vision model read N > 0 images on I pages is one record, max(I, ceil(N /
    10)) x <backend>/<device>/conversion-images-<model>, the other pages as a
    plain conversion and the tokens under prompt-ocr / completion-ocr; with
    N = 0 it is a plain conversion. BOUNDS: without image_pages (an older
    file-processor) I = P."""

    BOUNDS = TestBilledResources.IMAGE_BOUNDS
    SPLIT = TestBilledResources.SPLIT

    def read(self, pages, images, **kw):
        """Form fields for a read_images order the backend answers with
        ``pages`` pages and ``images`` images read (``kw``: usage fields)."""
        return {"read_images": "true", "_pages": str(pages),
            "_usage_raw": json.dumps(usage(requests=images, **kw))}

    async def billed(self):
        """Billed rows as (api key, {product: quantity}) per record."""
        db = await get_db(self.app["config"]["db"]["uri"])
        cur = await db.db.execute(
            "SELECT api_key, rid, product, quantity FROM event_oneoff")
        rows = await cur.fetchall()
        await db.close()
        records = {}
        for row in rows:
            key, products = records.setdefault(row["rid"],
                (row["api_key"], {}))
            products[row["product"]] = row["quantity"]
        return list(records.values())

    async def test_sync_result_recorded_per_page(self):
        metric = metrics.FILE_CONVERSIONS_TOTAL.labels("mymarker")
        for pages, images, billed in self.BOUNDS:
            with self.subTest(pages=pages, images=images):
                before = metric._value.get()
                status, _, data = await self.submit(background=None,
                    **self.read(pages, images))
                self.assertEqual(status, 200, data)
                self.assertEqual(data["vision_usage"]["requests"], images)
                self.assertEqual(await self.billed(), [("myuser",
                    {IMAGES_PRODUCT: billed, **OCR_TOKENS})])
                # The metric counts the pages converted, not billed.
                self.assertEqual(metric._value.get(), before + pages)
                await self.clear_records()

    async def test_poll_without_order_records_once(self):
        for pages, images, billed in self.BOUNDS:
            with self.subTest(pages=pages, images=images):
                job_id = await self.queued(**self.read(pages, images))
                for _ in range(3):
                    status, _, data = await self.poll(job_id)
                    self.assertEqual(status, 200, data)
                    self.assertEqual(data["status"], "completed")
                    self.assertEqual(data["page_count"], pages)
                self.assertEqual(await self.billed(), [("myuser",
                    {IMAGES_PRODUCT: billed, **OCR_TOKENS})])
                await self.clear_records()

    async def test_pages_without_images_recorded_as_a_plain_conversion(self):
        # One record per result, sync and polled, with both page products.
        metric = metrics.FILE_CONVERSIONS_TOTAL.labels("mymarker")
        for pages, image_pages, images, billed, plain in self.SPLIT:
            with self.subTest(pages=pages, image_pages=image_pages,
                    images=images):
                fields = self.read(pages, images, image_pages=image_pages)
                before = metric._value.get()
                status, _, data = await self.submit(background=None, **fields)
                self.assertEqual(status, 200, data)
                job_id = await self.queued(**fields)
                for _ in range(2):
                    status, _, data = await self.poll(job_id)
                    self.assertEqual(status, 200, data)
                record = {IMAGES_PRODUCT: billed, **OCR_TOKENS}
                if plain:
                    record[PRODUCT] = plain
                self.assertEqual(await self.billed(),
                    [("myuser", record)] * 2)
                # Pages converted, each counted once per delivery.
                self.assertEqual(metric._value.get(), before + 2 * pages)
                await self.clear_records()

    async def test_no_image_read_is_a_plain_conversion(self):
        # Ordered with read_images, but the model read nothing: vision_usage
        # null, or no requests and no tokens.
        for raw in ("null", json.dumps(usage(prompt_tokens=0,
                completion_tokens=0, requests=0))):
            with self.subTest(usage=raw):
                fields = {"read_images": "true", "_pages": "3",
                    "_usage_raw": raw}
                status, _, data = await self.submit(background=None,
                    **fields)
                self.assertEqual(status, 200, data)
                job_id = await self.queued(**fields)
                for _ in range(2):
                    status, _, data = await self.poll(job_id)
                    self.assertEqual(status, 200, data)
        self.assertEqual(await self.records(), [{PRODUCT: 3}] * 4)

    async def test_cached_result_billed_like_a_fresh_one(self):
        # A file-processor cache hit answers with the vision_usage saved
        # with the first conversion of the document, under a request id of
        # its own. Each delivery of it, to any key, sync or background, is
        # one record at the same price; later polls add none.
        await self.insert_key("othertoken", "otheruser")
        other = {"Authorization": "Bearer othertoken"}
        saved = self.read(3, 45)
        for headers in (self.AUTH, other):
            status, _, data = await self.submit(background=None,
                headers=headers, **saved)
            self.assertEqual(status, 200, data)
            status, _, queued = await self.submit(headers=headers, **saved)
            self.assertEqual(status, 202, queued)
            for _ in range(2):
                status, _, data = await self.poll(queued["id"],
                    headers=headers)
                self.assertEqual(status, 200, data)

        record = {IMAGES_PRODUCT: 5, **OCR_TOKENS}
        self.assertEqual(await self.billed(), [("myuser", record)] * 2
            + [("otheruser", record)] * 2)

    async def test_unbillable_image_results_are_not_delivered(self):
        cases = (
            ("not in [files] vision_models", usage(model="nolimit")),
            ("answered without usage", usage(unmetered_requests=1)),
            ("tokens but no requests", usage(requests=0)),
            ("reported no tokens", usage(prompt_tokens=0,
                completion_tokens=0)),
            ("malformed vision_usage", usage(requests=1.5)),
            ("malformed vision_usage", usage(requests=None)),
            ("malformed vision_usage image_pages", usage(image_pages=0)),
            ("image_pages above page_count", usage(image_pages=3)),
        )
        for reason, u in cases:
            fields = {"read_images": "true", "_pages": "2",
                "_usage_raw": json.dumps(u)}
            with self.subTest(reason=reason, usage=u):
                with self.assertLogs(self.app.logger, level="ERROR") as logs:
                    status, _, data = await self.submit(background=None,
                        **fields)
                self.assertEqual(status, 502, data)
                self.assertIn(reason, logs.output[-1])

                job_id = await self.queued(**fields)
                with self.assertLogs(self.app.logger, level="ERROR") as logs:
                    status, _, data = await self.poll(job_id)
                self.assertEqual(status, 502, data)
                self.assertNotIn("hello", str(data))
                self.assertIn(reason, logs.output[-1])
        self.assertEqual(self.backend.app["marker_claims"], [])
        self.assertEqual(await self.records(), [])

    async def test_model_other_than_ordered(self):
        # The synchronous answer must match the order; a poll cannot know
        # it and bills the model that read the images, by its name.
        fields = self.read(2, 4, model="mymodel")
        with self.assertLogs(self.app.logger, level="ERROR") as logs:
            status, _, _ = await self.submit(background=None, **fields)
        self.assertEqual(status, 502)
        self.assertIn("the order was", logs.output[-1])
        self.assertEqual(await self.records(), [])

        job_id = await self.queued(**fields)
        status, _, data = await self.poll(job_id)
        self.assertEqual(status, 200, data)
        self.assertEqual(await self.records(), [{
            "mymarker/none/conversion-images-mymodel": 2,
            "mymodel/none/prompt-ocr": 1200,
            "mymodel/none/completion-ocr": 300}])

    async def test_production_config_unchanged(self):
        # No [files] at all, as deployed at 67d9c9d: vision options are a
        # 400, a plain conversion is billed per page, with the
        # file-processor of today and with the one reporting ocr_engine.
        del self.app["config"]["files"]
        for fields, param in (({"ocr_engine": "vision"}, "ocr_engine"),
                ({"read_images": "true"}, "read_images"),
                ({"vision_model": "myvision"}, "vision_model")):
            for background in ("false", "true"):
                with self.subTest(fields=fields, background=background):
                    status, _, data = await self.submit(
                        background=background, **fields)
                    self.assertEqual(status, 400, data)
                    self.assertEqual(data["error"]["message"],
                        "Vision OCR is not available on this server.")
                    self.assertEqual(data["error"]["param"], param)
        self.assertEqual(self.marker_calls(), [])

        for vision in (False, True):
            self.backend.app["marker_control"]["vision"] = vision
            status, _, data = await self.submit(background=None, _pages="3")
            self.assertEqual(status, 200, data)
            self.assertEqual("ocr_engine" in data, vision)
            job_id = await self.queued(_pages="4")
            status, _, data = await self.poll(job_id)
            self.assertEqual(status, 200, data)
        self.assertEqual(await self.records(), [{PRODUCT: 3}, {PRODUCT: 4}]
            * 2)


class TestReviewerGaps(VisionTestCase):
    """Reviewer P3 additions: cases the mutation run left unguarded."""

    async def test_repeated_forged_fields_are_all_dropped(self):
        # Every copy goes, not just the first: a backend reading the last
        # copy of page_count must never see one from the client.
        forged = json.dumps(usage(prompt_tokens=1, completion_tokens=1))
        fields = [("ocr_engine", "vision"),
            ("page_count", "1"), ("page_count", "999"),
            ("vision_usage", forged), ("vision_usage", forged),
            ("delivery_claimed", "false"), ("delivery_claimed", "true")]
        for background in ("false", "true"):
            with self.subTest(background=background):
                status, data = await self.submit_fields(fields, background)
                self.assertIn(status, (200, 202), data)
                self.assertFalse({"vision_usage", "page_count",
                    "delivery_claimed"} & set(self.last_form()))

    async def test_read_images_bool_spellings_like_background(self):
        # Same convention as `background`: case does not matter.
        for value, sent in (("TRUE", "true"), ("True", "true"),
                ("FALSE", "false"), ("False", "false"), ("0", "false")):
            with self.subTest(value=value):
                status, _, data = await self.submit(background=None,
                    read_images=value, _pages="2")
                self.assertEqual(status, 200, data)
                self.assertEqual(self.last_form()["read_images"], sent)
        self.assertEqual(await self.records(),
            [{IMAGES_PRODUCT: 2, **OCR_TOKENS}] * 2 + [{PRODUCT: 2}] * 3)

    def assertManualBillingLine(self, line):
        # What a person needs to bill the work by hand, and no secrets.
        for part in ("page_count=4", "'model': 'myvision'",
                "'prompt_tokens': 1200", "'completion_tokens': 300",
                "'unmetered_requests': 1", "ocr_engine='marker'",
                "api_key_id=myuser"):
            self.assertIn(part, line)
        for secret in ("mytoken", "mybackendtoken", "hello"):
            self.assertNotIn(secret, line.replace("api_key_id", ""))

    async def test_refusal_log_carries_the_quantities(self):
        raw = json.dumps(usage(unmetered_requests=1))
        with self.assertLogs(self.app.logger, level="ERROR") as logs:
            status, _, _ = await self.submit(background=None,
                read_images="true", _pages="4", _usage_raw=raw)
        self.assertEqual(status, 502)
        self.assertManualBillingLine(logs.output[-1])

        job_id = await self.queued(read_images="true", _pages="4",
            _usage_raw=raw)
        with self.assertLogs(self.app.logger, level="ERROR") as logs:
            status, _, _ = await self.poll(job_id)
        self.assertEqual(status, 502)
        self.assertManualBillingLine(logs.output[-1])
        self.assertEqual(await self.records(), [])


if __name__ == "__main__":
    unittest.main()
