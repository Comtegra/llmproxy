# LLM Billing Proxy

HTTP proxy that sits between end users and LLM servers and bills them per token.

## Requirements

* Python >=3.11
* Python packages from [pyproject.toml](pyproject.toml) (dependencies)

## Quick start

```sh
python3 -m venv venv
source venv/bin/activate

python3 -m llmproxy
```

The SQLite schema is created automatically on first run (and by
`llmproxyctl`). You can pre-create it with `sqlite3 db.sqlite <
llmproxy/schema.sql`, but that step is optional; the schema script is
idempotent.

## Configuration

See [llmproxy/config.toml](llmproxy/config.toml) for an example configuration file.
The program will update the list of configured backends, the rate limits
(including the `[files]` poll limits, vision models and `vision_engine`)
and the `[provenance]` settings (see
[AI Act provenance marking](#eu-ai-act-provenance-marking-art-502)) from the
config file on SIGHUP. SIGHUP also flushes the authentication cache (see
[Authentication](#authentication)).

Each backend must define `type`, which decides the endpoints it is served on:

| `type` | Endpoints |
|--------|-----------|
| `chat` | `/v1/chat/completions`, `/v1/completions`, `/v1/messages`, `/v1/responses` |
| `embedding` | `/v1/embeddings` |
| `transcription` | `/v1/audio/transcriptions` |
| `realtime` | `/v1/realtime` (WebSocket) |
| `conversion` | `/v1/files/convert` |
| `decision` | `/v1/systemone` (native), `/v1/decisions` (OpenAI Decisions subset) |
| `web` | `/v1/web/scrape`, `/v1/web/search`, `/v1/web/map`, `/v1/web/crawl` (see [Web search and scraping](#web-search-and-scraping-v1web)) |
| `speech` | `/v1/audio/speech` (see [Text to speech](#text-to-speech-v1audiospeech)) |

A multimodal chat backend downloads the media URLs a request names. On
`/v1/chat/completions`, `/v1/messages` and `/v1/responses` the proxy refuses
with `400` (`param` names the field) an `image_url`, `audio_url`,
`video_url`, `file_url` or `server_url` (as a string or as `{"url": ...}`)
and an Anthropic `{"type": "url", "url": ...}` source anywhere in
`messages`, `input`, `tools` or `mcp_servers` unless it is a `data:` URL or
an `http(s)` URL to a public host, by the same rules as the
[web endpoints](#web-search-and-scraping-v1web). Names that resolve to
internal addresses and redirects are for the backends' egress policy (for
vLLM also `--allowed-media-domains`). `[security] block_internal_urls =
false` turns the check off. With the check on, a request may carry at most
1000 such URLs (web endpoints: `urls` entries), and a host longer than 1024
characters, a name longer than 253 or a last label longer than 63 is refused.

On `/v1/responses` the backend copies some request fields into the final
event, the one that carries the usage, so the proxy refuses with `400`
oversized ones: `metadata` (at most 16 string values, keys up to 64 and
values up to 512 characters) and `user`, `prompt_cache_key` and
`safety_identifier` (up to 512 characters). If a stream is still cut off
by `max_sse_event_bytes` (top-level, default 16 MiB per event) after the
answer went out, the request is billed an estimate (request body and the
deltas sent, at 4 bytes per token) and logged as an error with the key id.

### Rate limits and the backend pool

`[rate_limit]` (global, per API key) and `[backends.<name>.rate_limit]`
(per API key and model) set `rpm` and `concurrency`; `0` means unlimited, and
a per-model value overrides the global one. All HTTP backend calls share one
connection pool, so without any configured `concurrency` an API key may still
have at most 32 HTTP requests in flight (further requests get 429): one key
can no longer hold the whole pool and make everyone else's requests time out
with 504. Set `concurrency` to change that, or `concurrency = 0` to turn the
limit off. The pool size is `backend_max_connections` (top-level, default
100). A client that stops reading a streamed answer (chat, messages and
responses streams, speech audio) for `timeout_read` seconds loses the
connection, so it cannot keep a pool connection either; a stream cut off
this way is still billed for what the backend generated, like any client
that disconnects mid-stream. Realtime sessions have their own limits (see
[Realtime transcription](#realtime-transcription-v1realtime)).

### Decision backends

- `/v1/systemone`: native Basal format; types `noul`, `choice`, `score`,
  `multi`, `act`, and `tool`.
- `/v1/decisions`: supported [OpenAI Decisions beta](https://developers.openai.com/api/docs/guides/decisions)
  format; types `predicate`, `choice`, and `score`.

Configure `type = "decision"` and `decision_adapter = "basal"` (the default).
Both endpoints use the configured Basal backend and share authentication,
rate limits, billing and metrics.

Use a Python client exposing `client.decisions` (tested with `openai==3.26.0`):

```python
from openai import OpenAI

client = OpenAI(
    base_url="YOUR_PROXY_BASE_URL/v1",
    api_key="YOUR_PROXY_API_KEY",
)
result = client.decisions.create(
    model="basal-20-max",
    input="The customer received a damaged product.",
    questions=[{
        "type": "predicate",
        "name": "complaint",
        "instructions": "Is this a complaint?",
    }],
)
print(result.answers[0].probability)
```

`/v1/decisions` accepts `model`, `input` and `questions`. Input is a string or
user messages with text content or `input_text` parts. Text parts are joined
with newlines, messages with blank lines. Tables can be supplied as text.
Images, audio, files, other roles, streaming and empty input are rejected
with 400. A state over the model's context gets 422 `context_length_exceeded`.

Answers preserve question order: `predicate` returns a probability, `choice`
returns one string/boolean option, and `score` returns the expected zero-based
level index. Choice and score questions require 2-255 unique options/labels.
Question and branch limits default to 16 and 64; each supported question uses
one branch. Other request parameters are rejected.

Billing uses native input/output token counts. Cache and reasoning detail
counters are zero. Invalid backend responses return 502 before billing.

Both endpoints answer with the model alias the client asked for, not the
backend's model id. On `/v1/systemone` a backend 400/413/422/429 (the backend
validates native semantics) keeps its status and body; any other backend 4xx
(e.g. 401/403 from a wrong backend token) is the proxy's fault and becomes a
502 without the upstream body.
`/v1/models` exposes supported endpoints and `decision_capabilities`.

A request naming a model on an endpoint of another type is rejected with 404
and `code: model_not_supported` before inference, rate limiting and billing.
An unknown model receives 404 and `code: model_not_found`. A request without
`model` (absent or null) is malformed: 400 with `param: model`.

**Upgrading:** the proxy refuses to start while any backend lacks a valid
`type` (a SIGHUP reload keeps the previous backends; `llmproxyctl`, which
loads the same config, refuses to run as well). Versions without
this check ignore the key, so add `type` to every backend in the deployed
config *before* rolling out the new version.

Each backend may define `max_model_len`, the real context limit of the
deployment in tokens (prompt plus completion). This value is exposed through
`/v1/models` so clients can avoid sending requests that exceed the backend
limit. It should match the backend deployment setting (for example vLLM
`--max-model-len`), not just the public model card.

A `chat` backend may set `cache_salt = true` to isolate vLLM's prefix
cache per API key: the proxy then sends `cache_salt` (an HMAC of the key id
under the backend token) with every JSON request and overwrites any value
the client sent. Without it, one key can tell whether another key recently
sent the same prompt prefix (from `cached_tokens` or from latency). Needs
vLLM 0.9 or newer; prefix sharing between different keys is lost, sharing
within one key stays.

A backend may also define `model`, the real model id (repo name, e.g.
`meta-llama/Meta-Llama-3-8B-Instruct`) the backend expects in place of the
client's `model` field. This is exposed through `/v1/models` as `model_repo` --
(null when unset) -- so clients can inspect which actual model is behind each
served model name.

```sh
pkill -f -HUP 'python3? .*llmproxy'

# or in Docker
docker kill -s=SIGHUP CONTAINER
```

## File conversion (PDF to Markdown)

`POST /v1/files/convert` (multipart: `file`, `model`, optional
`output_format` and the [OCR options](#vision-ocr)) converts a PDF with a
`conversion` backend (the marker microservice) and bills
`MODEL/DEVICE/conversion` per page. A `conversion` backend must have a
non-empty `token` and `device`:

```toml
[backends.pdf-to-markdown]
url = "https://marker-microservice.example.com"
token = "APP_TOKEN"      # the microservice's APP_TOKEN
device = "a5000"         # billed as pdf-to-markdown/a5000/conversion
type = "conversion"
timeout = 1800           # a synchronous conversion takes minutes
health_path = "healthz"  # the microservice serves /healthz, not /health
```

By default the request is synchronous: the response arrives when the
conversion is done, which can take minutes. With `background=true` the proxy
answers as soon as the job is queued and the client polls for the result, so
an agent does not have to hold a connection open for the whole conversion:

```sh
curl -s -i https://llm.example.com/v1/files/convert \
  -H "Authorization: Bearer $KEY" \
  -F model=pdf-to-markdown -F background=true -F file=@document.pdf
# HTTP/1.1 202 Accepted
# Location: /v1/files/convert/fc_WyJwZGYt...
# Retry-After: 5
# {"id": "fc_WyJwZGYt...", "object": "file.conversion",
#  "model": "pdf-to-markdown", "status": "queued"}

curl -s https://llm.example.com/v1/files/convert/fc_WyJwZGYt... \
  -H "Authorization: Bearer $KEY"
```

```python
import time
import requests

API = "https://llm.example.com/v1/files/convert"
AUTH = {"Authorization": "Bearer YOUR-API-SECRET"}

with open("document.pdf", "rb") as f:
    res = requests.post(API, headers=AUTH,
        files={"file": ("document.pdf", f, "application/pdf")},
        data={"model": "pdf-to-markdown", "background": "true"})
res.raise_for_status()
job = res.json()

while job["status"] in ("queued", "in_progress"):
    time.sleep(int(res.headers.get("Retry-After", "5")))
    res = requests.get("%s/%s" % (API, job["id"]), headers=AUTH)
    res.raise_for_status()
    job = res.json()

if job["status"] == "completed":
    print(job["output"])  # same fields as the synchronous response
else:
    print("failed:", job["error"]["message"])
```

Other form fields are refused with `400` (`param` names the field) and never
reach the backend: `file`, `model`, `background`, `output_format` and the
vision OCR fields `ocr_engine`, `read_images`, `vision_model` and
`vision_prompt` are the only ones accepted.

`GET /v1/files/convert/{id}` answers `200` with `status` `in_progress`
(with `Retry-After`), `completed` (`output`, `output_format`, `page_count`,
`images`; `provenance`, `ocr_engine` and `vision_usage` when the backend
sends them) or `failed` (`error`, not billed). `background` accepts
`true`/`false` (or `1`/`0`); anything else is a `400`.

* **Billing:** the pages are billed when a completed result is picked up for
  the first time; later polls return the same result unbilled. Nothing is
  billed at submission or for a failed conversion. Once the proxy holds a
  complete, valid result it claims the delivery from the backend, which
  grants the claim exactly once per job, so this holds across repeated or
  concurrent polls, proxy restarts and replicas; a fetch that fails or is
  refused does not use up the first pickup. A result the proxy cannot bill
  (no valid `page_count`, unusable `vision_usage`, a backend without delivery
  claims) is never handed out: the poll is a `502`.
* **Access:** the id is bound to the API key that submitted the conversion;
  any other key, a modified id, or a job the backend no longer keeps (results
  expire with the backend's retention, 7 days by default) gets `404` with
  `code: conversion_not_found`. The proxy keeps no state: the id carries the
  backend and its job id, signed with a key derived from the backend's
  `token`. Changing that token invalidates the ids of open conversions.
* **Rate limits:** polls do not count against the model's `rpm` or
  `concurrency` limits; only the submission does. For a background
  submission `concurrency` bounds only the upload, not the jobs waiting on
  the backend after the `202`: the number of jobs a key can queue is bounded
  by `rpm`. Polls have a limit of their own: each API key may
  have at most 4 polls in flight (more get `429` with `Retry-After`), and a
  backend answer over 128 MiB is a `502`. A completed result that was
  already handed out can be fetched again once per 30 seconds; a poll in
  between gets `429` with `Retry-After` and does not reach the backend
  (polls of unfinished jobs are not limited). These are set in `[files]`
  (`max_polls_in_flight`, `max_poll_response_bytes`, `redelivery_interval`,
  `0` turns the last off) and reloaded on SIGHUP.
  A client that stops reading a result for `timeout_read` loses the
  connection (the result was billed; a poll after `Retry-After` returns it
  unbilled).
* **Upgrading:** the backend must support background conversions
  (file-processor with `background` and delivery claims). Deploy it before
  the proxy. With an older file-processor synchronous requests keep working
  and `background=true` is a `502` at submission: it either converts
  synchronously (the work is not billed) or, with
  `MARKER_DATALAB_COMPAT_SYNC=False`, queues the job under a content-hash id
  the proxy refuses.

### Vision OCR

A conversion can read the document with a vision model (a `chat` backend of
this proxy, e.g. Gemma or Qwen) instead of, or on top of, marker. Optional
form fields:

| Field | Meaning | Default |
|---|---|---|
| `ocr_engine` | `marker`, or `vision`: page by page with the vision model (needs `vision_engine`) | `marker` |
| `read_images` | `true`: after marker, read the images with the vision model (`marker` only) | `false` |
| `vision_model` | one of `[files] vision_models` | the first of them |
| `vision_prompt` | own prompt for `ocr_engine=vision`, checked by the backend | the backend's |

```toml
[files]
vision_models = ["gemma-3-27b", "qwen2.5-vl-72b"]  # chat backends; first = default
vision_engine = false  # true: also offer ocr_engine=vision
```

Each entry must be a `chat` backend with a `device`. Without `vision_models`
the vision options are a `400`. `vision_models` turns on `read_images`;
`ocr_engine=vision` also needs `vision_engine = true` (a boolean, default
`false`), otherwise it is the same `400` (`Vision OCR is not available on
this server.`, `param: ocr_engine`). A model outside the list, an unknown
`ocr_engine`, `read_images` with `ocr_engine=vision`, a bad boolean, or
`ocr_engine`, `read_images` or `vision_model` given twice is a `400` before
the backend is called. Any API key may
use any listed model, as on `/v1/chat/completions`. The proxy always sends
`ocr_engine` and `read_images` to the backend, and `vision_model` whenever a
vision model runs, so the backend's own defaults never decide what is billed.

The file-processor calls the vision model through this proxy with its own
service key and reports what it used in the completed result:
`ocr_engine` and `vision_usage` (`null` when no vision model ran, or
`{model, prompt_tokens, completion_tokens, requests, unmetered_requests}`,
all five required, the sum over the calls that got an answer; with
`read_images` also `image_pages`, the number of pages the images read are
on). When the result is delivered (the synchronous answer,
or the first pickup of a background conversion), the client's key gets one
billing record:

* `ocr_engine=marker`: `MODEL/DEVICE/conversion` x pages (P);
* `ocr_engine=marker` with `read_images`, when the vision model read
  N > 0 images (`vision_usage.requests`) on I pages
  (`vision_usage.image_pages`):
  `MODEL/DEVICE/conversion-images-VISION_MODEL` x max(I, ceil(N / 10)),
  one price per page with the conversion included, and
  `MODEL/DEVICE/conversion` x (P - I) for the pages without an image read
  (left out when there are none). E.g. 10 pages with one chart are
  `pdf-to-markdown/a5000/conversion-images-gemma-3-27b` = 1 and
  `pdf-to-markdown/a5000/conversion` = 9; 3 pages, 2 of them with 45 images
  together, are 5 and 1. Without `image_pages` (file-processor before 2.6.3)
  I = P. Added to that are the tokens as `VISION_MODEL/DEVICE/prompt-ocr` and
  `/completion-ocr` (the vision model's device), for statistics: price them
  at 0. They are never billed as the model's chat products. With N = 0
  (`vision_usage` null, or no requests and no tokens) the result is billed
  as a plain conversion;
* `ocr_engine=vision`: the vision model's tokens only, as its chat products
  `VISION_MODEL/DEVICE/prompt` and `/completion`.

Billing prices a record by the exact product name (a name missing from the
price list costs 0), so add `MODEL/DEVICE/conversion-images-VISION_MODEL`
for each vision model before turning `read_images` on.

The quantities come from the backend's answer only; form fields named like
them (`page_count`, `vision_usage`, `delivery_claimed`) are dropped. A
result is not delivered (`502`, and an error log line `cannot bill it` with
the key id, request id, pages and usage for billing by hand) when:
`vision_usage.model` is not in `vision_models` (also after a reload removed
it), `unmetered_requests` > 0, `vision_usage` is malformed or missing a
field, `image_pages` is there but not a whole number from 1 to both N and P,
`ocr_engine` is reported without the `vision_usage` key, `ocr_engine`
is `vision` without `vision_usage` or without tokens, `ocr_engine` is
unknown, or a quantity (pages or tokens) is above 2^53. On the synchronous path the answer must also match the request (the
engine, the model, and an older file-processor that does not report
`ocr_engine` cannot serve vision OCR). A poll does not know what was ordered
and checks the answer alone. A refused poll does not spend the delivery
claim: once the backend or the config is fixed, the first pickup bills.

A file-processor without vision OCR (no `ocr_engine` in its answer) keeps
being billed per page as before, as long as no vision model was ordered.
Deploy in this order (an older proxy passes the vision fields through
unchecked and unbilled):

1. This proxy with `[files] vision_models` empty: vision orders are a
   `400`, marker conversions work as before.
2. The file-processor with vision OCR, without `MARKER_VISION_BASE_URL`.
3. To turn it on: the file-processor's service key in this proxy, the
   file-processor's vision settings with the same model aliases, then
   `[files] vision_models` (and `vision_engine = true` to offer
   `ocr_engine=vision` too) and SIGHUP.

Vision OCR adds no rate limits or token budgets of its own: the submission
counts against the conversion model's `rpm`/`concurrency`, and the
file-processor's calls to the vision model against its service key's. That
key is subject to the vision models' `rpm`/`concurrency` like any other and
is shared by all clients: do not set a limit on a vision backend below the
file-processor's traffic (or set it to 0).

## Web search and scraping (/v1/web)

Search the web, scrape pages to Markdown, map a site's URLs and crawl a site,
backed by a self-hosted [Firecrawl](https://github.com/firecrawl/firecrawl)
behind a small gateway that checks a service key, keeps crawl jobs per owner
and reports what to bill.
Request and response bodies are Firecrawl's v2 API; only the path prefix
changes:

| Proxy | Gateway | Billed |
|---|---|---|
| `POST /v1/web/scrape` | `POST /v2/scrape` | 1 `web_page` if the page was fetched |
| `POST /v1/web/search` | `POST /v2/search` | 1 `web_query`, plus 1 `web_page` per result fetched via `scrapeOptions` |
| `POST /v1/web/map` | `POST /v2/map` | 1 `web_query` |
| `POST /v1/web/crawl` | `POST /v2/crawl` | nothing (starts a job) |
| `GET /v1/web/crawl/{id}` | `GET /v2/crawl/{id}` | `completed` pages, on the first pickup of a completed crawl only |
| `GET /v1/web/crawl/{id}/errors` | `GET /v2/crawl/{id}/errors` | nothing |
| `DELETE /v1/web/crawl/{id}` | `DELETE /v2/crawl/{id}` | nothing |

```toml
[backends.firecrawl]
url = "http://firecrawl-gateway:8080"
token = "FIRECRAWL_API_KEY"   # the gateway's service key
device = "cpu"                # billed as firecrawl/cpu/web_page and web_query
type = "web"
timeout = 300                 # a scrape can render the page in a browser
health_path = "healthz"
```

```sh
# Search, with the top results scraped to Markdown (billed as 1 web_query
# plus 1 web_page per scraped result)
curl -s https://llm.example.com/v1/web/search \
  -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" \
  -d '{"query": "EU AI Act article 50", "limit": 3,
       "scrapeOptions": {"formats": ["markdown"]}}'

# Scrape one page
curl -s https://llm.example.com/v1/web/scrape \
  -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" \
  -d '{"url": "https://example.com", "formats": ["markdown"]}'

# Start a crawl, then poll it with the id from the answer
curl -s https://llm.example.com/v1/web/crawl \
  -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" \
  -d '{"url": "https://example.com", "limit": 10}'
# {"success": true, "id": "<uuid>",
#  "url": "/v1/web/crawl/<uuid>"}

curl -s "https://llm.example.com/v1/web/crawl/<uuid>?limit=5" \
  -H "Authorization: Bearer $KEY"
```

All `/v1/web` routes require an API key. On the crawl status routes only the
`skip` and `limit` query parameters are forwarded to the gateway; other
parameters are dropped. A crawl id that is not a UUID, or a deployment
without exactly one `web` backend, answers `404` (`code: not_found`) without
reaching the gateway. These routes have no `HEAD`, because a `GET` of a
completed crawl may bill it. Responses above 64 MiB are refused with `502`.

Bodies carry no `model`: with exactly one `web` backend configured it is used
by default (a `model` field, if sent, selects the backend and is not
forwarded). The proxy keeps no state. It sends the API key id as
`X-Owner-Id`, so a crawl started by one key is a 404 for every other key, and
it bills what the gateway reports in `X-Billable-Pages` and
`X-Billable-Queries`. A crawl that is started but never picked up is not
billed. Crawl status polls share the per-key `[files] max_polls_in_flight`
limit with file conversion polls. `url` and `next` links in crawl responses
point at `/v1/web/crawl/...`.

The proxy refuses with `400` (`param` names the field) a `url`, `urls` entry
or crawl `webhook` that Firecrawl would fetch from inside the cluster: any
scheme but `http`/`https` (a URL without one is read as `http://`, as
Firecrawl does), IP literals outside public unicast space (loopback, private,
link-local, CGNAT, multicast, reserved; IPv4 also in decimal, octal and hex
forms, IPv6 also IPv4-mapped) and internal names (`localhost`, names without
a dot, `*.local`, `*.internal`, `*.svc`, `*.cluster.local`, ..., and any
name whose last label is not a top-level domain of the public root zone, which
covers Kubernetes short names such as `kubernetes.default` or
`<service>.<namespace>`). A namespace named like a public top-level domain
(`prod`, `dev`, `app`, `web`, `data`, ...) is not covered by that rule: list
such namespaces in `[security] internal_tlds` (e.g. `["prod"]`), and hosts
ending in them are refused too. The host is read after UTS 46 mapping, like URL
parsers do, so invisible characters cannot hide an IP address. It does not
resolve DNS, so a public name pointing at an internal address, a redirect and
the links a crawl follows must be stopped by the Firecrawl pods' egress
policy. `[security] block_internal_urls = false` turns the check off.

The gateway decides what is billable: a page that was blocked, missing or
failed (Firecrawl answers `success: true` with an error status) carries no
`X-Billable-Pages`. It also answers `400` to a search without a `query` and to
features that need an LLM inside Firecrawl (the `json` and `summary` formats,
a crawl `prompt`), whose tokens could not be billed to the caller; clients
scrape Markdown and process it with `/v1/chat/completions` instead. The proxy
passes these `400`s through unbilled.

## Text to speech (/v1/audio/speech)

`POST /v1/audio/speech` takes the OpenAI Audio Speech body (`input`, `voice`,
`speed`, `response_format`) and forwards it, extra fields such as `lang`
included, to a backend of `type = "speech"`. With exactly one such backend
configured `model` may be omitted; the backend's `model` setting replaces it
in the forwarded body. The audio is streamed back with `X-AI-Generated: true`.

The proxy answers `400` without reaching the backend when `input` is missing,
blank or longer than 4096 characters, or `response_format` is not `wav`
(the default), `flac` or `ogg`.

Billing: one ONEOFF event `{backend}/{device}/speak` per request, quantity =
characters of the client's `input`. It is recorded when the backend answers
`200` (the synthesis is finished by then), so a client that stops reading the
audio is still billed; backend errors are not billed.

The voice routes need no API key and are forwarded to the backend:

| Proxy | Backend | Answer |
|---|---|---|
| `GET /v1/audio/voices` | `GET /v1/voices` | `{"voices": [{"voice_id", "name", "gender", "preview_url"}]}` |
| `GET /v1/audio/voices/{id}` | `GET /v1/voices/{id}` | one voice |
| `GET /v1/audio/voices/{id}/preview` | `GET /v1/voices/{id}/preview` | a short sample; `lang` and `format` query parameters pass through |

`preview_url` is rewritten to the proxy's route. Samples are synthesized once
and cached by the backend, so the open routes cost no GPU time per call.
`format` must be `wav`, `flac` or `ogg` and `lang` a language code (`en`,
`pt-BR`), or one of the backend's `languages` when that list is set,
otherwise the answer is `400`. Set `languages`: without it any well-formed
code reaches the backend, which synthesizes and caches a sample per code
it accepts. At most `voices_max_in_flight` (top-level, default 16, `0` = no
limit) voice requests are in flight at once, from all clients together;
further ones get `503` with `Retry-After`. The voice list and single voices
are kept by the proxy for 60 seconds and served without taking a slot, so
they stay available while the slots are busy; a sample holds its slot
until the client has it, for at most 30 seconds.

```toml
[backends.supertonic]
url = "https://supertonic.example.cgc-krk-01.comtegra.cloud"
token = "APP_TOKEN"        # the backend's endpoint key (bearer)
device = "a5000"           # billed product: supertonic/a5000/speak
type = "speech"
model = "supertonic-3"     # the model id the backend expects
# sample languages accepted on the open preview route (supertonic-3)
languages = ["en", "ko", "ja", "ar", "bg", "cs", "da", "de", "el", "es", "et",
  "fi", "fr", "hi", "hr", "hu", "id", "it", "lt", "lv", "nl", "pl", "pt", "ro",
  "ru", "sk", "sl", "sv", "tr", "uk", "vi"]
timeout = 120
health_path = "v1/health"
```

## Realtime transcription (/v1/realtime)

`GET /v1/realtime` upgrades to a WebSocket and proxies a realtime
speech-to-text backend (`type = "realtime"`). The backend speaks the OpenAI
Realtime transcription subset (session.update, input_audio_buffer.*, partial
and completed transcript events); the proxy forwards frames verbatim in both
directions and adds the gateway around them:

* **Authentication** — the same API keys as the HTTP endpoints, via the
  `Authorization: Bearer` header (the standard `require_auth` path; there is
  no WebSocket-specific credential channel). The client's key is never
  forwarded to the backend: the backend sees only the configured backend
  `token`.
* **Model routing** — `?model=` is optional (OpenAI SDKs send it anyway):
  absent means the single configured realtime backend and is a `400` with
  `param: model` when more than one is configured; an unknown model gets
  `404` `model_not_found`, a model of another type `404`
  `model_not_supported` — both before any backend connection. The backend
  config's optional `model` overrides the model id sent to the backend
  (the real model the deployment expects), like on chat backends. A client
  cannot pick another model in the session: in a client JSON frame with a
  `session` object (`session.update`, `transcription_session.update`) the
  proxy sets `session.model`, `session.input_audio_transcription.model` and
  `session.audio.input.transcription.model`, where present, to that model
  id. Other frames pass verbatim.
* **Rate limits** — the usual `[backends.X.rate_limit]` semantics, scoped to
  the session: `rpm` bounds handshakes, `concurrency` bounds parallel
  sessions per user+model and is held for the whole session (including the
  short drain after the client disconnects).
* **Errors** — handshake failures are ordinary HTTP errors (401/400/404/429).
  In session: a backend that rejects the proxy (close 1008, e.g. a wrong
  `token`) is a configuration fault — the client sees close 1011 and the
  log gets a CRITICAL naming the backend; the backend's session limit
  (close 1013) passes through as 1013. The API key is re-checked every
  second during the session (through the auth cache): a key that expires or
  is revoked mid-session (`llmproxyctl user update <hash> -e now`, then
  SIGHUP) ends it with close 1008, also when the client only listens. Nothing
  is forwarded or billed after that. A database outage does not end live
  sessions.
* **Usage metering and billing** — each
  `conversation.item.input_audio_transcription.completed` event is billed as
  its own ONEOFF event (`MODEL/DEVICE/transcription`, the same product shape
  as offline transcription) before it is forwarded to the client, and its
  `usage.seconds` is counted in `llmproxy_audio_seconds_total{model}`.
  Billing per segment, not per session: an hours-long call never loses more
  than the segment that was in flight when the worker died. Audio the client
  never committed is never billed. A completed event without a finite,
  positive `usage.seconds` is never forwarded unbilled: the session ends
  with close 1011 and an ERROR log (as offline transcription's 502).
* **Timeouts and limits** — the global `timeout_read` does not bound a
  session. A client that sends no frame for `idle_timeout` seconds (per
  backend, default 300) is closed with 1000. `heartbeat` (default 30 s) is
  the WebSocket keepalive to the backend. A disconnected client gets a short
  drain grace (~2 s) so the backend's last reply is still metered, then the
  backend session is closed. Sessions use their own connection pool, so they
  cannot starve the HTTP endpoints; at most `realtime_max_sessions`
  (top-level, default 100) are open at once, further handshakes get 503
  with `Retry-After`. One API key may hold at most
  `realtime_max_sessions_per_key` (default 10) sessions, further handshakes
  get 429; `[backends.<name>.rate_limit] concurrency` can lower that. A request without the
  WebSocket upgrade is a 400 and never opens a backend session.
* **Provenance** — the 101 carries `X-AI-Generated` (transcripts derive from
  the input audio — the Art. 50(2) no-substantial-alteration carve-out — so
  marking is header-only, like on `/v1/audio/transcriptions`).

Example backend:

```toml
[backends.parakeet-realtime]
url = "https://parakeet.example.cgc-krk-01.comtegra.cloud"
token = "APP_TOKEN"        # the backend's endpoint key (bearer)
device = "a5000"           # billed product: parakeet-realtime/a5000/transcription
type = "realtime"
model = "nvidia/parakeet-tdt-0.6b-v3"  # optional: the model id the backend expects
heartbeat = 30             # optional: WS keepalive ping, seconds
idle_timeout = 300         # optional: close a client silent this long, seconds
health_path = "v1/health"  # optional: the STT pod serves health under /v1
```

**Upgrading:** a `realtime` backend needs a non-empty `token` (authenticates
the proxy to the backend) and `device` (names the billed product); the proxy
refuses to start otherwise. Sessions bill one ONEOFF event per completed
segment — monitor `llmproxy_audio_seconds_total` and the billing stream.

## Monitoring (Prometheus metrics)

The proxy exposes Prometheus-compatible metrics at `/metrics` by default.
This endpoint can be scraped by Prometheus to monitor request volume,
error rates, backend latency, and token usage — enabling alerts when
traffic spikes or error rates increase.

### Configuration

Metrics are controlled by the `[metrics]` section in
[config.toml](llmproxy/config.toml):

```toml
[metrics]
enabled = true        # set to false to disable the /metrics endpoint
path = "/metrics"     # path under which metrics are served
#port = 9090          # serve metrics on a separate listener, not the API port
#host = "0.0.0.0"     # bind address of that listener (requires port)
#token = "..."        # bearer token the scraper must send; else 404
```

**Do not expose the metrics to API clients.** The `user` labels name every
API key's owner and show who is using which model right now. Without `port`
the endpoint shares the API listener, so anyone who can reach the API can
read it unless the ingress blocks the path: deny `/metrics` (and everything
under it) for the public host on the ingress, and check it from outside.
Alternatively set `port` (and keep that port out of the public
Service/Ingress); a `token` (or the `LLMPROXY_METRICS_TOKEN` env var) adds a
second check. The endpoint never sends CORS headers. A scrape without the
right token gets `404`.

### Available metrics

| Metric | Type | Labels | Description |
|--------|------|--------|-------------|
| `llmproxy_requests_total` | Counter | `method`, `path`, `status` | Total HTTP requests received |
| `llmproxy_request_duration_seconds` | Histogram | `method`, `path`, `status` | End-to-end request latency |
| `llmproxy_active_requests` | Gauge | — | In-flight requests |
| `llmproxy_backend_requests_total` | Counter | `model`, `status` | Requests forwarded to backends |
| `llmproxy_backend_duration_seconds` | Histogram | `model` | Backend response latency |
| `llmproxy_backend_errors_total` | Counter | `model`, `error_type` | Backend errors (timeout, connection, client_error) |
| `llmproxy_tokens_total` | Counter | `model`, `type` | Tokens processed (prompt, completion, embedding) |
| `llmproxy_audio_seconds_total` | Counter | `model` | Seconds of audio transcribed |
| `llmproxy_file_conversions_total` | Counter | `model` | PDF pages converted to Markdown |
| `llmproxy_web_pages_total` | Counter | `model` | Web pages billed (scrape, fetched search results, crawl) |
| `llmproxy_web_queries_total` | Counter | `model` | Web searches and maps billed |
| `llmproxy_speech_characters_total` | Counter | `model` | Characters of text synthesized to speech |
| `llmproxy_user_requests_total` | Counter | `user`, `model` | Admitted requests per user (api-key comment, else key id) and model |
| `llmproxy_user_active_requests` | Gauge | `user`, `model` | In-flight requests per user and model — non-zero series are who is connected right now |
| `llmproxy_db_up` | Gauge | — | 1 if the last database health check succeeded, 0 otherwise (see [Database outages](#database-outages)) |
| `llmproxy_billing_writes_failed_total` | Counter | — | Billing writes that failed in-request (then buffered, or lost if buffering failed too) |
| `llmproxy_billing_buffer_size` | Gauge | — | Billing records waiting in the shared buffer directory; aggregate with `max()` |
| `llmproxy_billing_buffer_replayed_total` | Counter | — | Buffered billing records written to MongoDB (or found already there) |
| `llmproxy_billing_buffer_corrupt_total` | Counter | — | Buffered billing files that could not be parsed and were renamed to `*.corrupt` |

### Quick start (Kubernetes + Prometheus Operator)

If you run Prometheus Operator (kube-prometheus-stack), the full path
from deploy to Grafana is:

1. **Deploy** llmproxy and block `/metrics` on the public Ingress (or set
   `[metrics] port = 9090` and add a `metrics` port to the Service, not
   routed from the Ingress). With a `token`, store it in a Secret, pass it
   to the proxy as `LLMPROXY_METRICS_TOKEN`, and reference the same Secret
   in the ServiceMonitor's `authorization` (see the manifests).

2. **Create a ServiceMonitor** so Prometheus Operator automatically
   starts scraping:

   ```sh
   # Check your Prometheus selector first:
   kubectl get prometheus -A -o jsonpath='{.items[*].spec.serviceMonitorSelector}'

   # Apply the ServiceMonitor (adjust the release label to match):
   kubectl apply -f k8s/servicemonitor.yaml
   ```

   If llmproxy has no Kubernetes Service, use the PodMonitor instead:

   ```sh
   kubectl apply -f k8s/podmonitor.yaml
   ```

3. **Verify** Prometheus sees the target:

   ```sh
   # Target should appear as "up":
   kubectl port-forward -n monitoring svc/prometheus-operated 9090:9090
   # Open http://localhost:9090/targets → look for "llmproxy"
   ```

4. **Import the Grafana dashboard**:

   - Grafana → Dashboards → New → Import → Upload JSON file
   - Select [grafana/dashboard.json](grafana/dashboard.json)
   - Choose your Prometheus datasource
   - The dashboard has 15 panels: request rate, error rate, status codes,
     active requests, latency percentiles, backend latency/errors, token
     usage, plus per-user visibility — connected right now (user × model,
     in-flight), request rate by user, and user × model activity over the
     selected time range. A `Model` variable filters every panel.

### Prometheus scrape config (standalone, non-Operator)

If you run Prometheus without the Operator, add a scrape job to your
`prometheus.yml` instead:

```yaml
scrape_configs:
  - job_name: "llmproxy"
    metrics_path: /metrics
    static_configs:
      - targets: ["llm-billing-proxy:9090"]
```

See [examples/prometheus-scrape.yml](examples/prometheus-scrape.yml) for
a complete example.

### Alert rules

Example alert rules for high request volume and high error rates are
provided in [examples/prometheus-alerts.yml](examples/prometheus-alerts.yml).
Key alerts:

* **LLMProxyHighRequestRate** — warning when request rate exceeds 100 req/s
* **LLMProxyVeryHighRequestRate** — critical when request rate exceeds 500 req/s
* **LLMProxyHighErrorRate** — warning when 5xx error rate exceeds 5%
* **LLMProxyCriticalErrorRate** — critical when 5xx error rate exceeds 20%
* **LLMProxyBackendErrors** — per-model backend errors
* **LLMProxyHighBackendLatency** — p95 backend latency above 30s

### Grafana dashboard

A pre-built Grafana dashboard is available at
[grafana/dashboard.json](grafana/dashboard.json).
Import it via Dashboards → New → Import → Upload JSON file.

## Output budgets

The optional [budget contract](docs/budget-contract.md) exposes forwarded output
limits, backend stop signals and reasoning usage through the model catalog,
HTTP headers, non-streaming JSON and Prometheus. It is off by default.
`mode = "observe"` leaves budgets untouched; `mode = "enforce"` independently
enables configured defaults and clamping. JSON metadata and headers have
separate switches, and config reloads on SIGHUP.

Native reasoning budgeting is verified only for Chat Completions; the tested
Qwen/vLLM 0.26.0 backend ignores that parameter on Responses and Messages.
The contract documents this limitation and the live E2E evidence.

## Testing

```sh
python3 -m unittest
```

Live budget tests are opt-in: set `BUDGET_VLLM_URL`, `BUDGET_VLLM_TOKEN` and
`BUDGET_VLLM_MODEL`, then run `python3 -m unittest tests.test_e2e_budget -v`.
The [contract documentation](docs/budget-contract.md#verification-and-live-evidence)
describes the backend requirements and bounded generation limits.

## Building the image

To build the Docker image locally, run the following command:

```sh
docker build -t llmproxy:local .
```

Release images are built by CI from release tags. The release process and the
production rollout are described in [docs/release.md](docs/release.md).

## Deployment

The following instructions assume that you already have a Docker compose
repository and file.

### SQLite

1. Create an SQLite database according to
   [llmproxy/schema.sql](llmproxy/schema.sql). This is optional: the proxy
   creates the schema automatically on first run. To pre-create it (the script
   is idempotent):

```sh
sqlite3 db.sqlite < llmproxy/schema.sql
```

2. Copy [llmproxy/config.toml](llmproxy/config.toml) to your repository. A good
relative path would be `secrets/llm-billing-proxy-config.toml`.
3. Add appropriate entries to your compose file's `services` and `secrets`
sections. There's a template [compose.yml](compose.yml) in this repository.
4. Bring the new service up and verify it started correctly
(e.g `docker compose up llm-billing-proxy`).

### MongoDB

1. Create a MongoDB user with the following privileges (see section
[Database](#database) below for JS snippets):
  * `{resource: {db: "cgc", collection: "api_keys"}, actions: ["find"]}`
  * `{resource: {db: "billing", collection: "events_oneoff"}, actions: ["insert"]}`
2. Copy [llmproxy/config.toml](llmproxy/config.toml) to your repository. A good
relative path would be `secrets/llm-billing-proxy-config.toml`.
3. In the config edit `uri` in section `db` so that it includes credentials for
the Mongo user (e.g. `mongodb://myuser:mypass@host:27017/?authSource=cgc`).
4. Add appropriate entries to your compose file's `services` and `secrets`
sections. There's a template [compose.yml](compose.yml) in this repository.
5. Bring the new service up and verify it started correctly
(e.g `docker compose up llm-billing-proxy`).

## Testing

Sample data can be added to an SQLite database by using [sample.sql](sample.sql).
Ditto for MongoDB in [sample.js](sample.js).

After loading sample data you may run a query like this:

```sh
curl -v -H'Content-Type: application/json' -H'Authorization: Bearer token2' \
    -d'{"messages": [{"role": "system", "content": "You are an assistant."}, {"role": "user", "content": "Write a limerick about python exceptions"}], "model": "llama31-70b", "stream": true}' \
    'http://localhost:8080/v1/chat/completions'
```

## Database

If using SQLite see [llmproxy/schema.sql](llmproxy/schema.sql).
Otherwise read on.

This program uses MongoDB for authentication and completion logging.
The schema is compatible with Comtergra GPU Core.
The MongoDB user needs the following privileges:

```js
db.getSiblingDB("cgc").createRole({
  role: "apiKeysReader",
  privileges: [
    {
      resource: {db: "cgc", collection: "api_keys"},
      actions: ["find"],
    },
  ],
  roles: [],
});
db.getSiblingDB("billing").createRole({
  role: "completionBillingWriter",
  privileges: [
    {
      resource: {db: "billing", collection: "events_oneoff"},
      actions: ["insert"],
    },
  ],
  roles: [],
});

db.getSiblingDB("cgc").createUser({
  user: "llm-billing-proxy",
  pwd: "mypass",
  roles: [
    { role: "completionBillingWriter", db: "cgc" },
    { role: "apiKeysReader", db: "billing" },
  ],
});
```

## Database outages

A MongoDB outage (for example its pod being moved during a node drain) does
not kill the proxy.

**Startup.** The proxy retries the database with exponential backoff (1 s up
to 30 s) for `db.startup_timeout` seconds (default 300) and only then exits
with an error, so a wrong URI still fails loudly. MongoDB clients use
`serverSelectionTimeoutMS=5000` and `socketTimeoutMS=10000` unless the URI
sets them (pymongo's own socket timeout is infinite: a Mongo that stops
answering without closing the connection would hang requests and the health
check forever).

**While running.** A background task pings MongoDB every
`db.health_interval` seconds (default 5). While a ping fails:

* `GET /readyz` returns 503 (200 otherwise), so a readiness probe takes the
  pod out of the Service without restarting it;
* every `/v1/*` request is rejected with 503 and `Retry-After: 5` before it
  reaches a backend, so no traffic is served that cannot be billed. `/readyz`,
  `/livez` and the metrics are never blocked;
* an API-key lookup that misses the auth cache returns 503.

In Kubernetes, point the readiness probe and a startup probe at `/readyz`.
Keep the startup probe window (`periodSeconds` x `failureThreshold`) longer
than `db.startup_timeout`, and point liveness at `/livez` on the API port: it
answers whenever the event loop does, so a database outage never restarts
the container.

```yaml
livenessProbe:
  httpGet: {path: /livez, port: 8080}
readinessProbe:
  httpGet: {path: /readyz, port: 8080}
startupProbe:
  httpGet: {path: /readyz, port: 8080}
  failureThreshold: 36
  periodSeconds: 10
```

```toml
[db]
uri = "mongodb://..."
startup_timeout = 300  # seconds to wait for the database at startup
health_interval = 5    # seconds between health pings (MongoDB only)
```

### Billing buffer

Billing is written after the response: for streams the client already has
every chunk. If that write fails, the record cannot be refused, only lost or
kept. With the optional `[billing_buffer]` table it is kept:

1. Every billing document gets its `_id` from the proxy, so writing the same
   record twice is harmless: a duplicate `_id` means it is already stored.
2. A failed write is retried once (or skipped when the health monitor
   already marks MongoDB down). The full document is then written to
   `<dir>/<_id>.json` (fsync'ed, atomic rename) and logged at CRITICAL, and
   the request completes normally.
3. A background task inserts buffered records every `replay_interval`
   seconds once MongoDB is back, and deletes each file after the insert.
   A file that cannot be parsed is renamed to `*.corrupt` for manual
   recovery.

```toml
[billing_buffer]
dir = "/var/lib/llmproxy/billing-buffer"
replay_interval = 10  # seconds between replay passes
```

**Without `[billing_buffer]`, or if writing to the buffer fails too** (for
example a full disk), a failed billing write still kills the worker, as it
always did.

In Kubernetes, `dir` must be a volume shared by all replicas (a
ReadWriteMany PVC). A rescheduled pod gets a new name, so a per-pod directory
would strand its records. Every replica replays the whole directory, and the
`_id` makes that safe without locking. An `emptyDir` is lost exactly when the
pod is moved, which is usually when MongoDB is moved too. The directory must
be writable at startup or the proxy refuses to start. The MongoDB user needs
no extra privileges: the buffer only uses `insert`.

Watch `llmproxy_billing_buffer_size` (records waiting; every replica reports
the same shared total, so aggregate with `max()`) and
`llmproxy_billing_writes_failed_total`.

## Authentication

Users authenticate via bearer tokens.
Tokens are stored in the database as SHA256 hashes.
They can be generated by the following command:

```sh
python3 -c 'import hashlib, secrets; print("Token:", t:=secrets.token_urlsafe(64)); print("Hash:", hashlib.sha256(t.encode()).hexdigest())'
```

If using SQLite see [llmproxy/schema.sql](llmproxy/schema.sql).
Otherwise read on.

When a user attempts to authenticate, the following query is performed to the
`cgc.api_keys` collection.

```js
{
    "access_level": "LLM",
    "secret": TOKEN-HASH,
    "$or": [
        {"date_expiry": {"$gt": new Date()}},
        {"date_expiry": null},
    ],
}
```

`TOKEN-HASH` is replaced with the SHA256 hash of the bearer token.

The documents are required to have an additional field: `user_id`.
The key is accepted only if `cgc.rest_users` has a document with that `_id`
whose `disabled` field is not `true` (a disabled platform account loses LLM
access even though its keys are not expired) and which has a non-empty
`namespace`. A key whose account is missing either is rejected with 401 and a
warning in the log.

### Authentication cache

Successful key lookups are cached in memory for `auth_cache_ttl` seconds
(default 5, set 0 to disable) so that repeated requests — including ones the
proxy is about to reject — do not each cost a database round trip.

Key **expiry** is not affected: the expiry timestamp is re-checked on every
request, so an expired key stops working immediately. What the cache does delay
is **revocation** — deleting or disabling a key can take up to `auth_cache_ttl`
seconds to take effect. Send SIGHUP to flush the cache and make a revocation
apply at once.

The `llmproxy_auth_cache_hits_total` and `llmproxy_auth_cache_misses_total`
counters show whether the cache is doing anything.

Cache misses run before the key is known to be valid, so they are bounded:
at most `auth_max_concurrent_lookups` (default 64, 0 = unlimited) database
lookups run at once, and a request that finds no free slot within 2 seconds
gets `503` with `Retry-After` instead of piling up connections. Concurrent
misses for the same key share a single lookup.

## Completion logging

If using SQLite see [llmproxy/schema.sql](llmproxy/schema.sql).
Otherwise read on.

When a user performs a completion, two events (prompt token and completion
token counts) are inserted into the collection `billing.events_oneoff`.
These documents have the following fields:

* `date_created` -- date and time when the request finished processing
* `user_id` -- `user_id` of the API key
* `api_key_id` -- id of the API key
* `product` -- a string in the following format: `MODEL/DEVICE/TYPE`, where
    * `MODEL` is the name of the backend
    * `DEVICE` is the name of the GPU where the model runs
    * `TYPE` is `prompt`, `completion`, `embedding`, `transcription`, or
      `conversion` (PDF pages for `/v1/files/convert`),
      `conversion-images-VISION_MODEL` (pages with images that vision model
      read) or `prompt-ocr` and `completion-ocr` (its
      tokens there, for statistics); with `ocr_engine=vision` the vision
      model's tokens are its `prompt` and `completion`
* `quantity` -- token count
* `request_id` -- request ID to correlate prompt/completion counts

## EU AI Act provenance marking (Art. 50(2))

Regulation (EU) 2024/1689 Art. 50(2) requires providers of generative AI
systems to mark outputs as artificially generated in a machine-readable
format, applicable from 2026-08-02. (The AI Omnibus package, provisionally
agreed in May 2026, extends the marking deadline to 2026-12-02 for generative
systems already on the market before 2026-08-02 -- verify the final enacted
text before relying on the extension.) The proxy marks its generative
responses at the point of generation:

* Every generative response (streaming and non-streaming) carries the
  `X-AI-Generated: true` header.
* Non-streaming responses of `/v1/chat/completions`, `/v1/completions`,
  `/v1/messages`, `/v1/responses`, `/v1/systemone` and `/v1/decisions`
  additionally carry a machine-readable top-level `provenance` object:

```json
"provenance": {
    "ai_generated": true,
    "digital_source_type": "http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia",
    "legal_basis": "Regulation (EU) 2024/1689, Article 50(2)",
    "generator": "comtegra-llmproxy",
    "generator_version": "1.4.0",
    "model_id": "llama3-8b",
    "request_id": "same UUID as the X-Request-ID header",
    "timestamp": "2026-08-03T12:00:00Z"
}
```

`digital_source_type` is the IPTC Digital Source Type vocabulary term for
content fully generated by a trained model (the same term C2PA, OpenAI and
Meta use), `model_id` is the public backend alias the client selected and
`request_id` correlates the content with the billing events and logs.
Downstream deployers can rely on the field for their own Art. 50(4)
disclosure duties and audits; the body field (not the header) is the durable
channel -- it flows through SDK response objects and survives persistence.
Cross-origin browser clients can read the header too: every response carries
`Access-Control-Expose-Headers: X-Request-ID, X-AI-Generated`.

Endpoint coverage:

* `/v1/chat/completions`, `/v1/completions`, `/v1/messages`,
  `/v1/responses` -- body field + header. SSE streams get the HEADER ONLY;
  stream bodies are forwarded byte-for-byte, because injecting synthetic
  events breaks strict SDK stream parsers.
* `/v1/audio/transcriptions` -- header only. A transcript's semantics come
  from the input audio (the Art. 50(2) carve-out for output that does not
  substantially alter the input), and the `verbose_json` body is forwarded
  byte-for-byte.
* `/v1/audio/speech` -- header only. The audio is fully generated, but the
  body is binary, so there is no JSON field to carry the marking.
* `/v1/files/convert` -- header only. Converted Markdown is derived from the
  uploaded PDF; Marker's JSON body (including any provenance object) is
  forwarded unchanged. The same holds for a completed background conversion
  picked up through `GET /v1/files/convert/{id}` (Marker's provenance object
  is passed through as the `provenance` field).
* `/v1/systemone`, `/v1/decisions` -- body field + header. On
  `/v1/systemone` the backend's native answer is otherwise unchanged (only
  `model` names the alias); a non-object body from another adapter keeps its
  bytes and gets the header only.
* `/v1/embeddings`, `/v1/models`, error responses -- never marked: vectors,
  metadata and errors are not synthetic content.

Non-streaming marked bodies are re-serialized (values unchanged; numbers are
bit-identical for any double-precision JSON consumer). With `logprobs`
enabled this re-serialization touches every float, which costs some CPU at
high request rates.

Official OpenAI/Anthropic SDKs in all languages tolerate and preserve the
extra field (e.g. `completion.model_extra["provenance"]` in openai-python).
Should a client with a strict, unknown-field-rejecting parser break, disable
the marking without a restart -- the emergency kill switch is:

```toml
[provenance]
enabled = false  # then send SIGHUP
```

The `generator` string is configurable in the same table. Marking is enabled
by default when the `[provenance]` table is absent.
