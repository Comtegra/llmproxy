import importlib.resources
import math
import os
import sys
import tomllib

from . import decision_adapters


class ConfigError(Exception):
    pass


# Every backend must declare one of these as its ``type``. Each endpoint
# handler passes the type it serves to proxy.request(), which rejects a model
# of any other type before the request reaches the backend.
BACKEND_TYPES = ("chat", "embedding", "transcription", "conversion",
    "decision", "realtime", "web", "speech")

DECISION_LIMITS = {"max_questions": 16, "max_branches": 64,
    "max_response_bytes": 4 * 1024 * 1024}

# [files] options: the limits on polling background file conversions
# (positive integers; defaults live in files.py), vision_models and the
# vision_engine switch (a boolean, default false).
FILES_LIMITS = ("max_polls_in_flight", "max_poll_response_bytes")
FILES_OPTIONS = FILES_LIMITS + ("vision_models", "vision_engine",
    "redelivery_interval")

# [security] options: block_internal_urls (a boolean, default true) refuses
# client URLs to internal hosts (urlguard.py); internal_tlds (a list of
# names) refuses hosts whose last label is one of them, for Kubernetes
# namespaces named like a public top-level domain.
SECURITY_OPTIONS = ("block_internal_urls", "internal_tlds")


def _validate_rate_limit(rl, prefix=""):
    """Validate a ``[rate_limit]`` / ``[backends.X.rate_limit]`` block.

    Phase 1 checks ``rpm`` and ``concurrency`` only; phase 2 appends the two
    ``*_tpd`` keys to the same loop. Each, if present, must be a non-negative
    int (``type(v) is not int`` excludes ``bool``). 0 = unlimited, NULL/absent
    = fall through. ``prefix`` labels backend errors.
    """
    for key in ("rpm", "concurrency"):
        if key in rl:
            value = rl[key]
            if type(value) is not int or value < 0:
                raise ConfigError(
                    "%srate_limit.%s must be a non-negative integer" %
                    (prefix, key))


def validate(cfg):
    _validate_budget_options(cfg.get("budget", {}), "budget", global_options=True)
    for key in ("client_max_size", "max_json_body", "max_response_body",
            "max_form_field", "max_form_fields"):
        if key in cfg:
            value = cfg[key]
            if type(value) is not int or value <= 0:
                raise ConfigError("%s must be a positive integer" % key)

    for key in ("realtime_max_sessions", "realtime_max_sessions_per_key",
            "backend_max_connections", "max_sse_event_bytes"):
        if key in cfg and (type(cfg[key]) is not int or cfg[key] <= 0):
            raise ConfigError("%s must be a positive integer" % key)

    for key in ("auth_cache_ttl", "auth_max_concurrent_lookups",
            "voices_max_in_flight"):
        if key in cfg and (type(cfg[key]) is not int or cfg[key] < 0):
            raise ConfigError("%s must be a non-negative integer" % key)

    if "provenance" in cfg:
        # Must be a table: `provenance = true` would otherwise only blow up at
        # request time inside cfg.get("provenance", {}).get(...).
        p = cfg["provenance"]
        if type(p) is not dict:
            raise ConfigError("provenance must be a table")
        if "enabled" in p and type(p["enabled"]) is not bool:
            raise ConfigError("provenance.enabled must be a boolean")
        if "generator" in p:
            value = p["generator"]
            if type(value) is not str or not value.strip():
                raise ConfigError(
                    "provenance.generator must be a non-empty string")

    _validate_metrics(cfg.get("metrics", {}))

    # TLS needs both; one alone used to fall back to plain HTTP silently.
    if bool(cfg.get("cert")) != bool(cfg.get("key")):
        raise ConfigError("cert and key must be set together (TLS)")

    db = cfg.get("db", {})
    for key in ("startup_timeout", "health_interval"):
        if key in db:
            value = db[key]
            if (type(value) not in (int, float) or not math.isfinite(value)
                    or value <= 0):
                raise ConfigError("db.%s must be a positive number" % key)

    if "billing_buffer" in cfg:
        bb = cfg["billing_buffer"]
        if type(bb) is not dict:
            raise ConfigError("billing_buffer must be a table")
        if type(bb.get("dir")) is not str or not bb["dir"].strip():
            raise ConfigError("billing_buffer.dir must be a non-empty string")
        if set(bb) - {"dir", "replay_interval"}:
            raise ConfigError("billing_buffer contains unknown options: %s" %
                ", ".join(sorted(set(bb) - {"dir", "replay_interval"})))
        if "replay_interval" in bb:
            value = bb["replay_interval"]
            if (type(value) not in (int, float) or not math.isfinite(value)
                    or value <= 0):
                raise ConfigError(
                    "billing_buffer.replay_interval must be a positive number")

    _validate_rate_limit(cfg.get("rate_limit", {}), "")

    files = cfg.get("files", {})
    if type(files) is not dict:
        raise ConfigError("files must be a table")
    if set(files) - set(FILES_OPTIONS):
        raise ConfigError("files contains unknown options: %s" %
            ", ".join(sorted(set(files) - set(FILES_OPTIONS))))
    for key in FILES_LIMITS:
        if key in files and (type(files[key]) is not int or files[key] <= 0):
            raise ConfigError("files.%s must be a positive integer" % key)
    if "redelivery_interval" in files and (
            type(files["redelivery_interval"]) is not int
            or files["redelivery_interval"] < 0):
        raise ConfigError("files.redelivery_interval must be a non-negative "
            "integer")
    if "vision_engine" in files and type(files["vision_engine"]) is not bool:
        raise ConfigError("files.vision_engine must be a boolean")
    _validate_vision_models(files.get("vision_models", []),
        cfg.get("backends", {}))

    security = cfg.get("security", {})
    if type(security) is not dict:
        raise ConfigError("security must be a table")
    if set(security) - set(SECURITY_OPTIONS):
        raise ConfigError("security contains unknown options: %s" %
            ", ".join(sorted(set(security) - set(SECURITY_OPTIONS))))
    if "block_internal_urls" in security \
            and type(security["block_internal_urls"]) is not bool:
        raise ConfigError("security.block_internal_urls must be a boolean")
    if "internal_tlds" in security:
        names = security["internal_tlds"]
        if type(names) is not list or not all(
                type(n) is str and n and "." not in n for n in names):
            raise ConfigError("security.internal_tlds must be a list of "
                "names without dots")
        security["internal_tlds"] = [n.lower() for n in names]

    for name, meta in cfg.get("backends", {}).items():
        # Required: without it the proxy cannot tell which endpoints may reach
        # this backend (e.g. chat completions sent to an embedding model).
        if meta.get("type") not in BACKEND_TYPES:
            raise ConfigError('Backend "%s" type must be one of: %s' %
                (name, ", ".join(BACKEND_TYPES)))

        if meta["type"] == "decision":
            try:
                decision_adapters.get_adapter(meta)
            except ValueError as exc:
                raise ConfigError('Backend "%s" unsupported decision_adapter' % name) from exc
            for key in ("url", "model", "device"):
                if type(meta.get(key)) is not str or not meta[key].strip():
                    raise ConfigError('Backend "%s" %s must be a non-empty string' % (name, key))
            if "token" in meta and type(meta["token"]) is not str:
                raise ConfigError('Backend "%s" token must be a string' % name)
            if "timeout" in meta and (type(meta["timeout"]) not in (int, float)
                    or not math.isfinite(meta["timeout"]) or meta["timeout"] <= 0):
                raise ConfigError('Backend "%s" timeout must be finite and positive' % name)
        elif "decision_adapter" in meta:
            raise ConfigError('Backend "%s" decision_adapter requires type decision' % name)
        if meta["type"] == "web":
            # The token authenticates the proxy to the gateway in front of
            # Firecrawl; the device names the billed products.
            for key in ("token", "device"):
                if type(meta.get(key)) is not str or not meta[key].strip():
                    raise ConfigError('Backend "%s" %s must be a non-empty string' % (name, key))
        if meta["type"] == "speech":
            # The device names the billed product; the token authenticates
            # the proxy to the TTS backend.
            for key in ("token", "device"):
                if type(meta.get(key)) is not str or not meta[key].strip():
                    raise ConfigError('Backend "%s" %s must be a non-empty string' % (name, key))
            # Languages a voice sample may be asked in (speech.voices).
            langs = meta.get("languages")
            if langs is not None and (type(langs) is not list or not langs
                    or not all(type(x) is str and x for x in langs)):
                raise ConfigError('Backend "%s" languages must be a '
                    'non-empty list of language codes' % name)
        if meta["type"] == "conversion":
            # Besides authenticating the proxy to the backend, the token keys
            # the signature of background conversion ids (conversion_id.py):
            # with an empty one anybody could mint an id for any job. The
            # device names the billed product; without it a background result
            # would be claimed and then fail to bill.
            for key in ("token", "device"):
                if type(meta.get(key)) is not str or not meta[key].strip():
                    raise ConfigError('Backend "%s" %s must be a non-empty string' % (name, key))
        if meta["type"] == "realtime":
            # The token authenticates the proxy to the WebSocket backend; the
            # device names the billed product (usage is metered per second;
            # billing events follow a pending decision and key off it).
            for key in ("token", "device"):
                if type(meta.get(key)) is not str or not meta[key].strip():
                    raise ConfigError('Backend "%s" %s must be a non-empty string' % (name, key))
            # heartbeat: WS keepalive ping interval, seconds; guards long
            # sessions against silent half-open connections. idle_timeout:
            # seconds without a client frame before the session is closed.
            for key in ("heartbeat", "idle_timeout"):
                if key in meta:
                    value = meta[key]
                    if type(value) not in (int, float) \
                            or not math.isfinite(value) or value <= 0:
                        raise ConfigError('Backend "%s" %s must be finite '
                            'and positive' % (name, key))
        if "decision_limits" in meta:
            limits = meta["decision_limits"]
            if meta["type"] != "decision" or type(limits) is not dict:
                raise ConfigError('Backend "%s" decision_limits requires a decision table' % name)
            if set(limits) - set(DECISION_LIMITS):
                raise ConfigError('Backend "%s" unknown decision_limits option' % name)
            for key, value in limits.items():
                if type(value) is not int or value <= 0:
                    raise ConfigError('Backend "%s" decision_limits.%s must be a positive integer' % (name, key))

        if "cache_salt" in meta:
            # vLLM >= 0.9 accepts cache_salt on its OpenAI endpoints.
            if type(meta["cache_salt"]) is not bool:
                raise ConfigError('Backend "%s" cache_salt must be a boolean'
                    % name)
            if meta["cache_salt"] and (meta["type"] != "chat"
                    or type(meta.get("token")) is not str
                    or not meta["token"].strip()):
                raise ConfigError('Backend "%s" cache_salt requires type chat '
                    "and a token" % name)

        if "max_model_len" in meta:
            value = meta["max_model_len"]
            if type(value) is not int or value <= 0:
                raise ConfigError(
                    'Backend "%s" max_model_len must be a positive integer' %
                    name)

        if "timeout" in meta:
            value = meta["timeout"]
            if type(value) not in (int, float) or value <= 0:
                raise ConfigError(
                    'Backend "%s" timeout must be a positive number' % name)

        _validate_rate_limit(meta.get("rate_limit", {}),
            'Backend "%s" ' % name)
        if "output_budget" in meta or "reasoning" in meta:
            if meta["type"] != "chat":
                raise ConfigError('Backend "%s" budgets require type chat' % name)
            _validate_budget_options(meta.get("output_budget", {}),
                'Backend "%s" output_budget' % name)
            _validate_reasoning(meta.get("reasoning", {}), name)
            policy = meta.get("output_budget", {})
            if meta.get("reasoning", {}).get("native_budget") and "output_budget" not in meta:
                raise ConfigError('Backend "%s" native reasoning budgets require output_budget' % name)
            default, ceiling = policy.get("default_max_tokens"), policy.get("ceiling")
            if default is not None and ceiling is not None and default > ceiling:
                raise ConfigError('Backend "%s" default budget exceeds ceiling' % name)
            if ceiling is not None and ceiling > meta.get("max_model_len", ceiling):
                raise ConfigError('Backend "%s" ceiling exceeds max_model_len' % name)
            reserve = meta.get("reasoning", {}).get("reserve_content_tokens")
            if reserve is not None and default is not None and reserve >= default:
                raise ConfigError('Backend "%s" reserve must be below default budget' % name)


METRICS_OPTIONS = ("enabled", "path", "token", "host", "port")


def _validate_metrics(m):
    if type(m) is not dict:
        raise ConfigError("metrics must be a table")
    if set(m) - set(METRICS_OPTIONS):
        raise ConfigError("metrics contains unknown options: %s" %
            ", ".join(sorted(set(m) - set(METRICS_OPTIONS))))
    if "enabled" in m and type(m["enabled"]) is not bool:
        raise ConfigError("metrics.enabled must be a boolean")
    if "path" in m and (type(m["path"]) is not str
            or not m["path"].startswith("/")):
        raise ConfigError("metrics.path must be a string starting with /")
    for key in ("token", "host"):
        if key in m and (type(m[key]) is not str or not m[key].strip()):
            raise ConfigError("metrics.%s must be a non-empty string" % key)
    if "port" in m and (type(m["port"]) is not int
            or not 0 < m["port"] < 65536):
        raise ConfigError("metrics.port must be a port number")
    if "host" in m and "port" not in m:
        raise ConfigError("metrics.host requires metrics.port")


def _validate_vision_models(models, backends):
    """[files] vision_models: the chat models a file conversion may use.

    What they read is billed under their name and device (the chat products
    <model>/<device>/prompt and /completion for ocr_engine=vision, /prompt-ocr
    and /completion-ocr with read_images), so each must be a chat backend
    with a device, or a delivered result could not be billed.
    """
    if type(models) is not list or len(set(map(str, models))) != len(models):
        raise ConfigError("files.vision_models must be a list of distinct "
            "model names")
    for name in models:
        meta = backends.get(name) if type(name) is str else None
        if type(meta) is not dict or meta.get("type") != "chat":
            raise ConfigError('files.vision_models: "%s" is not a chat '
                "backend" % name)
        if type(meta.get("device")) is not str or not meta["device"].strip():
            raise ConfigError('files.vision_models: backend "%s" device must '
                "be a non-empty string" % name)


def _validate_budget_options(options, prefix, global_options=False):
    if type(options) is not dict:
        raise ConfigError("%s must be a table" % prefix)
    flags = ("enabled", "echo_headers", "echo_body") if global_options else ("apply_default", "clamp")
    numbers = () if global_options else ("default_max_tokens", "ceiling", "backend_default_max_tokens")
    allowed = set(flags + numbers + (() if global_options else ("mode",)))
    if set(options) - allowed:
        raise ConfigError("%s contains unknown options: %s" %
            (prefix, ", ".join(sorted(set(options) - allowed))))
    for key in flags:
        if key in options and type(options[key]) is not bool:
            raise ConfigError("%s.%s must be a boolean" % (prefix, key))
    for key in numbers:
        if key in options and (type(options[key]) is not int or options[key] <= 0):
            raise ConfigError("%s.%s must be a positive integer" % (prefix, key))
    if not global_options:
        if options.get("mode", "observe") not in ("observe", "enforce"):
            raise ConfigError("%s.mode must be observe or enforce" % prefix)
        for flag, required in (("apply_default", "default_max_tokens"), ("clamp", "ceiling")):
            if options.get(flag) and required not in options:
                raise ConfigError("%s.%s requires %s" % (prefix, flag, required))


def _validate_reasoning(options, name):
    prefix = 'Backend "%s" reasoning' % name
    if type(options) is not dict:
        raise ConfigError("%s must be a table" % prefix)
    allowed = {"native_budget", "endpoints", "reserve_content_tokens",
        "effort_budgets", "default_effort", "dialect"}
    if set(options) - allowed:
        raise ConfigError("%s contains unknown options" % prefix)
    if "dialect" in options and (type(options["dialect"]) is not str
            or options["dialect"] not in ("native", "effort_enum")):
        raise ConfigError("%s.dialect must be native or effort_enum" % prefix)
    if "native_budget" in options and type(options["native_budget"]) is not bool:
        raise ConfigError("%s.native_budget must be a boolean" % prefix)
    endpoints = options.get("endpoints", ["chat"])
    if (type(endpoints) is not list or not endpoints
            or endpoints != ["chat"]):
        raise ConfigError("%s.endpoints must be [chat]; native reasoning budgets "
            "are not supported on Responses/Messages" % prefix)
    reserve = options.get("reserve_content_tokens")
    if reserve is not None and (type(reserve) is not int or reserve <= 0):
        raise ConfigError("%s.reserve_content_tokens must be a positive integer" % prefix)
    efforts = options.get("effort_budgets", {})
    if type(efforts) is not dict:
        raise ConfigError("%s.effort_budgets must be a table" % prefix)
    for effort, value in efforts.items():
        if (effort not in ("minimal", "low", "medium", "high", "xhigh")
                or type(value) is not int or value <= 0):
            raise ConfigError("%s.effort_budgets requires known efforts and positive integers" % prefix)
    if "default_effort" in options and (type(options["default_effort"]) is not str
            or options["default_effort"] not in efforts):
        raise ConfigError("%s.default_effort requires a matching effort_budgets entry" % prefix)
    if options.get("dialect", "native") == "effort_enum":
        # The effort-enum dialect reuses the native token-budget
        # computation VERBATIM (precedence, reserve math, 400-edges); only
        # the final injection swaps thinking_token_budget for the enum.
        if not options.get("native_budget", False):
            raise ConfigError("%s.effort_enum requires native_budget" % prefix)
        if not efforts:
            raise ConfigError("%s.effort_enum requires effort_budgets" % prefix)


def load(path=None, create=False):
    choices = [path, os.environ.get("LLMPROXY_CONFIG"), "config.toml"]

    for p in choices:
        if not p:
            continue

        if create:
            if not os.path.lexists(p):
                config = importlib.resources.files("llmproxy") \
                    .joinpath("config.toml").read_bytes()
                try:
                    with open(p, "wb") as f:
                        f.write(config)
                    print("Created default config file", file=sys.stderr)
                except OSError as e:
                    print("Failed creating default config file:", e,
                        file=sys.stderr)
            else:
                print("Skipped creating default config because it already exists",
                    file=sys.stderr)

        with open(p, "rb") as f:
            try:
                cfg = tomllib.load(f)
            except tomllib.TOMLDecodeError as e:
                raise ConfigError("Failed parsing config: %s" % e) from e
            print("Loaded config from \"%s\"" % p, file=sys.stderr)
            cfg["_path"] = p

        if db_uri := os.environ.get("LLMPROXY_DB_URI"):
            if "db" not in cfg:
                cfg["db"] = {}
            cfg["db"]["uri"] = db_uri
            print("Loaded database URI from the LLMPROXY_DB_URI env var",
                file=sys.stderr)

        # Like the DB URI, the scrape token is a secret and is better kept
        # in the environment (a Kubernetes Secret) than in the config map.
        if metrics_token := os.environ.get("LLMPROXY_METRICS_TOKEN"):
            if "metrics" not in cfg:
                cfg["metrics"] = {}
            cfg["metrics"]["token"] = metrics_token
            print("Loaded metrics token from the LLMPROXY_METRICS_TOKEN env "
                "var", file=sys.stderr)

        validate(cfg)

        return cfg
