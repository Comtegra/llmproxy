FROM alpine:3.23

# upgrade: the base tag lags behind Alpine security fixes
RUN apk upgrade --no-cache && apk add --no-cache \
	py3-aiohttp \
	py3-aiosqlite \
	py3-gpep517 \
	py3-installer \
	py3-mongo \
	py3-pip \
	py3-prometheus-client \
	py3-setuptools \
	py3-setuptools_scm \
	py3-yarl \
	python3 \
	sqlite

# motor is not present in Alpine Linux package repositories
RUN pip install --break-system-packages motor==3.5.0

WORKDIR /root/llmproxy
COPY scripts scripts
COPY MANIFEST.in .
COPY pyproject.toml .
COPY llmproxy llmproxy

ARG LLMPROXY_VERSION
RUN if [ -n "$LLMPROXY_VERSION" ]; then export SETUPTOOLS_SCM_PRETEND_VERSION="$LLMPROXY_VERSION"; fi; gpep517 build-wheel --wheel-dir .dist --output-fd 3 3>&1 >&2
RUN python3 -m installer .dist/llmproxy-*.whl

RUN rm -rf /root/llmproxy

WORKDIR /

ENTRYPOINT ["python3", "-m", "llmproxy"]
