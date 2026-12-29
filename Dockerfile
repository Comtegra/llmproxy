FROM alpine:3.23

# upgrade: the base tag lags behind Alpine security fixes
RUN apk upgrade --no-cache && apk add --no-cache \
	py3-aiohappyeyeballs \
	py3-aiosignal \
	py3-aiosqlite \
	py3-attrs \
	py3-brotli \
	py3-gpep517 \
	py3-idna \
	py3-installer \
	py3-mongo \
	py3-multidict \
	py3-pip \
	py3-prometheus-client \
	py3-propcache \
	py3-setuptools \
	py3-setuptools_scm \
	python3 \
	sqlite

# aiohttp and yarl: newer than the Alpine packages, see requirements.txt
COPY requirements.txt /root/llmproxy/
RUN pip install --break-system-packages --no-cache-dir --no-deps \
	--only-binary :all: --require-hashes -r /root/llmproxy/requirements.txt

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
# installs nothing: fails if an installed package does not fit pyproject.toml
RUN pip install --break-system-packages --no-index llmproxy

RUN rm -rf /root/llmproxy

WORKDIR /

ENTRYPOINT ["python3", "-m", "llmproxy"]
