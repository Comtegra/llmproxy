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

# One layer, so the build tree does not stay in a lower layer.
# LLMPROXY_VERSION (the release tag, passed by CI) sets the package version;
# the build context has no .git (.dockerignore), so without it the version is
# setuptools_scm's fallback.
ARG LLMPROXY_VERSION
RUN if [ -n "$LLMPROXY_VERSION" ]; then export SETUPTOOLS_SCM_PRETEND_VERSION="$LLMPROXY_VERSION"; fi \
	&& gpep517 build-wheel --wheel-dir .dist --output-fd 3 3>&1 >&2 \
	&& python3 -m installer .dist/llmproxy-*.whl \
	&& rm -rf /root/llmproxy

# Run unprivileged. A mounted billing_buffer dir or SQLite directory must be
# writable by this UID (in Kubernetes: securityContext.fsGroup: 10001).
# /data is the working directory, so a relative sqlite://db.sqlite lands in a
# directory this UID can write (/ is not writable for it).
RUN adduser -D -H -u 10001 llmproxy \
	&& install -d -o 10001 -g 10001 /data
USER 10001

WORKDIR /data

ENTRYPOINT ["python3", "-m", "llmproxy"]
