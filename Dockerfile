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

# motor is not present in Alpine Linux package repositories. Pinned by hash
# (requirements-image.txt). --no-deps: its dependency pymongo is py3-mongo
# above, and the build fails if that stops satisfying motor's requirement.
COPY requirements-image.txt /tmp/
RUN pip install --break-system-packages --no-cache-dir --require-hashes \
		--no-deps --only-binary :all: -r /tmp/requirements-image.txt \
	&& rm /tmp/requirements-image.txt \
	&& python3 -c 'import importlib.metadata as m; \
from pip._vendor.packaging.requirements import Requirement as R; \
bad = [r for r in map(R, m.requires("motor")) if r.marker is None \
	and m.version(r.name) not in r.specifier]; \
assert not bad, bad'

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
