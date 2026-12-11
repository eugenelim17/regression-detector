# Pinned to the same 3.12 the local toolchain and CI use. A floating tag would
# let the container drift from the environment baselines were recorded in,
# which would make an environment change look identical to a model regression.
#
# The digest, not just the tag, is what makes that true: `python:3.12-slim` is
# republished on every patch release, so the tag alone would still drift. This
# digest is the multi-arch index (3.12.14-slim-trixie), so it resolves on both
# an arm64 workstation and an amd64 CI runner. Bumping it is a deliberate,
# one-variable commit that invalidates environment-sensitive baselines.
FROM python:3.12-slim@sha256:2c941e860699f878900b0edc2403613c234d4b32eda3cc9fa7036991a2a63c4a AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH="/opt/venv/bin:$PATH"

# uv comes from its own pinned image rather than a curl|sh installer.
COPY --from=ghcr.io/astral-sh/uv:0.12.4 /uv /usr/local/bin/uv

WORKDIR /app

# Dependency layer: cached until the lockfile actually changes.
#
# README.md and LICENSE are here because `pyproject.toml` names both - `readme`
# and `license = { file = ... }` - and hatchling resolves them at build time, so
# the image fails to build without them rather than merely shipping without
# them. CI caught exactly that when the licence was added.
COPY pyproject.toml uv.lock README.md LICENSE ./
RUN uv sync --frozen --no-install-project --no-dev

# Source layer.
COPY src/ ./src/
COPY prompts/ ./prompts/
COPY data/ ./data/
RUN uv sync --frozen --no-dev

# Non-root: the container runs untrusted model output through graders, so it
# should not be able to write outside its own report directory.
RUN groupadd --gid 10001 regressor \
 && useradd --uid 10001 --gid regressor --create-home regressor \
 && mkdir -p /app/reports \
 && chown -R regressor:regressor /app
USER regressor

ENTRYPOINT ["python", "-m", "regressor"]
