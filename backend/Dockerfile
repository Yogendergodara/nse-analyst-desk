# AlphaDesk backend.
#
# Python 3.14 to match what the code is developed and tested against — the
# codebase uses `StrEnum`, PEP 604 unions and `datetime.UTC` freely, and an
# older interpreter fails at import rather than at runtime.

FROM python:3.14-slim

# Keeps the image honest: no .pyc clutter, and logs appear immediately rather
# than sitting in a buffer until the container stops, which is exactly when you
# need them.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Dependencies first, as their own layer, so editing a source file costs a few
# seconds rather than a full reinstall. There is no requirements.txt - the
# dependency list lives in pyproject.toml and copying only that keeps the layer
# cache keyed on the dependencies rather than on every source change.
COPY pyproject.toml README.md* ./
RUN mkdir -p alphadesk \
    && touch alphadesk/__init__.py \
    && pip install --no-cache-dir .

COPY . .

# Reinstall now that the real package is present. Fast: every dependency is
# already satisfied from the layer above, so this only relinks alphadesk itself.
RUN pip install --no-cache-dir --no-deps -e .

# Run as a non-root user. The container reaches a database and the public
# internet; a compromise here should not also be root inside the image.
RUN useradd --create-home --uid 10001 alphadesk \
    && chown -R alphadesk:alphadesk /app
USER alphadesk

EXPOSE 8000

# The app falls back to an in-process store and cache when Postgres or Redis
# are unreachable, so this starts cleanly even if the databases are still
# coming up — and says so in the logs rather than crashing.
#
# Single uvicorn worker, one event loop for the whole app: a real analysis
# cycle against a real LLM provider can legitimately hold that loop busy for
# tens of seconds (cycle_deadline_seconds), during which this same endpoint
# cannot answer either. A 3s timeout / 5-retry budget flagged a container as
# unhealthy for doing real work, not for being broken. 10s/8 retries tolerates
# one full cycle without falsely tripping, while still catching a genuinely
# hung process within about a minute and a half.
HEALTHCHECK --interval=10s --timeout=10s --start-period=20s --retries=8 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/api/system/status', timeout=10)" || exit 1

CMD ["python", "-m", "uvicorn", "alphadesk.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
