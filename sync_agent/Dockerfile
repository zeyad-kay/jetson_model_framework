# The sync agent is stdlib-only Python reading the sessions directory; no GPU or PyTorch.
FROM ubuntu:24.04

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends python3 python-is-python3 ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Build context is the repo root (see docker-compose.yml).
COPY common/ common/
COPY sync_agent/ sync_agent/

CMD ["python", "-m", "sync_agent.main"]
