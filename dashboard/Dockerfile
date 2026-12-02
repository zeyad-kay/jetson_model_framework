# The dashboard is Python with Flask: it keeps what the Jetson's sync agent pushes and serves the
# page. It runs in the cloud (or anywhere); no GPU or PyTorch.
FROM ubuntu:24.04

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends python3 python-is-python3 python3-flask \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Build context is the repo root (see docker-compose.yml).
COPY common/ common/
COPY dashboard/ dashboard/

CMD ["python", "-m", "dashboard.main"]
