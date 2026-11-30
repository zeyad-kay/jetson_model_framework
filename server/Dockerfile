# The server is stdlib-only Python plus ffmpeg (CPU codecs, to decode the uploaded audio and
# remux the uploaded video); it needs no GPU or PyTorch, so a plain Ubuntu base is enough.
FROM ubuntu:24.04

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg python3 python-is-python3 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY common/ common/
COPY server/ server/

CMD ["python", "-m", "server.main"]