# inkwell — CPU-only story studio image.
# Build from the repo root:
#   docker build -t inkwell .
# Run (checkpoint mounted read-only at /models):
#   docker run --rm -p 8020:8020 -v "$PWD:/models:ro" -e INKWELL_CHECKPOINT_DIR=/models inkwell
# Or without Docker: see docs/DEPLOY.md (systemd + Caddy/nginx).

FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# CPU-only torch keeps the image a fraction of the CUDA build.
RUN pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.1" \
 && pip install "tokenizers>=0.15" "numpy>=1.24"

COPY inkwell/requirements.txt inkwell/requirements.txt
RUN pip install -r inkwell/requirements.txt

COPY . .
RUN useradd --create-home --uid 10001 studio && chown -R studio:studio /app
USER studio

WORKDIR /app/inkwell
EXPOSE 8020

# start_period is generous: best.pt takes a few seconds to mmap + warm up.
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=5 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8020/healthz', timeout=4)" || exit 1

# 0.0.0.0 inside the container is fine — publish the port explicitly (-p 127.0.0.1:8020:8020)
# and put a TLS proxy in front. See docs/DEPLOY.md.
CMD ["python", "-m", "uvicorn", "server.main:app", "--host", "0.0.0.0", "--port", "8020"]
