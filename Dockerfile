# TEMPO inference sidecar: serves one trained bundle over HTTP for boom to call.
#
# CPU-only torch on purpose. The CUDA wheels are ~2 GB, and this service does
# single-object inference on request rather than batch training. For a GPU
# deployment, swap the extra index below for the matching cuXX one and give the
# container a device.
FROM python:3.12-slim

ENV TEMPO_BUNDLE_DIR=/models/tempo \
    TEMPO_HOST=0.0.0.0 \
    TEMPO_PORT=8500 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# torch first, from the CPU index, so nothing later pulls the default CUDA build
# in as a transitive dependency. Its own layer because it is by far the slowest
# step and changes least often.
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch

RUN pip install numpy pandas fastapi "uvicorn[standard]"

# README.md is required: pyproject declares it as the package readme.
COPY pyproject.toml README.md ./
COPY src ./src

# --no-deps keeps hyrax out. It is a base dependency of this package for training,
# but the serving path never imports it and doing so would cost a ~2 min startup
# and the whole pytorch-ignite/mlflow/chromadb stack (see README "Serving").
RUN pip install --no-deps .

# Non-root: the container only ever reads the bundle, which is mounted read-only.
RUN useradd --create-home --uid 10001 tempo
USER tempo

EXPOSE 8500

# start-period is generous: a cold torch import plus a checkpoint load is slow,
# and /health deliberately returns 503 until the bundle is in memory.
HEALTHCHECK --interval=15s --timeout=10s --start-period=120s --retries=5 \
    CMD python -c "import urllib.request as u,sys; sys.exit(0 if u.urlopen('http://localhost:8500/health').status==200 else 1)"

CMD ["tempo-hyrax-serve"]
