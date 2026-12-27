# Spike S5: GOVERNOR's RealMLP stack in a Linux container (throwaway).
# Python 3.14 is what ds-tools will run; build with --build-arg PYTHON_VERSION=3.13 for
# GOVERNOR's own Python.
ARG PYTHON_VERSION=3.14
FROM ghcr.io/astral-sh/uv:0.11.21 AS uv
FROM python:${PYTHON_VERSION}-slim-trixie

# uv does not compile bytecode by default. Without it, every spawned child recompiles what it
# imports: 2 to 3 s more per child on Python 3.14 (measured in this spike).
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_NO_CACHE=1 \
    UV_COMPILE_BYTECODE=1

# LightGBM's Linux wheel links the system libgomp (torch then shares that copy).
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*

COPY --from=uv /uv /usr/local/bin/uv
COPY requirements.txt /tmp/requirements.txt
RUN uv pip install --system --index-strategy unsafe-best-match \
        --extra-index-url https://download.pytorch.org/whl/cpu -r /tmp/requirements.txt

RUN useradd --create-home --uid 10001 spike
WORKDIR /spike
COPY --chown=spike:spike *.py *.sh /spike/
USER spike

CMD ["python", "-c", "import torch, pytabkit; print(torch.__version__, torch.get_num_threads())"]
