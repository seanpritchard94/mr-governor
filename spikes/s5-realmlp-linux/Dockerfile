# Spike S5: GOVERNOR's RealMLP stack in a Linux container (throwaway).
FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

COPY requirements.txt /tmp/requirements.txt
RUN pip install --extra-index-url https://download.pytorch.org/whl/cpu -r /tmp/requirements.txt
# LightGBM's Linux wheel links the system libgomp; it only imports without it if torch loaded its
# own copy first.
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*

RUN useradd --create-home --uid 10001 spike
WORKDIR /spike
COPY --chown=spike:spike *.py /spike/
USER spike

CMD ["python", "-c", "import torch, pytabkit; print(torch.__version__, torch.get_num_threads())"]
