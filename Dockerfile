# TrustMAS app image. Ollama is NOT inside the container: it runs on the host
# (lighter on a CPU-only laptop) and the container reaches it via OLLAMA_URL.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HUB_DISABLE_SYMLINKS_WARNING=1 \
    OLLAMA_URL=http://host.docker.internal:11434

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src ./src
COPY scripts ./scripts
COPY tests ./tests

# Run as a non-root user: model-written code from the verifier runs in here too.
# .cache must belong to that user, or the dataset volume mounted there is read-only.
RUN useradd --create-home trustmas && mkdir -p results /home/trustmas/.cache \
    && chown trustmas results /home/trustmas/.cache
USER trustmas

CMD ["python", "-m", "pytest", "-q", "tests"]
