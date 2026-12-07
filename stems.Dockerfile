# ASTERISK's built-in stem splitter (docs/STEMS_PLAN.md), run as a Vercel
# Daemon (vercel.json "daemons.stems"). CPU build; on a GPU machine install the
# CUDA build of torch instead. Needs SUPABASE_URL and SUPABASE_SECRET_KEY.
#   docker build -f stems.Dockerfile -t asterisk-stems .
#   docker run --env-file .env.local asterisk-stems
FROM python:3.13-slim
RUN apt-get update && apt-get install -y --no-install-recommends libsndfile1 && rm -rf /var/lib/apt/lists/*
ENV PYTHONUNBUFFERED=1 NUMBA_CACHE_DIR=/tmp/numba_cache
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch torchaudio \
 && pip install --no-cache-dir . "demucs==4.1.0" fastapi
# fetch the model weights at build time, so a worker never downloads them mid-run
RUN python -c "from demucs.pretrained import get_model; get_model('htdemucs')"
COPY web ./web
COPY worker ./worker
CMD ["python", "worker/stems_worker.py"]
