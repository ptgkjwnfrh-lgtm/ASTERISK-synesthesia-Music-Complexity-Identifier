# Stems worker (docs/STEMS_PLAN.md). CPU build; on a GPU machine install the
# CUDA build of torch instead. Needs SUPABASE_URL and SUPABASE_SECRET_KEY.
FROM python:3.13-slim
RUN apt-get update && apt-get install -y --no-install-recommends libsndfile1 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
COPY web ./web
COPY worker ./worker
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch torchaudio \
 && pip install --no-cache-dir . "demucs==4.1.0" fastapi
# fetch the model weights at build time, so a worker never downloads them mid-run
RUN python -c "from demucs.pretrained import get_model; get_model('htdemucs')"
CMD ["python", "worker/stems_worker.py"]
