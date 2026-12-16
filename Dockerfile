FROM node:22.22.3-bookworm-slim AS frontend
WORKDIR /app
COPY package.json package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY index.html style.css vite.config.js ./
COPY src ./src
RUN npm run build

FROM python:3.11.15-slim-bookworm AS models
WORKDIR /app
COPY backend/model_artifacts.py backend/fetch_models.py ./backend/
COPY backend/models/ ./backend/models/
RUN python -m backend.fetch_models

FROM python:3.11.15-slim-bookworm AS runtime
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1 OMP_NUM_THREADS=1 TF_ENABLE_ONEDNN_OPTS=0 MALLOC_ARENA_MAX=2
COPY requirements.txt ./
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && pip install --no-cache-dir --only-binary=:all: -r requirements.txt \
    && pip check \
    && groupadd --system mindcare \
    && useradd --system --gid mindcare --no-create-home mindcare
COPY server.py gunicorn.conf.py ./
COPY backend/*.py ./backend/
COPY --from=models /app/backend/models ./backend/models
COPY --from=frontend /app/dist ./dist
USER mindcare
EXPOSE 10000
CMD ["gunicorn", "-c", "gunicorn.conf.py", "server:app"]
