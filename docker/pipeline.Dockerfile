# NBA EDGE AI data pipeline for a home computer (Docker Desktop). Same job as .github/workflows/pipeline.yml,
# run by scripts/pipeline_loop.py every NBA_EDGE_LOOP_MINUTES instead of by GitHub Actions.
# See docs/RUN_PIPELINE_ON_PC.md.
FROM python:3.13-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    NBA_EDGE_DATA_SOURCE=cdn \
    NBA_EDGE_SCHED_INTERVALS=monitor=150,status=150 \
    NBA_EDGE_NTFY_SERVER=https://ntf-ai.app \
    NBA_EDGE_LEAGUES=all \
    NBA_EDGE_LOOP_MINUTES=30

WORKDIR /app

COPY requirements-pipeline.txt .
RUN pip install --no-cache-dir -r requirements-pipeline.txt

COPY . .

CMD ["python", "scripts/pipeline_loop.py"]
