FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

RUN groupadd --system urbanmind && useradd --system --gid urbanmind --create-home urbanmind

COPY pyproject.toml LICENSE README.md ./
COPY backend ./backend
COPY ml ./ml

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -e . && \
    mkdir -p /app/db /app/data /app/artifacts && \
    chown -R urbanmind:urbanmind /app

USER urbanmind

EXPOSE 8000

CMD ["sh", "-c", "alembic -c backend/alembic.ini upgrade head && uvicorn backend.app.main:app --host 0.0.0.0 --port 8000"]
