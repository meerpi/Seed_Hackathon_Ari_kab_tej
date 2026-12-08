FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy

COPY pyproject.toml uv.lock .python-version ./
RUN uv sync --frozen --no-dev --no-install-project

COPY src ./src
COPY eval ./eval
COPY README.md ./README.md
RUN uv sync --frozen --no-dev

EXPOSE 8000 8765

CMD ["sh", "-c", "exec uv run --no-sync coc serve --transport http --host 0.0.0.0 --port \"${PORT:-8000}\" ${COC_UI_PORT:+--ui-port \"$COC_UI_PORT\"} ${COC_UI_HOST:+--ui-host \"$COC_UI_HOST\"}"]
