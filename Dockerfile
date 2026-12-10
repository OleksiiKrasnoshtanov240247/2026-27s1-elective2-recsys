# Demo image: serves precomputed artefacts, no training and no torch inside.
# Build after `uv run python scripts/evaluate.py` has written models/:
#   docker build -t recsys-demo .
#   docker run -p 8501:8501 recsys-demo     -> http://localhost:8501
FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:0.13.9 /uv /usr/local/bin/uv
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy

COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-default-groups --no-install-project
COPY src src
RUN uv sync --frozen --no-default-groups

COPY app app
COPY data/raw/users.csv data/raw/videos.csv data/raw/interactions.csv data/raw/
COPY models models

EXPOSE 8501
CMD ["uv", "run", "--no-sync", "streamlit", "run", "app/app.py", "--server.port=8501", "--server.address=0.0.0.0", "--server.headless=true"]
