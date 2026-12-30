FROM python:3.12-slim

WORKDIR /app

RUN pip install --no-cache-dir uv

COPY pyproject.toml uv.lock README.md ./
COPY src ./src
COPY data ./data
COPY eval/cp3_config.json eval/golden_set.json ./eval/

RUN uv sync --frozen --no-dev

EXPOSE 8000

CMD ["uv", "run", "uvicorn", "offer_web.app:app", "--host", "0.0.0.0", "--port", "8000"]
