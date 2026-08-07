FROM python:3.10-slim

WORKDIR /app

COPY pyproject.toml .
RUN pip install --no-cache-dir .

COPY . .

EXPOSE 8001
CMD ["uvicorn", "src.api.routes:app", "--host", "0.0.0.0", "--port", "8001"]
