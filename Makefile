.PHONY: install lint test run-api run-dashboard docker-build

install:
	pip install -e .

lint:
	python3 -m ruff check src tests || true

test:
	pytest tests/ --cov=src

run-api:
	uvicorn src.api.routes:app --reload --port 8001

run-dashboard:
	streamlit run dashboards/streamlit_app.py

docker-build:
	docker build -t clinical-rag-platform:latest .
