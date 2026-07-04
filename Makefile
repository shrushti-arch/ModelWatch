.PHONY: install train test lint api dashboard drift docker-up docker-down

install:
	pip install -e ".[dev]"

train:
	python -m modelwatch.ml.train

test:
	pytest -v

lint:
	ruff check src tests

api:
	uvicorn modelwatch.api.main:app --reload --port 8000

dashboard:
	streamlit run src/modelwatch/dashboard/app.py

drift:
	python -m modelwatch.jobs.drift_check

traffic:
	python scripts/generate_traffic.py --requests 300 --drift-after 150

docker-up:
	docker compose up --build

docker-down:
	docker compose down -v
