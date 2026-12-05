PYTHON ?= python3
VENV ?= .venv
BIN := $(VENV)/bin

.PHONY: setup test lint format demo cases clean

setup:
	$(PYTHON) -m venv $(VENV)
	$(BIN)/python -m pip install --upgrade pip
	$(BIN)/python -m pip install -r requirements-dev.txt

test:
	$(BIN)/python -m pytest -q

lint:
	$(BIN)/ruff check .
	$(BIN)/black --check .

format:
	$(BIN)/ruff check --fix .
	$(BIN)/black .

demo:
	PYTHONPATH=src $(BIN)/python -m servicemate demo

cases:
	PYTHONPATH=src $(BIN)/python -m servicemate cases run

clean:
	rm -rf .pytest_cache .ruff_cache build dist src/*.egg-info
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
