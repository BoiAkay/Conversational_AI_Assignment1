PYTHON ?= python3
VENV ?= .venv
BIN := $(VENV)/bin
LOGDIR ?= logs
RUN ?= final_run_$(shell date -u +%Y%m%dT%H%M%S)
LOG ?= $(LOGDIR)/$(RUN).jsonl

.PHONY: setup test lint format demo cases final-run check-log report-numbers experiments probe clean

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

# all 43 cases with the scripted model: no network, no key
cases:
	PYTHONPATH=src $(BIN)/python -m servicemate cases run

# the final run: all 43 cases with the real model of .env, one new log and its sha256 manifest in logs/
final-run:
	PYTHONPATH=src $(BIN)/python -m servicemate cases run --live --log $(LOG) --manifest-dir $(LOGDIR)

# schema, personal details and manifest of a finished log: make check-log LOG=logs/final_run_X.jsonl
check-log:
	PYTHONPATH=src $(BIN)/python -m servicemate log check $(LOG)
	PYTHONPATH=src $(BIN)/python -m servicemate manifest verify $(LOGDIR)/MANIFEST.sha256

# every number of the report, from the log only: make report-numbers LOG=logs/final_run_X.jsonl
report-numbers:
	PYTHONPATH=src $(BIN)/python -m servicemate eval report --log $(LOG) --out results

# the experiments of Tasks 2, 3, 5 and 6 with the real model, each one a table (see docs/evaluation.md)
experiments:
	PYTHONPATH=src $(BIN)/python -m servicemate experiment compare --csv results/compare.csv
	PYTHONPATH=src $(BIN)/python -m servicemate experiment optimise --csv results/optimise.csv
	PYTHONPATH=src $(BIN)/python -m servicemate experiment verify --csv results/verify.csv
	PYTHONPATH=src $(BIN)/python -m servicemate experiment prompts --csv results/prompts.csv
	PYTHONPATH=src $(BIN)/python -m servicemate experiment generation --csv results/generation.csv
	PYTHONPATH=src $(BIN)/python -m servicemate experiment rungs --csv results/rungs.csv
	PYTHONPATH=src $(BIN)/python -m servicemate experiment recovery

# the understanding probe: zero-shot and few-shot, prompt v1 and v2, on the dev cases
probe:
	PYTHONPATH=src $(BIN)/python -m servicemate eval probe --dev --probe-log $(LOGDIR)/probe_$(RUN).jsonl

clean:
	rm -rf .pytest_cache .ruff_cache build dist src/*.egg-info
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
