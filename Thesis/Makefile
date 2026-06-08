# Common entry points for thesis-gs. See THESIS_SPEC.md §6.
# Usage: `make <target>`. Override the env name with `ENV=<name>`.

ENV ?= thesis-gs
PY  ?= python

.PHONY: help env install test lint fmt smoke solovev clean

help:  ## Show this help.
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-12s\033[0m %s\n", $$1, $$2}'

env:  ## Create the conda env from environment.yml.
	mamba env create -f environment.yml

install:  ## Editable install of the package + dev extras into the active env.
	$(PY) -m pip install -e ".[dev]"

test:  ## Run the test suite (gradient FD-tests are non-negotiable).
	$(PY) -m pytest

lint:  ## Lint with ruff.
	ruff check src tests experiments

fmt:  ## Auto-fix lint + format with ruff.
	ruff check --fix src tests experiments
	ruff format src tests experiments

smoke:  ## Phase-0 FreeGS smoke test (exp01).
	$(PY) experiments/exp01_freegs_smoke.py seed=0 out_dir=runs/smoke

solovev:  ## Phase-0 Solov'ev analytic validation (exp03) — Gate G0 (ii).
	$(PY) experiments/exp03_solovev_validation.py seed=0 out_dir=runs/solovev

clean:  ## Remove caches and __pycache__ (does NOT touch runs/ or data/).
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
	rm -rf .pytest_cache .ruff_cache
