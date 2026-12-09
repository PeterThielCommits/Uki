PY ?= .venv/bin/python
SEED ?= 42

.PHONY: setup verify lint types test bench license-audit privacy

setup:  ## core + docs + dev extras into .venv (lab extras: add ,lab — needs torch)
	uv venv --allow-existing .venv
	uv pip install --python $(PY) -e '.[docs,dev]'

verify: lint types test privacy license-audit

lint:
	$(PY) -m ruff check src tests benchmarks

types:
	$(PY) -m mypy

test:
	$(PY) -m pytest --cov --cov-report=term-missing --cov-fail-under=80

privacy:
	$(PY) -m pytest tests/privacy -q -p no:cacheprovider

bench:  ## PYTHONHASHSEED must be set before the interpreter starts (uki.core.seeds)
	PYTHONHASHSEED=$(SEED) $(PY) -m uki.cli bench --suite all --device lab --seed $(SEED)

license-audit:
	$(PY) benchmarks/license_audit.py --out THIRD_PARTY.md
