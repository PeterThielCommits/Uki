PY ?= .venv/bin/python
SEED ?= 42

.PHONY: verify lint types test bench license-audit privacy

verify: lint types test privacy license-audit

lint:
	$(PY) -m ruff check src tests benchmarks

types:
	$(PY) -m mypy

test:
	$(PY) -m pytest --cov --cov-report=term-missing --cov-fail-under=80

privacy:
	$(PY) -m pytest tests/privacy -q -p no:cacheprovider

bench:
	$(PY) -m uki.cli bench --suite all --device lab --seed $(SEED)

license-audit:
	$(PY) benchmarks/license_audit.py --out THIRD_PARTY.md
