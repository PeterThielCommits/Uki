PY ?= .venv/bin/python
SEED ?= 42

.PHONY: setup verify lint types test bench license-audit privacy phone phone-test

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

phone-test:  ## the adb probe against the fake phone (tests/fakes/fake_adb.py): no device needed
	$(PY) -m pytest tests/unit/test_adb_probe.py tests/integration/test_adb_fake_phone.py -q -p no:cacheprovider

phone:  ## a real Android phone on USB (USB debugging on): hardware facts + idle trace into reports/
	$(PY) benchmarks/s5_adb_probe.py --minutes $(or $(MINUTES),10) --interval $(or $(INTERVAL),30)
