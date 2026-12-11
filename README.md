# ML Hegemony

On-device nightly LoRA fine-tuning for Kazakh/Russian (Uki).

## Layout

```
docs/        Specification, ADRs and reports (docs/ml/)
src/uki/     The package: core, ingest, pii, dataset, rag, eval, runtime, companion, lab, synth
tests/       unit, property (hypothesis), integration, privacy
benchmarks/  Benchmark scripts; `uki bench --suite ...` writes reports/<run_id>/
reports/     Evidence per run: config, metrics, provenance (run_id = date-sha-config)
schemas/     JSON schemas for records and reports
configs/     Gate and governor criteria
```

Set up once with `make setup` (creates `.venv` with the core, docs and dev extras via `uv`; the lab extras are
`uv pip install --python .venv/bin/python -e '.[lab]'`). Run `make verify` (lint, mypy --strict, tests with
coverage >= 80%, privacy suite, license audit) before committing.

## Provenance

The history was migrated from an earlier repository. Commit SHAs and run ids quoted in `docs/` and `reports/`
refer to the original commits; [`docs/ml/SHA-MAP.tsv`](docs/ml/SHA-MAP.tsv) maps each one to its commit here.
