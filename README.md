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

Run `make verify` (tests, coverage >= 80%, privacy suite, license audit) before committing.
