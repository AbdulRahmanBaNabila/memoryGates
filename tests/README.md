# `tests/` — Test Suite

Unit and integration tests for all Memory Gates modules.

## Running Tests

```bash
conda activate memory-gates
pytest                          # run all tests with coverage
pytest tests/test_selector.py   # run a single module
pytest -v --tb=short            # verbose output
```

## Coverage

The `pyproject.toml` is configured to report coverage for `src/`.
A minimum coverage threshold can be enforced by adding `--cov-fail-under=80`
to the pytest call.

## Test Files

| File | Module Under Test |
|---|---|
| `test_selector.py` | `src/selector` |
| `test_utility.py` | `src/utility` |
| `test_training.py` | `src/training` |
| `test_inference.py` | `src/inference` |
| `test_evaluation.py` | `src/evaluation` |
| `test_loaders.py` | `data/loaders` |
