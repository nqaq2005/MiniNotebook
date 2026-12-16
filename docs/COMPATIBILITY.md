# Compatibility matrix

Verified on 2026-12-16, Python 3.12.14, Linux. Suite: `pytest -m integration` (`tests/integration/test_lightrag_real.py`,
real LightRAG + deterministic fake LLM + `HashingEmbedder`, fully offline).

| `lightrag-hku` | `raganything` | Integration (6 tests) | Notes |
|---|---|---|---|
| 1.4.9.11 | 1.4.3 | 6 passed | Lowest supported (lower bound in `requirements.txt`) |
| 1.4.16 | 1.4.3 | 6 passed | Newest release allowed by `raganything` |
| 1.5.8 | not installed | 6 passed | Canary only: the text-only LightRAG path works on 1.5, but `raganything` (1.4.4 latest) requires `lightrag-hku<1.5`, so the project pins `<1.5` |

## Pin policy
- `lightrag-hku>=1.4.9,<1.5` and `raganything>=1.4.2,<1.5` (in `requirements.txt` and `pyproject.toml`).
- The `<1.5` cap comes from `raganything`, not from this project. Lift it once `raganything` supports `lightrag-hku>=1.5`;
  the CI canary job (`lightrag 1.5.8`, `continue-on-error`) will show whether the engine already works.
- LightRAG downloads its default `tiktoken` encoding on first use. Integration tests replace the tokenizer
  (`tests/integration/test_lightrag_real.py::_offline_lightrag_tokenizer`) so CI stays hermetic.

## Python
- Baseline 3.12 (CI, Docker, `pyright`). 3.13 runs as a non-blocking CI job (Colab currently uses 3.13).
- `mineru` (dependency of `raganything`) does not support 3.14, so integration tests cannot run there.

## Run locally
```bash
uv venv --python 3.12 .venv312
uv pip install --python .venv312/bin/python -r requirements.txt pytest ruff pyright
.venv312/bin/pytest -q -m integration     # real LightRAG
.venv312/bin/pytest -q -m "not integration"
```
