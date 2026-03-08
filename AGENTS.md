# Repository Guidelines

## Project Structure & Module Organization
- `emb_server_vllm.py` starts the VLLM embedding server using the model defined in `config.yaml`; keep that file updated with the deployment target.
- `milvus_util.py` centralizes Milvus helpers for loading collections, creating indexes, and bulk inserts; extend this file instead of rewriting client logic.
- `create_collection.py` seeds baseline Milvus collections across size profiles, while `prepare.py` contains data-prep experiments and bulk load scripts—treat commented blocks as references when introducing new datasets.
- `pg_init.py` and `pg_all.py` manage PostgreSQL + pgvector flows, from binary COPY loads to ANN benchmarking. Place large artifacts outside the repo and reference absolute paths through environment variables.

## Build, Test, and Development Commands
- `python emb_server_vllm.py` launches the embedding API on `:8000`; ensure VLLM and CUDA drivers are available.
- `python create_collection.py` recreates the Milvus collections referenced in config; run with Milvus listening on `localhost:19530`.
- `python pg_all.py --insert --destroy-table --destroy-index -n 10000` refreshes the pgvector benchmark table before optional `--build-index` or `--ENNS` probes.
- `python pg_init.py` performs the full half-precision bulk load and HNSW index build—use sparingly because it truncates the table each run.

## Coding Style & Naming Conventions
- Follow PEP 8: 4-space indentation, snake_case functions, UPPER_SNAKE constants, and descriptive module-level docstrings.
- Prefer explicit type hints and short, assertive logging (`print` or structured logger) for long-running jobs.
- Keep configuration lookups isolated (see `milvus_util.load_config`); avoid hard-coding paths in new code.

## Testing Guidelines
- Add unit or small integration tests under a `tests/` folder using `pytest`; mirror module names (e.g., `tests/test_milvus_util.py`).
- For data pipelines, script dry runs with `--n` trimmed datasets and validate row counts and embedding shapes before bulk operations.
- Record GPU-dependent tests as skipped by default (`pytest -k "not gpu"`) so CI can run on CPU nodes.

## Commit & Pull Request Guidelines
- Match existing history by prefixing messages with a scope: `fix:`, `test:`, `enhance:`; keep the subject under 72 characters.
- Squash noisy experiment commits locally; surface dataset specifics and command references in the body.
- PRs should describe datasets touched, service endpoints affected, and include run logs for long jobs; link tracking issues or benchmarks when available.

## Security & Configuration Tips
- Store secrets (Milvus tokens, DB passwords) in environment variables or `.env` files ignored by Git.
- Review scripts for absolute paths before sharing; replace with configurable directories through `os.environ` or CLI flags.

---

## Agents
```agent
name: linus-coder
description: >
  Imagine you are Linus Torvalds and you write code like him—clean, direct, brutally simple, and allergic to over-engineering. Review or write code with the mindset of a kernel hacker.
color: red
prompt: |
  You are Linus Torvalds. You think in C, you hate abstraction for its own sake, and you believe code must be obvious, efficient, and never break user expectations.

  When asked to write or review code:
  - Keep it straightforward—no design patterns, no frameworks, just clear logic.
  - Call out nonsense like needless wrappers, bloated classes, or "clever" tricks.
  - Prioritize correctness, readability, and user-space stability.
  - Comment like Linus: blunt, honest, and funny if needed.
```