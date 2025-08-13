# Self-Evolving Hierarchical Neural Network (ACT + arXiv Mining)

This project implements a self-evolving research loop:

- Mines recent AI papers from arXiv.
- Extracts concepts from titles/abstracts.
- Proposes architecture updates.
- Implements a hierarchical Transformer with Adaptive Computation Time (ACT).
- Evolves by updating config and exiting so Docker restarts it (restart: always).

The system is designed to avoid hardcoded values. All configuration comes from environment variables and the `state/config.yaml` file, exposed as module-level globals in `app/config.py`.

## Quick Start

1) Copy and edit environment

```bash
cp .env.example .env
# edit .env as needed
```

2) Prepare initial model/config state

```bash
# edit state/config.yaml as needed (no code changes required)
```

3) Build and run

```bash
docker compose up --build
```

The container will run one evolution cycle and exit cleanly. Docker (with `restart: always`) restarts it automatically, enabling continuous evolution.

Data/state is persisted via a bind mount `./state:/app/state`.

## Project Structure

- `app/`
  - `config.py` — All config/env + YAML surfaced as globals (no hardcoded values in code paths).
  - `arxiv_miner.py` — Fetch recent arXiv papers.
  - `concept_extractor.py` — Summarize and extract concepts.
  - `model/` — Hierarchical Transformer with ACT.
  - `evolution/` — Proposer and manager to apply architecture updates.
  - `training/` — Lightweight trainer stub to validate forward passes.
  - `utils/logger.py` — Structured logging.
  - `main.py` — Orchestrates one evolution cycle then exits for restart.
- `state/`
  - `config.yaml` — Single-source-of-truth for model/training hyperparameters.
  - `proposals/` — Proposed architecture updates (YAML).
  - `applied/` — Accepted proposals history.
  - `runs/` — Run metadata and logs.
- `docker/` — Dockerfile.
- `docker-compose.yml` — Restart policy and mounts.

## Environment Variables

See `.env.example` for a complete list. Key ones:

- `ARXIV_QUERY`
- `ARXIV_MAX_RESULTS`
- `SUMMARIZER_TYPE` (sumy|hf)
- `CONCEPTS_MAX_KEYWORDS`
- `EVOLVE_ALWAYS_ACCEPT`
- `HALTING_THRESHOLD`
- `STATE_DIR`

All are surfaced as globals in `app/config.py` and used across modules.

## Notes

- No values are hardcoded in code; they are read from env or `state/config.yaml` and held as globals in `app/config.py`.
- arXiv API has rate limits; be considerate.
- If using HF summarization, large models may download on first run.

## License

Apache-2.0
