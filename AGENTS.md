# vietnamese-nlp: agent notes

Project 02 in the AI Engineer portfolio roadmap: Vietnamese feedback triage (topic → team, sentiment → priority, NER, human review when unsure). Public at github.com/luongducthangDS/vietnamese-nlp.

Read first: [docs/RULES.md](docs/RULES.md) > [docs/PRD.md](docs/PRD.md) > [ARCHITECTURE](docs/ARCHITECTURE.md), [DESIGN](docs/DESIGN.md), [TASKS](docs/TASKS.md), [PROGRESS](docs/PROGRESS.md).

## State (2026-11-11)
- Done 2026-11-10: PhoBERT topic macro-F1 0.800 vs TF-IDF 0.750; OOD AUROC 0.956; 85 % auto-routed at 95.1 % accuracy. Details in `docs/PROGRESS.md`.
- 2026-12-11: PhoBERT NER done on CPU with open phobert-base v1 (micro-F1 0.560 vs CRF 0.501). Next: top unchecked item in `docs/TASKS.md`.
- 2026-12-12: PRD updated (NER no longer a non-goal); all approved TASKS items done. Open items (OOD class, relabel) are PRD non-goals.

## Gotchas
- Use `.venv` in this folder (the shell default `python` is DocuMindAI's venv).
- `SQLAlchemy==2.0.36` is pinned: 2.1.x breaks MLflow 2.19 (`FallbackAsyncAdaptedQueuePool`).
- MLflow metric names cannot contain `@` (report.py replaces it with `_at_`).
- `artifacts/phobert_topic/` (517 MB) is gitignored; retrain or copy it manually.
- `vinai/phobert-base-v2` is gated (401) for unauthenticated runs; set `PHOBERT_NAME=vinai/phobert-base` to use the open v1.
