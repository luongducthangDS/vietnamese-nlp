# Tasks

## Done (2026-11-10)
- [x] Classic models (TF-IDF + LR/SVM, CRF NER), PhoBERT topic, OOD evaluation
- [x] Report, API, tests (8 pass), Docker, public repo

## Next (top to bottom)
- [x] PhoBERT NER (2026-12-11) on CPU, ~50 min, with open `vinai/phobert-base` (v1) because base-v2 is gated (401): test micro-F1 0.560 vs CRF 0.501. Not yet in `docs/REPORT.md`: `report.py` needs the other gitignored preds. Re-run with base-v2 when access exists (`PHOBERT_NAME` unset).
- [ ] Add product titles / banking text as an explicit "out of scope" class and re-measure OOD leak (product titles leak 26 %)
- [ ] Relabel the obvious label-noise errors listed in `docs/REPORT.md` and measure the effect
- [x] CI workflow `.github/workflows/tests.yml` (2026-12-11): runs `pytest --ignore=tests/test_api.py`; test_core needs no models. Not yet run on GitHub (unverified there).

## Approved 2026-12-11 (user approved the night-run proposals, top to bottom)
- [x] (2026-12-12) Fix `vnlp.data.download()` for VSFC/bank parquet: use `resolve/refs%2Fconvert%2Fparquet/default/<split>/0000.parquet` (the `api/.../parquet` URL returns 400); add a test for the URL builder
- [x] (2026-12-12) PhoBERT NER results + per-entity F1 (both models) are in `docs/REPORT.md`. CRF preds regenerated (micro-F1 0.5013, identical to before); run `python -m vnlp.train crf-ner` then `python -m vnlp.report ner` (rewrites only the NER section; the full report still needs the gitignored topic preds)
- [x] (2026-12-12) Update `docs/PRD.md`: PhoBERT NER is done, no longer a non-goal (user approved 2026-12-11). The OOD class and relabel tasks stay non-goals
