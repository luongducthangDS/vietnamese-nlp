# Tasks

## Done (2026-11-10)
- [x] Classic models (TF-IDF + LR/SVM, CRF NER), PhoBERT topic, OOD evaluation
- [x] Report, API, tests (8 pass), Docker, public repo

## Next (top to bottom)
- [ ] PhoBERT NER on GPU via `notebooks/colab_phobert.ipynb`, then rerun the report
- [ ] Add product titles / banking text as an explicit "out of scope" class and re-measure OOD leak (product titles leak 26 %)
- [ ] Relabel the obvious label-noise errors listed in `docs/REPORT.md` and measure the effect
- [ ] CI workflow running the tests (none yet) (unverified: whether tests need downloaded models)
