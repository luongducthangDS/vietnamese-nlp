# Progress

## Status (2026-11-10)
Public at github.com/luongducthangDS/vietnamese-nlp.

- PhoBERT-base-v2 topic (3 epochs on CPU, ~3 h): test macro-F1 0.800 (val 0.813) vs TF-IDF 0.742–0.750.
- OOD AUROC 0.956; at threshold 0.885 it auto-routes 85.0 % at 95.1 % accuracy; OOD leak 8.8 % (banking 4 %, product titles 26 %).
- Sentiment: TF-IDF + LR accuracy 0.884, macro-F1 0.752 (neutral F1 0.43).
- Latency on idle CPU: PhoBERT 83 ms p50 / 109 ms p95; TF-IDF + LR 3.1 ms.
- Tests: 8 pass.

## Known weaknesses
- `others` class weak (F1 0.53, recall 0.46).
- Most confident PhoBERT "errors" are label noise in UIT-VSFC.
- PhoBERT NER not trained.

## 2026-12-11
- Added CI workflow (tests.yml). Locally the same command gives 4 passed; the workflow itself has not run on GitHub. test_api.py is excluded because it needs gitignored artifacts.
- Skipped TASKS items 2 and 3: PRD lists them as non-goals; item 1 needs a GPU.

## Next step
Top unchecked item in `TASKS.md`: PhoBERT NER on GPU.
