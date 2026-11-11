# Rules

## Invariants (never remove)
- All text (train, test, OOD) is NFC-normalised, lower-cased and punctuation-spaced like VSFC, and banking paragraphs are split into 5–40-word sentences. Otherwise casing or length gives away OOD text and OOD numbers look better than they are.
- The auto-route threshold is chosen on validation for ≥95 % accuracy, then applied unchanged to test.
- PhoBERT input must be word-segmented (`underthesea.word_tokenize`, cached in `data.segment`). NER is aligned by tokenising word by word (PhoBERT has only a slow tokenizer, no `word_ids`).

## Conventions
- Use this folder's `.venv`; the shell's default `python` is DocuMindAI's venv.
- Keep `SQLAlchemy==2.0.36` pinned: 2.1.x breaks MLflow 2.19.
- Measure latency only on an idle CPU (it read 212 ms instead of 83 ms while CV training shared the CPU).
- Numbers in README come from `docs/REPORT.md` / artifacts.

## The AI must never
- Commit `artifacts/phobert_topic/` (517 MB).
- Push without the user's go-ahead.
