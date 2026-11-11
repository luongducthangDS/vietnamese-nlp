# Architecture

## Stack
Python 3.11 · underthesea (word segmentation) · scikit-learn (TF-IDF, LR, calibrated linear SVM) · sklearn-crfsuite (CRF NER) (unverified: package name) · transformers + PhoBERT-base-v2 · MLflow 2.19 (SQLAlchemy pinned 2.0.36) · FastAPI · pytest · Docker.

## Folders
```
vnlp/data.py      load UIT-VSFC, ViEcomNER, OOD set (banking sentences + product titles); NFC + lower-case + VSFC-style spacing; cached word segmentation
vnlp/classic.py   TF-IDF + LR / SVM (topic, sentiment), CRF NER
vnlp/phobert.py   PhoBERT topic fine-tune (word-segmented input), NER alignment by syllable
vnlp/train.py     trains everything → artifacts/ (phobert_topic/ 517 MB, gitignored)
vnlp/report.py    metrics, auto-route threshold for ≥95 % accuracy, OOD AUROC/leak, MLflow, docs/REPORT.md
vnlp/api.py       POST /classify, GET /monitoring, GET /health
notebooks/colab_phobert.ipynb   GPU run for PhoBERT NER (not run yet)
tests/test_core.py, tests/test_api.py
```

## Data flow
```
text → normalise → (segment for PhoBERT) → topic probs → max prob ≥ 0.885 ? route to team : human review
                                         → sentiment → priority
                                         → NER → fields
```
