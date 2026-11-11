# PRD: Vietnamese feedback triage

## Problem
Vietnamese feedback must reach the team that handles it (topic → team), be prioritised (sentiment → priority), have key fields extracted (product, brand, phone, email via NER), and go to a person when the model is unsure or the text is outside the training domain.

## Users
- Support / operations staff receiving routed tickets; reviewers handling the "unsure" queue.
- Portfolio readers (AI Engineer roadmap, project 02). (unverified: audience inferred from AGENTS.md)

## Goals
1. Compare traditional ML (TF-IDF + LR/SVM, CRF) with PhoBERT fine-tuning on the same splits.
2. Auto-route only at ≥95 % accuracy; measure how much is auto-routed and how much OOD text leaks through.
3. API with monitoring, Docker, tests.

## Non-goals
- PhoBERT NER (needs a GPU; notebook prepared, not run).
- Cleaning UIT-VSFC label noise (identified, not fixed).
- A dedicated OOD detector or "out of scope" class (recommended, not built).
