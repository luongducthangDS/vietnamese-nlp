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
- PhoBERT NER (open v1) beats CRF on micro-F1 but loses on macro-F1 (0.429 vs 0.492): it scores 0 on rare types (POWER, BODY_PART, CONCENTRATION, support ≤7).

## 2026-12-11
- Added CI workflow (tests.yml). Locally the same command gives 4 passed; the workflow itself has not run on GitHub. test_api.py is excluded because it needs gitignored artifacts.
- Skipped TASKS items 2 and 3: PRD lists them as non-goals; item 1 needs a GPU.

- PhoBERT NER trained on CPU (8 epochs, ~6 min/epoch) with `vinai/phobert-base` v1, not v2 (v2 returns 401 gated). Span micro-F1 on ViEcomNER test 0.560 (seqeval, exact match) vs CRF 0.501; best val 0.569. Per-type and macro F1 now in REPORT.md (2026-12-12). Model in gitignored `artifacts/phobert_ner/`.
- `vnlp.data.download()` is broken for VSFC/bank parquet (HF `api/.../parquet` URL returns 400; `resolve/refs%2Fconvert%2Fparquet/default/<split>/0000.parquet` returns 200). NER jsonl URLs still work. Fixed 2026-12-12 via `parquet_url()` (HEAD on val/bank URLs gave 200; full download not re-run; test checks URL builder only).

## 2026-12-19 S0 demo (một phần)
- Thêm `GET /` (vnlp/static/index.html, tiếng Việt, 390 px), `/healthz`, `/benchmark` (đọc artifacts/results.json), 6 mẫu bấm-là-chạy; test_api 5 pass. Mở bằng Playwright ở 390 px: console 0 lỗi/cảnh báo, ảnh `docs/img/demo-390.png`.
- Dockerfile đọc `$PORT`, train TF-IDF + CRF lúc build từ dữ liệu HF mở (chưa ghim revision dữ liệu). Build xong (~4 phút, image 2,75 GB). Chạy `--memory=512m --memory-swap=512m --cpus=0.1`: `/healthz` 200, `/` 200, `/classify` 200 (mẫu cơ sở vật chất → facility 0,9918, auto); RAM đỉnh 176 MiB (memory.peak), ~146 MiB sau vài request, OOMKilled=false. Chỉ mới thử 5 request tuần tự, chưa tải song song.
- Huấn luyện lại classic trên máy (4 phút): classic_params.json đổi nhẹ so với bản cũ.
- Chưa làm: PhoBERT từng văn bản (artifacts/phobert_topic không có ở máy này; chỉ so số đo tổng hợp); deploy là việc của user.
- Lưu ý: CRF NER trong API nhận token thô, không chuẩn hoá như lúc huấn luyện nên span trên mẫu "Sony..." chất lượng kém (hành vi có sẵn, chưa sửa).

## Next step
PRD updated 2026-12-12 (NER removed from non-goals). All approved items are done. Remaining open items (OOD class, relabel) are PRD non-goals and need a user decision to change that.
