# Tasks

## Done (2026-11-10)
- [x] Classic models (TF-IDF + LR/SVM, CRF NER), PhoBERT topic, OOD evaluation
- [x] Report, API, tests (8 pass), Docker, public repo

## Next (top to bottom)
- [x] PhoBERT NER (2026-12-11) on CPU, ~50 min, with open `vinai/phobert-base` (v1) because base-v2 is gated (401): test micro-F1 0.560 vs CRF 0.501. Not yet in `docs/REPORT.md`: `report.py` needs the other gitignored preds. Re-run with base-v2 when access exists (`PHOBERT_NAME` unset).
- [ ] **S0 (một phần, 2026-12-19: UI + API + Dockerfile xong; đã đo RAM 512 MB bằng docker 19/12: đỉnh 176 MiB; còn so PhoBERT từng văn bản (cần artifacts/phobert_topic), deploy)** Sản phẩm dùng thử (user yêu cầu 19/12, ưu tiên trên mọi việc khác)** Ứng dụng phân tích văn bản tiếng Việt: dán văn bản (có mẫu), xem chủ đề + độ tin cậy, cờ ngoài phân phối và quyết định tự xử lý/chuyển người, thực thể NER tô màu trong văn bản; so PhoBERT với TF-IDF. Dùng lại API có sẵn. Yêu cầu chung: FastAPI + HTML/JS thuần (không Streamlit cho demo public), giao diện tiếng Việt, dùng được ở 390 px, chạy được không cần khoá API trả tiền (thiếu khoá thì chế độ demo dùng model/dữ liệu mở hoặc kết quả đã chạy, ghi rõ trên giao diện), có dữ liệu mẫu bấm là chạy, không lưu dữ liệu người dùng. Test API bằng TestClient; mở bằng Playwright, xem console, chụp ảnh vào `docs/img/`. Đích deploy: Render free (512 MB RAM, 0,1 CPU; user chọn 19/12, không Cloud Run/HF PRO). Model nặng không vừa thì bản demo chạy model nhỏ nhất vừa 512 MB (đo bằng `docker run --memory=512m`, ghi RAM vào README), phần còn lại dùng kết quả đã chạy sẵn cho dữ liệu mẫu và ghi rõ "kết quả chạy sẵn" trên giao diện. Model tải lúc build image, revision ghim. Dockerfile đọc biến `$PORT` để cùng image chạy được trên Render, Cloud Run, Koyeb, Railway; có `/healthz`. README: mục "Dùng thử" đặt link demo cloud ở đầu (để `TODO: link` tới khi deploy) và ảnh chụp; không hướng dẫn người dùng cuối chạy local. Khoá API (nếu có) chỉ đọc từ biến môi trường của nền tảng. Deploy thật, tạo tài khoản, push là việc user (hoặc phiên ban ngày được user cho phép) làm, không phải bộ chạy đêm.
- [ ] Add product titles / banking text as an explicit "out of scope" class and re-measure OOD leak (product titles leak 26 %)
- [ ] Relabel the obvious label-noise errors listed in `docs/REPORT.md` and measure the effect
- [x] CI workflow `.github/workflows/tests.yml` (2026-12-11): runs `pytest --ignore=tests/test_api.py`; test_core needs no models. Not yet run on GitHub (unverified there).

## Approved 2026-12-11 (user approved the night-run proposals, top to bottom)
- [x] (2026-12-12) Fix `vnlp.data.download()` for VSFC/bank parquet: use `resolve/refs%2Fconvert%2Fparquet/default/<split>/0000.parquet` (the `api/.../parquet` URL returns 400); add a test for the URL builder
- [x] (2026-12-12) PhoBERT NER results + per-entity F1 (both models) are in `docs/REPORT.md`. CRF preds regenerated (micro-F1 0.5013, identical to before); run `python -m vnlp.train crf-ner` then `python -m vnlp.report ner` (rewrites only the NER section; the full report still needs the gitignored topic preds)
- [x] (2026-12-12) Update `docs/PRD.md`: PhoBERT NER is done, no longer a non-goal (user approved 2026-12-11). The OOD class and relabel tasks stay non-goals
