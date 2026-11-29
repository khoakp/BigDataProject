# BigDataProject v2.0

Đề tài: **Thiết kế và đánh giá hệ thống cập nhật đồ thị tương tác tăng dần và chiến lược làm mới mô hình LightGCN trên dữ liệu MovieLens 32M.**

- **RQ1:** Điều kiện để Incremental Graph Update tương đương Full Rebuild nhưng có chi phí thấp hơn.
- **RQ2:** Đánh đổi giữa Stale Model (S0), Propagation-only (S1) và Popularity (S2) về chi phí và chất lượng. Fine-tuning/Retraining không thuộc protocol thực nghiệm đã duyệt.
- **Engineering study:** Chu kỳ tạo normalized graph snapshot ảnh hưởng thế nào đến chi phí và độ trễ dữ liệu.

Graph là cumulative historical-positive user–movie, ngưỡng `rating >= 4.0`. Project Owner đã chốt **01/01/2020 00:00 UTC** làm cutoff sau temporal profiling: toàn bộ history trước mốc này là base, phần sau là replay. MovieLens 32M là dataset chính; quy mô graph benchmark và LightGCN training được quyết định riêng. GOAL 04 đã hoàn tất nghiên cứu model freshness v2 trên fixed cohort; xem [Phase E và Owner acceptance](docs/research/goal04-phase-e.md). GOAL 05 MovieGraph v2 đã được Owner nghiệm thu UX demo-first; xem [hướng dẫn dùng](docs/current/moviegraph-v2-user-guide.md) và [báo cáo kỹ thuật](docs/research/goal05-streamlit-v2.md).

Luồng chính: MovieLens CSV → canonical events → Full Rebuild/Incremental Graph → normalized snapshot → LightGCN → temporal evaluation/inference → Research Dashboard.

## Tài liệu hiện hành

- [Phạm vi và quyết định v2](docs/current/scope-and-decisions.md)
- [Kiến trúc và version contract](docs/current/architecture.md)
- [Protocol thực nghiệm](docs/current/experiment-protocol.md)
- [Tiến độ và bằng chứng](docs/current/progress-and-evidence.md)
- [Khôi phục C0/G0 artifacts](docs/current/artifact-recovery.md)
- [MovieGraph v2: chạy app và khôi phục private artifacts](docs/current/moviegraph-v2-user-guide.md)
- [Reporting workspace v2](docs/reporting-v2/claim-evidence-map.md)
- [Architecture Walkthrough tiếng Việt](docs/current/architecture-walkthrough-vi.md)
- [Bảo trì tài liệu](docs/current/documentation-maintenance.md)
- [Chỉ mục nghiên cứu](docs/research/README.md)
- [Hồ sơ lưu trữ](docs/archive/README.md)
- [AGENTS.md](AGENTS.md) — quy tắc triển khai hiện hành.

Measured reports và protocol đã khóa nằm trong research index. Kế hoạch, milestone và thiết kế cũ nằm trong archive; chúng không điều khiển mục tiêu v2.

## Chạy pipeline nhỏ, có thể kiểm tra

Từ root repo, dùng venv có sẵn. Hai toy tests dưới đây tạo dữ liệu trong thư mục tạm và chạy luồng canonical events → Full Rebuild / Incremental replay → equivalence → normalized snapshot/export; chúng không ghi đè dataset hay artifact. Lệnh Full Rebuild sau đó là ví dụ riêng trên canonical 100k, cần chọn thư mục `--out` mới.

```powershell
..\venv\Scripts\python.exe -m unittest tests.test_exp01 tests.test_exp02 -v
..\venv\Scripts\python.exe -m unittest tests.test_rec01_train tests.test_rec01_inference -v
..\venv\Scripts\python.exe -m src.graph.full_builder --events data/processed/canonical_events/canonical_100000.parquet --out data/processed/v2_toy_full
..\venv\Scripts\python.exe -m unittest discover -s tests -v
```

For a fresh canonical prefix from `../ml-32m/ratings.csv`, run `python -m src.ingest.d02_profile --source ... --out <fresh-directory>` only after choosing a fresh output directory; it scans the full CSV. Existing graph benchmark commands are `python -m src.benchmarking.exp01 --help` and `python -m src.benchmarking.exp02 --help`; both require explicit resource planning before large runs. Fixed REC-01 training is `python -m src.models.rec01_train --help`; MovieGraph v2 runs with `python -m streamlit run src/app/streamlit_app.py`. The research dashboard works from tracked aggregates; recommendation and refresh need recovered private GOAL 04 artifacts as listed in the user guide.

The sealed REC-01 artifact at `data/processed/rec01_kaggle_runs/version_3/rec01_project/REC01-Kaggle-1M` is verified by checkpoint, graph, mapping and config contracts. Historical source-code hashes remain provenance. The app shows stale model recommendations when feedback advances the graph.
