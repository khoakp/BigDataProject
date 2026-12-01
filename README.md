# BigDataProject v2.0 — MovieGraph v2

## 1. Giới thiệu đề tài

- **Tên đề tài:** Thiết kế và đánh giá hệ thống cập nhật đồ thị tương tác tăng dần và chiến lược làm mới mô hình LightGCN trên dữ liệu MovieLens 32M.
- **Sinh viên thực hiện:** Phan Khánh Khoa (MSSV: 23673611 — Lớp: DHKHDL19A)
- **Giảng viên hướng dẫn:** TS. Bùi Thanh Hùng
- **Học phần:** Nhập môn dữ liệu lớn
- **Repository chính thức:** https://github.com/khoakp/BigDataProject
- **Nhánh triển khai chính:** `develop/v2` (nhánh thực nghiệm bổ sung RQ1: `experiment/rq1-supplementary`, giữ tách riêng, không merge tự động)

## 2. Mục tiêu và câu hỏi nghiên cứu

Hệ thống giải quyết bài toán duy trì đồ thị tương tác người dùng–phim (cumulative historical-positive bipartite graph với ngưỡng `rating >= 4.0`) theo dòng sự kiện thời gian trên MovieLens 32M và đánh giá đánh đổi chi phí–chất lượng khi làm mới mô hình gợi ý LightGCN.

- **RQ1 (Incremental Graph Maintenance):** Trong điều kiện nào cập nhật đồ thị tăng dần (Incremental Graph Update) bảo toàn tương đương logic chính xác (`exact logical equivalence`) với Full Rebuild và đạt chi phí thấp hơn?
- **RQ2 (LightGCN Refresh Strategies):** Đánh đổi giữa chi phí tính toán và chất lượng gợi ý (Top-20 Recall/NDCG) giữa mô hình tĩnh (**S0** — Stale Model), chỉ lan truyền lại embedding trên đồ thị mới với tham số đóng băng (**S1** — Propagation-only) và đối chứng phổ biến (**S2** — Popularity) trên fixed cohort? *(Lưu ý: Fine-tuning/Retraining không nằm trong ngân sách và protocol thực nghiệm GOAL 04 đã duyệt.)*
- **Nghiên cứu kỹ thuật bổ trợ (EXP-02):** Ảnh hưởng của chu kỳ tạo ảnh chụp đồ thị chuẩn hóa (`normalized graph snapshot cadence`, $R=1$ so với $R=5$) đến chi phí vật thể hóa và độ trễ trạng thái (`staleness`).

## 3. Kiến trúc hệ thống

```text
MovieLens 32M CSV (ratings.csv, movies.csv)
  └──► Canonical Event Stream (DuckDB / Parquet, deterministic ordering)
         ├──► RQ1 Graph Maintenance: Full Rebuild vs. Incremental (NodeRegistry, EdgeState, DegreeState, Batch Ledger)
         │      └──► Exact Logical Equivalence Verifier (same watermark, 3-table export contract)
         └──► RQ2 Temporal Projection (cutoff 2020-01-01 00:00 UTC, fixed cohort: 49,587 users × 40,666 movies)
                └──► Immutable Normalized Graph Snapshot (A_norm[u,i] = 1 / sqrt(d_u * d_i))
                       └──► LightGCN (3 layers, 64-dim, BPR, C0 step 1500)
                              └──► Refresh Strategies (S0 / S1 / S2) & Temporal Evaluation (Val 2020, Dev 2021–2022, Holdout Jan–Sep 2023)
                                     └──► MovieGraph v2 Interactive Demo (Streamlit: Overview, Research Lab, Recommendations, Graph Explorer, Model Refresh)
```

Hợp đồng phiên bản tách riêng: `v` (canonical graph), `g` (normalized snapshot), `c` (checkpoint), `p` (propagated embeddings) và `boundary` (mốc thời gian UTC). Mọi hiện vật đều neo theo SHA-256 manifest và kiểm chứng fail-closed.

## 4. Công nghệ sử dụng

- **Ngôn ngữ & Runtime:** Python 3.10 (kiểm chứng trên `3.10.11`, Windows 10/11 và Kaggle Linux T4)
- **Xử lý dữ liệu & đồ thị:** DuckDB (`1.5.6`), PyArrow (`25.0.1`), Pandas (`2.3.3`), NumPy (`2.2.6`), định dạng Parquet
- **Mô hình đồ thị (LightGCN):** PyTorch (`2.8.0` CPU/CUDA local; `2.11.0+cu130` trên Kaggle T4)
- **Ứng dụng demo & trực quan hóa:** Streamlit (`>=1.54.0`, kiểm chứng `1.54.0` và `1.65.0`), Altair (`6.2.2`), psutil (`7.2.2`)

## 5. Cấu trúc repository (`develop/v2`)

```text
BigDataProject/
├── README.md                        # Tài liệu tổng quan dự án
├── .env.example                     # Biến môi trường tùy chọn ghi đè đường dẫn runtime
├── requirements-app.txt             # Dependency tối thiểu thêm cho Streamlit
├── requirements-local-repro.txt     # Dependency đầy đủ cho chạy local & kiểm chứng
├── .streamlit/config.toml           # Cấu hình giao diện MovieGraph v2
├── src/
│   ├── artifacts.py                 # Tiện ích SHA-256 và kiểm chứng manifest
│   ├── ingest/                      # Đọc MovieLens 32M, tạo canonical events, temporal profiling
│   ├── graph/                       # Full Rebuild, Incremental Maintenance, Equivalence, Normalization, Snapshots, Model Replay
│   ├── models/                      # LightGCN, BPR training, C0 loader, refresh cache, REC-01 lịch sử
│   ├── evaluation/                  # Fixed cohort, C0 validation/selection, S0/S1/S2 strategies, temporal & bootstrap evaluation
│   ├── benchmarking/                # EXP-01, EXP-02, GPU feasibility, GOAL 04 refresh benchmark
│   ├── metadata/                    # Join movie title/genres sau ranking (không ảnh hưởng điểm/thứ hạng)
│   └── app/                         # Ứng dụng MovieGraph v2 (Streamlit, sandbox feedback, S1 propagation)
├── scripts/                         # Runner thực nghiệm Kaggle/local, verifiers độc lập (C3/C4/C5/C6/D4/D5/E)
├── tests/                           # 42 module kiểm thử tự động (unittest)
├── docs/
│   ├── current/                     # Kiến trúc, protocol đã khóa, hướng dẫn dùng MovieGraph v2 & khôi phục artifacts
│   ├── research/                    # Báo cáo thực nghiệm chi tiết từng pha (D12/D13, Phase B–E, GOAL 05)
│   ├── reporting-v2/                # Bản đồ claim→evidence, bảng số liệu có truy xuất nguồn
│   └── report-assets/               # Biểu đồ SVG cho báo cáo
└── results/                         # Summary JSON/CSV, manifests, verifiers, locks và Owner acceptance đã kiểm chứng
```

> **Lưu ý về nhánh `experiment/rq1-supplementary`:** Mã nguồn và bằng chứng thực nghiệm RQ1 bổ sung **EXP-03** (GOAL 06-S: `src/benchmarking/exp03*.py`, `results/exp03/`, `docs/research/exp03-*.md`, commit bằng chứng `3efa305af501ef8f32656643d78ec6918c09d23d`, đã được Owner nghiệm thu `EXP03_COMPLETE`) được lưu tách riêng trên nhánh `experiment/rq1-supplementary` và đồng thời được đóng gói trong thư mục `evidence/RQ1_EXP03_supplementary/` của gói nộp bài Google Drive.

## 6. Thiết lập môi trường

```powershell
# 1. Tạo và kích hoạt môi trường ảo Python 3.10
py -3.10 -m venv venv
.\venv\Scripts\Activate.ps1

# 2. Cài đặt PyTorch trước (chọn CPU hoặc CUDA phù hợp với máy)
# CPU-only:
pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
# Hoặc CUDA 12.6 (nếu có NVIDIA GPU):
# pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu126

# 3. Cài các thư viện còn lại
pip install -r requirements-local-repro.txt
```

## 7. Chuẩn bị dữ liệu và sử dụng checkpoints có sẵn

GitHub chỉ lưu mã nguồn, tài liệu và các tệp kết quả/manifest dạng văn bản nhẹ. Các tệp dữ liệu lớn và nhị phân (MovieLens 32M CSV, Parquet canonical/snapshots, checkpoint `.pt`, embedding caches `P0`/`S1`) **không lưu trên GitHub** mà được phân phối đầy đủ trong **Google Drive Submission Package (`BigDataProject_Submission.zip`)**.

- **Dữ liệu gốc:** MovieLens 32M (`ratings.csv`, `movies.csv`, `links.csv`, `tags.csv`, `README.txt`, `checksums.txt`) đặt tại thư mục `../ml-32m/` liền kề thư mục `BigDataProject/` (hoặc trỏ qua biến môi trường `MOVIELENS_MOVIES_CSV`).
- **Checkpoints & hiện vật runtime bắt buộc cho MovieGraph v2** (không cần huấn luyện lại LightGCN):
  - `results/goal04_c4/run_04/goal04_c4/candidates/candidate_1500.pt` — Checkpoint **C0** (step 1500, SHA-256 `2bf073f3...25e66`)
  - `data/processed/goal04_d5_job9_input_dataset_v1/g0/base_snapshot/manifest.json` — **G0** base snapshot manifest (`0feaa2c5...0ebdb`)
  - `data/processed/goal04_d4_v5_review/goal04_d4/p0/{embeddings.pt,manifest.json}` — Base propagated embeddings **P0**
  - `data/processed/goal04_d4_v5_review/goal04_d4/s1/{embeddings.pt,manifest.json}` — **S1** cache tại mốc 01/01/2021 UTC
  - `data/processed/goal04_d4_v5_review/goal04_d4/snapshot/{manifest.json,nodes.parquet,edges.parquet,degrees.parquet,adjacency.parquet}` — Normalized snapshot **D4 v5** (`5,128,001` cạnh)
  - Chi tiết khôi phục và kiểm chứng checksum xem tại [docs/current/artifact-recovery.md](docs/current/artifact-recovery.md).

## 8. Khởi chạy MovieGraph v2

Từ thư mục gốc `BigDataProject/`:

```powershell
python -m streamlit run src/app/streamlit_app.py
```

Ứng dụng cung cấp 5 trang điều hướng thực tế trên cả 2 chế độ (**Research Mode** và **User Mode**):
1. **Overview** — Tổng quan dự án, trạng thái khóa nghiên cứu GOAL 04 và nút bắt đầu demo.
2. **Research Lab** — Biểu đồ và bảng số liệu đã khóa cho RQ1 (D12 grid) và RQ2 (Development 24 tháng & Holdout 9 tháng).
3. **Recommendations** — Chọn người dùng trong fixed cohort (49.587 users) và xem Top-20 gợi ý (S0/S1/S2).
4. **Graph Explorer** — Quan sát đồ thị cục bộ trước/sau phản hồi (`rating >= 4.0` thêm cạnh màu orchid).
5. **Model Refresh** — Workspace 4 bước: ghi nhận phản hồi sandbox, xem đồ thị cập nhật, chạy lan truyền S1 (CPU/GPU, 0 optimizer updates, giữ nguyên C0) và so sánh Top-20 trước/sau & giữa S0/S1/S2 trên cùng observed-positive mask.

Xem hướng dẫn chi tiết tại [docs/current/moviegraph-v2-user-guide.md](docs/current/moviegraph-v2-user-guide.md).

## 9. Quy trình kiểm chứng và tái lập thực nghiệm

```powershell
# Chạy kiểm thử đơn vị và kiểm chứng pipeline đồ thị / mô hình (tạo dữ liệu trong thư mục tạm, không ghi đè artifacts)
python -m unittest tests.test_exp01 tests.test_exp02 tests.test_goal05_app -v
python -m unittest discover -s tests -v

# Ví dụ Full Rebuild trên tập canonical 100k (khi có dữ liệu đã tiền xử lý)
python -m src.graph.full_builder --events data/processed/canonical_events/canonical_100000.parquet --out data/processed/v2_toy_full

# Kiểm chứng toàn vẹn checkpoint C0, G0 và các bảng kết quả đã khóa (khi có đủ hiện vật nhị phân)
python -m scripts.verify_kaggle_c3 --root results/goal04_c3/run_03/goal04_c3 --package results/goal04_c3/run_03 --output .tmp/c3_check.json
python -m scripts.verify_kaggle_c4 --root results/goal04_c4/run_04/goal04_c4 --package results/goal04_c4/run_04 --output .tmp/c4_check.json
python -m scripts.verify_kaggle_c5 --root results/goal04_c5/run_02/download/goal04_c5 --package data/processed/goal04_c5_retry_official_v4 --c4-root results/goal04_c4/run_04/goal04_c4 --output .tmp/c5_check.json
python -m scripts.finalize_goal04_c0 --verify --output results/goal04_training/selection.json
```

> Huấn luyện đầy đủ LightGCN C0 (5.000 steps) và chạy toàn bộ 24 tháng Development (D5) + 9 tháng Holdout (Phase E) yêu cầu GPU NVIDIA T4 (16 GB VRAM) và thời gian chạy nhiều giờ trên Kaggle; không cần chạy lại để kiểm chứng kết quả đã khóa hoặc chạy giao diện demo.

## 10. Tóm tắt kết quả và giới hạn nghiên cứu

- **RQ1 (Graph Maintenance — EXP-01 & EXP-03):**
  - **Tính đúng đắn:** Đạt 100% tương đương logic chính xác (`exact logical equivalence`) trên mọi mốc đã kiểm (EXP-01: 72/72 dòng core + 24/24 dòng scale 2M; EXP-03: 72/72 cặp core + 12/12 cặp P1 10M + 105/105 cặp tuần tự EXP-03C).
  - **Hiệu năng:** Incremental **không luôn nhanh hơn** Full Rebuild. Trong EXP-03A/B (cùng hợp đồng xuất 3 bảng `registry/edges/degrees`), Full Rebuild nhanh hơn ở **60/60 cặp core** ($H \le 5\text{M}$), trong khi Incremental nhanh hơn ở **10/10 cặp P1 tại $H=10\text{M}$** (median paired speedup `1.229x` tại $\Delta=1\text{k}$ và `1.155x` tại $\Delta=10\text{k}$). Ở $H=5\text{M}, \Delta=1\text{k}$, pha xử lý của Incremental nhanh hơn (`0.164s` vs `1.598s`), nhưng chi phí xuất 3 bảng và mở/đóng DuckDB chi phối thời gian toàn lượt (`3.345s` vs `3.262s`). Trong cập nhật tuần tự 20 lô tại $H=5\text{M}, \Delta=10\text{k}$ (EXP-03C), Incremental tiết kiệm khi đã có trạng thái (`47.932s` vs `68.358s`, `1.419x`), nhưng chưa hoàn vốn nếu tính cả chi phí khởi tạo (`125.500s` vs `71.651s`, `0.571x`).
  - **EXP-02 (Cadence):** $R=5$ giảm thời gian chuẩn hóa/xuất tích lũy `3.206x` (`1.648s` vs `5.283s`) nhưng tạo độ trễ tối đa 4 batches (40.000 events) và giữ snapshot rỗng trước v5.
- **RQ2 (LightGCN Refresh — GOAL 04, `GOAL04_COMPLETE`):**
  - C0 được chọn tại step `1500` (2020 validation macro Recall@20 `0.038659`, NDCG@20 `0.028306`; 1 training seed = 7; 0 optimizer updates trong toàn bộ pha refresh; 100 accepted scheduled research forwards).
  - **Development (24 tháng 2021–2022):** Macro Recall@20 S0/S1/S2 = `0.039737` / `0.039870` / `0.039999`; Macro NDCG@20 = `0.025707` / `0.025753` / `0.025853`.
  - **Final Holdout (9 tháng 01–09/2023):** Macro Recall@20 S0/S1/S2 = `0.041943` / `0.042385` / `0.042515`; Macro NDCG@20 = `0.025248` / `0.025387` / `0.025689`. Paired S1−S0 dương nhỏ (`ΔRecall +0.000442`, `ΔNDCG +0.000139`), còn khoảng tin cậy 95% của S1−S2 cắt 0 (bootstrap CI mức `RECORDED_PASS`, conditional trên C0/seed cố định). S1 **không luôn tốt hơn** S0 ở mọi tháng và **không vượt** S2 Popularity trên fixed warm cohort.
  - **Chi phí Holdout:** S1 GPU propagation median `0.203s`, nhưng chi phí toàn ranh giới (`fully_charged_if_alone`) là `405.09s` so với `321.13s` (S0) và `393.66s` (S2).
- **Giới hạn chính:** Đánh giá offline trên fixed warm cohort (`49,587` users / `40,666` movies, phủ `11.73%` future positive pairs), không sinh embedding cho cold-start user/item, chỉ dùng 1 training seed, đo RQ1 trên một máy Windows với cache OS không kiểm soát (chưa đo 20M/32M), và một số raw historical artifacts (byte mã nguồn runtime D12 dirty `e1a63d1a...`, per-user Kaggle raw outputs của Phase E) không còn tái tạo trực tiếp từ Git.

## 11. Phân phối hiện vật trong Submission Package

Bộ sản phẩm nộp riêng qua Google Drive (`BigDataProject_Submission.zip`) chứa đầy đủ:
- **Mã nguồn tinh gọn:** `BigDataProject/` (không `.git`, không cache, không secrets).
- **Dữ liệu gốc & đã tiền xử lý:** `ml-32m/` (MovieLens 32M đầy đủ kèm `README.txt` & `checksums.txt`), `BigDataProject/data/processed/canonical_events/`, `canonical_32000204.parquet`, fixed cohort 5M (`results/model_cohort_v2_final/edges_5000000/`).
- **Checkpoints & Snapshots:** C0 (`candidate_1500.pt`) và đầy đủ 5 checkpoints nghiên cứu (`0/500/1500/3000/5000`), G0 base/monthly snapshots (`results/goal04_c3/`), D4 v5 snapshot & P0/S1 embedding caches (`data/processed/goal04_d4_v5_review/`).
- **Bằng chứng nghiên cứu & Demo:** Toàn bộ summary/manifests/locks RQ1 & RQ2, bằng chứng bổ sung EXP-03 (`evidence/RQ1_EXP03_supplementary/`), bằng chứng demo F18 (`demo/F18/`), cùng các bảng đối chiếu `DATA_MANIFEST.csv`, `EVIDENCE_INDEX.md`, `SUBMISSION_MANIFEST.csv` và `SHA256SUMS.txt`.

## 12. Tài liệu kỹ thuật liên quan

- [Phạm vi và quyết định v2](docs/current/scope-and-decisions.md)
- [Kiến trúc và version contract](docs/current/architecture.md)
- [Protocol thực nghiệm GOAL 04](docs/current/experiment-protocol.md)
- [Báo cáo Phase E (Final Holdout)](docs/research/goal04-phase-e.md)
- [Báo cáo GOAL 05 (MovieGraph v2)](docs/research/goal05-streamlit-v2.md)
- [Bản đồ Claim → Evidence](docs/reporting-v2/claim-evidence-map.md)
- [Bảng kết quả thực nghiệm có truy xuất nguồn](docs/reporting-v2/experiment-results.md)
- [Khôi phục C0/G0 và Phase E artifacts](docs/current/artifact-recovery.md)
