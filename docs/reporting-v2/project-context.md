# Bối cảnh dự án và phương pháp v2

**Cập nhật Phase E ngày 29/11/2026:** Development đã khóa, final holdout Jan–Sep 2023 có đủ 3 repetition và [summary](../../results/goal04_e/summary/summary.json) đã qua verifier; [final lock](../../results/goal04_e/meta/final-lock.json) đã được [Owner nghiệm thu](../../results/goal04_e/meta/owner-acceptance.json). [Báo cáo Phase E](../research/goal04-phase-e.md) ghi kết quả, coverage, cost và giới hạn. Các mô tả tiến độ ngày 28/11 bên dưới là snapshot lịch sử.

**Historical snapshot:** 28/11/2026, 20:25 ICT (UTC+07), HEAD `f01a05285c052157af51838d252cb6cc1244b789`; không là provenance chung cho mọi run. Trạng thái hiện hành lấy theo [Phase E report](../research/goal04-phase-e.md), source bundle SHA `80cb33ea…644f96dd` và final lock; GOAL 04 đã đóng; research experimentation hoàn tất.

## Đề tài, câu hỏi và phạm vi

Tên đề tài tiếng Việt chính thức: **Thiết kế và đánh giá hệ thống cập nhật đồ thị tương tác tăng dần và chiến lược làm mới mô hình LightGCN trên dữ liệu MovieLens 32M** ([README](../../README.md)). Bản dịch tiếng Anh đề xuất, **chưa thấy quyết định phê duyệt**: *Design and Evaluation of Incremental Interaction Graph Maintenance and LightGCN Model Refresh Strategies on MovieLens 32M*.

Hệ gợi ý (recommender system) dự đoán phim phù hợp từ phản hồi cộng tác (collaborative filtering). Dự án xử lý hai câu hỏi chính: **RQ1**, khi nào incremental graph update giữ exact logical equivalence với Full Rebuild và chi phí thấp hơn; **RQ2**, đánh đổi chi phí, độ mới và chất lượng giữa mô hình cũ (S0), chỉ lan truyền lại embedding (S1), và các chiến lược đối chứng. Snapshot cadence là nghiên cứu kỹ thuật hỗ trợ RQ1/RQ2, không là RQ thứ ba. [Scope đã duyệt](../current/scope-and-decisions.md) ban đầu nhắc fine-tuning/retraining; [protocol GOAL 04 mới hơn](../current/experiment-protocol.md) chỉ đo S0/S1/S2 Popularity, **không cấp ngân sách fine-tuning/retraining**. Đây là thay đổi phạm vi thực nghiệm, không được đổi S2 thành retraining khi viết báo cáo.

Giả thuyết RQ1: incremental tương đương logic tại cùng watermark, lợi thế chi phí phụ thuộc H, Δ và ranh giới đo. Giả thuyết RQ2 H1–H3 và phép bác bỏ nằm trong [protocol](../current/experiment-protocol.md); kết quả thực tế và giới hạn ở [Phase E report](../research/goal04-phase-e.md). Đóng góp đã có: canonicalization, Full/Incremental graph, normalized snapshots, cohort cố định, C0 checkpoint, S0/S1/S2 implementation, development lock và final holdout. Ngoài phạm vi hiện tại: online production serving, cold-node embedding và retraining/fine-tuning v2.

## Nền tảng phương pháp

MovieLens rating là phản hồi tường minh; dự án chuyển `rating >= 4.0` thành positive implicit feedback để dựng đồ thị hai phía user–movie (bipartite graph). Mỗi cặp chỉ có **một cạnh lịch sử** sau positive đầu tiên; rating thấp không xóa cạnh. Graph Neural Network (GNN) LightGCN học embedding từ lan truyền trên đồ thị. Bayesian Personalized Ranking (BPR) huấn luyện sao cho positive item có điểm cao hơn sampled negative. Incremental maintenance cập nhật state theo batch thay vì xây lại toàn history. Normalization làm trọng số cạnh phụ thuộc degree hai đầu; thêm một cạnh có thể đổi trọng số các cạnh cũ. Vì vậy canonical update và normalized model-ready snapshot là hai thời điểm khác nhau. Temporal evaluation chỉ dùng graph/history trước boundary và nhãn tương lai sau boundary để tránh leakage. Chi tiết cùng giới hạn trong [architecture](../current/architecture.md), [protocol](../current/experiment-protocol.md) và [Results](experiment-results.md).

## Dữ liệu và hợp đồng graph

Nguồn là `ratings.csv` (`userId,movieId,rating,timestamp`) và `movies.csv` (`movieId,title,genres`) của MovieLens 32M; metadata chỉ join **sau** ranking. [Temporal profile](../research/temporal-profile-v2.md) đo **32.000.204 rating events**, 15.938.231 positive events và 15.938.231 unique positive pairs trong bản dữ liệu này. Sự bằng nhau của hai count positive là quan sát dữ liệu, không phải giả định thuật toán. Base `< 2020-01-01 00:00:00 UTC` có 27.364.974 ratings và 13.644.889 edges; replay `>=` có 4.635.230 ratings. Base canonical graph 179.192 positive users + 41.515 positive movies; đây **không** phải workload train.

`src/ingest/d02_profile.py` sắp canonical events theo `(event_ts,user_raw_id,movie_raw_id,source_row_id)` và gán `event_id`; `src/ingest/canonical.py` kiểm schema, ID, domain và thứ tự trong DuckDB/Parquet. Canonical graph nhận mọi positive pair; fixed-cohort model projection chỉ giữ cặp có cả hai endpoint thuộc 49.587 users + 40.666 movies đã chọn từ base, đúng 4.999.981 base edges/90.253 nodes ([cohort manifest](../../results/model_cohort_v2_manifest.json)). Cohort chọn user theo recency/degree/ID trước cutoff; catalog 40.666 movies cố định. Projection không thêm embedding cho cold/omitted nodes. Tỷ lệ 268.965/2.293.342 future positive pairs evaluable (11,73%) là phân tích coverage trên replay, **không** là quality toàn dataset. Distinct users từng tháng không cộng thành distinct cả kỳ.

## Kiến trúc và vòng đời artifact

```mermaid
flowchart LR
  CSV[MovieLens CSV] --> CAN[Canonical Parquet]
  CAN --> FULL[Full reference]
  CAN --> INC[Incremental state / ledger]
  FULL --> EQ[Exact equivalence]
  INC --> EQ
  CAN --> PROJ[Fixed-cohort replay]
  PROJ --> SNAP[Immutable normalized snapshot G]
  SNAP --> TRAIN[LightGCN + BPR C0]
  TRAIN --> CACHE[P0 / S1 propagated embeddings]
  CACHE --> RANK[Top-20 evaluation / serving-like benchmark]
  RANK --> REPORT[Raw metrics / manifests / verifiers]
```

CPU giữ DuckDB replay, projection, normalization, Parquet và kiểm hash; GPU T4 thực hiện LightGCN propagation/training và dot-product ranking. `src/graph/full_builder.py` là reference; `incremental.py` quản lý NodeRegistry, EdgeState, DegreeState và batch ledger trong transaction. ID ổn định, duplicate positive không tăng degree; cùng batch/hash replay là idempotent, hash conflict bị từ chối, lỗi rollback. `equivalence.py` so registry/edges/degrees tại **cùng watermark**. `snapshot.py` xuất normalized COO bất biến và manifest; `model_replay.py` dùng namespace version projection riêng, tiến canonical watermark kể cả khi event ngoài cohort. Snapshot load kiểm mapping, version, boundary, source hash và normalization. [Bằng chứng correctness](../research/evidence-matrix.md) và [Phase B](../research/goal04-phase-b.md) giới hạn theo toy/scale đã chạy.

Với cạnh `(u,i)`, `A_norm[u,i] = 1/sqrt(d_u d_i)` (đối xứng). Eager R=1 tạo model snapshot mỗi batch; deferred R=5 giữ canonical mới hơn model graph giữa các lần materialize. Version `v` (canonical), `g` (model snapshot), `c` (checkpoint), `p` (propagated embeddings) và boundary phải được lưu riêng; embedding cache chỉ hợp lệ với đúng checkpoint, graph, mapping và môi trường. [EXP-02](../research/d13-exp02-results.md) đo cost/staleness ở 100k, không đo quality.

## Model và refresh

LightGCN có embedding gốc `E^(0)`, lan truyền `E^(l+1)=A_norm E^(l)` qua **3 lớp**, rồi trung bình `E=(E^(0)+E^(1)+E^(2)+E^(3))/4`; score là tích vô hướng user–movie. BPR tối ưu `-log sigmoid(s(u,i+)−s(u,i−))` với negative sampling từ catalog chưa positive trong graph train ([model](../../src/models/lightgcn.py), [training](../../src/models/training.py)). C0 v2 dùng 64 chiều, seed 7, batch 1024, Adam LR 0,001; một trajectory 5.000 optimizer steps, candidate checkpoints 0/500/1500/3000/5000. [Validation 2020](../research/goal04-phase-c.md) chọn step 1500 theo macro-window NDCG@20, tie theo Recall rồi step nhỏ nhất. Đây là **một seed**, năm checkpoints cùng trajectory; C0 checkpoint hash và số liệu ở [Results](experiment-results.md). REC-01 1M là protocol/artefact lịch sử riêng; Streamlit dashboard ở `src/app` minh họa graph feedback và stale checkpoint, không là production v2 refresh.

Theo protocol hiện hành, S0 giữ C0 và P0 trên G0 bất biến, 0 forward sau P0; S1 giữ **chính tham số C0**, dùng graph projection cập nhật `< b`, normalize và một forward inference/boundary, 0 optimizer; S2 là popularity của unique positive users/movie trong projection `< b`, 0 forward. Cả ba dùng cùng 40.666 movie catalog, eligible users, seen-positive mask, labels và tie theo raw movie ID; K=20. Propagation không phải retraining. `refresh_boundary.py`, `refresh_cache.py`, `refresh_strategies.py`, `refresh_results.py` và `goal04_development.py` hiện thực; D4/D5/E đã đo P0/S1, development và holdout ([D4](../research/goal04-phase-d4.md), [D5](../research/goal04-phase-d5.md), [E](../research/goal04-phase-e.md)). Cost gồm replay/snapshot, refresh, ranking và verification theo ranh giới riêng; offline quality dùng eligible users từ labels, serving-like dùng tối đa 1.000 user từ positive history 90 ngày trước boundary. Hai timers không trộn.

## Thời gian, evaluation và giới hạn

Train G0 `<2020`; validation 12 tháng 2020 chọn C0; development 24 tháng 2021–2022; final holdout **9 tháng đầy đủ 01–09/2023**; tháng 10/2023 partial chỉ mô tả. Tại đầu tháng `b`, replay events `< b`, freeze graph/mask, rồi mới chấm unique eligible positive pairs trong `[b,e)`. Seen positives `< b` bị mask; rating thấp không bị mask. Recall@20 và NDCG@20 lấy trung bình user đủ nhãn trong từng window, primary macro trung bình các full windows cùng split; pooled user-window là secondary. Bootstrap đã chạy 2.000 replicates seed 7, cluster raw user ID trên từng split riêng. Rep 1 quality + serving-like; reps 2–3 **serving-like cost only**, không là ba training seeds. [Protocol](../current/experiment-protocol.md) có gate, fairness và hai amendment Owner 28/11: 100 forward **theo lịch** (attempt phục hồi ghi riêng), 30/32 giờ là dự toán chứ không còn stop cap.

Threats: fixed warm cohort bỏ phần lớn future pairs; cohort/support đã được xem khi thiết kế nên holdout chỉ độc lập về quality; C0 được chọn trên stale G0 có thể ưu ái S0; một seed; cache/hardware/OS và concurrency khác giữa runs không tự gộp; GPU utilization chưa đo chuẩn; canceled versions có physical attempts chưa rõ. Trạng thái đo cụ thể và negative results ở [Results](experiment-results.md); luận điểm được phép dùng ở [Claim Map](claim-evidence-map.md).

## Tra cứu nguồn

| Topic | Source file | Documentation | Artifact/evidence |
| --- | --- | --- | --- |
| Canonical/data | `src/ingest/d02_profile.py`, `canonical.py`, `temporal_profile.py` | [Temporal profile](../research/temporal-profile-v2.md) | [monthly](../../results/temporal_profile_v2/monthly.csv), [manifest](../../results/temporal_profile_v2/manifest.json) |
| Full/Incremental/snapshot | `src/graph/full_builder.py`, `incremental.py`, `normalize.py`, `snapshot.py` | [Architecture](../current/architecture.md), [D12](../research/d12-exp01-results.md), [D13](../research/d13-exp02-results.md) | `results/raw/exp01*.csv`, `results/raw/exp02*.csv` |
| Fixed projection | `src/graph/model_replay.py`, `src/evaluation/model_cohort.py` | [Phase B](../research/goal04-phase-b.md) | [cohort](../../results/model_cohort_v2_manifest.json), [C3 verifier](../../results/goal04_c3/run_03/verification.json) |
| C0/validation | `src/models/lightgcn.py`, `training.py`, `c0.py`; `src/evaluation/c0_validation.py`, `checkpoint_selection.py` | [Phase C](../research/goal04-phase-c.md) | [selection](../../results/goal04_training/selection.json), [verification](../../results/goal04_training/verification.json) |
| Refresh/D5 | `src/evaluation/refresh_boundary.py`, `refresh_strategies.py`, `refresh_results.py`; `src/benchmarking/goal04_development.py` | [Protocol](../current/experiment-protocol.md), [D5](../research/goal04-phase-d5.md) | [development lock](../../results/goal04_d5/meta/development-lock.json), [final ledger D5](../../results/goal04_d5/meta/forward-ledger-development-final.json) |
| Final holdout/E | `scripts/verify_goal04_e_job.py`, `verify_goal04_e_quality.py`, `finalize_goal04_e.py`, `lock_goal04_e.py` | [Phase E report](../research/goal04-phase-e.md) | [summary](../../results/goal04_e/summary/summary.json), [final lock](../../results/goal04_e/meta/final-lock.json) |
| Dashboard/metadata | `src/app/streamlit_app.py`, `feedback.py`; `src/metadata/movie_lookup.py` | [Evidence matrix](../research/evidence-matrix.md) | REC-01 sealed artifact local/private |
