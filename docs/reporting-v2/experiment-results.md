# Kết quả thực nghiệm có truy xuất nguồn v2

**Cập nhật Phase E ngày 29/11/2026:** Development đã khóa và final holdout Jan–Sep 2023 đã qua verifier độc lập; [Phase E summary](../../results/goal04_e/summary/summary.json), [final lock](../../results/goal04_e/meta/final-lock.json) và [báo cáo](../research/goal04-phase-e.md) là bằng chứng đã được [Owner nghiệm thu](../../results/goal04_e/meta/owner-acceptance.json). Mục 7–11 bên dưới giữ ảnh chụp D5 ngày 28/11; kết quả Phase E hiện hành ở mục 12.

**Historical snapshot:** 28/11/2026, 20:30 ICT (UTC+07), HEAD `f01a05285c052157af51838d252cb6cc1244b789`; không là provenance của mọi run. Phase E source commit `f1eda2a5ec94728f918b36e1f6b44059d77ea2b8`, source ZIP SHA `80cb33ea…644f96dd`, per-job receipts ở [final lock](../../results/goal04_e/meta/final-lock.json). Owner acceptance được ghi riêng tại [bản ghi nghiệm thu](../../results/goal04_e/meta/owner-acceptance.json); không suy từ verifier.

`VERIFIED` dưới đây nghĩa verifier/manifest hiện có hỗ trợ phạm vi nói rõ, **không** đồng nghĩa Owner đã nghiệm thu. `RECORDED_PASS` là pass lịch sử chưa chạy lại trong audit tài liệu này. `[PENDING]`, `[MISSING]`, `[UNVERIFIED]`, `[INVALID]` là các trạng thái dữ liệu, không thay bằng 0. Audit này chỉ đọc báo cáo, raw nhỏ và manifests; không tái chạy experiments/verifier nặng. Xem [Context](project-context.md) cho phương pháp và [Claim Map](claim-evidence-map.md) cho luận điểm.

## 1. Inventory và provenance

| Experiment ID | Mục tiêu / workload | Protocol | Trạng thái / evidence |
| --- | --- | --- | --- |
| D02, temporal profile v2 | 32M rating/data profiling | Canonical/2020 cutoff | RECORDED_PASS: [profile](../research/temporal-profile-v2.md), [raw monthly](../../results/temporal_profile_v2/monthly.csv), [manifest](../../results/temporal_profile_v2/manifest.json) |
| D03–D06, Phase B/C3 | Full/Incremental, normalization, fixed projection correctness | Toy/100k; C3 real 5M | RECORDED_PASS toy/100k; C3 VERIFIED by [verification](../../results/goal04_c3/run_03/verification.json), [Phase B](../research/goal04-phase-b.md) |
| EXP-01 / D12/S06/S07 | Full vs Incremental cost, H≤2M | Historical RQ1 grid | RECORDED_PASS: [D12](../research/d12-exp01-results.md), [S06](../research/s06-exp01-audit.md), `results/raw/exp01_full_vs_incremental.csv`, `exp01_scale2m_d12.csv` |
| EXP-02 / D13 | Snapshot cadence R=1/5, 100k | Historical engineering | RECORDED_PASS: [D13](../research/d13-exp02-results.md), `results/raw/exp02_normalization.csv`, `exp02_summary.json` |
| GPU feasibility v2 | 5M/64d/3 layers T4 workload | Resource probe, không quality | RECORDED_PASS: [feasibility](../research/gpu-feasibility-v2.md), [cohort manifest](../../results/model_cohort_v2_manifest.json) |
| REC-01/S04 | Historical 1M training/test | Khác v2 | RECORDED_PASS: [S04](../research/s04-rec01-results.md), [evidence matrix E-023](../research/evidence-matrix.md) |
| C3/C4/C5/C6 | G0, một training trajectory, validation và chọn C0 | GOAL 04 Phase C | VERIFIED theo [C3](../../results/goal04_c3/run_03/verification.json), [C4](../../results/goal04_c4/run_04/verification.json), [C5](../../results/goal04_c5/run_02/verification.json), [C6](../../results/goal04_training/verification.json) |
| D4/D5 Phase D | P0/S1 refresh, development quality rep 1, serving cost reps 1–3 | Monthly 2021–2022 | PARTIAL VERIFIED theo [D4](../research/goal04-phase-d4.md), [D5](../research/goal04-phase-d5.md), [wave completion](../../results/goal04_d5/meta/job3-job6-job9-completion.json); Job 4/7 active tại snapshot |
| Phase E | 2023 Jan–Sep independent quality holdout và serving | Locked monthly protocol | VERIFIED: [9-month summary](../../results/goal04_e/summary/summary.json), [final lock](../../results/goal04_e/meta/final-lock.json), [report](../research/goal04-phase-e.md); [Owner accepted](../../results/goal04_e/meta/owner-acceptance.json) |
| Metadata/D09/S10/S11 | Enrichment, dashboard, feedback integration | Historical 100k/1M | RECORDED_PASS correctness/smoke [E-018/027–029](../research/evidence-matrix.md), không là v2 quality |
| Reproducibility/S12 | Frozen historical report/artifact checks | Historical | RECORDED_PASS [S12](../s12-reproducibility.md); v2 D5 chưa commit/push |

Run provenance **không dùng một SHA chung**: D12/D13 HEAD `123942550cf8192e5cc85f1c6f1432216ff39ab5` dirty; C4 training Git HEAD `1745739744f6f4aae0d97ddf83d03a7a80eacbb9`, source bundle SHA `4884205b49063cd12a9b277678f5d121161b33506cb323ffc7dc6be1f04c81a2`; C0 checkpoint SHA `2bf073f328551561bf21941ee9fa7f3d239080139922de348f86426862a25e66`, G0 manifest `0feaa2c521b0adb364fa78468a86f8a39fac979d630053fe0cb8aff39910ebdb`, mapping `996848022d92e20ef63b498cfedb38b97545fb006da4c00fef9ed35d40dc90f9`, C5 matrix `e88170c851dd1658fd31491a83eb11dcac8b6276e7e87cf4904928df5bceb138`. D5 source bundles/receipts/job verifier hashes nằm trong [D5 report](../research/goal04-phase-d5.md) và [ledger](../../results/goal04_d5/meta/forward-ledger-wave.json); các kết quả D5 hiện là local/uncommitted, Kaggle private. Cần đóng băng commit/source bundle/path của mỗi job khi phát hành snapshot cho BigData-report.

## 2. Môi trường và ranh giới đo

| Run | CPU/RAM/OS/Python/libs/GPU | Config/cache/measurement |
| --- | --- | --- |
| D12/D13 | Windows 10 build 26300, Intel64 Family 6 Model 183, RAM 16.780.570.624 bytes; Python 3.10.11, DuckDB 1.5.6; GPU không dùng | DuckDB 1 thread, `warm-cache-uncontrolled`; mỗi case warm-up và 5 measured reps EXP-01 hoặc 3 EXP-02; peak RSS sampled 5 ms, không phải absolute peak |
| Temporal profile | Python 3.10.11, DuckDB 1.5.6; CPU 2 threads, 1GB DuckDB limit | [Manifest](../../results/temporal_profile_v2/manifest.json); không là GPU run |
| C3 | Kaggle private, T4×2 **allocated nhưng không dùng GPU**, Python/libs/CPU/RAM chi tiết trong [C3 report](../research/goal04-phase-c3.md) | G0/projection export–reload; runner 379,03 s, RSS tree 1,922 GiB |
| C4/C5 | Kaggle T4; C4 train trên `cuda:0`, C5 validation chia T4×2 sau gate | seed 7, 64d/3 layers, batch 1024, LR .001; [C4 report](../research/goal04-phase-c4.md), [C5 report](../research/goal04-phase-c5-preparation.md) |
| D4/D5 | Kaggle private T4, D5 loader yêu cầu Python 3.13.16, Torch 2.11.0+cu130, CUDA 13.0, DuckDB 1.3.2; job resource records có CPU/RAM/disk và peak GPU | S1 inference `cuda:0`, FP32, 0 optimizer; user scoring tách offline/serving; không cộng subtimers lồng nhau; D5 accounts `khoakp`/`oanhlu` có quota riêng |

Exact machine/seed/cache/storage fields chưa hiện đầy đủ ở bảng này phải lấy từ từng run manifest, **không suy ra hardware giống nhau**. GPU allocated/reserved là telemetry bộ cấp phát, không phải GPU utilization. C5 validation và D5 development không ghép thành một chất lượng holdout.

## 3. Data profiling và correctness

`ratings.csv` có 32.000.204 rating events, 15.938.231 positive events (`>=4.0`) và cùng số unique positive pairs; timestamps từ 09/01/1995 11:46:44 đến 13/10/2023 02:29:07 UTC ([temporal profile](../research/temporal-profile-v2.md)). Base `<2020` có 27.364.974 ratings, 13.644.889 edges, 179.192 positive users/41.515 positive movies; replay có 4.635.230 ratings và 2.293.342 positive pairs. Fixed model G0 là 4.999.981 edges/49.587 users/40.666 movies; 268.965 replay pairs (11,73% của 2.293.342) thuộc warm catalog và chưa seen. Số `positive_events = unique_positive_pairs` là đo của dataset này, không phải logic graph bắt buộc. [Monthly raw](../../results/goal04_protocol/monthly.csv) có 46 windows; 24/24 development tháng đạt predeclared support ≥100 users/≥500 labels; Jan–Sep 2023 là 9 full holdout, October partial. Không cộng monthly distinct users để suy annual distinct. Các nhóm base-cold/omitted/seen/eligible được đếm theo **pair** theo thứ tự loại trừ ([protocol](../current/experiment-protocol.md)).

`D04/D05/D06` kiểm idempotency, transaction rollback, stable IDs, degree và normalization trên toy/100k; D12 correctness 72/72 core và 24/24 scale rows PASS; D13 8/8 common-boundary comparisons PASS, `max_abs_diff=0` trong run đó. Phase B 8 toy projection tests trong full regression 83 PASS; C3 real 5M G0 và monthly 14.882 new model edges snapshot/export–reload, normalized COO SQL/Python `max diff=0` ([C3 verifier](../../results/goal04_c3/run_03/verification.json)). Đây là phạm vi test theo từng commit/run, **không cộng các test counts** để tuyên bố một suite hiện hành. C5/D5 kiểm temporal boundary, shared users/labels/catalog/mask theo verifier; audit tài liệu này không tái tạo labels từ full canonical source. D13 hai lượt chẩn đoán chậm trước `-final` là `[INVALID]` cho bảng performance, giữ hồ sơ tại [D13](../research/d13-exp02-results.md). C5 v1 lỗi wrapper trước runner, 0/60 validation rows; C5 v2 mới hợp lệ ([progress](../current/progress-and-evidence.md)).

## 4. EXP-01: Full Rebuild so với Incremental

H là history canonical events, Δ là new events. Timer gồm update và export cùng `registry/edges/degrees`; prebuild H, ingest/split, correctness validation ngoài timer. Speedup = **median của 5 tỷ số ghép cặp Full wall / Incremental wall**, không tính từ throughput với mẫu số khác. Raw (`../../results/raw/exp01_full_vs_incremental.csv`, local evidence), scale raw (`../../results/raw/exp01_scale2m_d12.csv`, local evidence), [D12](../research/d12-exp01-results.md), [S06 verifier](../research/s06-exp01-audit.md).

| H events | Δ events | Full median s | Incremental median s | Paired speedup median | Incremental wins |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 100k | 1k | 0,0911 | 0,1624 | 0,559 | 0/5 |
| 100k | 10k | 0,0953 | 0,2024 | 0,471 | 0/5 |
| 500k | 1k | 0,1748 | 0,2219 | 0,779 | 0/5 |
| 500k | 10k | 0,1865 | 0,2602 | 0,702 | 0/5 |
| 1M | 1k | 0,2865 | 0,2970 | 0,965 | 0/5 |
| 1M | 10k | 0,2847 | 0,3366 | 0,841 | 0/5 |
| 2M* | 1k | 0,4908 | 0,4321 | 1,156 | 5/5 |
| 2M* | 10k | 0,4951 | 0,4941 | 0,999 | 2/5 |

`*` H=2M là **run/prefix/config riêng**, prebuild 8,133 s ngoài timer. Core grid có 72/72 rows PASS; scale 24/24 PASS. Full nhanh hơn ở toàn core ≤1M; Incremental chỉ thắng nhất quán 2M/1k trong mẫu này, 2M/10k gần hòa. Crossover quan sát giữa 1M và 2M/1k, không xác định ngưỡng và không suy 32M. CPU time, sampled RSS, app/OS I/O, export bytes, DB growth, throughput và min–max từng repetition có trong summary (`../../results/raw/exp01_summary_d12.csv`, local evidence) và scale summary (`../../results/raw/exp01_scale2m_summary_d12.csv`, local evidence); không rút speedup từ throughput do denominator khác. Cache OS không kiểm soát, một máy, n=5/case; prebuild/export có thể thay kết luận khi đổi workload/timer.

## 5. EXP-02: snapshot cadence

Prefix 100k, 10 batch ×10k, R=1 hoặc 5; warm-up +3 measured repetitions/method. Timer cộng canonical apply + normalize/materialize + export, không gồm snapshot v0, process setup hoặc validation. Raw (`../../results/raw/exp02_normalization.csv`, local evidence), summary (`../../results/raw/exp02_summary.json`, local evidence), [D13](../research/d13-exp02-results.md).

| Chỉ số | R=1 | R=5 |
| --- | ---: | ---: |
| Cumulative measured phases median s (min–max) | 5,283 (5,253–5,320) | 1,648 (1,625–1,724) |
| Canonical update / materialize / export median s | 1,035 / 2,717 / 1,519 | 0,822 / 0,508 / 0,298 |
| Snapshots sau v0; export bytes | 10; 3.270.467 | 2; 856.995 |
| Sampled peak RSS MiB | 128,37 | 104,01 |
| Max staleness | 0 batch / 0 events | 4 batches / 40.000 events |

R=1/R=5 ratio của medians = 3,206 **trong run này**. 80/80 raw rows và 8/8 comparisons v5/v10 PASS, coordinates equal, max abs diff 0. R=5 giữ v0 rỗng đến v5 nên availability trước refresh đầu tiên kém; không suy quality/serving latency từ tiết kiệm normalization. Canonical update subtimer khác dù dữ liệu như nhau nên không gán nhân quả riêng cho cadence. Không suy rộng scale.

## 6. Feasibility, training và C0

[GPU feasibility](../research/gpu-feasibility-v2.md) chọn 5M edges/90.253 nodes/64d/3 layers trên một T4 `cuda:0`; directed COO là 9.999.962 entries, theoretical 190,7 MiB tensor payload nhưng observed process RSS 3,42 GiB/GPU reserved 1.124 MiB trong probe. Forward/backward/500-step trajectory chứng minh khả thi tài nguyên, **không** chứng minh quality. Full base 13,64M edges và source 32M ratings không phải training graph. Local C preflight run_01 dừng do host RAM <2 GiB, số RSS launcher đánh `[INVALID]`; run_02 và C3 private Kaggle PASS ([progress](../current/progress-and-evidence.md)).

C4 v4 một seed 7, một trajectory 5.000 steps trên T4 `cuda:0`, optimizer elapsed 1.847,12 s; candidates 0/500/1500/3000/5000 strict reload PASS. C5 v2 dùng 12 tháng 2020, 60/60 candidate-window rows, fixed catalog, rolling mask, một G0 propagation/candidate (5 forwards), 0 optimizer, numerical sample gate PASS. Selection C6: macro-window NDCG cao nhất, tie Recall rồi step nhỏ nhất. [Raw matrix](../../results/goal04_c5/run_02/download/goal04_c5/validation-matrix.json), [selection](../../results/goal04_training/selection.json), [C6 report](../research/goal04-phase-c.md).

| Checkpoint step | Training loss | 2020 validation macro Recall@20 | 2020 validation macro NDCG@20 |
| ---: | ---: | ---: | ---: |
| 0 | — (chưa optimizer) | 0,000578651 | 0,000395025 |
| 500 | 0,076977 | 0,038282769 | 0,028192684 |
| **1500 (C0)** | 0,072429 | **0,038658790** | **0,028306432** |
| 3000 | 0,060620 | 0,038405946 | 0,028085449 |
| 5000 | 0,070978 | 0,038323185 | 0,028011263 |

C0 tham chiếu bytes C4 step 1500, 23.107.674 bytes, SHA trong mục 1; không train lại. Step 3000 có loss thấp hơn step 1500 nhưng validation NDCG thấp hơn: loss không là luật chọn. Chỉ một seed, chọn trên stale G0 có thể bias S0; 2020 không là independent holdout. REC-01 lịch sử trên 1M/403 warm users có LightGCN test Recall/NDCG@20 0,128000/0,085161, Popularity 0,128099/0,086897; baseline nhỉnh hơn, không trộn với C0 v2 ([S04](../research/s04-rec01-results.md)).

## 7. Refresh development và repetition management — snapshot 28/11

S0=C0+P0/G0 stale, S1=C0+updated graph propagation mỗi boundary, S2=Popularity; cùng catalog/mask/labels K=20. Offline quality chỉ rep 1; serving-like ranking tối đa 1.000 users dựa **90 ngày lịch sử trước boundary** ở cả 3 reps, scoring chạy riêng. D5 không có retraining/optimizer. Quality theo user rồi macro full windows; mỗi tháng là một window, không là independent training run. D4 tạo P0 một lần và S1 rep 1/b1; [D4 report](../research/goal04-phase-d4.md) ghi 2 forward, 0 optimizer, runner 995,389 s; serving S0/S1/S2 57,9/57,6/67,4 s cho b1. D5 Job 1 giữ b1 và có quality Jan–Jun 2021, Job 2 Jul–Dec 2021, Job 3 Jan–Jun 2022: **18/24 development quality windows verified**. Monthly raw/coverage/strategy metrics nằm tại [D5](../research/goal04-phase-d5.md) và từng job verification; không báo macro 24 tháng sớm.

| Repetition | Run/job ID và tháng | Workload | Môi trường/commit | Trạng thái tại snapshot; verification/artifact |
| --- | --- | --- | --- | --- |
| 1 | `d5-r1-j1/3` Jan–Jun 2021; `d5-r1-j2/1` Jul–Dec 2021; `d5-r1-j3/2` Jan–Jun 2022 | Quality + serving | Kaggle T4, C0 cùng SHA; D5 bundle riêng, working tree uncommitted | VERIFIED per-job [Job 1](../../results/goal04_d5/raw/rep-1/job-1-verification.json), [Job 2/5](../../results/goal04_d5/meta/job2-job5-verification.json), [Job 3](../../results/goal04_d5/meta/job3-verification.json); Owner review pending. `d5-r1-j4/2` Jul–Dec 2022 **RUNNING lúc 11:31 UTC**, `[PENDING]`; v1 cancelled, 0–6 physical attempts `[UNVERIFIED]` |
| 2 | `d5-r2-j1/1` Jan–Jun 2021; `d5-r2-j2/1` Jul–Dec 2021 | Serving cost only | Kaggle T4; same C0, fresh replay | VERIFIED [Job 5/6](../../results/goal04_d5/meta/job6-verification.json); `d5-r2-j3` v1–v6 cancelled/archived không có accepted output, 0–6 attempts/version `[UNVERIFIED]`; phiên mới **QUEUED lúc 11:24 UTC**, `[PENDING]` [restart](../../results/goal04_d5/meta/job7-restart-submission.json). Job 8 `[MISSING]` |
| 3 | `d5-r3-j1/1` Jan–Jun 2021 | Serving cost only | Kaggle `oanhlu` T4, private; C0 same SHA | VERIFIED [Job 9](../../results/goal04_d5/meta/job9-verification.json); Job 10 bị capacity reject/version 0, **chưa nộp**; Job 11/12 `[MISSING]` |

Số `37/100` trong [ledger](../../results/goal04_d5/meta/forward-ledger-wave.json) là accepted **scheduled** forwards (1 P0 +36 S1); 36 D5 và 27 Phase E slots còn lại tại snapshot, 0 optimizer. Physical attempts của Job 3 v1, Job 7 v1–v6, Job 4 v1 không xác định, ghi riêng; không gọi chúng là zero hoặc accepted. 36/72 serving repetition-boundaries verified; 18/24 quality development months verified. Phê duyệt thực thi Job 4/7 và approval kết quả khoa học là hai việc khác; không thấy Owner nghiệm thu tất cả kết quả D5. Trạng thái Kaggle sau timestamp `[UNVERIFIED]` vì audit này không đụng session sống.

**Số development mô tả, không là kết luận:** [Job 3 verifier](../../results/goal04_d5/meta/job3-verification.json) Jan–Jun 2022 mean 6 tháng Recall@20 S0/S1/S2 = 4,2209/4,2293/4,1872%; NDCG = 2,6396/2,6421/2,6421%; paired S1−S0 = +0,008352 điểm % Recall, +0,002440 điểm % NDCG. NDCG S1 thấp hơn S0 ở Jan/Feb 2022, bằng/gần bằng ở các tháng khác; không tuyên bố S1 luôn tốt hơn. Job 3/6/9 serving mean s/strategy/window lần lượt S0/S1/S2 = 62,66/62,59/72,21; 63,73/62,78/72,42; 65,41/64,64/75,12 trên **các tháng và jobs khác nhau**, không tính pooled paired speedup giữa chúng. Runner/log lower bound Job 3 = 8.844,95/8.859,20 s; Job 6 = 5.814,07/5.829,23 s; Job 9 = 5.487,24/5.501,79 s. Peak process-tree RSS tương ứng 4,61/4,53/4,63 GiB; GPU allocated 357,3/358,2/355,3 MiB, reserved 524/624/520 MiB. Subtimers có thể lồng nhau; sampled peaks không là tuyệt đối. [D5 report mục 20](../research/goal04-phase-d5.md) là nguồn đầy đủ từng window/phase/resource.

## 8. Statistics, diễn giải và gaps

EXP-01 n=5 paired repeats/case, dùng median paired ratio và min–max trong raw summary; EXP-02 n=3/method, median và range, không làm CI. C5 là 12 validation windows **cùng một training seed**; D5 đến snapshot là 18 quality windows của **một quality repetition**, chưa đủ primary macro 24 tháng và chưa có 2.000 user-cluster bootstrap. Không coi windows/user-windows là independent runs, không suy significance. Protocol định nghĩa secondary pooled user-window mean nhưng chưa báo như primary. Không trộn hardware/caches của D12, C4, D5 hoặc hai tài khoản Kaggle thành một sample. Dự toán execution D/E 30/32 giờ đã được Owner đổi thành mốc kế hoạch; không là stop cap ([amendment](../current/experiment-protocol.md)).

| Experiment | Observation → interpretation | Claim hỗ trợ / chưa hỗ trợ; giới hạn |
| --- | --- | --- |
| D02/C3 | Graph full pre-2020 lớn hơn 5M model projection; fixed cohort chỉ phủ 11,73% future pairs | Hỗ trợ mô tả workload/cold coverage; không chứng minh quality toàn MovieLens |
| D12 | Full thắng core ≤1M, Incremental thắng 2M/1k | R1-01/02 trong grid; không nói incremental luôn nhanh hơn hoặc crossover chính xác. Overhead transaction/export là giả thuyết từ code, chưa phân rã nhân quả |
| D13 | R=5 tiết kiệm materialization/export nhưng stale tối đa 4 batches, v0 rỗng trước v5 | R1-03 cost–freshness; quality/availability trade-off chỉ theo workload này |
| GPU/C4/C5 | 5M train khả thi, C0 step 1500 theo validation; step 3000 loss thấp hơn nhưng quality kém hơn | R2-01–04; feasibility không là quality; validation không là test |
| D4/D5 | Propagation với C0 cố định và quality 18/24 months; S1 không thắng nhất quán từng tháng | R2-06 partial; H1/H2/H3 chưa được kết luận; holdout, uncertainty, remaining jobs `[PENDING]` |

## 9. Danh mục bảng/hình cho Report/Paper

| ID / tiêu đề | Experiment / mục đích | Raw source → generator / output | Units, verification, caption và giới hạn |
| --- | --- | --- | --- |
| T-RQ1: Full vs Incremental | EXP-01, crossover | D12 raw (`../../results/raw/exp01_full_vs_incremental.csv`, local evidence), scale (`../../results/raw/exp01_scale2m_d12.csv`, local evidence) → `src/benchmarking/exp01_analysis.py` → bảng mục 4 | s, median n=5/paired ratio; S06 audit; caption nêu H=2M run riêng, prebuild ngoài timer |
| F-RQ1: Crossover | EXP-01 | cùng raw/script → [SVG](../report-assets/exp01_crossover.svg) | sampled grid, không nội suy ngưỡng; [S07](../research/s07-exp01-engineering-conclusions.md) |
| T-Cadence / F-Cadence | EXP-02, cost–staleness | raw (`../../results/raw/exp02_normalization.csv`, local evidence) → `src/benchmarking/exp02_analysis.py` → bảng mục 5, [SVG](../report-assets/exp02_cost_staleness.svg) | s, bytes, batches; 8/8 common comparisons; R=5 v0 rỗng trước v5 |
| T-C0 | C5/C6, checkpoint selection | [matrix](../../results/goal04_c5/run_02/download/goal04_c5/validation-matrix.json) → `scripts/finalize_goal04_c0.py` → bảng mục 6 | Recall/NDCG fractions, macro 12 validation months; C6 VERIFIED |
| T-D5-window / F-D5-cost | D5 partial development | [job verifiers](../../results/goal04_d5/meta/job3-job6-job9-completion.json), per-window raw tại `results/goal04_d5/raw/` → [D5](../research/goal04-phase-d5.md); **chưa có hình chính thức** | Chỉ các job verified, % quality và s serving tách riêng; phải giữ caption “partial development, one quality repetition”; không sinh/ghi đè asset lúc session chạy |

## 10. Phần chưa thể đưa vào kết luận chính — snapshot 28/11

[PENDING] Job 4 v2/Job 7 phiên mới và Job 10; các jobs D5 còn lại; macro 24 development months, paired cluster CI và sensitivity; Phase E 9-month independent holdout. [UNVERIFIED] live statuses sau thời điểm audit, physical forward attempts cancelled, full per-user recomputation từ canonical nguồn trong audit tài liệu; Owner approval cho kết quả D5. [INVALID] C preflight run_01 launcher RSS và C5 v1 validation; D13 diagnostic runs không dùng làm hiệu năng. Chúng vẫn được bảo toàn trong hồ sơ. Các phần Report về RQ2 final quality/uncertainty và Paper kết luận chiến lược tối ưu cần chờ; phương pháp, RQ1, profiling, feasibility, C0 validation và D5 descriptive partial có thể viết với nhãn đúng.

## 11. Reporting readiness và kiểm tra nhất quán

| Report/Paper section | Readiness | Có thể viết ngay / phần phải chờ | Claim/evidence và blocker |
| --- | --- | --- | --- |
| Đặt vấn đề, RQ, scope | READY | Tên Việt, RQ1/RQ2, graph/model freshness và giới hạn warm cohort | [Context](project-context.md), [scope](../current/scope-and-decisions.md); tên Anh chỉ là bản dịch đề xuất |
| Related background và kiến trúc | READY | Bipartite implicit graph, LightGCN/BPR, version contracts, Full/Incremental, S0/S1/S2 theo protocol | [Context](project-context.md), [architecture](../current/architecture.md); không mô tả fine-tuning là đã đo |
| Dataset, profiling, correctness | READY trong phạm vi ghi | 32M rating events, base/replay, fixed 5M model graph, D04–D06/Phase B/C3 tests | D-01/D-02/C-01; không suy full 32M model workload |
| RQ1 EXP-01 và cadence | READY cho historical measured grid | Bảng §4–5, negative cases, staleness/availability; hình có raw/script | R1-01–03; không suy 32M/crossover chính xác |
| Feasibility, training và C0 | READY cho feasibility/validation | 5M T4, C4 trajectory, C0 step 1500; ghi rõ validation 2020 | F-01/R2-01–04; không gọi C0 validation là test |
| RQ2 development | PARTIAL | D4/D5 18/24 quality windows và 36/72 serving boundaries chỉ mô tả; chờ Job 4/7/10, rest D5, macro/CI | R2-06–08/P-01; một quality repetition, Owner result approval pending |
| RQ2 final holdout, statistical conclusion | VERIFIED, Owner accepted | 9 full months, 27 quality/81 serving strategy-window; chỉ claim theo [Phase E §4–6](../research/goal04-phase-e.md), không tuyên bố strategy luôn thắng | [summary](../../results/goal04_e/summary/summary.json), [lock](../../results/goal04_e/meta/final-lock.json); October partial không vào primary |
| Reproducibility/limitations | PARTIAL | Historical manifests và per-run hashes có; D5 local/private chưa thành GitHub snapshot ổn định | X-01, [ledger](../../results/goal04_d5/meta/forward-ledger-wave.json); cần commit/push sau Owner approval nếu muốn BigData-report dùng GitHub |

Kiểm tra chéo ba tài liệu tại snapshot: tên Việt/RQ1–RQ2, cutoff `1577836800`, positive `>=4.0`, canonical vs fixed G0, 64d/3 layers/seed 7, C0 step 1500, S2 Popularity, train/validation/development/holdout boundaries, 1 quality +2 cost repetitions, 37 scheduled forwards, 18/24 và 36/72 đều cùng nghĩa. Claim Map không gọi partial D5 là final RQ2; Context không lấy số EXP-01/02 thay Results. Mâu thuẫn tài liệu nguồn còn thấy: [scope](../current/scope-and-decisions.md) vẫn nhắc fine-tuning/retraining của ý tưởng ban đầu, trong khi [protocol GOAL 04](../current/experiment-protocol.md) không cấp ngân sách và dùng S2 Popularity; [architecture](../current/architecture.md) và [research index](../research/README.md) chứa đoạn trạng thái D1–D5 cũ, phải đọc theo milestone/date, không coi câu “chưa có P0/D5” ở các đoạn lịch sử là trạng thái hiện hành. Không sửa các nguồn này trong nhiệm vụ documentation reporting vì chúng đang do session thực nghiệm sử dụng.

## 12. Phase E final holdout — trạng thái hiện hành 29/11

[Verifier job R1](../../results/goal04_e/meta/e-r1-j1-verification.json), [R2](../../results/goal04_e/meta/e-r2-j1-verification.json), [R3](../../results/goal04_e/meta/e-r3-j1-verification.json) và [tính lại nhãn/metric R1](../../results/goal04_e/meta/e-r1-j1-quality-verification.json) PASS. [Final summary](../../results/goal04_e/summary/summary.json) có 9 full windows, 27 quality strategy-window, 81 serving strategy-window, 18.207 per-user-strategy rows, 6.069 user-window, 2.436 distinct users. Tháng 10 partial chỉ có terminal replay, không có S1 refresh/quality. [Monthly quality](../../results/goal04_e/summary/monthly-quality.csv) và [coverage](../../results/goal04_e/summary/monthly-coverage.csv) giữ từng tháng; eligible users 593–806, labels 2.346–4.286/tháng, warm-pair coverage 5,59–8,93%.

| Split/strategy | Macro Recall@20 | Macro NDCG@20 |
| --- | ---: | ---: |
| Development S0 | 0,03973709 | 0,02570660 |
| Development S1 | 0,03987017 | 0,02575300 |
| Development S2 | 0,03999890 | 0,02585328 |
| Holdout S0 | 0,04194321 | 0,02524771 |
| Holdout S1 | 0,04238501 | 0,02538687 |
| Holdout S2 | 0,04251499 | 0,02568903 |

Hai split tính macro riêng; không pooled 24+9 tháng. Paired holdout [bootstrap](../../results/goal04_e/summary/bootstrap-confidence-intervals.json) theo raw user, 2.000/2.000 replicate hợp lệ, seed 7:

| Contrast | Δ Recall@20 [95% CI] | Δ NDCG@20 [95% CI] |
| --- | --- | --- |
| S1−S0 | +0,00044180 [0,00002554; 0,00099658] | +0,00013917 [0,00002926; 0,00027758] |
| S2−S0 | +0,00057179 [−0,00060013; 0,00165875] | +0,00044132 [0,00003974; 0,00087534] |
| S1−S2 | −0,00012998 [−0,00111965; 0,00093832] | −0,00030215 [−0,00070593; 0,00008987] |

S1−S0 dương nhỏ trong phân tích có điều kiện trên C0/seed cố định; S1−S2 và S2−S0 Recall CI cắt 0. Không điều chỉnh multiple comparisons và không đo temporal shock/training-seed variability. [Resource costs](../../results/goal04_e/summary/resource-costs.csv) ghi median serving-like ranking batch tối đa 1.000 user S0/S1/S2 = 63,00/62,45/72,22 giây; fully charged boundary-if-alone = 321,13/405,09/393,66 giây, S1 GPU propagation median 0,203 giây. Không gọi batch cost là single-request latency hoặc cộng timer shared ba lần. Ba runner v2 thành công cộng 30.573,64 giây execution, không phải calendar elapsed. [Forward ledger](../../results/goal04_e/meta/forward-ledger-final.json) có 73 D5 +27 Phase E accepted scheduled forwards, 0 optimizer; 3 Phase E v1 hủy vẫn có physical attempts chưa xác định. [Final lock](../../results/goal04_e/meta/final-lock.json) giữ nguyên trạng thái lịch sử; [Owner acceptance](../../results/goal04_e/meta/owner-acceptance.json) ghi nghiệm thu riêng. Xem [Phase E report](../research/goal04-phase-e.md) cho cả chín tháng, coverage, timer và giới hạn.

## 13. Trạng thái sau Owner acceptance

`GOAL04_COMPLETE`: development 24 tháng và holdout 9 tháng đã được chốt theo [Owner acceptance](../../results/goal04_e/meta/owner-acceptance.json), [final lock](../../results/goal04_e/meta/final-lock.json) và [D5 development lock](../../results/goal04_d5/meta/development-lock.json). Mục 7–11 là snapshot lịch sử ngày 28/11, không là trạng thái hiện hành. Bảng kết quả hiện hành ở mục 12; per-run source, receipts và [recovery guide](../current/artifact-recovery.md) dùng cho tái lập. Research experimentation hoàn tất; report, paper, slides và Streamlit v2 là công việc tiếp theo, chưa thực hiện trong GOAL 04.
