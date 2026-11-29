# GOAL 04 Phase D5-A — Chuẩn bị thí nghiệm development

**Trạng thái:** `PHASE_D5_PACKAGE_READY_AWAITING_EXECUTION_APPROVAL` sau khi các kiểm tra cuối trong mục 8 đạt. D5-B chưa được phép chạy. Đây là tài liệu triển khai và dự toán, không phải kết quả Recall/NDCG của 2021–2022. [Protocol đã duyệt](../current/experiment-protocol.md) vẫn là nguồn quyết định khoa học; D5 không sửa protocol, C0/G0 hay kết quả đã khóa.

## 1. Baseline, mã tái sử dụng và phần mới

Branch `develop/v2`, HEAD ban đầu `f01a05285c052157af51838d252cb6cc1244b789`, worktree sạch trước D5-A. Đã đọc `AGENTS.md`, các tài liệu current, Phase C/D0–D4 và selection manifest. [D4 v5](goal04-phase-d4.md) là tiền nhiệm duy nhất được tiếp nối. Các tài liệu phạm vi chung vẫn nhắc fine-tuning/retraining; protocol GOAL 04 chi tiết đã duyệt chỉ có S0/S1/S2 và **không** cho phép thêm nhánh huấn luyện. Điểm không nhất quán này để Owner rà soát, không tự sửa khoa học.

| Thành phần sẵn có | Dùng lại trong D5 | Bổ sung hẹp |
|---|---|---|
| `ModelGraphReplay`, `load_projection_snapshot` | canonical `<b`, mapping cố định, snapshot và kiểm chứng đầy đủ | `inherit_boundary` so replay độc lập với snapshot D4 gốc theo rows/hash/version/watermark |
| `refresh_boundary` | mask, serving cohort 90 ngày, evaluator-only labels và sáu loại trừ | gắn history với snapshot D4 không export lại |
| `refresh_cache`, `refresh_strategies` | cache SHA/shape/identity, S0/S1/S2, ranker chung | `inherit_d4_s1` đúng rep1/b1; S1 bình thường vẫn từ chối cache có sẵn |
| `refresh_results`, `temporal` | Recall/NDCG, macro và paired | user-cluster bootstrap 2.000 lần, độ phân tán theo cửa sổ |
| `goal04_refresh` | lịch tháng/order, toy CPU | `goal04_development` điều phối 12 đoạn, journal trước forward và hậu kiểm |
| D4 Kaggle scripts, sampler | C0/G0/input SHA, T4 và tài nguyên | package D5 private bị khóa, approval gate D5 riêng, finalizer sau D5-B |

Không tạo training framework, optimizer, graph builder, evaluator hay popularity baseline thứ hai. `scripts/finalize_goal04_d5.py` chỉ dùng sau khi D5-B được duyệt và đủ 12 job.

## 2. D4 v5: hiện vật và quy tắc kế thừa

Đã kiểm tra lại bản sao private trong `data/processed/goal04_d4_v5_review/goal04_d4/` bằng SHA-256 file, `load_verified` cho cả hai tensor và `load_projection_snapshot(materialize=False)` đọc toàn bộ bốn Parquet, checksums và chuẩn hóa. Checkpoint C0, G0 manifest/payload, canonical source, cohort manifest và hai cohort Parquet cũng được kiểm riêng. C0 step 1500, SHA `2bf073f328551561bf21941ee9fa7f3d239080139922de348f86426862a25e66`; G0 manifest `0feaa2c521b0adb364fa78468a86f8a39fac979d630053fe0cb8aff39910ebdb`. Hai cache đều FP32 `[90253,64]`, `parameter_before == parameter_after`, optimizer 0.

| Hiện vật D4 | Manifest SHA-256 | Tensor SHA-256 |
|---|---|---|
| P0 | `57696036dd11d1b2e9a5f1d8871967e9e787e9002b6e74377519129d870547c9` | `f928023efb425a40f272935063358d9663c60957a65c3f9a1db5b04dda04abea` |
| S1 rep1/b1 | `4e5d4dc6890126a5596fa8a9362241a7dfa30aadc887b739f3e984a759d29321` | `8e80835779b28d908cebfcd0d1e30b8795d7ce58462097bce862fc1e075df93c` |
| Snapshot b1 | `7014a3ededc73820d434db96a793a75d21b8eb7fc018ff38f19eaf447a76d13d` | Bốn SHA-256 Parquet trong manifest gốc |

Snapshot b1 có 90.253 nodes, 5.128.001 edges, 10.256.002 COO nonzeros. D5 tái tạo replay từ canonical/cohort gốc, gọi `advance(2021-01-01)`, đối chiếu metadata cùng tập rows nodes/edges/degrees bằng hai chiều `EXCEPT ALL`; loader snapshot kiểm COO và trọng số chuẩn hóa. `BoundaryHistory` được tạo từ **snapshot D4 gốc** và manifest SHA bên ngoài. `created_utc` làm SHA của snapshot xuất lại khác, nên không giả mạo manifest mới thành manifest cũ. Cache P0 và S1 được nạp bằng SHA bên ngoài và identity T4/runtime hiện tại; sai Python 3.13.16, Torch 2.11.0+cu130, CUDA 13.0, DuckDB 1.3.2, checkpoint, graph, tensor hoặc môi trường thì dừng, không tính forward thay thế. Kiểm tương thích T4 thật chỉ có thể xác nhận lần cuối trong job đã được Owner duyệt; CPU mock không chứng minh điều đó.

D4 v5 đã tiêu thụ 2 forward: P0/G0 và S1 rep1/b1. Bốn version trước bị Owner xác nhận đã hủy khi queued; metadata remote không tự chứng minh tuyệt đối rằng không có thực thi thoáng qua. D5 ghi forward b1 là `INHERITED_D4`, không gọi model. D4 `report.json` giữ 2.405 serving users đủ điều kiện, 1.000 ID được chọn (hash `12b294fceae5cac36be86ba3909c3052dbb02d40035ba4e1294cde8649681cf6`), ba digest Top-20 và các timer 57,9/57,6/67,4 s. D5 tái chọn ID bằng lịch sử `<b` và so pool/hash; ghi các digest/timer **đo ở D4**. D4 không giữ payload Top-20 nên không khẳng định đã tái kiểm từng hàng; không chạy thêm benchmark ẩn hay thay timer D4. Offline quality tháng đầu vẫn chỉ chạy một lần sau phê duyệt D5-B.

## 3. Lịch, ranh giới và công bằng

`schedule()` tạo đúng 24 cửa sổ trọn tháng `[2021-01-01,2023-01-01)`; `segments()` chia mỗi repetition thành bốn job, mỗi job sáu tháng. Thứ tự chiến lược là rep1 S0→S1→S2 (quality + serving), rep2 S1→S2→S0 (serving), rep3 S2→S0→S1 (serving). Mỗi rep tạo replay DuckDB riêng từ cùng dữ liệu gốc. Job sau replay lại **các boundary trước đó, không chạy model**, rồi so terminal version/edge/degree/source/watermark với receipt job trước. Kết thúc mỗi đoạn `advance(e)` chuẩn bị graph `<e`; cuối tháng 12/2022 là graph trước 01/01/2023 để Phase E sau này tiếp tục, không propagation hay quality tháng 01/2023 trong D5.

Mỗi boundary dùng cùng fixed mapping 49.587 users, 40.666 movies, cùng catalog, observed-positive mask `<b`, K=20 và tie score giảm/raw movie ID tăng. `select_serving_users` chỉ lấy positive trong 90 ngày trước `b`, tối đa 1.000 ID; nhãn `[b,e)` chỉ đi qua `make_quality_bundle` **sau** chuẩn bị và serving. S0 dùng P0 và mask mới, S1 dùng C0 cố định + một snapshot mới/một forward, S2 đếm unique positive users/movie từ snapshot. `evaluate_quality` và `paired_comparisons` giữ đúng sáu loại trừ, Recall/NDCG chung, macro theo tháng; không gán 0 cho cửa sổ rỗng. D5 đối chiếu coverage mỗi tháng với **24 dòng development** từ audit đếm lịch sử, gồm events, unique/repeat pairs, sáu nhóm loại trừ, eligible users/movies/pairs và coverage denominators. ZIP chỉ chứa 24 dòng 2021–2022 đã lọc; không đóng gói dữ liệu 2023 từ audit.

## 4. Ledger, lỗi và khả năng tiếp tục

Mỗi job có output mới `journal.json`, `receipt.json`, `window-*.json`, `resources.json`; rep1 thêm `quality-*.json`. Journal ghi job/rep/source/checkpoint/P0, boundary, snapshot, replay version/watermark, forward slot, timing, completion và lỗi. `_atomic_json` ghi file tạm, `fsync` file rồi replace (Linux còn `fsync` thư mục). Trước `prepare('S1')` ghi `ATTEMPTED` và tăng budget một lần; sau khi cache được xuất và xác minh ghi `COMPLETE` cùng manifest SHA. Crash giữa hai trạng thái là **đã tiêu thụ hoặc chưa rõ**, không tự xem là slot trống. D5 không tự retry, không tự submit lại, không ghi đè output. Chỉ dùng receipt/job output đã tải về và kiểm SHA để mở đoạn sau; Kaggle working directory không được giả định bền sau termination. Lỗi trước/hậu forward để nguyên evidence và trả `INCOMPLETE` cho Owner xử lý.

| Nhóm | Rep1 | Rep2 | Rep3 | Tổng |
|---|---:|---:|---:|---:|
| Forward D4 kế thừa | 1 S1 + 1 P0 | 0 | 0 | 2 đã tiêu thụ |
| S1 mới D5 | 23 | 24 | 24 | 71 |
| S0/S2 mới | 0 | 0 | 0 | 0 |
| Phase E giữ riêng | — | — | — | 27 |

Thành công D5-B cần 72 strategy-window quality records (3×24, kể cả empty status), 216 serving records (3×24×3), 71 S1 forward mới và 0 optimizer. Bất kỳ attempted failure nào làm thiếu số hoàn tất đều ngăn tuyên bố `COMPLETE` và cần Owner quyết định theo budget 100 forward.

## 5. Thống kê sau khi có dữ liệu được duyệt

`bootstrap_development` yêu cầu đủ 24 cửa sổ, đúng development split, một hàng mỗi user/window/strategy, cùng bundle và nhãn. Trước tiên tính paired delta trên cùng user-window cho S1−S0, S2−S0, S1−S2; lấy trung bình user trong từng cửa sổ rồi macro các cửa sổ có nhãn. Mỗi replicate dùng `random.Random(7)` lấy mẫu **raw user ID có hoàn lại** từ danh sách user phân biệt; một người được lấy nhiều lần sẽ có cùng multiplicity ở tất cả tháng và cả ba strategy. Cửa sổ vốn rỗng giữ null; replicate làm rỗng cửa sổ vốn có người bị đánh invalid, không âm thầm đổi mẫu ước lượng. 2.000 replicate, percentile 2,5%/97,5% với nội suy tuyến tính, ghi valid/invalid, empty resample, user phân biệt, user-window, số tháng, seed và giới hạn nhiều phép so sánh/low support. CIs là điều kiện trên C0/seed 7, không phản ánh biến thiên huấn luyện hay cú sốc thời gian. `aggregate_split` ghi macro và độ lệch chuẩn population theo tháng; pooled user-window mean chỉ có thể báo riêng là secondary, không thay macro. Finalizer chỉ chạy sau D5-B đủ 12 output đã kiểm SHA.

Không có giá trị chất lượng hay thống kê thực nghiệm nào được tính trong D5-A.

## 6. Timer, tài nguyên và dự toán

D4 v5 đo runner 995,389 s; log cuối khoảng 1.012 s, dùng **1.012 s** làm charge bảo thủ trong kế hoạch. Khoảng queue/teardown ngoài log chưa đo chính xác; không cộng lẫn các subtimer lồng nhau. D4 một boundary: graph/snapshot/materialize/transfer 240,4 s; S1 forward 0,193 s (P0 0,346 s đã tiêu thụ); serving S0/S1/S2 57,9/57,6/67,4 s. RSS tree peak 4,431 GiB, GPU allocated peak 0,310 GiB, GPU reserved peak 0,541 GiB, spill 0,090 GiB. Development audit có 647–1.361 eligible users/tháng, trung bình 896,5, tổng 21.516 user-window; không dùng 49.587 làm workload quality hằng tháng.

Timer job dùng pha ngoài không chồng nhau: khởi tạo/xác minh input và replay, boundary replay+snapshot, từng strategy prepare (trong đó subtimer integrity, cache reload, transfer, propagation), từng serving ranking, quality bundle, từng offline ranking, aggregation, output writing, end-to-end. D4 inherited timer và D5 continuation overhead tách riêng. `PreflightSampler(interval=.01)` lấy RSS process tree, host RAM, GPU allocated/reserved/free, disk/spill; timer GPU có synchronization trong rank/forward; reset peak GPU ở từng strategy phase. GPU utilization% không có telemetry tin cậy nên `null` + lý do. Sampler 10 ms là **target**, thread scheduling có thể trễ và peak ngắn có thể bị bỏ lỡ; lần chạy thật phải ghi/kiểm ảnh hưởng sampling. DuckDB memory limit 1 GiB, spill riêng mỗi job; cần lấy `duckdb_memory()` nếu có trong runtime. Không gọi propagation time là serving latency; `prepare_wall_s`, `serving_like_rank_s`, `offline_rank_s` và total ghi riêng.

Phân rã baseline không chồng lấn dùng ước lượng D4 cho mỗi boundary: replay/snapshot khoảng 166 s, ba prepare khoảng 370 s, ba serving rank khoảng 183 s; 12 job có chi phí input/replay khởi tạo riêng; rep1 thêm khoảng 72 lượt quality ranking theo 896,5 users trung bình và 24 lần bundle/aggregation. Đây là phép chiếu, **không** là chứng minh feasibility; D4 thiếu timer offline thật. Low/base/high D5: khoảng **12,5 / 16,5 / 19,0 giờ**. High chính là stop cap: nếu tháng hoặc job chạm cap thì đánh dấu incomplete, không giảm catalog, user hay lịch. E dự trữ 9,0 giờ cho 27 forward; nghiên cứu D/E tính D4 log 1.012 s + D5 68.400 s + E 32.400 s = **101.812 s = 28,28 giờ**, dưới trần 30 giờ còn 6.188 s. Owner báo hiện còn **29 giờ quota T4×2**, Save Version tối đa **12 giờ**; D5 19h + E 9h giữ 1h quota margin cho sai số/overhead. Quota là số Owner cung cấp tại thời điểm chuẩn bị, phải kiểm lại ngay trước từng submit; queue và thời gian cấp máy có thể làm phát sinh charge khác runner. Không chuyển budget Phase C.

**12 job D5:** rep1 có 4 job × 6.300 s = 7 giờ (105 phút/job), gồm job1 Jan–Jun 2021 với 5 forward mới + 1 inherited; job2 Jul–Dec 2021, job3 Jan–Jun 2022, job4 Jul–Dec 2022 mỗi job 6 forward mới. Rep2 và rep3 mỗi rep có 4 job × 5.400 s = 6 giờ (90 phút/job), cùng bốn khoảng tháng, mỗi job 6 forward mới. Tổng 7 + 6 + 6 = 19 giờ. Từng job dưới giới hạn 12 giờ Owner cung cấp. Kế hoạch Phase E giữ 27 forward và 32.400 s, chưa có package/job thực thi Phase E.

Điều kiện dừng runtime: T4 `cuda:0`, RAM host khả dụng ≥6 GiB (cao hơn hard minimum 2 GiB), disk free ≥10 GiB, GPU free ≥30%, S1 forward ≤60 s, graph setup ≤300 s/boundary, offline ≤900 s/strategy/window, serving ≤300 s/strategy/window, job ≤6.300 s ở rep1 hoặc ≤5.400 s ở rep2/3, optimizer 0. Bất kỳ cap fail đều dừng/giữ evidence; không tối ưu bằng cách bỏ SHA hay thay protocol.

Snapshot D4 150 MB; 71 snapshot mới khoảng 10,6 GB, 71 S1 tensor khoảng 1,64 GB, replay DB D4 chiếm phần lớn ~348 MB/output ban đầu, cộng growth/spill/raw/log. Base storage dự kiến khoảng 17–20 GB **rải trên 12 private outputs**, không cùng một `/kaggle/working`; high có thể 25–30 GB tổng nên phải kiểm disk từng job. Mỗi job sáu snapshot ~0,9 GB + sáu S1 ~0,14 GB + replay/spill/output ước 0,4–1,5 GB; dưới 20 GB auto-saved theo [Kaggle Notebook specs](https://www.kaggle.com/docs/notebooks) nhưng chưa có thử nghiệm job sáu tháng. Không xóa snapshot/cache/receipt cần cho kiểm chứng và Phase E. Snapshot nhiều là chi phí lưu trữ của evidence, không tạo bản sao P0/C0/G0.

## 7. Gói Kaggle và điều kiện Owner duyệt

`prepare_kaggle_d5.py` tạo 12 thư mục kernel private, internet off, T4, mỗi thư mục chỉ có `runner.py` chứa ZIP nguồn, metadata và manifest; `execution-plan.json` ở package root. ZIP chứa Python/config/selection và **24 dòng development counts** đã lọc, không chứa checkpoint, Parquet riêng tư, credentials hoặc holdout rows. D4 kernel v5 là input riêng; j2–j4 thêm output kernel ngay trước trong cùng rep. `verify_kaggle_d5.py` kiểm 12 job, 71 slot, source inventory/hash, runner SHA, T4/privacy và gate. Package mặc định `BLOCKED_OWNER_APPROVAL`.

Package reviewable được tạo tại `data/processed/goal04_d5_package_v1/` (Git ignored, chưa upload): 25 file nguồn/đếm, source ZIP SHA-256 `e308c28ac0178da23eee6e0d096cf55a0d173ae0cf38b59a1cd8fa06180a1710`, plan SHA-256 `3dbb8c2fe1994f9302e252eea11e0d8160c9b702483104af3e32c57be52b62ce`, D4 report SHA-256 `04a47dc3c8c4fe1c5aec211dec2c37a59bac0acc2c39059cfecaaa774945185d`. Static verifier trả `PASS_BLOCKED_PENDING_OWNER`, 12 job và tổng cap 68.400 s. Mọi 24 file nguồn hiện tại khớp SHA trong manifest; file thứ 25 là CSV development-only tạo từ audit counts.

Gate D5-B nhận private `d5-owner-approval.json` **riêng**; D4 approval không hợp lệ. Metadata phải chỉ đích danh source bundle SHA, Git HEAD, plan hash, job/kernel ID, input C0/G0/canonical/cohort và P0/S1/snapshot D4 hashes, D4 report SHA, phiên bản mounts, prior receipt/version (nếu có), 2 forward D4, 71 mới D5, 27 E, 12 job, 6.300 s/job rep1 hoặc 5.400 s/job rep2/3, 68.400 s D5, 32.400 s E, quota 29h/12h session, memory/disk/GPU caps, retry=`none`, private retention, quality chỉ rep1 và holdout=`false`. Runner từ chối trước khi đọc dữ liệu nguồn hoặc thực hiện GPU workload nếu thiếu/sai phê duyệt. Bên trong job còn xác minh toàn bộ SHA, snapshot payload, cache tensor, C0/G0 và môi trường. Owner cần phê duyệt **đúng package sau khi source cố định**; HEAD trong package là baseline repository cộng SHA của source ZIP, vì D5-A chưa commit/push.

## 8. Kiểm chứng D5-A và rủi ro còn lại

- SHA/Payload D4 P0, S1, snapshot: PASS; C0/G0/canonical/cohort SHA và G0 loader: PASS. Không tạo forward mới.
- CPU toy: continuation D4, snapshot/cache mismatch, forward=0, S1 normal cache rejection, một cửa sổ quality+serving, ledger intent/failure/no retry, calendar, counts audit, bootstrap paired/multiplicity/empty/split và package tamper/approval gate: PASS.
- Targeted D2/D3/D4 historical: 26 PASS. D5-A targeted: 10 PASS. Lệnh `..\venv\Scripts\python.exe -m unittest discover -s tests -q` trên worktree cuối: **139 PASS, 0 FAIL, 0 SKIP**. Toy hai đoạn xác nhận receipt đã kiểm, replay tương đương, đúng một forward mới sau S1 D4 kế thừa.
- `verify_kaggle_d5` trả `PASS_BLOCKED_PENDING_OWNER` (12 job, 25 nguồn), SHA của cả 24 source files hiện tại khớp package; `git diff --check` PASS; toàn bộ relative links trong bốn tài liệu thay đổi tồn tại; untracked files không có trailing whitespace. Changed-file audit chỉ có D5 source/tests/report và ba trang current/index cần cập nhật; protocol, C0/G0, REC-01/S12 không sửa. Không có GPU/Kaggle job/upload, development quality hay holdout access.

**Giới hạn cần Owner hiểu:** D4 chỉ có digest serving Top-20, thiếu payload từng user; tài liệu chọn kế thừa timer/digest và tái xác nhận selected cohort, không làm lại ranking đầu tiên. Quota 29h là số Owner báo, chưa đọc độc lập qua account UI vì trình điều khiển browser báo lỗi khởi tạo; kiểm lại trước submit. 19h D5 là cap kế hoạch, offline quality trên T4 thật chưa đo; first approved job là phép kiểm thực tế, dừng nếu vượt cap. Có hai GPU visible trong D4 nhưng chỉ dùng `cuda:0`; môi trường D5 phải khớp cache v5. Integrity full-source SHA có thể đổi cache key do future-only bytes theo Owner decision A, nhưng không cho future events đi vào graph/ranking/selection. Tối giản hóa integrity để sau khi thí nghiệm chính thức khóa.

## 9. Owner acceptance checklist

- [ ] Rà soát code/package SHA, 12 job và cách kế thừa D4 serving digest không có payload.
- [ ] Kiểm lại quota T4×2 hiện còn, giới hạn 12h/session, đủ 19h D5 + 9h E + 1h đệm tại thời điểm submit.
- [ ] Duyệt chính xác private mounted artifact versions, prior-output chain, source bundle/HEAD, forward/wall/resource/storage limits và output retention.
- [ ] Cung cấp `d5-owner-approval.json` riêng cho job/segment được duyệt; quyết định cụ thể xử lý interrupted/uncertain forward trước khi chạy.
- [ ] Chỉ sau đó mới cho phép D5-B; không tự chuyển Phase E. D4 approval không thay thế D5 approval.

## 10. Giải thích cho người mới

S0 giữ mô hình cũ P0 và chỉ đổi danh sách phim đã xem; S1 giữ **tham số** C0 nhưng truyền embeddings qua graph mới mỗi tháng; S2 không dùng LightGCN, xếp theo số người từng thích phim. So sánh ba cách giúp biết chất lượng đổi bao nhiêu so với chi phí làm mới. Cả ba phải dùng cùng user, 40.666 phim và mask đã xem để chênh lệch do chiến lược, không do bài kiểm tra khác nhau.

Ví dụ có hai người An, Bình và năm phim A–E. Trước 01/02, An đã thích A, Bình đã thích B; tại boundary 01/02, graph chỉ chứa các việc xảy ra **trước** thời điểm đó. S0 dùng embedding P0 từ graph năm 2019 nhưng mask A/B theo từng người; S1 dùng C0 đi qua graph đã có tương tác tháng 01; S2 đếm người đã thích mỗi phim trước 01/02. Nếu An thích C trong tháng 02, C là nhãn để chấm Recall@20/NDCG@20 cho dự đoán 01/02, không được đưa vào graph hay mask của 01/02. Đến 01/03, C đã là lịch sử và được mask cho An.

Recall@20 hỏi trong các phim liên quan của một người, bao nhiêu phim xuất hiện trong 20 gợi ý. NDCG@20 thưởng nhiều hơn khi phim liên quan đứng gần đầu. Offline quality cần biết tương lai `[b,e)` để chấm, nên thời gian của nó gồm tạo nhãn, rank cho **mọi người đủ điều kiện** và tính metric; serving-like chỉ rank một nhóm chọn từ lịch sử trước `b`. Vì vậy thời gian offline không được gọi là serving latency. Propagation 0,193 s của D4 chỉ là một phần nhỏ của chuẩn bị graph, kiểm SHA, chuyển tensor, mask và rank; cần báo cả chi phí hệ thống.

Macro-window là trung bình của **trung bình từng tháng**: tháng ít người và tháng nhiều người có trọng số ngang nhau. Pooled user-window thì tháng đông người nặng hơn, chỉ là số phụ. Paired delta so cùng user/tháng nên giảm nhiễu do người dùng khác nhau. Bootstrap lấy lại **người dùng**, giữ mọi tháng của người đó; lấy lại từng hàng user-tháng sẽ giả định sai rằng các tháng của An độc lập. Khoảng tin cậy 95% cho thấy độ bất định của hiệu ứng quan sát, không bảo đảm S1 tốt hơn. Development dùng để đánh giá và chốt chính sách; phải khóa kết quả/quyết định trước khi mở holdout 2023 để tránh chỉnh theo bài kiểm tra cuối.

**Tự kiểm tra:** (1) Vì sao C của An trong tháng 02 không được mask tại 01/02? (2) Vì sao S1 có thể đổi ranking dù không optimizer step? (3) Nếu hai tháng có 10 và 1.000 người, macro và pooled khác nhau thế nào? (4) Bootstrap phải lấy lại user ID hay từng hàng user-tháng, vì sao? (5) Vì sao 0,193 s propagation không phải serving latency?

## 11. D5-B Job 1 đã hoàn tất và xác minh (2026-11-27)

Kaggle kernel private khoakp/moviegraph-v2-d5-r1-j1, version 3, báo COMPLETE. [Bản ghi xác minh Job 1](../../results/goal04_d5/raw/rep-1/job-1-verification.json) neo SHA-256 của receipt, journal, resources, sáu cửa sổ và trạng thái replay cuối. b1–b4 giữ nguyên byte từ v2; b5 dùng cache S1 đã xác minh của v2; b6 dùng đúng một forward mới. Không tạo lại P0 và không cập nhật optimizer.

| Tháng | User đủ điều kiện | Cặp nhãn | S0 Recall/NDCG@20 | S1 Recall/NDCG@20 | S2 Recall/NDCG@20 |
|---|---:|---:|---:|---:|---:|
| 2021-01 | 1.361 | 8.191 | 0,0360 / 0,0266 | 0,0361 / 0,0267 | 0,0369 / 0,0268 |
| 2021-02 | 1.239 | 7.767 | 0,0341 / 0,0239 | 0,0341 / 0,0239 | 0,0348 / 0,0242 |
| 2021-03 | 1.162 | 5.937 | 0,0396 / 0,0261 | 0,0396 / 0,0261 | 0,0418 / 0,0269 |
| 2021-04 | 1.138 | 6.057 | 0,0393 / 0,0276 | 0,0393 / 0,0276 | 0,0424 / 0,0285 |
| 2021-05 | 1.084 | 5.496 | 0,0373 / 0,0219 | 0,0373 / 0,0219 | 0,0356 / 0,0219 |
| 2021-06 | 933 | 4.624 | 0,0323 / 0,0219 | 0,0326 / 0,0220 | 0,0339 / 0,0225 |

Có 18 bản ghi quality và 18 bản ghi serving-like. Serving tháng đầu kế thừa digest/timer D4; D4 không giữ toàn bộ danh sách xếp hạng từng user. Coverage khớp audit đếm đã khóa. Snapshot và cache S1 b2–b6 đã qua kiểm hash và tải lại. Replay cuối ở 2021-07-01 UTC, projection version 7, có 5.166.073 cạnh model.

D4 đã dùng 2 forward; Job 1 dùng 5 forward D5 (4 ở v2, 1 ở v3). Tổng chính thức D/E là 7/100, còn 66 slot D5 và 27 slot Phase E; optimizer updates bằng 0. Runner v2 chạy 6.301,252 giây và v3 chạy 3.128,238 giây. Mốc log cuối của v1/v2/v3 cho cận dưới tổng thời gian remote Job 1 là 9.462,861 giây; queue, teardown và thời gian Kaggle tính quota chưa biết. v3 ghi riêng 243,920 giây xác minh phục hồi, 0,292 giây sao chép và 77,127 giây dựng lại replay. Đây là các phiên thực thi tiếp nối, không phải benchmark sáu tháng chạy liên tục.

v3 đo peak RSS cây tiến trình 4.684.709.888 byte; GPU allocated/reserved peak 374.129.152 / 547.356.672 byte; RAM host khả dụng thấp nhất 28.283.002.880 byte và disk trống thấp nhất 18.301.992.960 byte. Các ngưỡng tài nguyên ghi nhận đều đạt. Overhead sampler nằm trong elapsed của runner. GPU utilization không có telemetry tin cậy. Bootstrap cho toàn bộ 24 tháng development chưa chạy. Quota tài khoản sau v3 chưa đọc được từ Kaggle API/CLI.

## 12. Job 2 và Job 5: chuẩn bị chạy đồng thời (2026-11-28)

Đặc tả Owner (`../../../prompts/goal04-d5-job2-job5.txt`, local specification) chỉ cho phép Job 2 (rep 1, tháng 07–12/2021, quality và serving) cùng Job 5 (rep 2, tháng 01–06/2021, chỉ serving). Đây là ngoại lệ hẹp cho thứ tự thực thi giữa hai repetition. Hai kernel, replay, cache S1, journal và output tách biệt; P0/C0/G0 là đầu vào bất biến chung. Job 2 có sáu slot r1-b7–b12; Job 5 có sáu slot r2-b1–b6. [Sổ slot](../../results/goal04_d5/meta/forward-ledger.json) ghi 7 forward đã tiêu thụ và 12 slot mới ở trạng thái RESERVED_NOT_ATTEMPTED.

Đối với đúng hai job này, các mốc graph setup 300 giây, S1 propagation 60 giây, offline quality 900 giây và serving ranking 300 giây là **ngưỡng cảnh báo**, được ghi trong journal/window; vượt mốc không tự hủy một tác vụ vẫn chạy đúng. Giới hạn phiên Kaggle 12 giờ và trần nghiên cứu D/E 30 giờ vẫn là ràng buộc thật. Phần này thay chính sách timeout của gói cũ cho Job 2/5; protocol khoa học, giới hạn forward và lịch 12 job giữ nguyên. Không áp dụng thay đổi này cho các job khác. Nguồn Job 1 được neo bằng receipt SHA 56529009…80c98f68 và source ZIP SHA e38af8fe…fcf26e11; Job 2 xác minh lại snapshot, cache và graph cuối trước khi forward. Job 5 tạo replay độc lập và không dùng cache S1 của rep 1.

Gói nguồn v4 SHA-256 5f487e6e…a1a978c, execution plan canonical JSON SHA-256 ac236f1c…dea70b1eee0, raw plan file SHA-256 926fa7db…de19b8f6. Hai metadata staging bổ sung dataset approval riêng, đều private, internet off, T4 cuda:0. [Bản ghi presubmit](../../results/goal04_d5/meta/job2-job5-presubmit.json) lưu SHA đầy đủ, trạng thái remote, phép đo và dự toán. Kiểm tra gói tĩnh PASS với 12 job/26 tệp nguồn; import cách ly xác nhận 23 module dự án chỉ đến từ ZIP; CPU smoke Job 5 và 12 test D5 đạt. Hồi quy toàn bộ: 141 PASS. Không thực hiện GPU forward trong chuẩn bị.

Từ b2/b3/b4/b6 của Job 1, trung bình pha không chồng lấn là 1.268,08 giây/tháng cho quality+serving và 771,50 giây/tháng cho serving. Cộng allowance khởi tạo 300 giây/job cho ước tính cơ sở Job 2 khoảng 7.908,50 giây, Job 5 khoảng 4.929,00 giây. Đây là dự toán, không phải số đo Job 2/5. Cận dưới đã ghi D4+Job 1 là 10.474,86 giây. Kế hoạch giữ 50.000 giây cơ sở cho chín job D5 còn lại và 32.400 giây Phase E; phân bổ dự kiến Job 2 là 8.500 giây, Job 5 là 5.500 giây. Tổng cận dưới cộng phân bổ là 106.874,86/108.000 giây, còn khoảng 1.125 giây cho phần chưa đo. Biên này hẹp; queue/teardown chưa biết và cần rà lại sau hai job. Quota cho hai job đang được duyệt cần tối thiểu 17.600 giây gồm 3.600 giây đệm; phần thiếu dự kiến 1.960 giây cho toàn bộ workload tương lai được ghi riêng.

Owner đọc quota GPU lúc 00:02 ngày 28/11/2026: **26 giờ 14 phút = 94.440 giây**. Quyết định quota mới cho phép nộp hai job khi số này đủ 17.600 giây; không giả định lần reset tương lai. Hai approval dataset private version 1 được tải lại và xác minh hash. Job 2 và Job 5 được nộp đúng một version 1 cho mỗi kernel. Kết quả sau chạy và hạch toán forward ở mục 13.

## 13. Job 2 và Job 5: nghiệm thu output (2026-11-28)

**Trạng thái: `PHASE_D5_JOB2_JOB5_COMPLETE_READY_FOR_OWNER_REVIEW`.** Cả hai kernel private báo `COMPLETE`; source kéo lại từ Kaggle khớp byte với staging, cùng source ZIP SHA-256 `5f487e6e40d3ac1ad907ef2499219ddf3d07ffbc7f07f7bec2daf0283a1a978c`. Execution plan canonical JSON SHA-256 `ac236f1c530d0ce2cf8dfd6ed446eda392cbbf7760d9b8d62e561dea70b1eee0`. Job 2 và Job 5 cùng dùng C0/G0/P0 đã duyệt, nhưng có replay, cache S1, receipt và output riêng. Không có submission phục hồi. [Bản ghi xác minh](../../results/goal04_d5/meta/job2-job5-verification.json), [mã kiểm tra](../../results/goal04_d5/meta/verify-job2-job5.py) và [sổ forward](../../results/goal04_d5/meta/forward-ledger.json) lưu đầy đủ hash, từng window, timer và tài nguyên. Bản ghi xác minh SHA-256 `f17350404926482ff1d2aaa54e12b2a650ba075347e221e4664afb72cbdc0cd8`.

Job 2, `d5-r1-j2` version 1: repetition 1, tháng 07–12/2021, thứ tự thực thi `S0 → S1 → S2`; 18 quality và 18 serving strategy-window records. Mỗi tháng có cùng eligible users, labels, catalog, mask và serving selection cho ba chiến lược. Coverage khớp frozen development count audit. Các số chất lượng dưới đây là **mean theo user trong từng tháng**, chưa phải kết quả tổng hợp 24 tháng hoặc kiểm định ý nghĩa thống kê.

| Tháng | Users / pairs đủ điều kiện | S0 Recall / NDCG @20 | S1 Recall / NDCG @20 | S2 Recall / NDCG @20 |
|---|---:|---:|---:|---:|
| 2021-07 | 981 / 5.217 | 0,038856 / 0,024173 | 0,038871 / 0,024225 | 0,039664 / 0,024776 |
| 2021-08 | 992 / 5.498 | 0,033519 / 0,019667 | 0,033514 / 0,019681 | 0,032388 / 0,019184 |
| 2021-09 | 909 / 4.912 | 0,040244 / 0,025964 | 0,040794 / 0,026131 | 0,039780 / 0,025972 |
| 2021-10 | 871 / 3.941 | 0,031683 / 0,018978 | 0,032831 / 0,019252 | 0,034027 / 0,019561 |
| 2021-11 | 882 / 3.857 | 0,040665 / 0,024918 | 0,040949 / 0,025037 | 0,039951 / 0,024810 |
| 2021-12 | 911 / 5.273 | 0,047598 / 0,037132 | 0,047602 / 0,037161 | 0,046205 / 0,036689 |

Job 5, `d5-r2-j1` version 1: repetition 2, tháng 01–06/2021, thứ tự thực thi `S1 → S2 → S0`; 18 serving records, **không có quality hoặc bootstrap**. Các hash mapping, catalog, mask, selected user, graph và watermark của Job 5 khớp Job 1 tại cùng boundary; sáu cache S1 có identity repetition 2 và manifest riêng, không dùng S1 của repetition 1. JSON artifact sắp xếp key theo tên, vì vậy thứ tự key trong file không phải bằng chứng thứ tự chạy; vòng lặp trong source ZIP đã nộp dùng `ORDERS[2]`.

Mỗi tháng chọn đúng 1.000 user từ pool quan sát trước boundary. Thời gian sau đây là **serving-like ranking** theo giây, tách khỏi offline quality và graph refresh.

| Job / tháng | Pool | S0 | S1 | S2 |
|---|---:|---:|---:|---:|
| J2 2021-07 | 1.967 | 59,99 | 59,39 | 69,11 |
| J2 2021-08 | 1.887 | 60,52 | 60,99 | 69,99 |
| J2 2021-09 | 1.848 | 61,20 | 61,01 | 70,85 |
| J2 2021-10 | 1.846 | 61,07 | 61,62 | 71,22 |
| J2 2021-11 | 1.780 | 61,52 | 61,28 | 72,21 |
| J2 2021-12 | 1.738 | 61,87 | 62,14 | 72,21 |
| J5 2021-01 | 2.405 | 59,88 | 61,83 | 68,77 |
| J5 2021-02 | 2.417 | 60,19 | 61,01 | 69,31 |
| J5 2021-03 | 2.449 | 60,06 | 60,91 | 69,45 |
| J5 2021-04 | 2.359 | 60,45 | 59,92 | 69,61 |
| J5 2021-05 | 2.211 | 61,39 | 60,33 | 70,08 |
| J5 2021-06 | 2.060 | 61,04 | 60,40 | 70,06 |

| Phép đo | Job 2 | Job 5 |
|---|---:|---:|
| Runner wall, giây | 8.496,66 | 5.132,25 |
| Kaggle log elapsed cận dưới, giây | 8.515,84 | 5.145,52 |
| Input verification, giây | 147,93 | 133,88 |
| Sáu tháng canonical replay, giây | 103,40 | 116,83 |
| Snapshot export / verify, giây | 447,79 / 366,87 | 439,76 / 355,49 |
| Sáu S1 propagation, giây | 1,37 | 1,34 |
| Serving ranking, 18 lần, giây | 1.158,20 | 1.144,69 |
| Offline ranking / quality aggregation, giây | 1.174,36 / 866,46 | Không áp dụng |
| Process-tree peak RSS, byte | 5.016.260.608 | 4.906.037.248 |
| GPU peak allocated / reserved, byte | 374.129.152 / 713.031.680 | 340.924.928 / 486.539.264 |
| Host RAM khả dụng thấp nhất, byte | 27.949.666.304 | 27.867.549.696 |
| Disk trống thấp nhất, byte | 19.005.308.928 | 19.005.313.024 |
| DuckDB spill peak, byte | 109.412.352 | 110.166.016 |
| Performance warnings / optimizer updates | 0 / 0 | 0 / 0 |

Các timer theo pha có phần lồng nhau, không cộng để suy ra wall time. Cả 12 cache ghi cùng môi trường `Linux:x86_64:torch-2.11.0+cu130:Tesla T4:15636037632:cuda-13.0`, dtype `torch.float32`; không phát hiện khác biệt môi trường material. GPU utilization không có telemetry được hiệu chuẩn; sampler có thể bỏ lỡ peak ngắn. Hai phiên cùng được Kaggle báo RUNNING, và khoảng thời gian từ snapshot đầu Job 2 (17:37 UTC) đến khi Job 5 kết thúc (18:52 UTC) nằm trong quá trình của cả hai; đây là bằng chứng thực thi chồng lấn, không phải phép đo chính xác thời gian GPU đồng thời.

Mỗi job có sáu slot `COMPLETE`, cache tensor 90.253×64, snapshot và payload khớp SHA-256, `forward_attempts=actual_model_calls=6`, optimizer 0. Receipt khớp journal/resources; `replay.duckdb` cuối khớp terminal replay trong receipt, ở 2022-01-01 cho Job 3 và 2021-07-01 cho Job 6. Tổng chính thức **19/100 forward**, còn **54 D5** và **27 Phase E**. Đã hoàn thành 3/12 logical jobs; quality hiện có 12/24 tháng development, serving 18/72 repetition-boundaries. Không có holdout hoặc final bootstrap.

Cận dưới chi phí D4+Job 1 là 10.474,86 giây; cộng log elapsed hai job 13.661,36 giây thành **24.136,22/108.000 giây**. Cận trên thời gian nghiên cứu còn lại là 83.863,78 giây. Dự toán cơ sở chín job D5 còn lại 50.320 giây và Phase E được giữ 32.400 giây, biên dự kiến khoảng 1.143,78 giây; queue/teardown còn chưa biết nên phải tính lại trước job sau. Quota tài khoản **sau hai job chưa có số đo tin cậy** từ API/CLI; số Owner 94.440 giây là trước khi nộp, không được trình bày là quota hiện tại. Thiếu quota dự kiến cho toàn bộ workload tương lai cần đánh giá riêng, không giả định reset.

Kiểm tra độc lập đã tính lại mean quality từ per-user records, so khớp frozen coverage counts, cache tensor, mọi file snapshot theo SHA-256, fairness giữa Job 5 và Job 1, và cơ sở dữ liệu replay cuối. Hai snapshot cuối của Job 2/5 còn được đọc lại bằng bộ kiểm chuẩn hóa đầy đủ trên CPU; checksum COO khớp tham chiếu Python và sai số tối đa 0. Nó không chạy lại GPU ranking hoặc tái dựng nhãn từ canonical source; kết quả quality vẫn cần hoàn tất 24 tháng development và bootstrap theo protocol trước khi kết luận nghiên cứu.

Diễn giải ngắn cho người mới: mỗi **forward S1** dùng checkpoint C0 cũ nhưng cập nhật embedding theo graph đã quan sát đến boundary; Job 5 phải làm sáu forward riêng dù các tháng trùng Job 1 vì đây là repetition khác. **Serving timing** chỉ đo việc tạo danh sách cho user được chọn từ quá khứ, còn **offline quality** dùng nhãn tháng sau để chấm Recall/NDCG, nên hai loại thời gian không thể gọi chung là latency. Cache, snapshot và receipt có hash để chứng minh Job 3/6 có thể tiếp tục đúng trạng thái mà không tính lại forward đã tiêu thụ.

Chỉ chờ Owner review; không nộp Job 3, Job 6 hay Phase E.

## 14. Job 3 và Job 6: presubmit, chờ quyết định ngân sách (2026-11-28)

**Trạng thái: `OWNER_DECISION_REQUIRED`; chưa nộp Kaggle, chưa dùng forward mới.** Đặc tả Owner (`../../../prompts/goal04-d5-job3-job6.txt`, local specification) cho phép Job 3 (rep 1, 01–06/2022, quality và serving) cùng Job 6 (rep 2, 07–12/2021, chỉ serving). Source ZIP mới SHA-256 `466b788d6e15a7ea6d66955edd72c0b9787aa887c946310918465d93996c34da`, execution plan canonical JSON SHA-256 `ba00c325cd28f5acb088892b3f16c888a861382b46fb467c4fa33f87daecb421` và raw file SHA-256 `6009cbc15df121001663dc8f8964129789f3c42b28cfe956c86aeeb7414d8851`. Gói gốc Job 2/5 và toàn bộ output đã xác minh được giữ nguyên.

[Ghi nhận presubmit](../../results/goal04_d5/meta/job3-job6-presubmit.json) lưu hash và kế toán. Kiểm thử D5: 12 PASS; hồi quy đầy đủ: 141 PASS; gói tĩnh: 12 job/26 tệp nguồn/71 forward D5 PASS; giải nén cách ly và smoke CPU hai segment: 23 module chỉ từ ZIP, mỗi segment đúng một forward toy, approval guard PASS. C0, G0 manifest, receipt và replay DB của Job 2/5, bản ghi xác minh trước đó đều khớp SHA-256. Kaggle báo Job 2/5 COMPLETE; hai dataset nền private vẫn ở version 2 và 1. Chưa tạo approval dataset mới hoặc thực hiện official quality.

Số đo Kaggle Job 2/5 làm mẫu cho chín job D5 còn lại: hai job quality × 8.515,84 giây cộng bảy job serving × 5.145,52 giây = **53.050,33 giây**. Cộng cận dưới đã dùng 24.136,22 giây và 32.400 giây giữ cho Phase E thành **109.586,56/108.000 giây**, vượt dự toán **1.586,56 giây** trước queue/teardown chưa đo. Đây là ngoại suy từ workload đã chạy, không phải runtime chắc chắn của 2022. Tổng timer pha theo tháng của Job 2 tăng khoảng 1.191 lên 1.246 giây từ tháng 7 đến tháng 12 dù eligible users giảm từ 981 xuống 911; vì vậy không có bằng chứng để lấy số user 2022 thấp hơn làm mức tiết kiệm thời gian. Theo điều kiện presubmit của đặc tả, không được bắt đầu nếu kế hoạch D/E còn lại không khả thi trong trần 30 giờ. Cần Owner quyết định trần tổng mới; quota tài khoản hiện tại và timestamp cũng chưa có số đáng tin cậy sau Job 2/5. Giữ nguyên 19/100 forward đã dùng, 54 D5 slot còn lại và 27 Phase E slot dự phòng.

## 15. Owner cho phép chạy Job 3/6 dù dự toán thời gian vượt trần (2026-11-28)

Owner chỉ thị “bỏ qua vấn đề cân nhắc về thời gian cứ việc chạy job”. Ngoại lệ này áp dụng cho cổng dự toán thời gian của **Job 3 và Job 6**; không đổi protocol khoa học, ngân sách 100 forward, 27 forward dành cho Phase E, giới hạn phiên Kaggle 12 giờ hoặc các guard tài nguyên. Quota tài khoản hiện tại không đọc được qua Kaggle CLI; approval ghi `null` thay vì tạo số giả. Trần 30 giờ và mức vượt dự phóng ở mục 14 được giữ làm bằng chứng lịch sử, không còn chặn hai job được Owner chỉ định.

Gói v2 source ZIP SHA-256 `af53cd2d9d1b7f2e3e4c68d9b453481e47b3d1b22e54c349c922749b1cb90094`; execution plan canonical JSON giữ SHA-256 `ba00c325cd28f5acb088892b3f16c888a861382b46fb467c4fa33f87daecb421`. So với v1, chỉ module runner thay đổi để nhận ngoại lệ Owner được ghi rõ trong approval; input hash và lịch 12 job không đổi. [Presubmit v2](../../results/goal04_d5/meta/job3-job6-presubmit-v2.json) ghi 12 test D5 PASS, 141 test toàn bộ PASS, kiểm tra gói 26 tệp PASS, smoke CPU cách ly 23 module PASS. Hai approval dataset private version 1 được tải lại và khớp byte; parent Job 2/5 kéo lại từ Kaggle cũng khớp source staging.

[Bản ghi submission](../../results/goal04_d5/meta/job3-job6-submission.json): Job 3 `d5-r1-j3` và Job 6 `d5-r2-j2` đã được Kaggle nhận **version 1**, mỗi job một kernel private. Source kéo lại từ Kaggle khớp byte, mount set khớp metadata staging, GPU bật và internet tắt. Lần quan sát đầu: Job 3 `QUEUED`, Job 6 `RUNNING`; đây chưa phải bằng chứng hoàn thành hoặc forward đã tiêu thụ. Không tự submit lại vì trạng thái chờ.

## 16. Owner yêu cầu ngắt Job 3 đang chờ và khởi động lại (2026-11-28)

Owner yêu cầu ngắt `r1-j3` vì nó bị treo khi `QUEUED`, rồi bắt đầu lại; `r2-j2` giữ nguyên. Trước khi xóa, API xác nhận Job 3 vẫn `QUEUED`, danh sách output rỗng; source và metadata version 1 được kéo về [thư mục bảo tồn](../../results/goal04_d5/raw/rep-1/job-3-v1-queued-evidence/). Kaggle CLI 1.7 không có lệnh hủy; CLI chính thức 2.2.5 dùng trong môi trường cách ly chỉ xóa đúng kernel Job 3, sau đó danh sách kernel không còn mục tương ứng, còn Job 6 vẫn `RUNNING`. Cổng forward ghi **không quan sát thấy forward Job 3**: runner chưa có output khi job ở `QUEUED`; mọi forward của Job 6 đang chạy vẫn chưa được hạch toán tới khi có journal. Đây là thao tác xóa kernel remote, nên bản version 1 đầu được lưu bằng chứng cục bộ nhưng không còn trên Kaggle.

Job 3 được nộp lại một lần từ đúng staging v2, source kéo về khớp byte SHA-256 `0cdb438d64a51113f15e355529baa43b6a45162bdcb31497fb0bbc183d63abc6`, private/GPU bật/internet tắt. Kaggle đánh version 1 cho kernel mới sau khi xóa bản cũ. [Bản ghi khởi động lại](../../results/goal04_d5/meta/job3-restart.json) tách hai submission cùng số version theo thời điểm và bằng chứng xóa. Lần kiểm tra sau nộp: Job 3 lại `QUEUED`, Job 6 `RUNNING`; không tiếp tục xóa/nộp lặp vì queue có thể do năng lực cấp máy của nền tảng.

CLI Kaggle chính thức 2.2.5 có `quota_view`: [bản ghi quota](../../results/goal04_d5/meta/job3-job6-live-quota.json) lúc 04:19 UTC cho thấy **106.554,31/108.000 giây GPU còn lại**, reset dự kiến 05/12/2026 00:00 UTC. Đây là quota tài khoản tại thời điểm đọc, không phải tổng thời gian nghiên cứu D/E; nó thay thông tin “CLI không đọc được quota” ở mục 15 vốn đúng với CLI cũ 1.7.4.5.

## 17. Tạm dừng theo yêu cầu Owner khi cả hai job RUNNING (2026-11-28)

Bản Job 3 nộp lại ở mục 16 chuyển thành `CANCEL_ACKNOWLEDGED`; [bản ghi](../../results/goal04_d5/meta/job3-restart-cancelled.json) và [thư mục chứng cứ](../../results/goal04_d5/raw/rep-1/job-3-restart-cancelled-evidence/) giữ log rỗng, danh sách output rỗng và source đã kéo về. Không có journal để xác nhận số forward, nên **không tự coi các slot là chưa dùng** chỉ dựa vào log rỗng. Owner tự Save Version 2 cho Job 3. API xác minh chính xác Job 3 `/2` và Job 6 `/1` cùng `RUNNING` lúc 04:27 UTC; Job 3 v2 private, GPU bật, internet tắt và mount set khớp staging. Source v2 chỉ thêm dòng chú thích Jupyter `# %% [code]` ở đầu; phần còn lại khớp byte, ZIP nhúng vẫn có SHA-256 `af53cd2d9d1b7f2e3e4c68d9b453481e47b3d1b22e54c349c922749b1cb90094`. [Checkpoint tạm dừng](../../results/goal04_d5/meta/job3-job6-owner-pause.json) ghi quota tài khoản tại thời điểm quan sát là 105.851,00 giây còn lại. Sổ forward chính thức vẫn chỉ xác nhận 19/100 trước hai job đang chạy; số attempt của chúng phải đợi journal/cache sau hoàn tất. Không nộp thêm hoặc tự chuyển Job 4/7 hay Phase E.


## 18. Job 6 hoàn tất; Job 9 chuẩn bị trên tài khoản cộng tác viên (2026-11-28)

Job 6 (`d5-r2-j2/1`) đã `COMPLETE`. [Kiểm chứng độc lập](../../results/goal04_d5/meta/job6-verification.json) xác nhận 6 cửa sổ tháng 07–12/2021, 18 bản ghi serving, không có quality theo repetition 2, 6 forward S1, 0 optimizer update, cache/snapshot/replay/receipt hợp lệ và không có cảnh báo tài nguyên. Runner đo 5.814,07 giây; log Kaggle cho cận dưới 5.829,23 giây. [Ledger](../../results/goal04_d5/meta/forward-ledger.json) hiện ghi **25 forward đã xác minh**; Job 3 v2 vẫn `RUNNING`, còn bản Job 3 v1 `CANCEL_ACKNOWLEDGED` không có journal nên 0–6 attempt vẫn chưa rõ.

Owner đã nâng trần cộng dồn D/E lên **32 giờ** (115.200 giây), giữ 9 giờ và 27 forward cho Phase E. Gói Job 9 v4 có source ZIP SHA-256 `1520eefd31b72649fcd54d15a2f2ada806a5f182538109b0689dfc470b48a487`, execution plan canonical SHA-256 `4d041ab0934f07f680eb3e067623d9ef8b58732da4d7e64af8b68b90ce9de2c5`; không sửa các gói Job 3/6 đang chạy. Tài khoản `oanhlu` xác thực bằng token đã xoay vòng, quota API còn 108.000/108.000 giây lúc 05:57 UTC. Dataset `oanhlu/moviegraph-v2-d5-job9-inputs` là **private version 1**; tải lại và đối chiếu SHA-256 đạt 22/22 tệp, 881.451.832 byte. Gói ZIP cách ly qua 24 module và smoke CPU 2 cửa sổ repetition 3, 2 toy forward, 0 optimizer, 0 quality; 141 regression tests đạt. [Presubmit](../../results/goal04_d5/meta/job9-presubmit-v3.json) ghi các điều kiện còn thiếu.

Chưa nộp Job 9 vì không có bằng chứng độc lập rằng Job 3 v1 chưa chạy forward. Theo quy tắc attempt không chắc chắn vẫn phải tính là đã tiêu thụ, kế hoạch đủ 12 job có thể vượt trần 100 forward tối đa 6. Owner đã được hỏi quyết định về bằng chứng Kaggle hoặc thay đổi ngân sách/kế hoạch; Job 3 v2 tiếp tục chạy, không bị gián đoạn. Không nộp Job 4/7/10 hoặc Phase E.


## 19. Owner amendment: 100 forward theo lịch, attempt phục hồi ghi riêng (2026-11-28)

[Protocol amendment](../current/experiment-protocol.md#owner-amendment-forward-accounting-and-recovery-2026-11-28) thay thế cổng 100/106 **hard maximum** trong các đoạn trước: 1 P0 + 72 development S1 + 27 holdout S1 vẫn là đúng 100 forward theo lịch. Recovery, diagnostic, failed và uncertain attempts được ghi riêng, không tự xem là forward theo lịch hoàn thành. Owner cho phép attempt phục hồi cần thiết mà không yêu cầu tăng trần số calls; quota GPU, tổng thời gian D/E 32 giờ, guard tài nguyên, xác minh provenance và quy tắc một kết quả được nghiệm thu cho mỗi slot vẫn bắt buộc. Không chọn execution theo quality. Job 3 v1 `CANCEL_ACKNOWLEDGED` tiếp tục có 0–6 attempt chưa rõ và không có kết quả được nghiệm thu; Job 3 v2 vẫn `RUNNING`. Quyết định này mở lại presubmit Job 9; không xóa chứng cứ v1 và không coi unknown là zero.


## 20. Job 3, Job 6 và Job 9: hoàn tất và kiểm chứng độc lập (2026-11-28)

**Trạng thái: `PHASE_D5_JOB3_JOB6_JOB9_COMPLETE_READY_FOR_OWNER_REVIEW`.** [Bản tổng hợp có hash](../../results/goal04_d5/meta/job3-job6-job9-completion.json) liên kết [Job 3 v2](../../results/goal04_d5/meta/job3-verification.json), [Job 6 v1](../../results/goal04_d5/meta/job6-verification.json), [Job 9 v1](../../results/goal04_d5/meta/job9-verification.json) và [ledger](../../results/goal04_d5/meta/forward-ledger.json). Cả ba Kaggle versions là private và `COMPLETE`; kiểm chứng riêng xác nhận mỗi job có đúng 6 cửa sổ, 18 bản ghi serving, 6 S1 forward theo lịch, 0 optimizer update, receipt/journal/replay và 6 cache/snapshot hợp lệ. Job 3 có thêm đúng 18 bản ghi quality; Job 6/9 không chạy quality/bootstrap. Mỗi cache có parameter hash trước=sau, inference mode, FP32, `cuda:0`; 18 cache có 18 key khác nhau và cùng môi trường T4. Job 3 kế thừa receipt Job 2; Job 6 kế thừa Job 5; Job 9 khởi tạo repetition 3 độc lập. Job 9 đối chiếu fairness cùng tháng với Job 5. Cả ba giữ replay terminal dùng được cho Job 4/7/10 tương ứng.

| Job | Tháng | Runner s | Log lower bound s | Input verify s | Boundary prep s | S1 propagation s | Serving ranking s | Quality offline rank / aggregation s |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Job 3, r1-j3 | 01–06/2022 | 8.844,95 | 8.859,20 | 138,74 | 1.050,53 | 1,335 | 1.184,78 | 1.192,37 / 883,06 |
| Job 6, r2-j2 | 07–12/2021 | 5.814,07 | 5.829,23 | 149,23 | 1.044,81 | 0,824 | 1.193,55 | Không áp dụng |
| Job 9, r3-j1 | 01–06/2021 | 5.487,24 | 5.501,79 | 134,21 | 1.097,87 | 1,300 | 1.230,99 | Không áp dụng |

Các pha con có thể lồng nhau, không cộng các cột để suy ra runner wall time. Serving mean giây/strategy/window: Job 3 S0/S1/S2 = 62,66/62,59/72,21; Job 6 = 63,73/62,78/72,42; Job 9 = 65,41/64,64/75,12. Pool từng tháng và 18 timer/job nằm trong verification JSON; mỗi tháng chọn 1.000 user từ lịch sử trước boundary. Job 3 có 706–929 user quality đủ điều kiện/tháng và 3.359–4.705 label; không có cửa sổ thiếu support.

| Job 3 tháng | Recall@20 S0 / S1 / S2 (%) | NDCG@20 S0 / S1 / S2 (%) |
|---|---|---|
| 2022-01 | 3,8044 / 3,8044 / 3,7337 | 2,9132 / 2,9131 / 2,9376 |
| 2022-02 | 3,9367 / 3,9354 / 3,9077 | 2,2949 / 2,2910 / 2,2972 |
| 2022-03 | 4,3126 / 4,3126 / 4,1460 | 2,6686 / 2,6707 / 2,6546 |
| 2022-04 | 4,0333 / 4,0754 / 4,0622 | 2,5206 / 2,5333 / 2,5422 |
| 2022-05 | 5,1026 / 5,1045 / 4,9999 | 2,9916 / 2,9946 / 2,9348 |
| 2022-06 | 4,1360 / 4,1434 / 4,2736 | 2,4488 / 2,4497 / 2,4858 |

Mean mô tả **chỉ sáu tháng Job 3**, chưa phải macro 24 tháng development: Recall@20 S0/S1/S2 = 4,2209/4,2293/4,1872%; NDCG@20 = 2,6396/2,6421/2,6421%. Paired mean S1−S0 = +0,008352 điểm phần trăm Recall và +0,002440 điểm phần trăm NDCG. Chưa bootstrap hoặc đưa ra claim thống kê/final quality.

Peak process-tree RSS Job 3/6/9 lần lượt 4,61/4,53/4,63 GiB; GPU allocated peak 357,3/358,2/355,3 MiB, GPU reserved peak 524/624/520 MiB; host RAM còn tối thiểu 25,39/25,92/25,98 GiB, disk còn ít nhất 17,7 GiB. DuckDB spill peak 133,2/105,5/110,3 MiB. Cả ba có **0 performance warnings**, RAM/disk/GPU headroom đạt guard. GPU utilization không có telemetry hiệu chuẩn; sampler có thể bỏ lỡ peak ngắn.

Tổng runner ba job = **20.146,26 s**; tổng log lower bound = **20.190,22 s**. Job 3 và Job 9 cùng được quan sát `RUNNING` ít nhất từ 06:17:53 đến 06:51:47 UTC; đây là bằng chứng hai phiên chồng thời gian, không đo chính xác GPU-active overlap. Job 6 đã hoàn tất trước khi Job 9 bắt đầu. Quota lúc 09:00 UTC: `khoakp` còn 93.310,19 s, `oanhlu` còn 102.497,53 s; không gộp hai quota làm một.

Sau wave, **37/100 forward theo lịch đã nghiệm thu**, còn 36 slot D5 và 27 slot Phase E; 6/12 logical jobs, 18/24 tháng quality development và 36/72 serving repetition-boundaries đã hoàn tất. Job 3 v1 bị hủy vẫn có 0–6 attempt *không xác định*, ghi riêng và không có kết quả được nghiệm thu; không chọn Job 3 v2 theo quality. Cộng các log lower bound lịch sử với wave cho cận dưới thời gian D/E **44.326,44 s**. Ngoại suy sáu job D5 còn lại theo log Job 3 ×1, Job 6 ×2, Job 9 ×3 là 37.023,03 s; cộng 9 giờ Phase E dự kiến **113.749,48/115.200 s**, còn khoảng **1.450,52 s trước queue/teardown, Job 3 v1 chưa rõ và biến thiên tương lai**. Đây là rủi ro ngân sách cho các job sau, chưa phải vi phạm hiện tại; không tự giả định quota reset.

Khi chạy hai bộ kiểm chứng CPU song song, truy vấn đối chiếu tọa độ snapshot báo sai lệch thoáng qua. Kiểm tra độc lập hai chiều đều cho 0 tọa độ thiếu/thừa, truy vấn đầy đủ cho 0 và cả hai bộ kiểm chứng tuần tự PASS. Không thay snapshot, cache hoặc source; giới hạn này được ghi để tránh diễn giải nhầm lần lỗi kiểm tra song song là artifact hỏng. Gói Job 9 có source ZIP SHA-256 `0f4632e1647fd06642116f72eaa9d5ce8c51f853d1ea261721ebe47d0d73a6c6`, private input dataset 22/22 hash trùng và approval dataset byte-trùng. [Submission evidence](../../results/goal04_d5/meta/job9-submission.json) giữ metadata private/GPU T4/internet-off. Không submit Job 4/7/10, Phase E; không commit hoặc push.

## 21. Owner amendment: thời gian D/E là dự toán, không phải trần dừng (2026-11-28)

[Protocol amendment](../current/experiment-protocol.md#owner-amendment-execution-time-is-a-planning-estimate-2026-11-28) thay thế trần 32 giờ ở các mục lịch sử phía trên. Owner yêu cầu tiếp tục đúng workload khoa học, ghi toàn bộ thời gian thực thi và phục hồi, kiểm quota tài khoản đang dùng và giới hạn phiên Kaggle thực tế. Dự toán thấp/cơ sở/cao cho sáu job D5 còn lại cộng mức tham chiếu 9 giờ Phase E lần lượt là **112.038,70 / 113.749,48 / 118.668,92 giây**; mức cao trước đây vượt mốc 32 giờ khoảng 3.468,92 giây. Đây là dự báo biến thiên, không phải điều kiện dừng hay quyền giảm workload. Trần 12 giờ/phiên của nền tảng, guard RAM/VRAM/disk, xác minh provenance, sổ forward theo lịch và attempt phục hồi vẫn bắt buộc. Job 4/7/10 là phạm vi hiện được ủy quyền; không tự nộp Job 8/11/12 hoặc Phase E.

## 22. Job 4/7/10: presubmit và tình trạng đang chạy (2026-11-28)

[Presubmit](../../results/goal04_d5/meta/job4-job7-job10-presubmit.json) ghi source ZIP SHA-256 `1c5c1b4b862a3ed64c157cb24b567377a414b1f6bb2d02138ffe3f5f3d2882b0`, execution plan canonical JSON SHA-256 `7ba973a33a24b87523a5e6b0662c3d2903791a8c6bb6ba05f6b5ae0e1e85745c` (raw file hash khác), 12/12 D5 test và 141/141 hồi quy đạt ở lần chạy xác nhận, smoke cách ly ZIP qua 23 module runtime và hai toy continuation CPU. Ba approval dataset private version 1 đã được tải lại trùng byte. Input C0/G0/canonical/cohort/D4 và receipt Job 3/6/9 giữ các hash gốc. Dataset private chuyển output Job 9 cho Job 10 đã được tải lại và đối chiếu SHA-256 đủ 51/51 payload cùng manifest; replay DB không chuyển vì runner dựng lại graph và đối chiếu terminal state.

[Submission record](../../results/goal04_d5/meta/job4-job7-submission.json): Kaggle nhận Job 4 và Job 7 private version 1, source kéo lại trùng byte, GPU bật, internet tắt. Hai job còn `QUEUED` lúc quan sát đầu; chưa ghi nhận forward của wave này. Job 10 gặp giới hạn **hai phiên batch GPU** và API trả version 0, không tạo kernel; [bản ghi từ chối dung lượng](../../results/goal04_d5/meta/job10-capacity-rejection.json) giữ sự kiện này. Chỉ nộp Job 10 sau khi một phiên thật sự trống; không hủy hay nộp lại hai job đang khỏe. Mọi thời gian và attempt thực tế sẽ cập nhật sau khi có output kiểm chứng độc lập.

## 23. Job 7: phục hồi phiên đợi theo yêu cầu Owner (2026-11-28)

Owner báo đã Save Version nhiều lần nhưng Job 7 vẫn treo `QUEUED`, và yêu cầu xóa kernel cũ rồi nộp lại. API xác nhận **v1–v6 đều `CANCEL_ACKNOWLEDGED`**, mỗi version không có log, journal hay output. [Kho lưu trước khi xóa](../../results/goal04_d5/raw/rep-2/job-3-v1-v6-queued-archive/archive.json) giữ mã nguồn, metadata và SHA-256 từng version; source ZIP bên trong cả sáu vẫn cùng hash đã duyệt. Không suy ra 0 forward vật lý từ việc thiếu output: [ledger cập nhật](../../results/goal04_d5/meta/forward-ledger-wave.json) ghi 0–6 attempt *chưa xác định cho mỗi version*, không nhận kết quả nào. Sau khi lưu và kiểm tra hash, kernel cũ được xóa theo chỉ thị Owner.

[Ý định nộp lại](../../results/goal04_d5/meta/job7-restart-intent.json) và [bằng chứng submission](../../results/goal04_d5/meta/job7-restart-submission.json) giữ source, approval, quota và phiên mới. Kaggle nhận kernel Job 7 mới, ID `148066277`, private version 1, source kéo lại trùng byte, metadata GPU T4 và input sources trùng tập đã duyệt (Kaggle chỉ đổi thứ tự dataset sources). Lúc 11:24 UTC, Job 7 mới còn `QUEUED`, Job 4 vẫn `RUNNING`. **Chưa có kết quả Job 7 được nghiệm thu; không nộp trùng khi đang đợi.**

Sau đó Job 4 v1 chuyển từ `RUNNING` sang `CANCEL_ACKNOWLEDGED` nhưng không có log/output; [bằng chứng v1](../../results/goal04_d5/raw/rep-1/job-4-v1-cancelled-evidence/status-evidence.json) và ledger ghi 0–6 forward vật lý chưa xác định. API phát hiện Job 4 **v2 đang `RUNNING`**; [bằng chứng v2](../../results/goal04_d5/meta/job4-v2-observation.json) xác nhận source ZIP và toàn bộ input/metadata khoa học giống bản duyệt, wrapper chỉ thêm một marker cell Kaggle. Không khởi chạy Job 4 khác hoặc can thiệp v2; chỉ nghiệm thu khi có output và kiểm chứng độc lập.

## 24. Job 4 v2 và Job 7 v2: kiểm chứng output (2026-11-28)

Kaggle báo cả hai private version 2 `COMPLETE`. Đã tải toàn bộ output và chạy verifier CPU tuần tự trên từng job. [Job 4](../../results/goal04_d5/meta/job4-verification.json) và [Job 7](../../results/goal04_d5/meta/job7-verification.json) đều `INDEPENDENTLY_VERIFIED`: mỗi job đủ sáu boundary, 18 bản ghi serving, sáu snapshot/cache S1 hợp lệ, sáu forward S1, 0 optimizer update. Job 4 có thêm 18 bản ghi quality và 12.813 dòng per-user; Job 7 đúng protocol chỉ serving, không có quality pass. Receipt SHA-256 lần lượt là `55edd5aefa31a2295c52f411371d1a36824f93880fc2027c2c37e141766b5d62` và `f89c3d59e9da6aee5ed51faab68aeeda910b848c03fed26f9b05494e8ad79f3b`.

| Tháng 2022 | User quality | S0 Recall@20 / NDCG@20 | S1 Recall@20 / NDCG@20 | S2 Recall@20 / NDCG@20 |
|---|---:|---:|---:|---:|
| 07 | 724 | 0.046497 / 0.029762 | 0.046318 / 0.029716 | 0.045320 / 0.029305 |
| 08 | 727 | 0.044868 / 0.029978 | 0.044792 / 0.029942 | 0.045666 / 0.030568 |
| 09 | 647 | 0.049022 / 0.030511 | 0.048867 / 0.030424 | 0.048864 / 0.030288 |
| 10 | 706 | 0.036743 / 0.025450 | 0.037215 / 0.025622 | 0.037348 / 0.025626 |
| 11 | 690 | 0.038066 / 0.020697 | 0.038307 / 0.020798 | 0.039467 / 0.020933 |
| 12 | 777 | 0.034040 / 0.023413 | 0.034043 / 0.023461 | 0.034732 / 0.023493 |

[Kiểm tra đủ 24 tháng quality repetition 1](../../results/goal04_d5/meta/rep1-quality24-completeness.json) xác nhận 72 bản ghi strategy-window, 64.548 dòng per-user, hash từng quality file khớp window record và không thiếu/trùng tháng. [Đối chiếu fairness](../../results/goal04_d5/meta/job3-job7-job4-fairness.json) xác nhận Job 3/7 có cùng graph, mask và serving-user hash trong sáu tháng 01–06/2022; terminal graph của hai job tại 2022-07-01 khớp snapshot đầu Job 4. Chưa chạy bootstrap cuối D5 hoặc truy cập holdout.

Runner elapsed Job 4/7 lần lượt **9.049,23 / 5.960,25 giây**, tổng thời gian thực thi hai job **15.009,48 giây**; các phiên có thể chồng nhau nên đây không phải thời gian lịch liên tục. Peak process-tree RSS **5,08 / 5,24 GB**; RAM host khả dụng thấp nhất **27,55 / 27,57 GB**, disk trống thấp nhất **19,01 GB** mỗi job, GPU reserved peak **549 / 489 MB**, GPU free thấp nhất **95,61% / 96,00%**. Không có performance warning trong resource records. Quota tài khoản `khoakp` còn **78.251,67 giây** lúc 14:11 UTC; quota này không thay thế kế toán thời gian nghiên cứu. [Ledger](../../results/goal04_d5/meta/forward-ledger-wave.json) ghi **49 scheduled forwards được nghiệm thu**, 24 slot D5 còn lại và 27 slot Phase E giữ nguyên; các phiên hủy với forward vật lý chưa xác định được ghi riêng.

Job 10 do cộng tác viên tự chạy trên `oanhlu`; [bản ghi submission](../../results/goal04_d5/meta/job10-oanhlu-submission.json) mới là bằng chứng cục bộ về version 1, **chưa phải nghiệm thu output**. Đang chờ quyền `Can view` của `khoakp` trên private notebook để tải và kiểm chứng Job 10 mà không dùng token tài khoản cộng tác viên. Không submit Job 8/11/12 hoặc Phase E.

## 25. Job 10 v3: kiểm chứng output, chờ kiểm tra version input (2026-11-28)

Cộng tác viên vận hành Job 10 trên `oanhlu` và chia sẻ private notebook cho `khoakp`; agent chỉ dùng quyền đọc của tài khoản dự án, không dùng token cộng tác viên. Kaggle cho thấy v1/v2 `CANCEL_ACKNOWLEDGED`, không log/output; [bằng chứng các version hủy](../../results/goal04_d5/raw/rep-3/job-2-v1-v2-cancelled-evidence/archive.json) ghi 0–6 forward vật lý *chưa xác định cho mỗi version*. **v3 `COMPLETE`** có source ZIP SHA-256 `6bc0decd772e44a8a775209975b5bb9c26bc7f50f2f68c6d6769c42d71242748` khớp bản duyệt, wrapper chỉ thêm một marker cell Kaggle, private GPU bật và internet tắt.

Đã tải 103 tệp output v3. [Verifier artifact](../../results/goal04_d5/meta/job10-verification.json) và [verifier đầy đủ](../../results/goal04_d5/meta/job10-wave-verification.json) đều PASS: sáu tháng 07–12/2021, 18 bản ghi serving, sáu snapshot/cache S1 có hash/provenance hợp lệ, sáu forward, 0 optimizer update, không có quality pass. Verifier đầy đủ còn đọc DuckDB ở chế độ chỉ đọc để đối chiếu terminal replay và kiểm tra `cuda:0` trong cache identity. [Fairness ba repetition](../../results/goal04_d5/meta/job2-job6-job10-fairness.json) xác nhận cùng graph/mask/catalog/selected-user hash ở cả sáu boundary; terminal Job 9 tại 2021-07-01 khớp snapshot đầu Job 10. Receipt v3 SHA-256 `b84cdb3743eb55b2b693e858b1c07a7cb93d80b8b57819af09fe2de91153cfea`.

Runner Job 10 v3 dùng **5.945,98 giây**, Kaggle log lower bound **5.959,23 giây**; peak RSS **4,93 GB**, RAM host khả dụng thấp nhất **27,89 GB**, disk trống **19,01 GB**, GPU reserved peak **713 MB**, GPU free thấp nhất **94,56%**; không có performance warning. Tổng runner của Job 4/7/10 đã nghiệm thu output là **20.955,46 giây**, tách khỏi thời gian các version hủy chưa đo được.

**Cổng còn thiếu:** quyền chia sẻ notebook không cấp quyền tự động cho ba dataset private gắn vào Job 10. API `khoakp` trả 403 khi đọc danh sách tệp của cả ba; pull metadata notebook che tên dataset. Bản approval tải trước đó khớp SHA, transfer Job 9 khớp 51/51 payload và manifest, và runner hoàn tất cổng hash/runtime; song version input remote chưa được kiểm tra trực tiếp bằng tài khoản dự án. Owner đã chọn chia sẻ quyền đọc dataset riêng. Cho tới lúc kiểm tra này PASS, ledger giữ 49 scheduled forwards được nghiệm thu và ghi Job 10 là output-verified, input-version-pending; không tự submit job khác.

Cập nhật quyền lúc 14:38 UTC: `khoakp` đã đọc trực tiếp đúng **version 1** của dataset `job9-continuation` và `d5-r3-j2-approval`; manifest transfer SHA `e081adac…`, receipt Job 9 SHA `641ed6cd…` và approval JSON SHA `52b232a7…` đều khớp bản duyệt. [Cổng input cập nhật](../../results/goal04_d5/meta/job10-input-version-gate.json) chỉ còn dataset `oanhlu/moviegraph-v2-d5-job9-inputs` trả 403. Chưa suy ra version của dataset này từ quyền notebook hoặc từ hai dataset đã mở.

Ba verifier đầy đủ còn xác nhận DuckDB terminal replay, thứ tự strategy, cache identity `cuda:0`, resource guard và hash source ZIP; [Job 4](../../results/goal04_d5/meta/job4-wave-verification.json), [Job 7](../../results/goal04_d5/meta/job7-wave-verification.json), [Job 10](../../results/goal04_d5/meta/job10-wave-verification.json) đều PASS. Tổng log lower bound của wave là **21.012,97 giây**; cộng cận dưới lịch sử **44.326,44 giây** thành **65.339,41 giây**, chưa gồm thời gian các version hủy không đo được. Nếu Job 10 được nhận sau cổng input, còn ba job D5 serving (Job 8/11/12), mỗi job sáu tháng và sáu forward. Ngoại suy *tham khảo*, không phải trần dừng: 5.500 / 6.000 / 8.000 giây mỗi job dẫn đến tổng D/E dự phóng **114.239 / 115.739 / 121.739 giây** khi cộng 9 giờ Phase E dự kiến. Giữ đầy đủ 18 forward D5 và 27 forward Phase E; không giả định quota reset hay nộp các job đó trong GOAL này.

## 26. Job 4/7/10: hoàn tất kiểm chứng và dừng tại Owner review (2026-11-28)

**Trạng thái: `PHASE_D5_JOB4_JOB7_JOB10_COMPLETE_READY_FOR_OWNER_REVIEW`.** [Bản ghi nghiệm thu](../../results/goal04_d5/meta/job4-job7-job10-completion.json) tổng hợp ba phiên được nhận: Job 4 `khoakp` v2, Job 7 `khoakp` v2, Job 10 do cộng tác viên vận hành trên `oanhlu` v3. Kaggle báo cả ba `COMPLETE`, nhưng nghiệm thu dựa trên output đã tải và hai bộ verifier CPU độc lập cho từng job. Không chọn kết quả theo quality; các phiên bị hủy và số forward vật lý chưa rõ vẫn giữ trong ledger.

[Cổng input Job 10](../../results/goal04_d5/meta/job10-input-version-gate.json) đã **PASS** qua quyền đọc dataset private của `khoakp`: Kaggle báo cả ba dataset `ready`, current version **1**. Đã tải version 1 của `moviegraph-v2-d5-job9-inputs` và đối chiếu SHA-256 **22/22 tệp, 881.451.832 byte** với C0/G0/canonical/cohort/D4 đã duyệt; 10 hash neo trong approval cũng khớp. Dataset continuation v1 có transfer manifest SHA `e081adac…` và receipt Job 9 SHA `641ed6cd…`; 51/51 payload transfer khớp manifest. Approval dataset v1 có JSON SHA `52b232a7…`. Các dataset đều private. Metadata notebook chia sẻ che tên dataset, nên đối chiếu dùng version/payload từ API dataset cùng cổng nguồn, approval và output runner; không sử dụng token của cộng tác viên.

Tiến độ sau wave: **9/12 job D5**, quality repetition 1 đủ **24/24 tháng, 72 strategy-window, 64.548 dòng per-user**; serving đủ **54/72 boundary, 162 strategy-window**. [Ledger cuối wave](../../results/goal04_d5/meta/forward-ledger-wave.json) ghi **55/100 scheduled full-graph forwards** được nghiệm thu, **18 forward D5** còn lại và **27 forward Phase E** dự trữ, **0 optimizer update**. Mười một version hủy ở các job trước và wave hiện tại có 0–6 forward vật lý *chưa xác định cho từng version*, hạch toán riêng; không coi output rỗng là 0 forward. Mỗi strategy/repetition/boundary chỉ có một kết quả được nhận.

Job 4/7/10 lần lượt dùng **9.049,23 / 5.960,25 / 5.945,98 giây runner**; tổng **20.955,46 giây** thực thi, log lower bound **21.012,97 giây**. Dựa trên timestamp hoàn tất trong journal trừ runner elapsed, ba phiên có khoảng **5.339 giây** chồng lấp; đây là ước lượng khoảng chạy runner, không phải timestamp bắt đầu/đóng phiên nền tảng. Cận dưới D/E đã ghi là **65.339,41 giây**, chưa tính chi phí các phiên hủy chưa đo được. Quota `khoakp` còn **78.251,67 giây** lúc 14:46 UTC; quota `oanhlu` sau Job 10 không đọc được bằng tài khoản dự án và được ghi là *không biết*, không gộp hai quota hoặc giả định reset. Ngoại suy thấp/cơ sở/cao cho ba job D5 serving còn lại cộng mốc kế hoạch Phase E 9 giờ là **114.239 / 115.739 / 121.739 giây** tổng D/E; các mốc cũ không còn là trần dừng.

Toàn bộ resource guard của ba job PASS: peak process-tree RSS lần lượt **5,08 / 5,24 / 4,93 GB**, RAM host khả dụng thấp nhất **27,55 / 27,57 / 27,89 GB**, disk trống tối thiểu khoảng **19,01 GB**, GPU free tối thiểu **95,61% / 96,00% / 94,56%**, không có performance warning. Cache identity ghi `cuda:0` và metadata Kaggle bật Tesla T4; các tài khoản/phiên khác nhau được giữ riêng trong báo cáo timing. Chưa chạy bootstrap cuối D5, chưa truy cập holdout hoặc Phase E, chưa submit Job 8/11/12, không sửa protocol khoa học, không commit/push/merge.

## 27. Job 8/11 và phục hồi telemetry Job 8 (2026-11-29)

Gói final wave dùng source ZIP SHA-256 `6f5a5826f7c3da46480f0ce9af50c524bbba2fb1ff80b149d917a8b990337e1b` và execution plan canonical JSON SHA-256 `01d7fe59053d5b19dbf0c56b96db8061667832885e3387644bfe4956e5edce4a`. [Presubmit](../../results/goal04_d5/meta/final-wave-presubmit.json) kiểm C0/G0/P0, các predecessor, private mounts, CPU smoke và quota. Job 8 v1 và Job 11 v1 do Owner Save Version/hủy; không có log/output, nên [bằng chứng Job 8 v1](../../results/goal04_d5/raw/rep-2/job-4-v1-cancelled-evidence/status-evidence.json) và [Job 11 v1](../../results/goal04_d5/raw/rep-3/job-3-v1-cancelled-evidence/status-evidence.json) vẫn ghi **0–6 forward vật lý chưa xác định mỗi version**, không nhận kết quả của hai version này.

Job 11 v2 `COMPLETE`; [verifier độc lập](../../results/goal04_d5/meta/job11-v2-independent-verification.json) xác nhận sáu tháng 01–06/2022, 18 strategy-window serving, sáu forward S1, 0 optimizer, sáu snapshot/cache và replay/coverage/fairness hợp lệ. Receipt SHA-256 `3fb4e699bef16d4e9fe57185a0a62f0db02fa11a5b7d66405de165512ef64444`. Runner **6.479,00 s**, log lower bound **6.505,76 s**; peak process RSS 4,64 GiB, GPU reserved 522 MiB. Không có quality pass ở repetition 3. Sau khi kiểm chứng Job 11 và approval dataset private version 1, [Job 12 presubmit](../../results/goal04_d5/meta/job12-presubmit.json) PASS; Kaggle nhận Job 12 v1 cho sáu tháng 07–12/2022. Không suy ra Job 12 hoàn tất từ trạng thái `RUNNING`.

Job 8 v2 đã chạy xong cả sáu tháng 07–12/2022 và sáu forward; lỗi race khi sampler đọc tệp spill DuckDB vừa bị xóa khiến journal/receipt gốc `INCOMPLETE` và Kaggle `ERROR`. [Verifier gốc](../../results/goal04_d5/meta/job8-v2-scientific-records-verification.json) xác minh đầy đủ 18 serving record, cache/snapshot, fairness và terminal replay; dữ liệu gốc được giữ bất biến. [Bản ghi recovery](../../results/goal04_d5/meta/job8-recovery-attempts.json) tách hai submission CPU lỗi trước model call (mount không hợp lệ, SHA receipt nhập tay sai) khỏi sáu forward gốc. Owner duyệt thêm đúng một recovery CPU. Bản v3 Kaggle `COMPLETE`, chỉ sao chép và kiểm SHA-256 artifact đã có, tạo attestation liên kết receipt gốc, không gọi LightGCN hoặc optimizer. [Verifier recovery v3](../../results/goal04_d5/meta/job8-recovery-v3-independent-verification.json) PASS với receipt phục hồi SHA-256 `c7a415490cb4db02de0d1c713bea25c4c32430bb999994bb707a8210bd2cfe55`. Runner gốc Job 8 v2 **6.016,06 s**, log lower bound **6.028,86 s**; bản recovery CPU không được trình bày như benchmark serving mới. Telemetry spill của v2 vẫn ghi thiếu, dù CPU RSS/GPU/disk guard còn bằng chứng. Bản v3 là nguồn continuation đã nghiệm thu; không lặp forward hoặc chọn kết quả theo chất lượng.

## 28. Khép development 2021–2022; chờ Owner duyệt khóa (2026-11-29)

**Trạng thái: `PHASE_D5_DEVELOPMENT_READY_FOR_OWNER_REVIEW`.** [Wave cuối](../../results/goal04_d5/meta/final-wave-completion.json) xác nhận Job 8 recovery v3, Job 11 v2 và Job 12 v1 đã qua verifier độc lập. Job 12 có sáu tháng 07–12/2022, 18 bản ghi serving, sáu S1 forward, 0 optimizer, receipt SHA-256 `ad8b1d06d32e0b779c1ce0dc519a5e97107da2b08f427b4978736803dd3ae339` và [bản ghi kiểm chứng](../../results/goal04_d5/meta/job12-v1-independent-verification.json). Cả ba repetition có terminal replay tại **2023-01-01 00:00 UTC**, 5.240.273 cạnh, cùng mapping/graph identities; chưa propagate hoặc đánh giá cửa sổ holdout nào.

[Bộ tổng hợp cuối](../../results/goal04_d5/summary/summary.json) xác minh **12/12 logical jobs, 72/72 repetition-boundaries, 216/216 serving strategy-window, 72/72 quality strategy-window** trong 24 tháng development của repetition 1. Có **64.548** bản ghi per-user-strategy, tương ứng **21.516** user-window và **4.727** raw user khác nhau. Không thiếu cửa sổ, không có cửa sổ quality rỗng, mỗi tháng có 647–1.361 user đủ điều kiện. Mọi strategy dùng cùng catalog 40.666 phim, Top-20, mask, nhãn và workload user tại boundary tương ứng; repetition 2/3 không chạy quality pass. [Ledger cuối](../../results/goal04_d5/meta/forward-ledger-development-final.json) ghi **73 forward theo lịch đã nghiệm thu** = 1 P0 + 72 S1 development, trong đó D5 có 71 forward mới và 2 forward D4 được kế thừa; **27 slot Phase E vẫn dự trữ**. Có 13 version hủy với 0–6 attempt vật lý chưa xác định mỗi version; ba submission phục hồi CPU Job 8 có 0 model call. Không xem số forward theo lịch là trần cho attempt vật lý. Không có optimizer update.

### Chất lượng development, tính từ per-user full precision

Macro là trung bình **24 mean tháng**; các mean tháng là trung bình trên user đủ nhãn. Không dùng pooled user-window mean làm primary estimand. [Monthly quality](../../results/goal04_d5/summary/monthly-quality.csv), [coverage](../../results/goal04_d5/summary/monthly-coverage.csv), [paired windows](../../results/goal04_d5/summary/paired-comparisons.csv) và [bootstrap](../../results/goal04_d5/summary/bootstrap-confidence-intervals.json) giữ các giá trị đầy đủ.

| Strategy | Macro Recall@20 | Macro NDCG@20 | Độ lệch chuẩn giữa 24 mean tháng: Recall / NDCG |
|---|---:|---:|---:|
| S0 stale C0/P0 | 0,039737089 | 0,025706600 | 0,005087648 / 0,003979590 |
| S1 propagation-only | 0,039870174 | 0,025752998 | 0,004967949 / 0,003945844 |
| S2 popularity | 0,039998903 | 0,025853283 | 0,004683743 / 0,003876106 |

Bootstrap paired theo raw-user cluster: **2.000 replicate, seed 7, 2.000 hợp lệ/0 không hợp lệ**, giữ toàn bộ tháng và multiplicity của user được lấy mẫu, tính lại macro của cùng estimand. CI percentile 95%:

| Hiệu macro | Recall@20; CI 95% | NDCG@20; CI 95% |
|---|---:|---:|
| S1 − S0 | +0,000133085; [0,000029137, 0,000269169] | +0,000046398; [0,000012874, 0,000085051] |
| S2 − S0 | +0,000261815; [−0,000356980, 0,000866013] | +0,000146683; [−0,000036680, 0,000327506] |
| S1 − S2 | −0,000128730; [−0,000728926, 0,000456566] | −0,000100285; [−0,000277746, 0,000074614] |

S1 − S0 dương ở 13/24 tháng Recall, âm ở 5 và bằng 0 ở 6; NDCG dương ở 18, âm ở 6. Vì thế không kết luận S1 thắng mọi tháng. CI chỉ phản ánh lấy mẫu lại user **với C0 và seed train cố định**, không bao trùm bất định do seed train hoặc các cú sốc thời gian độc lập. Ba so sánh là thăm dò, không hiệu chỉnh multiple comparisons; CI cắt 0 không chứng minh tương đương. Chưa có kết luận final holdout. [Bootstrap tính độc lập trước đó](../../results/goal04_d5/meta/bootstrap24-precheck.json) khớp chính xác output cuối.

[Coverage có thứ tự](../../results/goal04_d5/summary/monthly-coverage.csv) cộng theo 24 cửa sổ: 112.272 cặp nhãn đủ điều kiện, cold user 888.276, omitted user 10.408, cold movie 31.051, omitted movie 46, already-seen positive pair 0. Đây là tổng *cặp theo cửa sổ*, không phải số user/phim duy nhất toàn kỳ. Warm-pair coverage mỗi tháng 0,0859–0,1329; warm-user coverage 0,3344–0,4391. Không gán điểm 0 cho user không có nhãn đủ điều kiện.

### Chi phí, tài nguyên và giới hạn diễn giải

[Resource rows](../../results/goal04_d5/summary/resource-costs.csv) có 216 bản ghi; [phân tích mô tả](../../results/goal04_d5/meta/development-cost-analysis.json) giữ shared boundary cost riêng, tránh cộng ba lần. Mean serving ranking giây/1.000 user theo repetition:

| Repetition | S0 | S1 | S2 | Mean fully charged nếu chạy riêng: S0 / S1 / S2 |
|---|---:|---:|---:|---:|
| 1 | 62,15 | 62,16 | 72,00 | 318,30 / 401,96 / 390,95 s; 22 tháng có timing so sánh được |
| 2 | 62,76 | 62,27 | 71,75 | 317,17 / 399,35 / 388,22 s; 24 tháng |
| 3 | 65,76 | 65,21 | 75,56 | 333,46 / 419,67 / 408,15 s; 24 tháng |

Shared replay/graph/boundary preparation mean **174,92 s/boundary** (72 boundary). S1 propagation mean **0,221 s** trên 70 timer còn đầy đủ; D4 January 2021 được kế thừa và Job 1 month 5 đã phục hồi cache v2 nên không có timer propagation trong row cuối. **71 forward D5 vẫn có bằng chứng attempt/cache**, không suy từ 70 timer rằng thiếu forward. Offline full-catalog quality ranking mean **66,17 s/strategy-window** trên 72 record repetition 1, tách khỏi serving ranking; cộng thêm evaluator/aggregation và artifact I/O khi tính cost offline. Đây không phải serving latency của một request production. Đồ thị tăng từ G0 4.999.981 cạnh lên 5.128.001 tại 2021-01-01 và 5.240.273 tại terminal 2023-01-01. Chất lượng S1 gần S0 về độ lớn dù graph đổi; số liệu mô tả này không chứng minh quan hệ nhân quả giữa graph growth và quality.

Tổng **76.485,57 s runner** trong 12 resource record đã nghiệm thu **không** bao gồm 6.301,25 s Job 1 v2 bị ngắt, thời gian phiên hủy không đo được, D4 hoặc teardown/queue; các phiên có thể chồng lấp nên không phải elapsed lịch. Cộng cận dưới log lịch sử 65.339,41 s với Job 8/11/12 cho **84.021,78 s**, rồi thêm khoảng **45,12 s** log ba recovery CPU; đây vẫn không phải billed time chính xác. Quota CLI `khoakp` sau Job 12 là **16,55/30 giờ**, chỉ có độ chính xác 0,01 giờ và không gộp quota cộng tác viên. Resource guard 12 job: peak process-tree RSS **5,01 GiB**, host RAM thấp nhất **25,27 GiB**, disk trống thấp nhất **17,05 GiB**, GPU reserved peak **680 MiB**, GPU free tối thiểu **94,56%**. GPU utilization không có telemetry hiệu chuẩn; sampler có thể bỏ sót peak ngắn và spill telemetry Job 8 v2 thiếu do race. Timing D4 inherited, Job 1 fragmented, bản CPU recovery, các phiên đồng thời, code/env khác nhau và Job 10 trên tài khoản cộng tác viên được giữ tách biệt khi diễn giải.

### Development lock và cổng Phase E

[Development lock](../../results/goal04_d5/meta/development-lock.json) ở trạng thái `PREPARED_FOR_OWNER_REVIEW`: hash protocol, plan canonical JSON và raw file khác nhau, C0/G0/P0, source bundle từng job, 73 accepted slot, 13 uncertain version, ba recovery CPU, hash sáu summary artifact và terminal replay của ba repetition. Không sửa C0/G0/P0 gốc, không mở nhãn holdout, không chạy GPU sau Job 12. Hash của package dùng tại từng run mới là bằng chứng runtime, không suy một HEAD chứng minh mọi byte source. Git lưu mã, báo cáo, manifest, summary và nhật ký nhỏ; per-user quality và các hiện vật nhị phân lớn vẫn được giữ trong kho Kaggle private và thư mục thí nghiệm cục bộ để tránh công bố dữ liệu user-level và làm phình repository.

Owner cần rà soát kết quả nhỏ và giới hạn bootstrap, nghiệm thu receipt kỹ thuật Job 8 recovery v3 và lock này trước khi mở Phase E. Checklist Phase E: chín tháng hoàn chỉnh **01–09/2023**, 27 S1 slot theo lịch, repetition 1 có quality và cả ba repetition có serving; không dùng tháng 10/2023 partial. Mỗi boundary vẫn replay `< b`, cố định C0/cohort/catalog/mask, và chỉ evaluator đọc nhãn `[b,e)`. Từ ba job sáu tháng cuối, ngoại suy mô tả cho Phase E khoảng **31.795 s (8,83 giờ)** và ~**5,9 GiB** output nếu tốc độ/kích thước tương tự; không là giới hạn hoặc bảo đảm. Quota thực tế 16,55 giờ tại lần đo sau D5 và platform 12 giờ/phiên cần kiểm lại trước từng submission; không giả định quota reset. Phase E cần Owner ủy quyền riêng và presubmit mới. Không thực hiện Phase E trong D5.

Giải thích ngắn cho người mới: checkpoint C0 là các tham số đã học; P0 là embedding sau khi C0 lan truyền trên G0. S0 giữ P0 cũ, S1 giữ C0 nhưng lan truyền lại trên lịch sử mới ở đầu tháng, S2 đếm phim phổ biến. Ví dụ user đã thích phim A trước 1/2 thì cả ba cùng ẩn A khi xếp hạng tháng 2; lượt thích phát sinh đúng 1/2 chưa vào graph đầu tháng nhưng chỉ được dùng làm nhãn đánh giá tháng đó. Cùng catalog và mask giúp chênh lệch phản ánh strategy; timer offline còn chứa xử lý nhãn nên không thể gọi là độ trễ serving. Tự kiểm tra: (1) Vì sao S1 đổi ranking khi C0 không đổi? (2) Một rating thấp có được đưa vào observed-positive mask không? (3) Vì sao 73 forward theo lịch không chứng minh tổng attempt vật lý là 73?
