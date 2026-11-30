# GOAL 06-S — EXP-03 bổ sung cho RQ1

**Trạng thái:** EXP03_FINAL_EVIDENCE_READY_FOR_OWNER_ACCEPTANCE (chưa commit/merge). Đây là khảo sát bổ sung trên CPU, không phải thí nghiệm khẳng định có đăng ký trước. [EXP-01 lịch sử](d12-exp01-results.md) và [EXP-02 lịch sử](d13-exp02-results.md) giữ nguyên.

## Phục hồi bằng chứng lịch sử

- EXP-01: gói `data/processed/exp01_evidence_recovery_v1.zip` trong worktree `BigDataProject`, SHA-256 `f441bb9e2d6cc546aeb10bd88f17513eb22de24ea80509f48719c96f034faa77`, 205 tệp. Raw core 72/72 dòng, scale 24/24 dòng và audit hiện có đều PASS.
- EXP-02: gói riêng `data/processed/exp02_evidence_recovery_v1.zip` trong worktree `BigDataProject`, SHA-256 `5da8490f8acf99d62f18ef585672ca75bcd7222f5f42fa76914238593ae6712b`, 13.720.463 byte, 159 tệp. Bao gồm 48 snapshot manifests, 96 Parquet payload, raw 80 dòng, summary, cấu hình, report, tám báo cáo đối chiếu, tài liệu D13 và integrity manifest; có sidecar `.sha256`. Kiểm ZIP CRC, SHA của từng member, schema/row count của 96 Parquet, cấu hình lịch sử và 8/8 common boundaries bằng quy trình độc lập: PASS. Không thiếu bằng chứng được yêu cầu. Các gói ở thư mục private/ignored, không đưa vào Git; xem [biên bản phục hồi](../../results/exp03/evidence-recovery.json).
- Không chạy lại EXP-01/02, không sửa byte của các tệp gốc. Các run chẩn đoán cũ, `state.duckdb` và canonical batch trung gian không nằm trong gói EXP-02 vì không phải final-run evidence cần chuyển giao.

## Nguồn, điều kiện đo và cách tính

Nguồn chung là canonical MovieLens 32M đã có của dự án, SHA-256 `494a1e70e67a2d750297872020b3919da9e557dd68cb631f53d2c5cb9570f73e`; chỉ cắt prefix theo thứ tự `event_id` được chuẩn hóa trước đây. Prefix 5,2M sự kiện SHA-256 `ecfe3efe2dada6cd3260a0c2ba80c54e2cf93f5ef8c2fc8eada800ee618e46b3`; prefix 10,01M SHA-256 `56e34b62df5bff6b59dac7b2bbef3a0f4842c6d7d701a49d1355b448e7e36275`. Hai prefix trùng logic ở 5,2M dòng đầu (`EXCEPT ALL` hai chiều: 0/0). Các input theo từng H/Δ có hash riêng trong `cases/*.json` và `input-manifest.json`. Không dùng fixed-cohort projection của GOAL 04; lịch sử positive là rating ≥4, theo API graph của EXP-01.

| H rating events | Positive events / unique positive edges | Users | Movies |
|---:|---:|---:|---:|
| 100.000 | 57.925 | 2.251 | 568 |
| 2.000.000 | 987.317 | 31.281 | 1.472 |
| 5.000.000 | 2.715.790 | 53.424 | 3.719 |
| 10.000.000 | 5.249.107 | 79.930 | 8.386 |

H là **số rating events**, không phải số edges. Trên các prefix đã kiểm, mỗi positive pair là một edge; điều này là thuộc tính dữ liệu quan sát được, không phải giả định của thuật toán. Số positive/inserted events theo từng delta nằm trong raw/receipts.

Máy Windows 10 build 26300, Intel64 Family 6 Model 183, RAM vật lý 16.780.570.624 byte, Python 3.10.11, DuckDB 1.5.6; một DuckDB thread, `memory_limit=1GB`, spill riêng từng method, cache OS **warm-cache-uncontrolled**. Không chủ động xóa cache hệ điều hành và không chạy hai method đồng thời. Mỗi cặp dùng cùng H, Δ, seed 7 xáo thứ tự method; DB Incremental được chuẩn bị và copy độc lập trước boundary. Các bản Parquet registry/edges/degrees đầy đủ được đối chiếu byte hoặc `EXCEPT ALL` hai chiều **ngoài timer**.

`boundary_wall_s` đo bằng `perf_counter` và được chia không chồng lắp thành `processing_s + export_s + other_s`; `cpu_s`, RSS lấy mẫu 5 ms, OS I/O, app input/output bytes và DB growth được ghi riêng. Full processing gồm tạo trạng thái logic và kiểm bất biến; input SHA nằm trong `other`, export gồm ghi ba Parquet, hash output và manifest. Incremental processing gồm `apply_batch` đến commit; mở/đóng connection nằm trong `other`, export là cùng ba bảng và manifest. Chi phí cắt prefix, validate, prebuild và copy DB ở ngoài boundary, được ghi riêng (`prebuild_wall_s`, `copy_s`). Vì thế kết quả boundary không đại diện cho chi phí tạo hệ thống từ đầu. Chỉ thêm optional timing hook vào `full_builder.rebuild`; không thay đổi phép xây graph.

Thí dụ chi phí chuẩn bị Incremental ngoài timer boundary: H=5M prebuild 75,269 s, DB 98,05 MB, copy DB median 0,109 s; H=10M prebuild 153,291 s, DB 194,79 MB, copy median 0,207 s. RSS lấy mẫu tối đa của core H=5M là 383,30 MB, P1 H=10M là 692,82 MB; EXP-03C tối đa 792,40 MB (startup Incremental median RSS 787,05 MB). Host có 16,78 GB RAM; đây là RSS process, không phải tổng RAM hệ thống hay peak tuyệt đối. Kết thúc có khoảng 40 GB đĩa trống; input và DB scratch tái tạo được vẫn ở thư mục ignored.

## EXP-03A/B — một ma trận đo cho cost và scalability

12 trường hợp H={100k, 500k, 1M, 2M, 3M, 5M} × Δ={1k, 10k}; mỗi trường hợp 1 warmup và 5 cặp measured. **72/72 cặp đúng graph**, trong đó 60 cặp measured/120 method runs dùng để thống kê. Median Full/Incremental dưới đây là median riêng của năm lần; speedup là **median của năm tỷ số ghép cặp** `Full wall / Incremental wall`, >1 nghĩa Incremental nhanh hơn. Khoảng min–max, processing speedup và RSS có trong [summary](../../results/exp03/core/core-summary.csv) và [paired summary](../../results/exp03/core/core-paired-summary.csv).

| H | Δ | Full wall median (s) | Incremental wall median (s) | Paired speedup | Incremental wins |
|---:|---:|---:|---:|---:|---:|
| 100k | 1k | 0,191 | 1,456 | 0,129 | 0/5 |
| 100k | 10k | 0,190 | 1,601 | 0,119 | 0/5 |
| 500k | 1k | 0,416 | 1,578 | 0,264 | 0/5 |
| 500k | 10k | 0,415 | 1,738 | 0,240 | 0/5 |
| 1M | 1k | 0,688 | 1,737 | 0,394 | 0/5 |
| 1M | 10k | 0,700 | 1,909 | 0,367 | 0/5 |
| 2M | 1k | 1,274 | 2,126 | 0,599 | 0/5 |
| 2M | 10k | 1,300 | 2,368 | 0,549 | 0/5 |
| 3M | 1k | 1,998 | 2,503 | 0,802 | 0/5 |
| 3M | 10k | 1,991 | 2,738 | 0,739 | 0/5 |
| 5M | 1k | 3,262 | 3,345 | 0,968 | 0/5 |
| 5M | 10k | 3,331 | 3,718 | 0,888 | 0/5 |

Phân rã cho **từng** workload, đơn vị giây. Trong mỗi ô, thứ tự là `processing / export / other / boundary wall` và mỗi số là median của năm lần đo. Các median từng pha được tính riêng nên tổng ba median có thể khác median wall vài mili giây. `other` gồm các thao tác không nằm trong processing/export, trong đó có mở/đóng connection và hash input; [raw](../../results/exp03/core/core-raw.csv) ghi từng khoảng thời gian và tài nguyên.

| H | Δ | Full: xử lý / xuất / khác / tổng | Incremental: xử lý / xuất / khác / tổng | Paired Full/Inc wall |
|---:|---:|---:|---:|---:|
| 100k | 1k | 0,059 / 0,092 / 0,038 / 0,191 | 0,076 / 0,103 / 1,277 / 1,456 | 0,129 |
| 100k | 10k | 0,059 / 0,090 / 0,039 / 0,190 | 0,212 / 0,104 / 1,278 / 1,601 | 0,119 |
| 500k | 1k | 0,170 / 0,195 / 0,050 / 0,416 | 0,083 / 0,214 / 1,279 / 1,578 | 0,264 |
| 500k | 10k | 0,171 / 0,196 / 0,049 / 0,415 | 0,225 / 0,218 / 1,297 / 1,738 | 0,240 |
| 1M | 1k | 0,311 / 0,316 / 0,063 / 0,688 | 0,088 / 0,357 / 1,294 / 1,737 | 0,394 |
| 1M | 10k | 0,315 / 0,325 / 0,063 / 0,700 | 0,231 / 0,360 / 1,319 / 1,909 | 0,367 |
| 2M | 1k | 0,603 / 0,577 / 0,094 / 1,274 | 0,115 / 0,670 / 1,348 / 2,126 | 0,599 |
| 2M | 10k | 0,615 / 0,591 / 0,095 / 1,300 | 0,270 / 0,687 / 1,408 / 2,368 | 0,549 |
| 3M | 1k | 0,992 / 0,888 / 0,124 / 1,998 | 0,102 / 1,073 / 1,331 / 2,503 | 0,802 |
| 3M | 10k | 0,979 / 0,892 / 0,123 / 1,991 | 0,259 / 1,056 / 1,402 / 2,738 | 0,739 |
| 5M | 1k | 1,598 / 1,479 / 0,184 / 3,262 | 0,164 / 1,740 / 1,461 / 3,345 | 0,968 |
| 5M | 10k | 1,621 / 1,521 / 0,187 / 3,331 | 0,344 / 1,762 / 1,610 / 3,718 | 0,888 |
| 10M (P1) | 1k | 3,190 / 2,873 / 0,344 / 6,408 | 0,240 / 3,406 / 1,555 / 5,196 | 1,229 |
| 10M (P1) | 10k | 3,233 / 2,913 / 0,342 / 6,491 | 0,448 / 3,426 / 1,740 / 5,611 | 1,155 |

Ở H=5M, Δ=1k, processing median của Full/Incremental lần lượt 1,598/0,164 s, nhưng Incremental có export 1,740 s và `other` 1,461 s (trong đó có mở connection), nên boundary vẫn chậm hơn Full. Đây là phân rã thời gian quan sát được; chưa có profile đủ để gán nguyên nhân sâu hơn. Median của từng pha không bắt buộc cộng đúng thành median của wall vì lấy median riêng.

**P1 tách riêng:** H=10M, Δ=1k/10k, thêm 2 warmup và 10 cặp measured; 12/12 cặp đúng graph. Với Δ=1k: Full 6,408 s, Incremental 5,196 s, paired speedup 1,229 (wins 5/5). Với Δ=10k: Full 6,491 s, Incremental 5,611 s, paired speedup 1,155 (wins 5/5). [Raw và summary P1](../../results/exp03/scale10m/core-summary.csv) dùng cùng canonical source nhưng prefix file/config hash riêng; không gộp vào 60 cặp core. Thấy đảo chiều ở các **điểm đã đo** giữa 5M và 10M; không suy ra ngưỡng crossover chính xác hoặc xu thế đơn điệu. Không đo 20M/32M để ưu tiên báo cáo core và giới hạn tài nguyên.

### Đối chiếu EXP-01 lịch sử tại H=2M, Δ=1k

| Run | Full median (s) | Incremental median (s) | Paired Full/Inc | Incremental thắng |
|---|---:|---:|---:|---:|
| EXP-01 D12-scale-2m | 0,4908 | 0,4321 | 1,156 | 5/5 |
| EXP-03 core | 1,2736 | 2,1264 | 0,599 | 0/5 |

Hai prefix Parquet có SHA khác (`b7f37b…` của EXP-01, `ecfe3efe…` của nguồn EXP-03), nhưng **2.010.000 hàng sự kiện đầu giống nhau về logic** (`EXCEPT ALL` hai chiều: 0/0); [biên bản đối chiếu](../../results/exp03/provenance/exp01-exp03-2m1k.json). Khác biệt đã ghi nhận: EXP-01 dùng config SHA `cfcd95ce…`, harness runtime SHA `e1a63d1a…`, Git HEAD `12394255…` với worktree dirty; EXP-03 dùng config SHA `3c08c6b8…`, bản harness lúc core SHA `a26b26b2…`, HEAD `f17ef04f…`. EXP-03 đặt rõ DuckDB `memory_limit=1GB`, temp/spill riêng và tách `processing/export/other`; D12 không ghi giới hạn RAM/spill và chỉ lưu một `wall_s`. Cả hai ghi Python 3.10.11, DuckDB 1.5.6, Windows build 26300, cùng loại CPU/RAM, một DuckDB thread, seed 7, một warmup + năm lần đo và cache không kiểm soát. EXP-01 đã chạy 20/11, EXP-03 chạy 30/11; tải máy và điều kiện cache tức thời không được kiểm soát như nhau.

Ở cả hai run, prebuild và copy DB nằm ngoài timer; EXP-01 ghi prebuild 8,133 s, EXP-03 core ghi 29,155 s cho H=2M. Cả hai boundary bao gồm cập nhật/rebuild và xuất ba bảng. Source hiện tại của `exp01.py` có thêm một truy vấn đếm delta trong timer Incremental, trong khi EXP-03 lấy số đếm từ `apply_batch`; **không thể khẳng định truy vấn đó có mặt trong bản runtime D12**, vì hash runtime D12 khác source hiện nay và byte source D12 không nằm trong evidence package. Không quy sự đảo chiều thắng/thua cho một yếu tố đơn lẻ; cũng không gộp số liệu hai run thành một đường xu thế chung.

## EXP-03C — 20 cập nhật liên tiếp

H=5M, 20 batch liên tiếp không chồng lắp × 10k events, năm sequence ghép cặp độc lập. Mỗi repetition dựng và export trạng thái H **riêng cho cả Full lẫn Incremental**; Full rebuild từ mọi event đã quan sát ở từng k, Incremental duy trì DB và chỉ apply batch mới. **105/105 cặp trạng thái** (k=0…20 × 5) tương đương chính xác; 210/210 dòng method-boundary PASS. [Raw](../../results/exp03/sequential-v2/sequential-raw.csv), [cumulative](../../results/exp03/sequential-v2/sequential-cumulative.csv), [paired speedup](../../results/exp03/sequential-v2/sequential-paired-speedup.csv), [summary](../../results/exp03/sequential-v2/sequential-summary.json).

| Chi phí median qua 5 sequence | Full | Incremental |
|---|---:|---:|
| Dựng và export H ban đầu, giây | 3,294 | 77,632 |
| 20 boundary, không tính startup, giây | 68,358 | 47,932 |
| Startup + 20 boundary, giây | 71,651 | 125,500 |

Cumulative được cộng **riêng trong từng repetition** trước khi lấy median; startup là boundary k=0 gồm dựng state **và export** cho cả hai phương pháp, được cộng đúng một lần. Các cặp per-repetition cuối k=20:

| Rep | Full startup / 20 batch / tổng (s) | Incremental startup / 20 batch / tổng (s) | Full/Inc tổng |
|---:|---:|---:|---:|
| 1 | 3,528 / 69,804 / 73,332 | 77,191 / 47,932 / 125,122 | 0,586 |
| 2 | 3,294 / 68,358 / 71,651 | 77,645 / 47,602 / 125,247 | 0,572 |
| 3 | 3,151 / 66,323 / 69,474 | 77,246 / 48,411 / 125,658 | 0,553 |
| 4 | 3,387 / 68,679 / 72,066 | 77,632 / 48,589 / 126,221 | 0,571 |
| 5 | 3,292 / 67,813 / 71,105 | 77,707 / 47,793 / 125,500 | 0,567 |

Median paired speedup cuối k=20 là 1,419 khi bỏ startup, và 0,571 khi tính startup. Cả năm repetition: Incremental có cumulative update nhanh hơn ngay từ batch 1 **nếu không tính startup**; không repetition nào bù được startup trong 20 batch. Không ngoại suy số batch hòa vốn ngoài dãy này. Outer `method_sequence_wall_s` trong receipts bao gồm thêm thao tác Python/ghi receipt, còn bảng trên là tổng boundary timers; cả hai được giữ riêng.

Run EXP-03C đầu tiên dừng trước Incremental startup vì scratch DB của smoke trùng `batch_id=0`; 21 Full boundaries đã chạy không tạo cặp kết quả nào. [Failure log](../../results/exp03/failures.json) và run `sequential/` được giữ; sửa harness tách scratch theo output rồi kiểm thử hai run độc lập trước khi chạy `sequential-v2`. Không chọn run nhanh, không lấy số từ run lỗi vào thống kê.

## Hình và tái lập

- [Latency theo H](../../results/exp03/core/figure-1-latency.svg): điểm measured và median/min–max, hai panel Δ.
- [Processing/export/other](../../results/exp03/core/figure-2-cost-breakdown.svg): median từng pha.
- [Paired speedup](../../results/exp03/core/figure-3-paired-speedup.svg): processing và boundary, vạch tham chiếu 1.
- [Cumulative sequence](../../results/exp03/sequential-v2/figure-4-sequential-cumulative.svg): median và min–max, có/không tính startup.

Tái tạo bảng/hình **từ raw, không chạy lại benchmark**:

```powershell
python -m src.benchmarking.exp03_analysis --core results/exp03/core --sequential results/exp03/sequential-v2
python -c "from pathlib import Path; from src.benchmarking.exp03_analysis import core; core(Path('results/exp03/scale10m'))"
```

Core [manifest](../../results/exp03/core/manifest.json), [raw](../../results/exp03/core/core-raw.csv) và 72 pair receipts ghi hash nguồn/config/code, thứ tự method, timer/tài nguyên và correctness. Bản `code-exp03-at-run.py` cạnh manifest giữ nguyên byte của harness core (SHA-256 `a26b26b25833947f01dda152a5d7ca93d9e97d252d0d83a66cc8b75c5bb37b8b`); sau core chỉ bổ sung tham số grid để đo P1. P1 [manifest](../../results/exp03/scale10m/manifest.json) có code hash riêng. C [manifest](../../results/exp03/sequential-v2/manifest.json) ghi cấu hình/cấu trúc scratch và code hash. `results/exp03` giữ scalar raw, receipts, manifests và SVG; input lớn/scratch nằm trong `data/processed/exp03` và bị Git ignore.

## Kết luận và giới hạn

1. Full nhanh hơn ở **mọi** cặp core H≤5M của lần đo này; Incremental nhanh hơn ở **mọi** cặp P1 H=10M. Đây là điểm quan sát của cùng máy/harness, không là ngưỡng crossover chính xác.
2. Ở các H lớn, pha xử lý delta của Incremental nhanh hơn Full nhưng mở connection, export toàn state và các overhead được đo vẫn ảnh hưởng wall boundary. Không so sánh bản Incremental bỏ export với Full có export.
3. Trong chuỗi 20 batch tại H=5M, Incremental tiết kiệm thời gian cập nhật sau khi đã có DB, nhưng chi phí dựng DB ban đầu chưa được bù trong dãy 20 batch. Lựa chọn phương pháp phụ thuộc việc DB đã tồn tại và chân trời cập nhật cụ thể.
4. EXP-01 D12 là run lịch sử với prefix/config/code/timer khác; tại H=2M, Δ=1k tài liệu cũ ghi Incremental thắng. Không gộp raw hoặc coi khác biệt là sai kết quả; EXP-03 tách timer và ghi connection overhead hiện tại nhưng chưa chứng minh được nguyên nhân đầy đủ của chênh lệch giữa hai run.
5. Chỉ một máy, một nguồn dữ liệu, seed xáo thứ tự 7, n=5, cache không kiểm soát; RSS là mẫu 5 ms, OS I/O chỉ theo process, không có power/cold-cache benchmark. Không kiểm định ý nghĩa thống kê, không khái quát sang 32M hoặc quality/serving của GOAL 04/05.

**Review gate:** [verification.json](../../results/exp03/verification.json) và [final-audit.json](../../results/exp03/final-audit.json) PASS: count/unique keys/pairing/timer/correctness từ raw, 158 hash member trong ZIP EXP-02, bốn raw hash lịch sử, SHA canonical nguồn, liên kết tài liệu, `git diff --check`. Full regression trong worktree sau khi nối các private artifact gốc: **156 test, 0 lỗi, 4 skip**. Lượt chạy đầu thiếu file ignored nên có ba lỗi môi trường; ba test đó đã PASS sau khi cấp đúng file và full regression được chạy lại. Chưa commit, push hay merge. Owner xem kết quả/giới hạn trước khi tích hợp vào báo cáo khóa học.
