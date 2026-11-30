# RQ1 — Bàn giao bằng chứng EXP-03 cho BigData-report

**Trạng thái:** `EXP03_FINAL_EVIDENCE_READY_FOR_OWNER_ACCEPTANCE`. EXP-03 là khảo sát CPU bổ sung, dùng một canonical MovieLens 32M source; H là số **rating events**, không phải số graph edges. [Báo cáo phương pháp và bảng đủ 14 workload](exp03-rq1-supplementary.md) · [audit độc lập](../../results/exp03/final-audit.json).

## Số liệu đưa vào báo cáo

Thời gian là median của năm cặp đo cho mỗi H/Δ, giây. Speedup là median của **năm tỷ số ghép cặp** `Full/Incremental` (>1: Incremental nhanh hơn). Mỗi boundary đều xuất và kiểm tra cùng ba bảng registry/edges/degrees; tính đúng đồ thị ở 72/72 cặp core và 12/12 cặp H=10M.

| Workload | Full boundary (s) | Incremental boundary (s) | Paired speedup | Kết quả |
|---|---:|---:|---:|---|
| H=2M, Δ=1k, core | 1,274 | 2,126 | 0,599 | Full thắng 5/5 |
| H=5M, Δ=1k, core | 3,262 | 3,345 | 0,968 | Full thắng 5/5 |
| H=5M, Δ=10k, core | 3,331 | 3,718 | 0,888 | Full thắng 5/5 |
| H=10M, Δ=1k, P1 | 6,408 | 5,196 | 1,229 | Incremental thắng 5/5 |
| H=10M, Δ=10k, P1 | 6,491 | 5,611 | 1,155 | Incremental thắng 5/5 |

**Chi phí giải thích kết quả:** [bảng pha của đủ 14 workload](exp03-rq1-supplementary.md) ghi processing/export/other/end-to-end cho từng phương pháp; [raw core](../../results/exp03/core/core-raw.csv) và [raw P1](../../results/exp03/scale10m/core-raw.csv) giữ từng lần đo. Ở H=5M, Δ=1k, processing của Incremental chỉ 0,164 s so với Full 1,598 s, nhưng export và `other` là 1,740 và 1,461 s; boundary tổng vẫn nghiêng về Full. Không xem riêng processing speedup là end-to-end speedup.

**20 cập nhật liên tiếp tại H=5M:** năm sequence, 20 batch × 10k events, 105/105 trạng thái tương đương. Median cumulative *bỏ startup* Full/Incremental là **68,358/47,932 s**; *tính cả dựng và export H ban đầu cho cả hai* là **71,651/125,500 s**. Median paired Full/Incremental lần lượt **1,419** và **0,571**. Mỗi repetition được cộng theo thời gian riêng trước khi lấy median; cả năm chưa hoàn vốn startup trong 20 batch. [Raw](../../results/exp03/sequential-v2/sequential-raw.csv) · [cumulative theo repetition](../../results/exp03/sequential-v2/sequential-cumulative.csv).

**Đối chiếu lịch sử:** EXP-01 D12 tại H=2M, Δ=1k ghi Full/Incremental **0,4908/0,4321 s**, paired speedup **1,156**, Incremental thắng 5/5; EXP-03 ở cùng H/Δ cho kết quả ngược lại. Hai nguồn Parquet khác hash nhưng 2.010.000 event đầu giống logic (so hai chiều 0/0). Run khác config/code hash, cách cấu hình DuckDB và độ chi tiết timer; runtime source EXP-01 không còn byte tương ứng với hash lịch sử. Máy/phiên bản Python và DuckDB được ghi giống nhau, còn tải máy/cache tại hai ngày đo không được kiểm soát. **Không gộp hai run, không gán nguyên nhân đảo chiều khi chưa có phép thử kiểm soát.**

## Hình có thể dùng trực tiếp

- [Latency theo H, Δ tách panel](../../results/exp03/core/figure-1-latency.svg).
- [Processing, export, overhead](../../results/exp03/core/figure-2-cost-breakdown.svg).
- [Paired speedup và mốc 1](../../results/exp03/core/figure-3-paired-speedup.svg).
- [Cumulative 20 batch, có/không startup](../../results/exp03/sequential-v2/figure-4-sequential-cumulative.svg).

**Câu kết luận được bằng chứng hỗ trợ:** Trong EXP-03, Full có boundary nhanh hơn ở mọi cặp core H≤5M; Incremental nhanh hơn ở hai workload H=10M đã đo. Khi state đã tồn tại, Incremental tiết kiệm thời gian cập nhật trong chuỗi 20 batch H=5M; tính từ lúc dựng state, chuỗi này chưa bù được startup. Đây là kết quả của một máy, một nguồn, n=5, cache OS không kiểm soát; không suy ra ngưỡng crossover chính xác, hiệu năng 20M/32M, hay ý nghĩa thống kê.

**Dữ liệu chuyển giao:** `data/processed/exp03_evidence_v1.zip` kèm `.sha256` trong worktree `BigDataProject-exp03`. ZIP chứa raw, summary, manifest/config/provenance, từng correctness receipt, bốn hình, protocol, tài liệu và failure log. Run scratch-collision đầu tiên có 21 Full boundary nhưng **0 cặp hoàn chỉnh** và lỗi trước Incremental startup; được giữ riêng, không bị loại do nhanh/chậm. Không có benchmark mới, không sửa EXP-01/02 hay GOAL 04/05.
