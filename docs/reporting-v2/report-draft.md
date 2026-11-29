# Bản thảo báo cáo nghiên cứu v2

**Trạng thái:** báo cáo đang phát triển, chỉ chứa kết quả đã có evidence. [Bản đồ claim](claim-evidence-map.md) nối mỗi số liệu với run/hạn chế. [Báo cáo lịch sử frozen](../final-report.md) và REC-01 1M giữ vai trò lịch sử, không được gộp vào kết quả v2 5M.

## 1. Giới thiệu và câu hỏi nghiên cứu

Hệ gợi ý dựa trên graph tương tác cần cập nhật khi ratings mới đến. RQ1 hỏi khi nào Incremental Graph Maintenance giữ đúng trạng thái của Full Rebuild mà giảm chi phí. RQ2 hỏi chi phí và chất lượng thay đổi thế nào nếu giữ model cũ (S0), chỉ tính lại propagation (S1), hoặc dùng popularity từ lịch sử quan sát (S2). Phase C chọn checkpoint C0; D5 development và Phase E final holdout đã so ba chiến lược trên cohort cố định, [final lock](../../results/goal04_e/meta/final-lock.json) đã được [Owner nghiệm thu](../../results/goal04_e/meta/owner-acceptance.json).

## 2. Cơ sở lý thuyết

MovieLens 32M được canonicalize theo `(event_ts,user_raw_id,movie_raw_id,source_row_id)`. Một cặp user–movie trở thành positive edge khi có rating ≥4; giữ first positive, rating thấp sau đó không xóa edge. Graph hai phía nối users với movies. Normalization đối xứng dùng `1/sqrt(degree(user)×degree(movie))`. LightGCN truyền embedding qua graph rồi lấy trung bình các lớp; BPR tối ưu thứ tự positive so với sampled negative. BPR training loss đo mục tiêu train, không phải Recall@20/NDCG@20. [Protocol](../current/experiment-protocol.md) định nghĩa metric, windows và exclusion order.

## 3. Phương pháp và kiến trúc

Luồng: raw CSV → canonical Parquet → fixed-cohort projection/versioned normalized G0 → một LightGCN training trajectory → C4 checkpoints → C5 monthly validation → C6 C0 selection → D5 development → Phase E final holdout. Base cutoff là 01/01/2020 UTC; 2020 là validation, 2021–2022 development và Jan–Sep 2023 là final holdout đã khóa. Model cohort cố định **49.587 users, 40.666 movies, 4.999.981 base positive edges, 90.253 nodes**. G0 chỉ có events `< cutoff`; cả ba strategy dùng cùng candidate catalog, observed-positive mask và evaluation users. [Architecture](../current/architecture.md), [C3](../research/goal04-phase-c3.md), [Phase C](../research/goal04-phase-c.md), [E](../research/goal04-phase-e.md).

## 4. Thiết kế thực nghiệm

RQ1 dùng exact graph/degree equivalence trước khi so chi phí Full/Incremental; paired runs và snapshot cadence được mô tả trong [D12](../research/d12-exp01-results.md) và [D13](../research/d13-exp02-results.md). RQ2 dùng một seed 7, LightGCN dim64/layers3, BPR batch1024, Adam LR0,001, tối đa 5.000 steps; checkpoints 0/500/1500/3000/5000. C5 chấm full catalog và rolling mask trên 12 monthly windows 2020, chọn bằng macro NDCG@20, tie Recall@20 rồi step nhỏ nhất. D5/E giữ C0 bất biến: S0 dùng P0/G0, S1 tính lại propagation trên history `< b`, S2 popularity theo history; cùng 40.666 phim, mask, users, Top-20. Repetition 1 chấm quality và serving-like; repetitions 2–3 chỉ đo serving-like. Primary macro mean qua 24 development hoặc 9 holdout windows riêng; paired bootstrap 2.000 replicate theo raw user ID, seed 7. [Protocol](../current/experiment-protocol.md), [D5](../research/goal04-phase-d5.md), [E](../research/goal04-phase-e.md).

## 5. Kết quả và thảo luận

**RQ1:** D12/S07 ghi nhận exact equivalence trong phạm vi đo H≤2M; tại Δ=1k và H=2M Incremental thắng 5/5 với median paired ratio 1,156. D13 cho thấy ít snapshot hơn khi R=5 với staleness tăng, normalized exports khớp ở common versions. Đây là kết quả prefix/config cụ thể, không chứng minh speedup trên 32M. [Claim R1-01–03](claim-evidence-map.md).

**RQ2 Phase C:** C3 v3 preflight G0 PASS trên dữ liệu thật. C4 v4 chạy một trajectory 5.000 steps, optimizer elapsed 1.847,123 s; năm checkpoint strict reload PASS. C5 v2 hoàn thành 60/60 quality records trên T4×2. Macro validation:

| Step | Recall@20 | NDCG@20 |
| ---: | ---: | ---: |
| 0 | 0,000579 | 0,000395 |
| 500 | 0,038283 | 0,028193 |
| **1500** | **0,038659** | **0,028306** |
| 3000 | 0,038406 | 0,028085 |
| 5000 | 0,038323 | 0,028011 |

C6 chọn **C0 step 1500**, SHA `2bf073f3…e66`; NDCG hơn step 500 khoảng 0,000113748. Step 3000 có loss thấp hơn nhưng không thắng validation NDCG. C5 runner mất 147,304 s, peak CPU process-tree RSS 5.762.551.808 bytes. [C0 selection](../../results/goal04_training/selection.json), [C5 matrix](../../results/goal04_c5/run_02/download/goal04_c5/validation-matrix.json).

**RQ2 D5/E:** [Development summary](../../results/goal04_d5/summary/summary.json) có đủ 24 tháng; [holdout summary](../../results/goal04_e/summary/summary.json) có đủ 9 tháng, 27 quality và 81 serving strategy-window, 18.207 per-user-strategy rows. Holdout macro:

| Strategy | Recall@20 | NDCG@20 |
| --- | ---: | ---: |
| S0 stale P0 | 0,04194321 | 0,02524771 |
| S1 propagation-only | 0,04238501 | 0,02538687 |
| S2 popularity | 0,04251499 | 0,02568903 |

S1−S0 ΔRecall `+0,00044180` (CI 95% `[0,00002554; 0,00099658]`) và ΔNDCG `+0,00013917` (`[0,00002926; 0,00027758]`); S2−S0 ΔNDCG `+0,00044132` (`[0,00003974; 0,00087534]`) nhưng Recall CI cắt 0; S1−S2 CI cắt 0 ở cả hai metric. Đây là chênh lệch nhỏ trên fixed warm cohort, conditional một C0/seed và không điều chỉnh nhiều so sánh. 9 tháng có 593–806 eligible users/tháng, warm-pair coverage 5,59–8,93%; không ngoại suy quality toàn MovieLens. [Monthly/CI/cost chi tiết](../research/goal04-phase-e.md). Serving-like batch ranking median S0/S1/S2 63,00/62,45/72,22 giây cho tối đa 1.000 user; S1 propagation median 0,203 giây nhưng fully charged boundary cost 405,09 giây, so S0 321,13 giây. Không gọi batch timing là single-request latency hoặc cộng timer shared ba lần. Ba runner v2 thành công cộng 30.573,64 giây execution; canceled versions có physical forward attempts chưa rõ. [Final lock](../../results/goal04_e/meta/final-lock.json) đã được [Owner nghiệm thu](../../results/goal04_e/meta/owner-acceptance.json).

## 6. Kết luận và hạn chế

Đã khóa protocol, xác minh G0/C0/P0, hoàn tất development và final holdout với 100 accepted scheduled forwards, 0 optimizer update trong D/E. Trên warm cohort, S1 cải thiện nhỏ so S0 theo macro Recall/NDCG và paired CI conditional; S2 có NDCG macro cao nhất, S1−S2 chưa tách rõ. Vì thế không tuyên bố S1 luôn tốt hơn hoặc incremental graph update gây ra chất lượng cao hơn. C0 selection dựa stale-G0 validation có thể ưu ái S0; một seed, fixed warm cohort, support đã được xem và CI không điều chỉnh multiplicity hạn chế suy rộng. RQ1 conclusions vẫn theo phạm vi D12/D13, không suy 32M từ prefix. Owner đã nghiệm thu final lock bằng [bản ghi riêng](../../results/goal04_e/meta/owner-acceptance.json).

## 7. Tài liệu tham khảo và phụ lục

**[CẦN HOÀN THIỆN]** Danh mục paper gốc về LightGCN, BPR, recommender evaluation và MovieLens theo chuẩn trích dẫn của trường; không tự chế DOI/trang. Phụ lục có thể lấy protocol, hashes, bảng monthly, run versions và lệnh verification từ [artifact recovery](../current/artifact-recovery.md) cùng [Phase E lock](../../results/goal04_e/meta/final-lock.json). Các biểu đồ hiện có: [RQ1 crossover](../report-assets/exp01_crossover.svg), [snapshot tradeoff](../report-assets/exp02_cost_staleness.svg). Figure RQ2 chưa tạo; bảng đã kiểm chứng là nguồn cho hình nếu làm sau.
