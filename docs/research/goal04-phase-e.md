# GOAL 04 Phase E — final holdout và khóa kết quả

**Trạng thái 29/11/2026:** `GOAL04_COMPLETE`. Ba repetition và 9 tháng holdout đã qua verifier độc lập; [final lock](../../results/goal04_e/meta/final-lock.json) đã được [Owner nghiệm thu](../../results/goal04_e/meta/owner-acceptance.json); bản lock gốc và kết quả khoa học giữ nguyên. Research experimentation hoàn tất. [Protocol GOAL 04](../current/experiment-protocol.md) là nguồn phương pháp; tài liệu này ghi việc thực thi và bằng chứng.

## 1. Đóng băng trước khi mở holdout

Owner cho phép Phase E sau khi [development lock](../../results/goal04_d5/meta/development-lock.json) SHA-256 `281c519701b88eb09ba60119c46e20803f937e20b43e3328ce84a295a1d39c92` được [kiểm chứng](../../results/goal04_e/meta/development-acceptance.json). D5 có 12 job, 72 repetition-boundary, 216 serving strategy-window, 72 quality strategy-window, 64.548 per-user-strategy rows, 21.516 user-window, 4.727 raw users và bootstrap 2.000 replicate. Sổ nghiệm thu ghi 73 forward theo lịch, 0 optimizer update. Job 8 recovery v3 chỉ xác nhận kết quả gốc v2; nó không tạo benchmark GPU mới. Lock D5 và hiện vật C0/G0/P0 gốc được giữ nguyên.

Ba chính sách được giữ cố định: S0 dùng P0 trên G0, S1 lan truyền C0 bất biến trên graph lịch sử tại boundary, S2 xếp hạng phim theo số user dương tính đã quan sát. Cả ba dùng đúng 40.666 phim, Top-20, cùng user, mask, labels và thứ tự tie theo raw movie ID. Tại mỗi `b`, chỉ sự kiện `< b` vào history; nhãn `[b,e)` chỉ được evaluator dùng sau khi trạng thái/ranking và serving cohort đã cố định. Không có training, fine-tuning hay refresh tháng 10/2023.

## 2. Package và phiên Kaggle

Package manifest private ở `data/processed/goal04_e_package_v2/package-manifest.json` ghi source ZIP SHA-256 `80cb33ea12405cd722a65c929b3ccf03edb8e8ab27c72c107603e893644f96dd`, execution plan canonical JSON SHA-256 `baf9b064afccd6843fca44a7c0d12c2313c735b371d1d7915e72416cb066d094`, baseline Git `f1eda2a5ec94728f918b36e1f6b44059d77ea2b8`. Gói private, tắt internet, một T4 `cuda:0` mỗi phiên. Isolated import 24 module từ ZIP giải nén và CPU smoke chín tháng PASS với 9 forward toy/0 optimizer. Full regression sau finalization: **147 tests, 0 fail, 2 skipped**; 4 test Phase E targeted PASS. Source ZIP không chứa checkpoint, full canonical Parquet, per-user holdout hay credentials.

Kaggle thêm dòng `# %% [code]` khi Owner Save Version. Bỏ đúng dòng đó thì wrapper của cả ba v2 khớp nguyên văn staging; ZIP nhúng và tập mount khớp. Repetition 1 có slug thực `khoakp/moviegraph-v2-phase-e-repetition-1/2` do Kaggle tạo theo title v1; ID logic trong receipt vẫn là `e-r1-j1`. Hai kernel còn lại là `khoakp/moviegraph-v2-e-r2-j1/2` và `khoakp/moviegraph-v2-e-r3-j1/2`.

Raw v2 tải về được giữ private/ignored ở `data/processed/goal04_e_raw_v1/rep-{1,2,3}-v2/goal04_e/`, lần lượt 142/133/133 tệp và 1.955.531.821 / 1.942.184.537 / 1.942.184.476 byte (tổng 5.839.900.834 byte). `results/goal04_e/meta/` chỉ giữ receipt/verifier hashes, sổ forward và lock; `results/goal04_e/summary/` giữ sáu bảng/JSON aggregate. Cách tách này tránh copy thêm tensor/Parquet/DuckDB hoặc per-user quality vào Git; private Kaggle output versions vẫn được giữ để khôi phục.

Ba v1 do Owner Save Version đã `CANCEL_ACKNOWLEDGED` và API không trả output; [bản ghi](../../results/goal04_e/meta/canceled-v1-evidence.json) giữ mỗi phiên 0–9 attempt **chưa xác định**. Không chọn phiên theo kết quả quality và không xem log rỗng là 0 forward. Số forward theo lịch nghiệm thu và attempt vật lý được ghi riêng.

## 3. Cổng nghiệm thu độc lập

Mỗi job phải đủ 9 cửa sổ Jan–Sep 2023, 27 serving records, 9 S1 cache/snapshot, 9 model calls, 0 optimizer và terminal replay `2023-10-01T00:00:00Z` version 34. [Verifier job](../../scripts/verify_goal04_e_job.py) kiểm receipt/journal/resource hashes, từng payload Parquet/tensor, cache identity, C0/P0 parameter hash, replay DuckDB và việc không có artifact tháng 10. R1 thêm [verifier nhãn](../../scripts/verify_goal04_e_quality.py): dựng lại replay từ canonical source, đối chiếu graph với snapshot từng boundary, tính lại exclusions/coverage và Recall@20/NDCG@20 từng user từ Top-20 đã lưu. Raw per-user, tensor, Parquet và DuckDB ở thư mục private/ignored; summary và hash mới được phép đưa vào Git.

Job `e-r2-j1` v2 đã PASS: 9 cửa sổ, 27 serving records, 9 S1 forward, không chạy quality, 0 optimizer. [Receipt/verifier](../../results/goal04_e/meta/e-r2-j1-verification.json) ghi receipt SHA-256 `d8a8015d8f98b0953beb8931af8aef72d61c49571afb245789b9fcdbcfdab3a2`, replay DuckDB SHA-256 `434bf73c3b642f09fa6c10166a5ee536d375997ce72e9d15513a7d42554de1aa`, runner 8.694,53 giây. Peak process-tree RSS 5.388.554.240 byte; RAM host khả dụng thấp nhất 27.136.450.560 byte, disk trống thấp nhất 18.789.621.760 byte, GPU free tối thiểu 95,34%. Đây là serving workload, chưa là chất lượng holdout hoặc single-request latency.

Job `e-r1-j1` v2 đã tải đủ 142 tệp và [verifier artifact](../../results/goal04_e/meta/e-r1-j1-verification.json) PASS: 9 cửa sổ, 27 serving strategy-window, 27 quality strategy-window, 9 S1 forward, 0 optimizer; cả chín snapshot/cache và replay DuckDB khớp. Receipt SHA-256 `5838a2ff39663f100eba9f2299d9f8599c4b8bf2173c2fe4eb6d5b512773aa05`. Runner 13.180,19 giây, peak process-tree RSS 5.317.054.464 byte, RAM host khả dụng thấp nhất 27.396.878.336 byte, disk trống thấp nhất 18.777.473.024 byte, GPU free tối thiểu 94,52%. [Verifier chất lượng độc lập](../../results/goal04_e/meta/e-r1-j1-quality-verification.json) PASS: dựng lại canonical history, kiểm 9 bundle nhãn/mask và tính lại Recall@20/NDCG@20 của 18.207 bản ghi user–strategy.

Job `e-r3-j1` v2 đã tải đủ 133 tệp và [verifier artifact](../../results/goal04_e/meta/e-r3-j1-verification.json) PASS: 9 cửa sổ, 27 serving strategy-window, 9 S1 forward, không có quality pass, 0 optimizer; snapshot/cache và replay DuckDB khớp. Receipt SHA-256 `6efde9d694a5ac82cf24d9599c41f258017a87e9f497ac91076f1499729f7853`. Runner 8.698,92 giây, peak process-tree RSS 5.428.948.992 byte, RAM host khả dụng thấp nhất 27.425.230.848 byte, disk trống thấp nhất 18.787.704.832 byte, GPU free tối thiểu 94,54%.

Ba runner v2 thành công cộng `30.573,64` giây (8 giờ 29 phút 33,64 giây) thời gian thực thi, **không** phải thời gian lịch vì có chạy đồng thời, và chưa gồm queue, teardown hoặc các v1 đã hủy. Peak RSS lớn nhất trong ba phiên là 5.428.948.992 byte; RAM khả dụng thấp nhất 27.136.450.560 byte, disk trống thấp nhất 18.777.473.024 byte, GPU free thấp nhất 94,52%. Quota tài khoản sau thực thi chưa có số đo Account Settings đáng tin cậy nên để `UNVERIFIED`.

## 4. Chất lượng holdout và coverage

[Finalizer](../../scripts/finalize_goal04_e.py) chạy sau ba verifier, thoát mã 0 và tạo đúng sáu [artifact tổng hợp](../../results/goal04_e/summary/summary.json): [quality theo tháng](../../results/goal04_e/summary/monthly-quality.csv), [coverage](../../results/goal04_e/summary/monthly-coverage.csv), [paired deltas](../../results/goal04_e/summary/paired-comparisons.csv), [resource costs](../../results/goal04_e/summary/resource-costs.csv), [bootstrap](../../results/goal04_e/summary/bootstrap-confidence-intervals.json) và summary. Nó kiểm lại payload của 27 snapshot/cache, fairness và denominator giữa ba repetition. Đúng 27 quality strategy-window, 81 serving strategy-window, 18.207 per-user-strategy rows, 6.069 user-window; không có cửa sổ rỗng hay quality tháng 10. Các số dưới đây làm tròn để đọc; tệp nguồn giữ precision đầy đủ.

| Tháng 2023 | Users | Labels | S0 Recall / NDCG@20 | S1 Recall / NDCG@20 | S2 Recall / NDCG@20 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 01 | 806 | 4.286 | 0,041861 / 0,028469 | 0,042481 / 0,028644 | 0,041941 / 0,028499 |
| 02 | 706 | 2.896 | 0,039049 / 0,019640 | 0,039049 / 0,019635 | 0,036330 / 0,019029 |
| 03 | 678 | 3.125 | 0,042722 / 0,022365 | 0,042599 / 0,022402 | 0,040708 / 0,021468 |
| 04 | 680 | 3.207 | 0,027977 / 0,016957 | 0,029200 / 0,017197 | 0,030232 / 0,018023 |
| 05 | 624 | 2.346 | 0,039735 / 0,021191 | 0,040216 / 0,021429 | 0,040769 / 0,021841 |
| 06 | 593 | 2.418 | 0,047027 / 0,030792 | 0,047027 / 0,030794 | 0,046594 / 0,031651 |
| 07 | 689 | 3.702 | 0,049362 / 0,029294 | 0,049413 / 0,029366 | 0,053687 / 0,030454 |
| 08 | 655 | 2.741 | 0,045489 / 0,032065 | 0,045545 / 0,032125 | 0,046168 / 0,032755 |
| 09 | 638 | 3.083 | 0,044268 / 0,026455 | 0,045935 / 0,026889 | 0,046206 / 0,027481 |

Primary là mean trên eligible users từng tháng, sau đó **macro** với 9 tháng trọng số bằng nhau. S0 macro Recall/NDCG là `0,04194321 / 0,02524771`; S1 `0,04238501 / 0,02538687`; S2 `0,04251499 / 0,02568903`. Không gộp với development hoặc dùng pooled user-window mean làm primary.

| Paired contrast (S trước trừ S sau) | Δ Recall@20; CI 95% | Δ NDCG@20; CI 95% |
| --- | --- | --- |
| S1−S0 | +0,00044180; [0,00002554, 0,00099658] | +0,00013917; [0,00002926, 0,00027758] |
| S2−S0 | +0,00057179; [−0,00060013, 0,00165875] | +0,00044132; [0,00003974, 0,00087534] |
| S1−S2 | −0,00012998; [−0,00111965, 0,00093832] | −0,00030215; [−0,00070593, 0,00008987] |

CI percentile lấy mẫu cụm theo raw user ID, giữ mọi tháng của user, 2.000/2.000 replicate hợp lệ, seed 7; có 2.436 distinct users và 6.069 user-window. S1−S0 dương nhỏ ở cả hai metric trong phép bootstrap này; S2−S0 NDCG dương nhỏ nhưng Recall CI cắt 0; S1−S2 CI cắt 0 ở cả hai metric. Đây là phân tích thăm dò, **không** điều chỉnh nhiều so sánh, không đo độ biến thiên qua seed huấn luyện hay temporal shock; CI cắt 0 không chứng minh hai phương pháp tương đương. S2 có NDCG macro cao nhất, nên không thể tuyên bố S1 luôn tốt nhất. Có tháng S1 Recall thấp hơn S0 (03) hoặc NDCG thấp hơn S0 (02); không bỏ các tháng đó.

Coverage theo ordered pair exclusions qua 9 tháng: base-cold user 327.814, omitted user 3.180, base-cold movie 12.821, omitted movie 6, already-seen positive 0, eligible 27.804 cặp. Eligible users/tháng 593–806; warm-pair coverage 5,59–8,93%, warm-user coverage 28,35–31,81%. Đây là fixed warm cohort, không đại diện chất lượng trên mọi user/movie của MovieLens 32M. Graph projection từ 5.240.273 cạnh tại 01/01 lên 5.264.994 tại 01/09 và terminal 5.268.077 tại 01/10; không có refresh tại 01/10.

Development và holdout là hai split riêng. Development 2021–2022 có macro Recall/NDCG S0 `0,03973709 / 0,02570660`, S1 `0,03987017 / 0,02575300`, S2 `0,03999890 / 0,02585328` ([D5 summary](../../results/goal04_d5/summary/summary.json)). S1−S0 dương nhỏ trong cả hai split; chỉ mô tả sự lặp lại có điều kiện trên C0/seed/cohort cố định, không coi 24+9 tháng là các lần train độc lập hoặc suy nhân quả từ chênh quality.

## 5. Chi phí, nguồn lực và sổ forward

[Resource rows](../../results/goal04_e/summary/resource-costs.csv) có 27 boundary–repetition cho mỗi strategy; bảng là **median của 27 hàng** theo từng cột, không cộng các median hoặc gán shared setup ba lần vào actual run elapsed.

| Strategy | Shared boundary setup (s) | Prepare (s) | S1 propagation (s) | Serving-like rank (s) | Fully charged if alone (s) | Offline rank rep 1 (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| S0 | 176,71 | 81,22 | — | 63,00 | 321,13 | 63,73 |
| S1 | 176,71 | 165,43 | 0,203 | 62,45 | 405,09 | 63,58 |
| S2 | 176,71 | 143,99 | — | 72,22 | 393,66 | 70,75 |

`Serving-like rank` là cả batch tối đa 1.000 user, không phải latency một request. `Prepare` gồm kiểm input/cache và setup phù hợp từng strategy; 0,203 giây chỉ là median GPU propagation S1, không đại diện toàn bộ refresh cost. Quality bundle và aggregation là workload riêng của repetition 1; timer của chúng xuất hiện lặp ở ba hàng strategy cùng boundary nên không cộng ba lần. Offline rank dùng tất cả eligible users và nhãn tương lai để chấm điểm, không gọi là serving latency. Bootstrap/finalizer chạy CPU sau các Kaggle runner; thời gian riêng của bootstrap không được instrument trong output nên không có claim định lượng về chi phí đó. R1/R2 đã từng chạy đồng thời; so chi phí giữa repetition và với D5 phải nhớ concurrency, phiên đã hủy và môi trường/đường chuẩn bị khác nhau. Không sửa benchmark hay suy causal cost–quality.

Ba runner v2 thành công cộng 30.573,64 giây thời gian thực thi; runner R1/R2/R3 lần lượt 13.180,19 / 8.694,53 / 8.698,92 giây. [Sổ forward](../../results/goal04_e/meta/forward-ledger-final.json) ghi 73 D5 +27 Phase E =100 **forward theo lịch được chấp nhận**, 0 optimizer; 3 version Phase E v1 hủy vẫn là 0–9 physical attempts *chưa xác định* mỗi phiên, cộng 13 version D5 uncertain được giữ từ ledger cũ. Không nói tổng physical attempts đúng 100. Quota tài khoản sau run `UNVERIFIED`; không dùng số quota lịch sử làm số hiện tại.

## 6. Khóa và giới hạn kết luận

[Final lock](../../results/goal04_e/meta/final-lock.json) SHA-256 `22facf2ecf2fe7872367a8303e103b7695903ac9f54b2a2e3d3104df8bc00553`, trạng thái `PREPARED_FOR_OWNER_REVIEW`, neo D5 lock SHA `281c5197…a1d39c92`, protocol SHA `0dbe29cf…d0678842b7bb0`, source ZIP SHA `80cb33ea…644f96dd`, execution plan canonical JSON SHA `baf9b064…6d094` (raw byte SHA được lưu riêng), C0/G0/P0, ba receipt, verifier R1 quality, [forward ledger](../../results/goal04_e/meta/forward-ledger-final.json) và hash sáu artifact. Lock có 27 slot S1 riêng theo repetition/boundary, không có optimizer hay October quality. Các Parquet/tensor/DuckDB/per-user rows vẫn private; [hướng dẫn khôi phục](../current/artifact-recovery.md) cần đúng private version và package.

RQ2 có bằng chứng về cải thiện nhỏ của S1 so S0 trên warm cohort này, song S2 cũng cạnh tranh mạnh và nhiều CI cắt 0; không có kết luận phương pháp nào luôn thắng. C0 được chọn qua validation trên stale G0 nên có thể ưu ái S0; support/cohort đã được xem trước nên holdout độc lập về quality, không hoàn toàn mù về coverage. Một seed, không điều chỉnh multiple comparisons, quota hiện tại chưa xác minh và phiên hủy có forward vật lý không rõ là các giới hạn cần giữ trong báo cáo. RQ1 tiếp tục dựa trên bằng chứng graph maintenance đã có; Phase E không thêm thí nghiệm RQ1.

**Owner acceptance checklist:** đối chiếu ba Kaggle v2 private và receipt hashes; xem quality/coverage của đủ 9 tháng cùng kết quả âm tính; xác nhận 2.000 paired bootstrap và giới hạn suy luận; kiểm tra tách offline/serving/shared timers, 27 accepted S1 slots/0 optimizer, canceled attempts uncertain; kiểm [final lock](../../results/goal04_e/meta/final-lock.json) và quyền truy cập private artifacts. Owner đã nghiệm thu riêng tại [owner-acceptance.json](../../results/goal04_e/meta/owner-acceptance.json); trạng thái `PREPARED_FOR_OWNER_REVIEW` trong lock là bản ghi lịch sử bất biến, không phải trạng thái hiện hành.

## 7. Giải thích cho người mới học

Development 2021–2022 giúp kiểm quy trình trước khi khóa; holdout Jan–Sep 2023 là phần chấm cuối để xem quy trình đã khóa còn đứng vững không. C0 là tham số học được, còn P0 là embedding sau khi lan truyền C0 trên G0. Khi sang đầu tháng mới, S0 tiếp tục dùng P0, S1 giữ C0 nhưng lan truyền lại trên lịch sử mới, S2 đếm phim phổ biến trong lịch sử. Ví dụ user A đã thích phim X trước ngày 01/02 thì X bị mask ở cả ba chiến lược ngày 01/02; rating thấp không làm X bị mask. Phim Y được thích đúng 01/02 chỉ là nhãn của cửa sổ tháng 2, chưa vào history lúc tạo ranking ngày 01/02.

Khoảng tin cậy bootstrap lấy mẫu theo **user**, giữ các tháng của cùng user đi cùng nhau. Nó mô tả độ bất định của chênh lệch quality trong một C0/seed cụ thể, không chứng minh quy luật nhân quả. Offline quality dùng tất cả user có nhãn tương lai và thêm thời gian chấm điểm; serving-like benchmark chọn tối đa 1.000 user từ 90 ngày lịch sử và không biết nhãn tương lai. Vì vậy thời gian offline quality không được gọi là serving latency.

Tự kiểm tra: (1) Vì sao S1 có thể đổi thứ hạng dù C0 không cập nhật? (2) Nếu một rating xảy ra đúng boundary `b`, nó thuộc history trước `b` hay cửa sổ `[b,e)`? (3) Vì sao phải dùng cùng catalog và observed-positive mask cho S0/S1/S2?
