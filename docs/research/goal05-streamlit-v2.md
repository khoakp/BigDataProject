# GOAL 05 — MovieGraph v2: triển khai và kiểm chứng

**Trạng thái:** `GOAL05_COMPLETE` — Owner đã nghiệm thu bản sửa UX demo-first trong cuộc trao đổi ngày 30/11/2026, sau khi bác giao diện research-first trước đó. GOAL 04 vẫn khóa ở commit `6cab3aacfa4277397ffa0953ee29020aa49cbb74`. Quy tắc nghiên cứu nằm trong [protocol](../current/experiment-protocol.md); báo cáo này chỉ ghi cách app dùng hiện vật đã duyệt.

## Bản sửa UX theo Owner review

| Trước | Sau sửa; dữ liệu vẫn thật |
|---|---|
| Overview mở bằng hai bảng | Ba con số quy mô có nhãn, sơ đồ canonical → graph → normalize → C0 → Top-20, timeline lịch sử riêng và nút **Bắt đầu demo**. Nguồn kỹ thuật ở expander. |
| Recommendations mở bằng Top-20 union table | User Mode mở bốn thẻ phim thật và S1 cho warm user, mỗi thẻ có hành động đánh giá; Research Mode mở ba danh sách Top-5 cùng mask. Top-20 union/rank Δ/scores vẫn nằm trong chi tiết. Form feedback dùng lại `Sandbox.record`, có ngay trên trang. |
| Graph Explorer vẽ 39 node cao | Biểu đồ hai phía 370 px với 7 phim lịch sử và phim mục tiêu; công tắc trước/sau giữ tọa độ, cạnh mới orchid luôn thấy. Tổng degree thực được ghi riêng, không gọi phần nhỏ là toàn graph. |
| Model Refresh mở bằng version table | Workspace bốn bước lấy trạng thái từ sandbox; có form rating, graph delta, nút refresh S1, Top-5 trước/sau và đối chiếu cùng mask. Sau rating, form ghi thêm được thu vào expander để kết quả trước/sau xuất hiện ngay; hash, watermark, cache nằm trong chi tiết kỹ thuật. Reset cần xác nhận và chỉ xóa phiên demo. |
| Research Lab kéo dài bằng bảng | RQ1/RQ2 thành hai tab. RQ1 có speedup và đường 1; RQ2 có tháng, CI/đường 0, coverage, chi phí theo một pha; bảng chính xác trong expander. Không thêm số liệu nghiên cứu. |

Mặc định User Mode là S1 trên user warm; cold user chỉ có S2. Chuyển mode giữ user/sandbox, mở trang mặc định một lần. Các nút điều hướng ở sidebar thay radio trang; tab và expander giảm tải nội dung. Backend C0/G0/P0/S1 và scientific protocol không đổi.

## Kiến trúc đã triển khai

| Nguồn / module | Trách nhiệm và giới hạn |
|---|---|
| `src/app/streamlit_app.py`, `navigation.py`, `theme.py`, `.streamlit/config.toml` | Một entrypoint, hai mode cùng năm trang, nút điều hướng giữ user/sandbox, màu semantic cho app và Altair. Form/radio/table native được giữ để bảo đảm bàn phím và responsive. |
| `research_data.py` | Xác minh Owner acceptance → Phase E lock → D5 lock → summary hashes, rồi đọc aggregate CSV/JSON và RQ1 CSV đã đo. Hash hoặc split sai thì fail closed. Không đọc per-user records. |
| `goal04_live.py` | Nạp và xác minh C0/G0/P0/S1/snapshot D4 v5, mapping/catalog/movie metadata; xếp hạng S0/S1/S2 dùng cùng observed-positive mask và raw Movie ID tie break. `Sandbox` ghi feedback riêng từng phiên, propagation C0 bất biến trên graph normalized sau cạnh mới, reset xóa riêng phiên. Không ghi lên cache nghiên cứu hoặc ledger chính thức. |
| `rank_compare.py`, `pages.py` | Một phép so hạng dùng chung; năm trang Overview, Recommendations, Graph Explorer, Model Refresh, Research Lab. Biểu đồ graph hai phía deterministic và giới hạn 50 node; RQ1/RQ2 và chi phí dùng đúng nguồn aggregate. |

`browser.gatherUsageStats = false` trong `.streamlit/config.toml` tránh việc Streamlit ghi telemetry vào home không có quyền ghi trong môi trường kiểm thử; nếu gói khởi tạo session lỗi, browser rơi về theme sáng và làm mất tương phản. Theme dark sau sửa được kiểm trực tiếp trong Edge: nền `rgb(20, 23, 27)`, chữ `rgb(240, 241, 243)`.

**Runtime:** từ root repository chạy `..\venv\Scripts\python.exe -m streamlit run src/app/streamlit_app.py`. Môi trường cần các thư viện trong venv dự án (Streamlit, pandas/Altair, DuckDB, PyTorch, psutil). Research Lab và Overview dùng file tracked. Ba trang suy luận cần original C0, G0, P0, S1 tháng 01/2021 và snapshot D4 v5, cùng `../ml-32m/movies.csv`; hướng dẫn vị trí và hash ở [artifact recovery](../current/artifact-recovery.md). App chỉ báo thiếu artifact, không tải/chế tác checkpoint thay thế. [Hướng dẫn sử dụng](../current/moviegraph-v2-user-guide.md) và [kịch bản 3–5 phút](../current/moviegraph-v2-instructor-walkthrough.md).

## Nguồn → biểu đồ/số liệu

| Trên app | File gốc đã khóa | Phép hiển thị |
|---|---|---|
| Macro Recall@20/NDCG@20, đường tháng | `results/goal04_d5/summary/{summary.json,monthly-quality.csv}` hoặc `results/goal04_e/summary/…` | Trung bình user trong tháng, rồi macro trên 24 development hoặc 9 holdout tháng; không gộp user-window. |
| Chênh lệch và CI 95% | `bootstrap-confidence-intervals.json` của từng split | S1−S0, S1−S2, S2−S0; đường 0; 2.000 bootstrap theo raw user, seed 7. |
| Coverage | `monthly-coverage.csv` của từng split | Tử/mẫu theo protocol; tỷ lệ trong nguồn nhân 100 và ghi `%`. |
| Chi phí | `resource-costs.csv` của từng split | Median theo pha/strategy; shared setup tách riêng, offline evaluation tách khỏi serving-like **batch** rank. |
| RQ1 | `results/raw/exp01_summary_d12.csv`, `exp01_scale2m_summary_d12.csv` | Tám dòng theo run; không ngoại suy crossover 2M sang 32M. |
| Đề xuất live | D4 v5 verified C0/P0/S1/snapshot + `ml-32m/movies.csv` | Top-20 cùng 40.666 phim, cùng observed-positive mask. Score dot product thô; S2 đếm user positive. Demo feedback/refresh tách khỏi quality lịch sử. |

Giới hạn khoa học hiển thị ngay trong Research Lab: fixed warm cohort, một C0/seed, bootstrap CI chưa hiệu chỉnh nhiều so sánh, tháng support thấp, 13 version D5 và 3 version Phase E hủy có physical forwards chưa chắc chắn, telemetry GPU/spill thiếu, October 2023 chỉ mô tả. [D5](goal04-phase-d5.md) và [Phase E](goal04-phase-e.md) giữ diễn giải chính thức.

## Bằng chứng chức năng

- CPU toy: điều hướng/mode state, hạng thiếu và dấu Δ, session isolation/idempotency, rating thấp/positive/duplicate, cache invalidation/reset, normalization lại cạnh cũ sau thêm cạnh, split/hash tamper/RQ1. Hai bài UI REC-01 cũ được cập nhật theo entrypoint GOAL 05; bài kiểm tra backend feedback lịch sử giữ nguyên.
- Real asset smoke (local, **không** tính forward nghiên cứu): D4 v5 boundary 01/01/2021 UTC, C0 hash trước/sau `840af294d00ea831…` khớp, user 8/movie 318, graph 5.128.001 → 5.128.002 cạnh sau rating 4,5; rating 2,5 không thêm cạnh. Propagation sandbox `cuda:0`: setup 1,482 s, forward 0,371 s, wall 1,976 s; đúng 1 demo forward, 0 optimizer; cache hit kế tiếp 0 forward, reset đạt. Ba Top-20 có thể giữ nguyên và trong smoke này đều giữ nguyên; không suy ra cải thiện quality. Bản ghi local bị ignore: `data/processed/goal05-real-smoke.json`.
- Browser thật trên app local: hai mode mở đúng trang mặc định, năm trang đều điều hướng được, chọn thẻ phim → ghi feedback → thấy cạnh/degree mới → refresh sandbox → đối chiếu hạng → reset có xác nhận; trạng thái thiếu artifact hiển thị hướng dẫn khôi phục. [Bảng hình ảnh bản sửa](#ảnh-bản-sửa-ux-demo-first) là tự kiểm kỹ thuật; Owner đã nghiệm thu UX sau khi xem bản sửa.
- Baseline trước bản sửa UX: `..\venv\Scripts\python.exe -X utf8 -m unittest discover -s tests -q` → **153 PASS, 0 FAIL, 0 SKIP**, 314,446 s. Hai test UI cũ kiểm entrypoint REC-01 đã được thay bằng kỳ vọng GOAL 05 theo đặc tả; backend REC-01 và các assertion khoa học còn nguyên. Có warning `fetch_record_batch` deprecated và `missing ScriptRunContext` trong AppTest, không phải lỗi test.

## Ảnh baseline research-first (lịch sử, Owner không nghiệm thu UX)

Ảnh local bị Git ignore vì có raw user/movie ID và thông tin phiên; đường dẫn tương đối dưới đây là vị trí trên máy kiểm chứng, không phải asset trong Git. Viewport thực 1440×900 và 800×900. Các PASS này chỉ là tự kiểm kỹ thuật **trước** Owner review; Owner đã bác UX vì bảng nhiều và hành trình khó dùng. Ảnh bản sửa nằm ở mục kế tiếp.

| Trang | 1440×900 | 800×900 |
|---|---|---|
| Overview | PASS · `data/processed/goal05-screenshots/overview-1440.png` | PASS · `…/overview-800.png` |
| Recommendations | PASS · `data/processed/goal05-screenshots/recommendations-1440.png` | PASS · `data/processed/goal05-screenshots/recommendations-800.png` |
| Graph Explorer | PASS · `data/processed/goal05-screenshots/graph-explorer-1440.png` | PASS · `data/processed/goal05-screenshots/graph-explorer-800.png` |
| Model Refresh | PASS · `data/processed/goal05-screenshots/model-refresh-1440.png` | PASS · `data/processed/goal05-screenshots/model-refresh-800.png` |
| Research Lab | PASS · `data/processed/goal05-screenshots/research-lab-1440.png` | PASS · `data/processed/goal05-screenshots/research-lab-800.png` |

Ảnh bổ sung cùng thư mục: `graph-edge-after-feedback-1440.png`, `refresh-after-1440.png`, `recommendations-after-{1440,800}.png`, `research-ci-800.png`, `missing-artifact-800.png`. Cả 10 ảnh baseline là PNG 1440×900 hoặc 800×900; browser ghi `overflow=0`, `exception=false`. Độ tương phản foreground/background 15,91:1, secondary/background 9,27:1. Điều này không chứng minh tính dễ dùng; Owner đã yêu cầu sửa.

## Ảnh bản sửa UX demo-first

Ảnh trong `data/processed/goal05-ux-screenshots/` bị Git ignore vì chứa ID/ngữ cảnh phiên. Đây là ảnh từ Edge headless đang chạy Streamlit local với đầu vào D4 v5 thật, viewport 1440×900 và 800×900. Mỗi ảnh được kiểm tra `overflow=0` và không có `stException`; đây là bằng chứng tự kiểm của người triển khai, tách với quyết định nghiệm thu UX của Owner.

| Trang | Desktop | 800 px |
|---|---|---|
| Overview | `overview-1440.png` | `overview-800.png` |
| Recommendations · Research Mode | `recommendations-1440.png` | `recommendations-800.png` |
| Graph Explorer · trước feedback | `graph-explorer-1440.png` | `graph-explorer-800.png` |
| Model Refresh · trước feedback | `model-refresh-1440.png` | `model-refresh-800.png` |
| Research Lab · RQ1 | `research-lab-1440.png` | `research-lab-800.png` |

Ảnh bổ sung: `research-rq2-{1440,800}.png`, `research-ci-1440.png`, `research-cost-1440.png`, `user-recommendations-1440.png`, `graph-before-1440.png`, `recommendations-after-feedback-1440.png`, `refresh-after-feedback-1440.png`, `refresh-after-propagation-1440.png`, `graph-after-1440.png`, `graph-edge-after-1440.png`, `missing-artifact-800.png`. Ảnh RQ2 dùng đúng summary holdout đã khóa; missing-artifact là một phiên riêng với `GOAL05_ASSET_ROOT` trỏ tới thư mục không có đầu vào. Biểu đồ có tooltip tên phim đầy đủ và bản chính xác ở expander.

**Lượt click cuối đã kiểm:** Overview → **Bắt đầu demo** → User Mode → thẻ phim *Shawshank Redemption, The (1994)* (Movie ID 318) → Graph Explorer trước feedback → Recommendations → rating 4,0 → **Xem thay đổi / Làm mới gợi ý** → **Làm mới gợi ý (S1)** → Graph Explorer sau feedback → reset có xác nhận. Với user 8, sandbox ghi đúng một rating và một cạnh, user degree 27→28, movie degree 26.721→26.722; cạnh orchid xuất hiện ở tọa độ cố định. Propagation CPU local 5,58 s, setup 1,87 s, wall 7,50 s, 0 optimizer; C0 hash trước/sau bằng nhau. Top-20 S1 trước/sau cùng phiên: 19 chung, 1 mới, 1 rời; đây là phép trình diễn và còn tác động của observed mask, **không phải** chất lượng offline hay kết luận nhân quả về propagation. Sau reset không còn thông báo S1 refresh và sandbox trở về không event. Các thời gian khác biệt giữa máy/phiên; không hứa tổng trình diễn cố định 3–5 phút khi phải chờ nạp private artifact/propagation.

**Kiểm tra bản sửa:** Full regression sau chỉnh sửa cuối `..\venv\Scripts\python.exe -X utf8 -m unittest discover -s tests -q` → **154 PASS, 0 FAIL, 0 SKIP**, 325,420 s. Test mới kiểm graph mục tiêu trước/sau và tọa độ cạnh; hai UI tests cũ giữ assertion chức năng, thêm đường quay lại Research Mode. SHA-256 của 24 đầu vào/lock/summary/ledger GOAL 04 khớp bản ghi trước sửa (`INTEGRITY_PASS`). Liên kết tương đối trong sáu tài liệu đã sửa/tham chiếu PASS; `git diff --check` PASS. Ảnh và click sequence là kiểm tra của người triển khai; **chưa có kiểm thử người dùng độc lập**. Owner đã nghiệm thu UX qua quyết định riêng trong chat.

## Kiểm tra repository và bàn giao

SHA-256 của 24 đầu vào/lock/summary/ledger GOAL 04 khớp bản ghi trước khi sửa app; sáu file Markdown mới/sửa có liên kết tương đối hợp lệ. `git diff --check` PASS, các file mới không có trailing whitespace; không có artifact riêng trong danh sách file Git chưa track. Ảnh, tensor, checkpoint, Parquet, DuckDB và dữ liệu theo user vẫn ngoài Git. Hạng mới khác hay không sau propagation không phải acceptance criterion. P1 poster và pan/zoom tương tác chưa triển khai; graph hai phía dùng Altair hiện tại và metadata phim thật. Giới hạn demo: một boundary D4 v5, một local checkpoint/seed; thời gian local không dự báo Kaggle/serving latency. Owner đã cho phép commit/push GOAL 05 app modules, theme, tests và tài liệu; không bao gồm artifact riêng hoặc ảnh thô.
