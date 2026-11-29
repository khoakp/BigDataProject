# MovieGraph v2 — kịch bản trình bày 3–5 phút

1. Mở Overview ở Research Mode. Chỉ ba con số: 32.000.204 rating nguồn, 49.587 user và 40.666 phim của fixed cohort. Dùng dòng chảy phía dưới giải thích rating → graph → chuẩn hóa → C0 cố định → gợi ý. Dòng thời gian là nghiên cứu lịch sử, tách khỏi sandbox.
2. Bấm **Bắt đầu demo**; chuyển User Mode. Chọn user thật, đọc vài phim gợi ý bằng tên/thể loại. Chọn **Đánh giá phim này** hoặc dùng form cùng trang. Ghi rating 4,0 cho phim chưa positive. Nói rõ rating thấp và rating lặp không thêm cạnh.
3. Bấm **Xem thay đổi / Làm mới gợi ý**. Workspace đánh dấu từng bước bằng trạng thái thật. Graph Explorer có thể bật trước/sau: đúng một cạnh orchid, user/movie degree tăng một; chỉ 8–12 node được vẽ, không phải toàn graph.
4. Bấm **Làm mới gợi ý (S1)**. Chỉ ra C0 không đổi, optimizer bằng 0, thời gian propagation đo ở máy local. Đọc Top-5 trước/sau và so S0/S1/S2 cùng mask hiện tại; danh sách giữ nguyên vẫn là kết quả hợp lệ. Mở chi tiết kỹ thuật khi giảng viên hỏi về checkpoint/cache. Reset sandbox có xác nhận.
5. Vào Research Lab: tab RQ1 có đường speedup = 1 và run 2M riêng; tab RQ2 có đường chất lượng tháng, CI qua/không qua 0 và chi phí theo từng pha. Nêu S1−S0 nhỏ, S2 cạnh tranh; fixed cohort/một C0/seed và CI chưa điều chỉnh nhiều so sánh giới hạn kết luận.

Theo [hướng dẫn sử dụng](moviegraph-v2-user-guide.md); nguồn khoa học chi tiết ở [Phase E](../research/goal04-phase-e.md). Thời gian 3–5 phút không bao gồm chờ nạp artifact hoặc propagation local.
