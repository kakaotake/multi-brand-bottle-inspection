# Trực quan hóa kết quả đã lưu

- Chỉ trực quan hóa file đã có; không train, không suy luận và không thay cấu hình/annotation.
- Đồ thị theo epoch lấy chỉ số validation trong results.csv; test chỉ đọc từ báo cáo đã lưu.
- Mỗi run được vẽ riêng; không ghép các lần train hoặc nối thêm epoch giả.
- Epoch cao nhất trên đồ thị không tự xác định epoch của best.pt; không chọn epoch/ngưỡng bằng test.
- Kết quả test hiện là thăm dò do annotation và split còn cần rà soát; không tự bật PASS.
- Không có loss history trong best.pt được triển khai thì cần results.csv gốc; không khôi phục đường cong từ metric cuối.
- Chưa tìm thấy báo cáo metrics.json đã lưu. Phần này không tự chạy đánh giá lại; có thể đặt EVALUATION_DIR nếu báo cáo ở vị trí khác.
