# Trực quan hóa kết quả đã lưu

- Chỉ trực quan hóa file đã có; không train, không suy luận và không thay cấu hình/annotation.
- Đồ thị theo epoch lấy chỉ số validation trong results.csv; test chỉ đọc từ báo cáo đã lưu.
- Mỗi run được vẽ riêng; không ghép các lần train hoặc nối thêm epoch giả.
- Epoch cao nhất trên đồ thị không tự xác định epoch của best.pt; không chọn epoch/ngưỡng bằng test.
- Kết quả test hiện là thăm dò do annotation và split còn cần rà soát; không tự bật PASS.
- Nếu mất CSV, checkpoint Ultralytics có thể còn train_results; dùng scripts.recover_training_history để xuất lịch sử thật. Không dựng đường cong từ metric cuối.
