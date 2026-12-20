import streamlit as st

st.title("Hướng dẫn sử dụng")
st.markdown("""
1. Huấn luyện hai mô hình bằng notebook 03 và 04 sau khi chạy notebook 01–02; đặt `best.pt` vào `models/brand_model/` và `models/defect_model/`.
2. Xác minh annotation từng thương hiệu trong `configs/annotation_coverage.yaml`. Chạy hiệu chỉnh validation trong notebook 05, rồi chép artifact vào `configs/calibration.json`.
3. Chọn ngưỡng ở sidebar và xác nhận chỉ có một sản phẩm chính. Khi thay đổi ngưỡng đã hiệu chỉnh, kết luận chuyển sang REVIEW.
4. Tải ảnh hoặc bật camera. Đảm bảo nắp và thân chai không bị che, ảnh đủ sáng và đủ nét.
5. Xem kết quả, lý do kiểm định và tải ảnh hoặc CSV. Camera chỉ lưu khi bạn bật chức năng lưu.
6. Mở Dashboard để xem lịch sử đã lưu và xuất bảng tổng hợp.

**Chụp sản phẩm bằng camera**

- Bấm Bắt đầu kiểm định, cho phép camera và đặt một chai trong khung hình.
- Bấm Chụp và giữ khung hình để giữ ảnh cùng kết quả tương ứng. Mô hình tạm ngừng xử lý các khung mới.
- Có thể lưu kết quả vào lịch sử, tải ảnh có Bounding Box hoặc tải thông tin JSON.
- Bấm Tiếp tục camera để kiểm định sản phẩm tiếp theo. Dừng kiểm định sẽ dừng phiên camera.

**Khi gặp lỗi**

- Không tìm thấy trọng số: kiểm tra hai đường dẫn ở trang Thông tin mô hình.
- Camera không chạy: cấp quyền camera, dùng nút Bắt đầu/Dừng, dùng HTTPS/localhost và cấu hình TURN nếu mạng hạn chế WebRTC.
- Tất cả kết quả là REVIEW: xem lý do; thường do chưa hiệu chỉnh, chưa có bằng chứng annotation hoặc chưa xác nhận một sản phẩm.

PASS chỉ áp dụng cho 5 loại lỗi đã kiểm chứng trong điều kiện hệ thống hỗ trợ. Với nhiều chai trong ảnh cần bổ sung bộ định vị và tách ROI trước khi phân loại.

Lịch sử SQLite và tệp kết quả trên Streamlit Cloud có thể mất khi ứng dụng khởi động lại. Dùng cơ sở dữ liệu/lưu trữ ngoài nếu cần lưu lâu dài. Hệ thống hiện chưa xác thực người dùng; triển khai công khai cần bổ sung phân quyền cho lịch sử kiểm định.
""")
