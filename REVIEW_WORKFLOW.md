# Hoàn tất điều kiện kiểm định

Huấn luyện và đánh giá thăm dò đã có, nhưng nguồn dữ liệu hiện chưa đủ bằng chứng để bật PASS tự động. Không thể hoàn tất việc xác minh chỉ bằng đổi một cờ JSON.

## 1. Xem và rà soát nhãn trên ảnh thật

Trước hết thống nhất tiêu chí: mực nước chuẩn theo loại chai, dấu hiệu nắp lỏng, mức lỗi nhãn chấp nhận, tạp chất nhìn thấy được và điều kiện ảnh đủ rõ. Nếu không biết chuẩn hoặc vùng cần kiểm tra bị che/không nhìn thấy, ghi “Chưa xác định”; không dùng dự đoán của chính model làm ground truth để xác minh model đó.

Từ thư mục dự án, chạy `python -m scripts.review_data`. Công cụ chỉ đọc dữ liệu gốc, tạo báo cáo trong `results/review/`.

Mở trực tiếp `results/review/review.html` bằng trình duyệt trên máy đang có thư mục `data`. Không cần GPU hay chạy server. Nhập tên người rà soát, chọn thương hiệu, xem ảnh với Bounding Box gốc, đánh dấu từng lớp:

- **Đủ nhãn:** mọi lỗi nhìn thấy thuộc lớp đó đã có box phù hợp; không có lỗi bị bỏ sót trong phạm vi ảnh đủ rõ.
- **Thiếu/sai annotation:** thấy lỗi chưa có box hoặc box/ID sai; cần sửa trong một phiên bản dữ liệu mới.
- **Chưa xác định:** ảnh mờ, che khuất, vùng cần kiểm tra không nhìn thấy hoặc không đủ cơ sở kết luận.
- **Chưa rà soát:** mặc định; không được xem là xác nhận không lỗi.

Có thể rà soát từng lớp trước. Không cần đánh dấu đủ 5 lớp nếu chỉ kiểm chứng được một số lớp. Chỉ ảnh rỗng nhãn đã được xác nhận cho cả 5 lớp mới có thể được đề xuất làm negative. 94 ảnh trong review list vẫn bị loại khỏi detector của phiên bản hiện tại.

Tải `annotation_decisions.json` từ trang và đặt vào `results/review/`. Khi mở lại trang có thể nạp JSON để tiếp tục công việc. Sau đó chạy:

```powershell
& ..\.runtime\python\python.exe -m scripts.review_data --decisions results/review/annotation_decisions.json
```

Công cụ kiểm tra hash ảnh/nhãn và xuất `annotation_review_summary.csv` cùng `annotation_coverage.proposed.yaml`. Chỉ lớp được rà soát đầy đủ trong phạm vi thương hiệu và có mẫu positive được gán nhãn mới được đề xuất. Các cấu hình đang hoạt động không tự thay đổi. Xem đề xuất và bằng chứng trước khi cập nhật `configs/annotation_coverage.yaml`.

Nếu một thương hiệu thiếu dữ liệu positive cho một loại lỗi, cần bổ sung ảnh thật đã gán nhãn để kiểm chứng khả năng nhận diện lỗi đó. Xác nhận không thấy lỗi trong các ảnh hiện tại không chứng minh model nhận diện được lỗi chưa có mẫu trên thương hiệu ấy.

## 2. Xác minh ảnh nguồn, phiên chụp và cách chia tập

`cross_split_candidates.csv.gz` chứa đầy đủ ứng viên gần trùng vắt qua các tập. Trang HTML chỉ hiển thị một mẫu để xem nhanh; mẫu đó không đủ xác nhận toàn bộ split độc lập.

Ghi nhóm ảnh cùng nguồn, cùng phiên chụp/cùng đối tượng vật lý vào `capture_groups_to_review.csv`. Không bỏ qua tính liên quan giữa các frame chỉ vì hash pixel khác. Nếu một nhóm chưa thể tách thành các đơn vị độc lập cho train/validation/test, cần thêm các phiên chụp thật; không chia ngẫu nhiên các frame gần giống để tạo test đẹp.

Chỉ ghi bằng chứng thực tế và SHA-256 của đúng `results/resplit/manifest.csv` vào `configs/split_review.yaml` sau khi đã rà soát. Nếu cần đổi nhóm/chia lại tập, tạo bản dữ liệu dẫn xuất mới và train lại: checkpoint cũ có thể đã nhìn thấy ảnh thuộc validation/test mới. Test đã dùng để xem và điều chỉnh model không còn là test độc lập cho vòng điều chỉnh đó.

## 3. Tạo phiên bản dữ liệu, huấn luyện và hiệu chỉnh

Nếu đã sửa nhãn trong bản dữ liệu mới hoặc xác minh thêm negative, tạo `datasets/prepared_v2` thay vì ghi đè `prepared_v1`. Giữ nguyên dữ liệu gốc. Chạy audit/chia tập lại khi nguồn hoặc nhóm thay đổi, ghi lại seed và manifest.

Huấn luyện lại nếu nhãn hoặc thành phần train/validation/test thay đổi. Sau khi có bằng chứng coverage/split hợp lệ, chọn ngưỡng chỉ trên validation bằng notebook 05 ở `PROVISIONAL=False` hoặc CLI `scripts.evaluate --calibrate-only` với đúng đường dẫn dữ liệu phiên bản mới. Nếu script vẫn trả `calibrated:false`, đọc lý do và xử lý dữ liệu tương ứng.

Chỉ artifact do đánh giá hợp lệ tạo ra với `calibrated:true`, `source_split: valid` và hash khớp hai trọng số mới được đưa vào `configs/calibration.json`. Dùng đúng các ngưỡng đó trong sidebar. Thương hiệu thiếu lớp lỗi đã kiểm chứng, ảnh kém hoặc unknown vẫn phải REVIEW; không phải mọi brand đều được bật PASS cùng lúc.

## Trạng thái hiện tại

Trong lúc chưa hoàn tất các bước trên, ứng dụng vẫn hiển thị thương hiệu, vùng nghi lỗi và confidence để demo dự đoán. Kết luận kiểm định giữ REVIEW theo yêu cầu kiểm tra dữ liệu ban đầu. Bộ công cụ rà soát không tạo annotation, không ký bằng chứng thay người rà soát và không kích hoạt PASS.
