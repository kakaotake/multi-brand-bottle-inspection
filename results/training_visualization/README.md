# Trực quan hóa huấn luyện và đánh giá

Xem thêm [báo cáo detector theo đầy đủ danh mục Train/Validation/Test](../defect_report/README.md): Results tổng hợp của YOLO, Best Epoch đối chiếu checkpoint, Confusion Matrix validation, TP/FP/FN và ảnh Test gắn nhãn dự đoán.

Biểu đồ dùng lịch sử thật của hai checkpoint đang triển khai: **brand 13 epoch**, **defect 35 epoch**. CSV được xuất từ trường `train_results` trong `best.pt`; không huấn luyện lại và không sửa trọng số. Nguồn và SHA-256 nằm trong [history_recovery.json của brand](../training/brand_baseline/history_recovery.json) và [defect](../training/defect_baseline/history_recovery.json).

- [Bản đầy đủ: huấn luyện và đánh giá](20261208_230647_583807/): loss train/validation, chỉ số validation theo epoch, learning rate, thời gian huấn luyện; bảng và biểu đồ test đã lưu.
- [Bản tải về từ Kaggle](20261208_161110_890749/): 17 file, gồm 8 biểu đồ huấn luyện; không kèm báo cáo test. Hai lịch sử đã được đối chiếu với dữ liệu trong checkpoint.
- [Lịch sử brand dạng CSV](../training/brand_baseline/results.csv), [lịch sử defect dạng CSV](../training/defect_baseline/results.csv).
- [Notebook 07](../../notebooks/07_training_visualization.ipynb), [cell vẽ trên Kaggle](../../scripts/kaggle_visualize.py), [cell khôi phục đường dẫn](../../scripts/kaggle_visualization_recovery.py).

## Loss thương hiệu

![Loss train và validation của classifier](20261208_230647_583807/training/run_01_brand_baseline/loss_curves.png)

## Loss phát hiện lỗi

![Box, classification và DFL loss của detector](20261208_230647_583807/training/run_02_defect_baseline/loss_curves.png)

## Chỉ số validation theo epoch

![Precision, Recall và mAP theo epoch](20261208_230647_583807/training/run_02_defect_baseline/validation_metrics.png)

## AP theo lớp trên test

![AP từng loại lỗi](20261208_230647_583807/evaluation/report_01_evaluation/defect_test/per_class_ap.png)

Chỉ số theo epoch là validation; các hình test đọc từ báo cáo đánh giá riêng, không dùng test chọn epoch/ngưỡng. Tất cả kết quả hiện ở mức **thăm dò** do annotation và tính độc lập giữa các tập chưa xác minh đầy đủ. Chưa có kết quả hoàn chỉnh về unknown/cross-brand. Xem [báo cáo đánh giá](../evaluation/README.md). Các bản chạy thiếu lịch sử trước đó, ZIP, dataset ảnh và lịch sử kiểm định không được đưa vào thư mục công bố này.
