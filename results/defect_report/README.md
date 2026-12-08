# Báo cáo huấn luyện và Test — YOLO11 Detection

**5 lớp:** loose_cap, no_cap, label_defect, underfilled, contamination. Toàn bộ kết quả là **thăm dò**, do annotation và split chưa xác minh đầy đủ. Không thay đổi cấu hình kiểm định hay tự mở PASS.

## 1. Sau huấn luyện

- [Toàn bộ chỉ số theo epoch](training/epoch_metrics.csv): Precision, Recall, mAP@50, mAP@50–95; train/val box, cls, DFL loss; 35 epoch thực tế.
- **Best Epoch: 23**, được đối chiếu duy nhất bằng 7 cột metric/loss trong checkpoint. [Bằng chứng và SHA-256](training/best_model.json), [chỉ số tại best epoch](training/best_epoch_metrics.csv), [chỉ số epoch cuối](training/last_epoch_metrics.csv).
- [Best Model — best.pt](../../models/defect_model/best.pt). Trường epoch trong checkpoint đã strip là -1; không dùng nó để suy ra chưa train.
- [Train và Validation Loss](training/loss_curves.png), [Precision/Recall/mAP theo epoch](training/validation_metrics.png).
- [Results tổng hợp YOLO](training/results.png): tạo lại bằng hàm plot_results của Ultralytics từ CSV khôi phục thật; không phải PNG gốc đã tải từ Kaggle. Đường nét đứt là đường làm mượt của Ultralytics.
- [Confusion Matrix Validation](validation/yolo/confusion_matrix.png): đã tính lại trên validation bằng best.pt, không huấn luyện lại.

Validation tính lại chạy CPU, batch 4, ảnh 640; giữ riêng với chỉ số theo epoch của lần train Kaggle và không thay bảng Test cũ. P/R/mAP có thể khác do điều kiện đánh giá; không dùng kết quả tính lại để đổi Best Epoch. Confusion Matrix Ultralytics dùng confidence 0,25 và IoU matching 0,45; TP/FP/FN vận hành ở phần Test dùng ngưỡng riêng ghi rõ bên dưới. Loss train/validation lấy từ lịch sử huấn luyện thật, không suy ra từ lần val độc lập.

## 2. Sau đánh giá Test

| Chỉ số | Giá trị |
|---|---:|
| Precision | 0.9602 |
| Recall | 0.9588 |
| mAP@0.50 | 0.9786 |
| mAP@0.50:0.95 | 0.7810 |

- [Bảng 4 chỉ số Test](test/test_metrics_summary.csv), [biểu đồ tổng hợp](test/test_metrics_summary.png).
- [AP của 5 lớp](test/per_class_ap.csv), [biểu đồ AP@50 và AP@50–95](test/AP_per_class.png).
- [Confusion Matrix](test/confusion_matrix.png), [Normalized](test/confusion_matrix_normalized.png).
- [Precision–Recall Curve](test/BoxPR_curve.png), [F1 Curve](test/BoxF1_curve.png).
- [Ảnh Test có box, lớp và confidence](test/test_predictions_grid.png); [từng ảnh và nguồn prediction](test/sample_predictions/).
- [TP / FP / FN](test/detection_counts.json): **TP 493 · FP 28 · FN 18** tại confidence 0,60 và matching class-aware IoU 0,50, từ báo cáo đã lưu. Đây là số box, không phải số chai. FP gồm dự đoán sai lớp, dư hoặc lặp; nhãn thiếu có thể gây lệch FP/FN.

P/R/mAP tổng thể là thống kê của Ultralytics; TP/FP/FN là tại ngưỡng vận hành cố định nên không ép chúng khớp với P/R tổng thể. Các ảnh có đường dẫn gốc train/images nhưng được đưa vào tập **test dẫn xuất** theo grouped resplit; đã kiểm tra từng ảnh thuộc manifest test. Không dùng Test để chọn epoch/ngưỡng.

Nguồn: results/training/defect_baseline, results/evaluation/defect_test, models/defect_model/best.pt, datasets/prepared_v1/defect_manifest.csv.

Tạo báo cáo: `python -m scripts.build_defect_report --run-validation --device cpu`. Không cần chạy lại train. Các đường cong Confusion/PR/F1 Test giữ nguyên từ lần đánh giá Kaggle trước; Validation tính lại được ghi riêng để tránh nhầm split.
