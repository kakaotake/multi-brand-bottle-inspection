# Kết quả đánh giá nhập từ Kaggle

Các báo cáo trong thư mục này được tải về từ lần đánh giá thật bằng hai trọng số triển khai. File JSON/CSV và hình được giữ nguyên; các thư mục `dataset*` chứa bản sao ảnh/nhãn dùng khi đánh giá được giữ ở máy, không đưa lên GitHub.

| Mô hình | SHA-256 của `best.pt` | Split | Số ảnh |
|---|---|---|---:|
| Brand | `4162603aa749e31f77304b74d933d0df0ed1e1d2b52958ec279ed295c2bc23d2` | test | 569 |
| Defect | `cb899e0a7486950dca1ef162c3175594f81194abeee495fcaaf1aa06df03709f` | test | 492 |

- [brand_test/metrics.json](brand_test/metrics.json): Accuracy, macro Precision/Recall/F1 và weighted F1 đều bằng 1,0 trên bốn lớp đã học. Có predictions, errors và confusion matrix; kết quả này chưa đánh giá unknown.
- [defect_test/metrics.json](defect_test/metrics.json): Precision 0,96017; Recall 0,95884; mAP@50 0,97864; mAP@50–95 0,78099 theo Ultralytics. P/R này là thống kê từ bộ đánh giá Ultralytics; xem [per_class_operating_metrics.csv](defect_test/per_class_operating_metrics.csv) và [per_brand_operating_metrics.csv](defect_test/per_brand_operating_metrics.csv) để xem kết quả tại ngưỡng vận hành 0,60.
- Các thư mục `yolo_*` chứa PR curve, confusion matrix và hình minh họa dự đoán trên các batch đánh giá.
- [validation_calibration/calibration.json](validation_calibration/calibration.json): lựa chọn ngưỡng từ validation, không dùng test để chọn ngưỡng. `calibrated:false`, `provisional:true`, `split_verified:false`, chưa có brand xác minh đầy đủ annotation. Các CSV cùng thư mục ghi quá trình tìm ngưỡng.

**Giới hạn:** annotation lỗi chưa có bằng chứng đầy đủ theo thương hiệu; thiếu nhãn có thể làm lệch FP/FN và AP. Các cặp ảnh gần trùng giữa các split chưa được rà soát hết. Vì vậy toàn bộ kết quả hiện được xem là thăm dò, bao gồm cả Accuracy thương hiệu 100%. Không dùng báo cáo này để tự bật PASS. Hàng đợi rà soát nằm trong [../review/](../review/); quy trình tại [../../REVIEW_WORKFLOW.md](../../REVIEW_WORKFLOW.md).

Bộ báo cáo đánh giá ban đầu không kèm CSV loss. Sau đó đã xuất lại lịch sử thật từ trường `train_results` trong hai checkpoint: brand 13 epoch, defect 35 epoch, lưu trong `results/training/` kèm `history_recovery.json` ghi SHA-256 và nguồn. Không train lại hay sửa trọng số. Thí nghiệm chéo thương hiệu và unknown chưa có kết quả hoàn chỉnh; [../experiments/plan.json](../experiments/plan.json) chỉ là kế hoạch có trạng thái thiếu bằng chứng coverage.
