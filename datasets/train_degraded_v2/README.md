# Ảnh train kém chất lượng (v2)

3.051 ảnh tạo từ 3.051 khung hình thuộc tập train (mỗi khung hình 1 ảnh), chia 5 nhóm: `lighting`, `resolution`, `coloring`, `drawing`, `occlusion`. Đây là ảnh biến đổi tổng hợp, dùng cho huấn luyện **cùng với** ảnh gốc, không thay thế ảnh gốc. `train_all.txt` liệt kê ảnh có box lỗi. Xem nhanh: `preview.jpg`. Chi tiết từng ảnh: `manifest.csv`.

## Nguồn và giấy phép

| Thương hiệu | Nguồn | Giấy phép |
|---|---|---|
| La Vie | [Detect deformed water bottles](https://universe.roboflow.com/datq-thanh/detect-deformed-water-bottles-sy25k) (datq-thanh, Roboflow) | MIT |
| Coca-Cola | [Coca Cola Bottle](https://universe.roboflow.com/coca-cola-bottle/coca-cola-bottle) (coca-cola-bottle, Roboflow), version 9 và 14 | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| Ron 88, Other Brand | [Water Bottle Defect-Level Detection](https://www.kaggle.com/datasets/jihadakbr/water-bottle-defect-level-detection-dataset) (jihadakbr, Kaggle) | MIT |

Thay đổi so với ảnh gốc: chỉnh sáng, giảm độ phân giải, tô, vẽ, che lấp; nhãn lỗi được đổi về 5 lớp của dự án.
