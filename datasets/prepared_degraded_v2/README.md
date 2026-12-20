# Ảnh kém chất lượng, đúng cấu trúc `prepared_v1`

Cùng ảnh với `datasets/{train,valid,test}_degraded_v2/`, xếp lại theo cấu trúc của `datasets/prepared_v1` để các script train/eval đọc được ngay. Ảnh được biến đổi tổng hợp theo 5 nhóm: ánh sáng (`lighting`), độ phân giải (`resolution`), tô (`coloring`), vẽ (`drawing`), che lấp (`occlusion`).

| Thư mục | train | val | test |
|---|---:|---:|---:|
| `classification/<tập>/<thương hiệu>/*.png` (224×224) | 3.051 | 568 | 1.930 |
| `detection/<tập>/{images,labels}` | 1.956 | 495 | 1.545 |

`detection` chỉ có ảnh có box lỗi, vì nhãn rỗng chưa được xác minh là chai đạt. Other Brand không có box lỗi nên chỉ có trong `classification`.

`brand_manifest.csv` và `defect_manifest.csv` có đủ cột như bản gốc, thêm `group`, `type`, `level`, `source_image`. Cột `image` và `label` tính từ thư mục `datasets/`. Tên file kết thúc bằng kiểu và mức, ví dụ `coca_1415_overexposed_l2`.

Không huấn luyện chỉ bằng bộ này: hãy trộn với `prepared_v1`.

## Nguồn và giấy phép

| Thương hiệu | Nguồn | Giấy phép |
|---|---|---|
| La Vie | [Detect deformed water bottles](https://universe.roboflow.com/datq-thanh/detect-deformed-water-bottles-sy25k) (datq-thanh, Roboflow) | MIT |
| Coca-Cola | [Coca Cola Bottle](https://universe.roboflow.com/coca-cola-bottle/coca-cola-bottle) (coca-cola-bottle, Roboflow), version 9 và 14 | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| Ron 88, Other Brand | [Water Bottle Defect-Level Detection](https://www.kaggle.com/datasets/jihadakbr/water-bottle-defect-level-detection-dataset) (jihadakbr, Kaggle) | MIT |

Thay đổi so với ảnh gốc: chỉnh sáng, giảm độ phân giải, tô, vẽ, che lấp; nhãn lỗi được đổi về 5 lớp của dự án; bản `classification` được đệm và thu về 224×224.
