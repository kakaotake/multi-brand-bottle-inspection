# Nhận diện thương hiệu và kiểm định chất lượng chai bằng Computer Vision

Đồ án dành cho sinh viên năm 3–4 Khoa học dữ liệu: **YOLO11n-cls** nhận diện thương hiệu, **YOLO11n** phát hiện lỗi, **Streamlit + OpenCV** xử lý ảnh/video/camera và tổng hợp lịch sử. Toàn bộ dữ liệu dùng từ thư mục `data` đã cung cấp. Không có trọng số huấn luyện hoặc metric thực nghiệm được tạo giả.

## Trạng thái bàn giao

- Có mã nguồn, 6 notebook chính và 1 notebook trực quan huấn luyện, CLI, kiểm thử, giao diện tiếng Việt và hướng dẫn Kaggle/Streamlit Cloud.
- Dữ liệu gốc được giữ nguyên. Dataset huấn luyện được tạo trong `datasets/prepared_v1/`.
- Chia lại **80% train – 10% validation – 10% test theo nhóm ảnh**, phân tầng đủ 4 thương hiệu, seed 42. Các nhóm cùng nguồn/trùng/gần trùng đã xác nhận được giữ trong một tập. Vì nhóm không thể chia nhỏ, tỷ lệ thực tế có thể xấp xỉ; báo cáo cả trước và sau loại bản trùng pixel.
- Annotation đầy đủ không thể được chứng minh chỉ từ số box. Cấu hình coverage mặc định chưa xác minh; hệ thống sẽ trả REVIEW thay vì tự động PASS. Phát hiện nhãn chưa đầy đủ là kết quả kiểm tra dữ liệu, không phải lỗi ứng dụng.
- Đã có hai trọng số người dùng huấn luyện trên Kaggle và báo cáo đánh giá thật, được đối chiếu SHA-256. Hai file `best.pt`, metadata và báo cáo được lưu trong repository; không cần huấn luyện lại để chạy suy luận.

## Trọng số và kết quả hiện có

- Thương hiệu: [models/brand_model/best.pt](models/brand_model/best.pt), metadata [best.json](models/brand_model/best.json).
- Phát hiện lỗi: [models/defect_model/best.pt](models/defect_model/best.pt), metadata [best.json](models/defect_model/best.json).
- Báo cáo đánh giá: [results/evaluation/](results/evaluation/README.md). Hàng đợi rà soát dữ liệu: [results/review/](results/review/), hướng dẫn [REVIEW_WORKFLOW.md](REVIEW_WORKFLOW.md).

| Mô hình | Số ảnh test | Chỉ số từ báo cáo đã nhập |
|---|---:|---|
| Nhận diện 4 thương hiệu | 569 | Accuracy 100%; Macro F1 100% |
| Phát hiện 5 lỗi | 492 | mAP@50 97,86%; mAP@50–95 78,10% |

Đây là **kết quả thăm dò**, chưa đủ cơ sở khẳng định khả năng tổng quát hóa: annotation chưa xác minh đầy đủ và còn ứng viên ảnh gần trùng giữa các tập. Detector test có La Vie, Coca-Cola và Ron 88; Other Brand chưa có annotation lỗi đủ điều kiện. Kết quả unknown và thí nghiệm chéo thương hiệu chưa hoàn tất.

Ngưỡng được khảo sát trên validation là brand **0,25**, defect **0,60**, review **0,10**. Artifact vẫn có `calibrated:false`, `provisional:true`; cấu hình chạy ứng dụng chưa được thay bằng một chứng nhận hiệu chỉnh. Ứng dụng tiếp tục REVIEW khi thiếu bằng chứng kiểm định. Không tự sửa cờ này chỉ để mở PASS/FAIL. Lịch sử thật **13 epoch brand và 35 epoch defect** đã được xuất từ trường `train_results` trong hai checkpoint vào `results/training/`; `history_recovery.json` ghi nguồn và SHA-256. Trọng số được giữ nguyên, không huấn luyện lại.

**Vẽ biểu đồ trong notebook Kaggle đã train:** sao chép toàn bộ [scripts/kaggle_visualize.py](scripts/kaggle_visualize.py) vào một Code cell mới ở cuối notebook cũ và chạy riêng cell đó. Mã tự đọc lịch sử của hai model, không train lại, xuất PNG/CSV/ZIP đúng cấu trúc `results/training_visualization/`. Xem [hướng dẫn từng bước](KAGGLE_QUICKSTART.md#vẽ-biểu-đồ-ngay-trong-notebook-kaggle-cũ) hoặc [notebook 07](notebooks/07_training_visualization.ipynb).

**Xem biểu đồ trực tiếp trên GitHub:** [kết quả trực quan hóa huấn luyện và đánh giá](results/training_visualization/README.md), kèm CSV gốc xuất từ checkpoint và bản kết quả tải về từ Kaggle.

**Báo cáo detector theo danh mục Train → Validation → Test:** [results/defect_report/](results/defect_report/README.md), gồm 6 loss, 4 metric theo epoch, Best Epoch có bằng chứng từ checkpoint, Results tổng hợp YOLO, Confusion Matrix validation, AP 5 lớp, TP/FP/FN, PR/F1 curve và ảnh Test có box/lớp/confidence.

## Dữ liệu và kết quả kiểm tra ban đầu

Đọc `data.yaml`, `brands.yaml`, nhãn brand cấp ảnh và file YOLO thực tế. Số ảnh gốc khớp thống kê người dùng:

| Tập gốc | La Vie | Coca-Cola | Ron 88 | Other Brand | Tổng |
|---|---:|---:|---:|---:|---:|
| train | 2.537 | 622 | 1.119 | 81 | 4.359 |
| valid | 530 | 161 | 281 | 19 | 991 |
| test | 266 | 80 | 0 | 0 | 346 |
| Tổng | 3.333 | 863 | 1.400 | 100 | 5.696 |

Có **94 ảnh** trong `review_missing_annotations.txt`. Các ảnh này bị loại khỏi mọi split của detector cho đến khi có quy trình xác minh và phát hành audit mới. Các ảnh đó vẫn có thể dùng cho classifier nếu nhãn brand hợp lệ.

Bản chia dẫn xuất đã tạo trong workspace:

| Tập mới | La Vie | Coca-Cola | Ron 88 | Other Brand | Tổng |
|---|---:|---:|---:|---:|---:|
| train | 2.667 | 691 | 1.120 | 80 | 4.558 |
| valid | 333 | 86 | 140 | 10 | 569 |
| test | 333 | 86 | 140 | 10 | 569 |

Không có cặp trùng đã xác nhận vắt qua split. Còn 129.582 cặp ứng viên pHash chưa xác minh vắt qua các tập mới; đây là các cặp ứng viên, không phải số ảnh trùng đã chứng minh.

Tập test ban đầu thiếu Ron 88 và Other Brand; pipeline tiền xử lý chia lại trên bản dẫn xuất theo yêu cầu mới. Bảng chia lại, phát hiện nhãn lỗi, trùng lặp và chất lượng ảnh nằm trong `results/data_audit/` và `results/resplit/` khi chạy audit. Có 2.728 ảnh rỗng nhãn lỗi; dữ liệu hiện quan sát annotation tạp chất chỉ ở Ron 88. Không có ảnh hỏng/box không hợp lệ được phát hiện ở lần audit bàn giao.

pHash tạo rất nhiều ứng viên do các chai có bố cục giống nhau. Nếu ghép tất cả ứng viên theo pHash, gần toàn bộ Ron 88 nối thành một nhóm và không thể chia ba tập. Do đó, hệ thống xác nhận thêm trên thumbnail RGB 64×64: RMSE ≤ 3/255 và SSIM cục bộ ≥ 0.995 trước khi nối nhóm. Những cặp không đủ tiêu chí vẫn nằm trong báo cáo để người dùng xem lại; **không mặc định chúng là ảnh độc lập**. `split_summary.json` báo số ứng viên chưa xác minh còn vắt qua split. Cần rà soát ảnh theo phiên chụp/đối tượng vật lý trước khi khẳng định test hoàn toàn độc lập trong thực nghiệm nghiên cứu.

**4 brand:** `lavie`, `coca`, `ron88`, `other_brand`.

**5 lỗi theo đúng ID gốc:** `0 loose_cap`, `1 no_cap`, `2 label_defect`, `3 underfilled`, `4 contamination`.

`other_brand` là lớp được huấn luyện. `unknown` là trạng thái từ chối dự đoán khi confidence không đạt ngưỡng, không phải lớp thứ năm.

## Cấu trúc

```text
multi-brand-bottle-inspection/
├── app.py
├── pages/                         # 7 trang tiếng Việt
├── assets/style.css
├── configs/
│   ├── app.yaml
│   ├── training.yaml
│   ├── annotation_coverage.yaml
│   └── calibration.json
├── datasets/                      # Sinh ra từ dữ liệu gốc, không commit
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_data_preprocessing.ipynb
│   ├── 03_train_brand_model.ipynb
│   ├── 04_train_defect_model.ipynb
│   ├── 05_model_evaluation.ipynb
│   ├── 06_cross_brand_experiment.ipynb
│   └── 07_training_visualization.ipynb
├── models/
│   ├── brand_model/               # best.pt + best.json đã có
│   └── defect_model/              # best.pt + best.json đã có
├── src/                           # Audit, chia dữ liệu, train/eval, suy luận, IO
├── scripts/                       # CLI, không phụ thuộc notebook
├── results/                       # Audit, đánh giá, hàng đợi review; lịch sử chạy giữ local
├── tests/
├── requirements.txt
├── packages.txt
└── .streamlit/config.toml
```

## Cài đặt

Khuyến nghị Python **3.11**. Thực hiện từ thư mục dự án:

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux/macOS:
# source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Nếu máy có GPU NVIDIA, cài bản PyTorch/torchvision tương thích CUDA theo hướng dẫn chính thức trước khi cài requirements. Không cần GPU để chạy ứng dụng; `device: auto` tự chọn CPU khi CUDA không có. `requirements.txt` cố định Ultralytics 8.3.253 để dùng API YOLO11 nhất quán; lưu môi trường thực nghiệm bằng `pip freeze > results/environment.txt`.

Dữ liệu mặc định nằm cạnh thư mục dự án:

```text
cvdata/
├── data/                          # Dữ liệu gốc do bạn cung cấp
└── multi-brand-bottle-inspection/
```

Nếu đặt `data` bên trong repository, sửa `configs/app.yaml` thành `data_root: data`. CLI có `--data-root`; notebook nhận biến môi trường `DATA_ROOT`. Các đường dẫn cấu hình khác được tính từ gốc dự án, không phụ thuộc thư mục mở terminal.

## Audit, chia lại và chuẩn bị dữ liệu

```bash
python -m scripts.audit_data
python -m scripts.prepare_data
```

Hoặc chạy notebook 01 → 02. Audit kiểm tra ảnh giải mã được, thiếu nhãn, nhãn orphan, tọa độ box/ID/nan, EXIF có thể làm lệch box, hash tệp/pixel, pHash, ảnh cùng nguồn `.rf`, phân bố brand/lỗi/nguồn, độ sáng/độ nét/kích thước.

Đầu ra chính:

- `results/data_audit/manifest.csv`, `boxes.csv`, `issues.csv`.
- `duplicate_candidates.csv.gz`: đầy đủ ứng viên trùng/gần trùng, RMSE/SSIM, xác nhận nhóm và cờ qua split; nén gzip để phù hợp GitHub. Pandas đọc trực tiếp bằng `pd.read_csv(...)`.
- `brand_counts.csv`, `defect_box_counts.csv`, `defect_image_counts.csv`, `source_comparison.csv`, `summary.json`.
- `results/resplit/manifest.csv`, `split_summary.json`: nhóm, split gốc, split mới, lý do loại và số lượng thực tế.
- `datasets/prepared_v1/classification/{train,val,test}/{brand}/*.png`.
- `datasets/prepared_v1/detection/{train,val,test}/{images,labels}`, `data.yaml`.
- Manifest brand/defect và `preparation_report.json` để truy nguyên về ảnh gốc.

Script không ghi đè một dataset dẫn xuất đã có nội dung. Khi sửa coverage hoặc audit, dùng `--output datasets/prepared_v2` và sửa đường dẫn trong các lệnh train/eval tương ứng. Không chỉnh split sau khi xem kết quả test; nếu làm vậy phải phát hành phiên bản thí nghiệm mới và xem test cũ như dữ liệu phát triển.

Classifier pad toàn bộ ảnh vào khung vuông 224×224, bảo toàn nắp và thân chai. Detector giữ nguyên ảnh, box và ID. Trùng pixel được bỏ khỏi bản dùng cho model; ảnh gần giống/biến thể được gán cùng split. Những brand có ít hơn 3 nhóm độc lập sẽ bị báo lỗi thay vì chia gây rò rỉ. Cần rà soát pHash bằng ảnh thật nếu một nhóm nối quá nhiều chai khác nhau.

## Tạo thêm ảnh kém chất lượng

```bash
python -m scripts.build_degraded --split test --data-root ../data
python -m scripts.build_degraded --split train --data-root ../data
python -m scripts.build_degraded --split valid --data-root ../data
# Máy không có dữ liệu gốc: thay --data-root bằng vn-product-qc và bản xuất Roboflow của coca-cola-bottle (v9, v14):
python -m scripts.build_degraded --split test --qc-root ../vn-product-qc --coca-root datasets/coca_roboflow
```

Ảnh tạo ra luôn ở cùng tập với ảnh nguồn. Script không chạy hay đánh giá hai model của dự án. Kết quả nằm ở `datasets/{train,valid,test}_degraded_v2/`, mỗi nhóm có `images/`, `labels/`, `brands/`. Tập test tạo đủ 5 nhóm cho mỗi ảnh nguồn; train và valid chỉ tạo 1 nhóm cho mỗi ảnh nguồn.

| Nhóm | Kiểu |
|---|---|
| `lighting` | `dark`, `overexposed`, `uneven` |
| `resolution` | `lowres`, `pixelated`, `lowres_jpeg` |
| `coloring` (tô) | `highlighter`, `paint`, `spray` |
| `drawing` (vẽ) | `scribble`, `symbols`, `hatching` |
| `occlusion` (che lấp) | `object`, `tape`, `fingers` |

Mỗi kiểu có 3 mức (`l1` nhẹ, `l2` vừa, `l3` nặng). Tọa độ box giữ nguyên; vết tô, vẽ, che không phủ quá 40% bất kỳ box lỗi nào. `manifest.csv` ghi nhóm, kiểu, mức, tham số và ảnh nguồn. Các file `<tập>_<nhóm>.txt` chỉ liệt kê ảnh có box lỗi; ảnh rỗng nhãn chỉ dùng cho nhận diện thương hiệu. Để huấn luyện detector, thêm `train_all.txt` và `valid_all.txt` vào cạnh ảnh gốc trong `data.yaml` (khóa `train` và `val` nhận danh sách nhiều đường dẫn); không huấn luyện chỉ bằng ảnh kém. Đánh giá bằng `test_degraded_v2/data_<nhóm>.yaml`, và báo cáo riêng với tập test gốc.

Để có cùng cấu trúc với `prepared_v1` (`classification/`, `detection/`, hai manifest), chạy:

```bash
python -m scripts.prepare_degraded
```

Kết quả nằm ở `datasets/prepared_degraded_v2/`; hai manifest có thêm cột `group`, `type`, `level`. Lưu ý: `scripts.train` ghi đè `models/*/best.pt` sau khi huấn luyện, nên đừng trỏ `--dataset` vào riêng bộ ảnh kém nếu muốn giữ checkpoint hiện tại.

Train và test dùng chung cách biến đổi, nên kết quả trên ảnh kém tổng hợp có thể cao hơn khi gặp ảnh kém chụp thật.

## Xác minh mức đầy đủ annotation

Để xem ảnh thật kèm Bounding Box và ghi nhận quyết định theo từng lớp, dùng `python -m scripts.review_data`, rồi mở `results/review/review.html` trực tiếp bằng trình duyệt. Công cụ xuất hàng đợi nhãn rỗng, ma trận rà soát và ứng viên gần trùng; chưa có quyết định nào được mặc định là đã xác minh. Xem [REVIEW_WORKFLOW.md](REVIEW_WORKFLOW.md) để đi từ rà soát đến hiệu chỉnh chính thức.

Ngoài nhãn, cần rà soát độc lập giữa các split theo phiên chụp/đối tượng. Ghi bằng chứng ở `configs/split_review.yaml` và SHA-256 của đúng `results/resplit/manifest.csv`. Khi còn ứng viên gần trùng chưa rà soát hoặc không có metadata split, artifact hiệu chỉnh vận hành vẫn bị chặn. Có thể dùng chế độ provisional để khảo sát, nhưng artifact đó không mở PASS. Nếu cần gom lại phiên chụp, phải tạo phiên bản chia tập mới trước khi xem kết quả test.

Mở `configs/annotation_coverage.yaml`. Ví dụ cấu trúc:

```yaml
brands:
  lavie:
    complete_defects: []
    verified_negative_images: []
    evidence: ""
```

Chỉ thêm lớp vào `complete_defects` sau khi kiểm tra toàn bộ phạm vi dữ liệu của thương hiệu đó và ghi bằng chứng (ai kiểm tra, thời điểm, danh sách/phạm vi ảnh, tiêu chí). Ví dụ: xác minh mọi ảnh La Vie đã gán đủ lỗi nắp thì có thể thêm `loose_cap` và `no_cap`; không suy ra 3 lớp còn lại cũng đầy đủ.

Ảnh rỗng nhãn mặc định bị loại khỏi detector. `verified_negative_images` chỉ chứa đường dẫn ảnh tương đối tính từ dữ liệu gốc đã được xác nhận không có lỗi trong phạm vi lớp kiểm định. Không dùng danh sách này để lách loại trừ của `review_missing_annotations.txt`; cần thực hiện rà soát và phát hành phiên bản audit mới có bằng chứng trước khi thay danh sách nguồn. Không sửa annotation gốc trong quá trình tiền xử lý.

Trong trạng thái hiện tại có thể huấn luyện thăm dò trên ảnh positive có nhãn, nhưng annotation thiếu có thể tạo false negative trong train và làm lệch P/R/mAP khi đánh giá. Đánh giá chính thức và PASS chỉ được mở khi đủ điều kiện xác minh. Không biến số 0 box thành bằng chứng lỗi không tồn tại.

## Huấn luyện

```bash
python -m scripts.train brand
python -m scripts.train defect
# Thăm dò khi chưa xác minh annotation (không được dùng để mở PASS):
python -m scripts.train defect --allow-partial-labels
# Có thể điều chỉnh số epoch hoặc thiết bị:
python -m scripts.train brand --epochs 60 --device cpu
```

Notebook 03–04 có cờ `RUN_TRAINING=False` để tránh vô tình chạy train khi kiểm tra notebook; bật thành True để huấn luyện thật. Notebook 04 yêu cầu xác nhận `ACKNOWLEDGE_PARTIAL_LABELS=True` nếu chạy thăm dò trước khi hoàn tất rà soát nhãn. CLI detector yêu cầu `--allow-partial-labels` khi annotation chưa có bằng chứng đầy đủ; thí nghiệm này không tự chứng nhận chất lượng dữ liệu.

Thiết lập mặc định: 60 epoch, patience 12, batch 16, seed 42, AdamW, mô hình n, kích thước classifier 224, detector 640. Thay model thành `yolo11s-cls.pt`/`yolo11s.pt` trong `configs/training.yaml` nếu GPU đủ.

Train dùng augmentation màu/độ sáng nhẹ; tắt flip, crop, rotation, translate, mosaic, mixup, copy-paste, cutmix, erasing. Custom classifier trainer bỏ RandomResizedCrop. Custom detector trainer tắt Albumentations ngầm định, kể cả khi Kaggle đã cài thư viện đó. Validation/test không augmentation. Nhãn trong dataset gốc không thay đổi.

Checkpoint tốt nhất và metadata được sao chép vào:

```text
models/brand_model/best.pt
models/brand_model/best.json
models/defect_model/best.pt
models/defect_model/best.json
```

Training history thật nằm ở `results/training/.../results.csv`. Notebook vẽ train/validation loss từ file này.

## Chạy trên Kaggle

Trên Kaggle, launcher dùng `requirements-kaggle.txt` và constraints để giữ bộ PyTorch/torchvision GPU cùng kernel/Jupyter của phiên hiện tại. Không chạy `pip install -r requirements.txt` trên hosted notebook chỉ để huấn luyện: file đầy đủ đó dành cho môi trường ứng dụng riêng và có thể thay các gói nền của Kaggle. Phiên bản backend thực tế vẫn được ghi vào metadata thí nghiệm; khi triển khai, đối chiếu metadata nếu cần tái tạo môi trường.

**Cách tải một lần:** dùng `bottle-inspection-kaggle-bundle.zip`, bao gồm cả mã nguồn và dữ liệu gốc. Tải lên một Kaggle Dataset rồi làm theo [KAGGLE_QUICKSTART.md](KAGGLE_QUICKSTART.md): tạo Notebook mới, Add Input và chạy một cell. Có thể tạo lại ZIP bằng `python -m scripts.package_kaggle`. ZIP có ảnh gốc được lưu ngoài repository, không push dữ liệu lên GitHub.

1. Upload repository/ZIP như một Kaggle Dataset riêng; upload `data/` gốc như Dataset riêng. Bật Internet và GPU. Không dùng ảnh giả hoặc dataset thay thế.
2. Giải nén/copy mã nguồn vào `/kaggle/working/multi-brand-bottle-inspection`. Dữ liệu nguồn có thể giữ read-only trong `/kaggle/input/.../data`.
3. Chạy cell cài đặt và chỉ rõ đường dẫn:

```python
%pip install -r /kaggle/working/multi-brand-bottle-inspection/requirements.txt
import os
os.environ["PROJECT_ROOT"] = "/kaggle/working/multi-brand-bottle-inspection"
os.environ["DATA_ROOT"] = "/kaggle/input/TEN_DATASET_CUA_BAN/data"
```

4. Mở lần lượt notebook 01–06. Các biến `PROJECT_ROOT`, `DATA_ROOT`, `PREPARED_ROOT` nằm ở cell đầu mỗi notebook; thay đúng đường dẫn của bạn. Không tự chọn một dataset khác nếu thiếu đường dẫn.
5. Khi thiếu VRAM, giảm `batch` xuống 8/4 trong `configs/training.yaml`. Giữ cùng cấu hình cho các cấu hình đang so sánh.
6. Bật `RUN_TRAINING=True` ở notebook 03–04. Sau train, thực hiện notebook 05 để hiệu chỉnh/đánh giá; notebook 06 có nhiều lượt train và có thể chạy nhiều phiên Kaggle.
7. Tải `models/`, artifact calibration, coverage có bằng chứng và `results/` về máy. Ghi rõ phần nào chưa chạy; không điền metric thay thế.

## Hiệu chỉnh và đánh giá

```bash
python -m scripts.evaluate --calibrate-only
python -m scripts.evaluate
# Chỉ thăm dò nhãn chưa đầy đủ, KHÔNG dùng để mở PASS:
python -m scripts.evaluate --provisional --output results/evaluation_provisional
```

Classifier: Accuracy; precision/recall macro; macro/weighted F1; báo cáo từng lớp; confusion matrix; accepted coverage và accepted accuracy. Detector: P/R/F1 tại ngưỡng đã chọn; mAP@50, mAP@50–95, PR curve và confusion matrix từ Ultralytics; kết quả theo lớp và theo brand đủ annotation.

Ngưỡng thương hiệu chọn trên validation để đạt selective precision ≥ 0.95, tối thiểu 5 mẫu chấp nhận, ưu tiên coverage lớn nhất. Nếu không đạt, báo lỗi, không tạo ngưỡng giả. Ngưỡng detector chọn macro F1 trên validation với matching class-aware một-một, IoU 0.5. mAP tính với conf thấp 0.001 để tích phân đường PR; không nhầm nó với P/R tại ngưỡng vận hành.

Artifact nằm tại `results/evaluation/validation_calibration/calibration.json`. Chỉ sau khi xem điều kiện và kết quả hợp lệ, sao chép vào `configs/calibration.json`. Artifact lưu SHA-256 hai trọng số và `source_split: valid`; thay trọng số hoặc đổi sidebar threshold sẽ vô hiệu hóa kết luận tự động cho đến khi kiểm chứng lại. Chưa đủ annotation validation → `calibrated:false`.

Known-only validation không chứng minh hiệu quả phát hiện brand lạ. Muốn báo cáo Unknown Brand phải chạy thí nghiệm leave-one-brand-out hoặc có bộ unknown validation/test độc lập, không trùng nguồn. Không dùng test unknown để chỉnh threshold.

Notebook 05 xuất `errors.csv`, ảnh FP/FN và bảng `error_analysis_to_review.csv`. Ghi nhận xét sau khi xem lỗi thật, dẫn ảnh/bảng cụ thể. Không kết luận trước model nào tốt hơn.

## Thực nghiệm bổ sung

```bash
python -m scripts.run_experiments --mode plan
python -m scripts.run_experiments --mode cross-brand --seeds 42 123 2026
python -m scripts.run_experiments --mode unknown
```

Detector: train từng brand → cùng/khác brand; train hai brand → brand còn lại; baseline đa brand; ablation augmentation; oversampling chỉ train theo brand và theo lớp lỗi hiếm. Phạm vi lớp dùng giao annotation đầy đủ trên ba brand chính để bảng so sánh nhất quán. Nhãn dẫn xuất được lọc/remap ID riêng cho thí nghiệm; không dùng trọng số thí nghiệm ít lớp thay model triển khai 5 lớp. Validation luôn từ brand train; target-test chỉ dùng báo cáo.

Không đủ coverage → ghi rõ `blocked_missing_coverage_evidence` trong kế hoạch/kết quả; không tự bịa metric để hoàn thành bảng. Khi chạy đủ seed, notebook 06 tổng hợp mean/std.

Unknown: bốn classifier phụ leave-one-brand-out, loại hẳn brand giữ lại khỏi train, chọn threshold bằng known/heldout validation, báo AUROC, unknown recall, false acceptance và known acceptance trên test. Đây là proxy OOD; model chính vẫn huấn luyện 4 lớp bao gồm other_brand.

```bash
python -m scripts.benchmark --images ../data/test/images/TEN_ANH.jpg
python -m scripts.benchmark --video DUONG_DAN_VIDEO.mp4
```

Benchmark ảnh có warmup và mean/p50/p95 latency; video có tổng thời gian đọc/suy luận/ghi/chuyển mã. Camera xuất FPS suy luận và FPS frame thực sự được xử lý. Ghi CPU/GPU, batch, độ phân giải và phiên bản môi trường khi báo cáo tốc độ.

## So sánh model

Kế hoạch nằm trong `configs/experiments.yaml`, gồm 4 study. Mỗi lần train chỉ đổi một yếu tố so với baseline:

| Study | So sánh |
|---|---|
| `detector_models` | YOLO11 n/s/m, YOLOv8 n/s, YOLO12 n/s, RT-DETR-L; cùng dữ liệu, cùng công thức train |
| `detector_ablation` | YOLO11n: `imgsz` 960/1280, `lr0`, SGD, 100 epoch, lật ngang, scale/translate, mosaic, trộn ảnh kém 25/50/100% |
| `classifier_models` | YOLO11n/s-cls, YOLOv8n-cls, ResNet-50, EfficientNet-B0, MobileNetV3, ConvNeXt-T, ViT-B/16 |
| `classifier_ablation` | YOLO11n-cls: bỏ color jitter, trộn ảnh kém 25/50/100% |

Mọi lần train đều chạy với 3 seed (42, 123, 2026), chọn epoch theo validation sạch, rồi đo trên test sạch (tổng và theo thương hiệu) cùng test ảnh kém (tổng, theo nhóm, theo nhóm và mức). Ngoài độ chính xác còn ghi số tham số, GFLOPs, thời gian suy luận một ảnh và thời gian train. Trọng số chỉ nằm trong thư mục kết quả; `models/` không bị thay.

```bash
git lfs pull --include "datasets/prepared_v1/**"   # dữ liệu sạch lưu bằng Git LFS
python -m scripts.compare_models --list            # 102 lần train
python -m scripts.compare_models --study detector_models --seeds 42 --allow-partial-labels
python -m scripts.compare_models --study classifier_models classifier_ablation
python -m scripts.compare_models --report          # chỉ dựng lại báo cáo
# Thử nhanh đường chạy: 1 epoch, 10% ảnh train, thư mục riêng
python -m scripts.compare_models --study detector_models --run yolo11n --seeds 42 --epochs 1 --fraction 0.1 --output results/model_comparison_smoke --allow-partial-labels
```

Lần train đã xong sẽ được bỏ qua; lần bị ngắt sẽ chạy tiếp từ `last.pt`. Vì vậy khi Kaggle hết giờ, chỉ cần chạy lại đúng lệnh cũ, miễn là thư mục `results/model_comparison/runs/` vẫn còn. `--batch 8` hoặc `--batch 4` dùng cho GPU dưới 16 GB, và áp cho mọi lần train để so sánh vẫn công bằng. `--keep-going` ghi lại lần lỗi rồi chạy tiếp.

Kết quả:

- `results/model_comparison/REPORT.md`: mỗi study một bảng (trung bình ± độ lệch chuẩn, mức sụt trên ảnh kém, chi phí) kèm heatmap theo nhóm và mức.
- `summary.csv` và `metrics_long.csv`: số liệu đầy đủ.
- Classifier có thêm McNemar test so với baseline.

`.gitignore` chỉ cho commit 4 file tổng hợp này; trọng số và dữ liệu trộn thì không.

Ước tính thô trên Kaggle T4, dựa trên lần train baseline: YOLO11n khoảng 15 phút; bản `s` và `m`, RT-DETR, `imgsz` 1280 lâu hơn vài lần. Hai study detector với 3 seed cần cỡ vài chục giờ GPU. Nên chạy trước với `--seeds 42` để sàng lọc, rồi mới chạy 3 seed cho các ứng viên tốt nhất. Classifier chỉ mất vài phút mỗi lần.

Khi đọc kết quả: chênh lệch nhỏ hơn độ lệch chuẩn giữa các seed thì chưa kết luận được. Detector vẫn dùng nhãn chưa xác minh đủ (`--allow-partial-labels`), nên con số chỉ dùng để so sánh các model với nhau. Ảnh kém là ảnh tổng hợp, có thể dễ hơn ảnh kém chụp thật.

## Chạy ứng dụng

```bash
streamlit run app.py
```

Trang chủ, ảnh, video, camera, Dashboard, thông tin mô hình và hướng dẫn đều dùng tiếng Việt. Sidebar điều chỉnh confidence; cần xác nhận một sản phẩm chính. Model được `st.cache_resource` lưu bộ nhớ và có khóa khi dùng chung; không nạp lại mỗi frame. Thiếu/sai trọng số có thông báo rõ.

- **Ảnh:** JPG/JPEG/PNG, xem ảnh gốc/kết quả, brand/probability, Bounding Box và lý do, tải PNG. Kết quả JSON/ảnh được lưu vào `results/inspections/`.
- **Video:** MP4/AVI/MOV, xử lý mọi frame, thanh tiến độ, video H.264 xem được trong trình duyệt, CSV từng frame. Video xuất không kèm audio.
- **Camera:** streamlit-webrtc lấy camera trình duyệt, có bật/tắt, FPS, lưu CSV phiên. Không mở camera server bằng `cv2.VideoCapture(0)`. Callback không gọi Streamlit; hàng đợi có giới hạn và báo số frame lưu bị bỏ nếu UI không thu kịp.
- **Dashboard:** số lượt, PASS/FAIL/REVIEW, brand, tần suất box lỗi, tỷ lệ frame phát hiện lỗi theo brand, latency, lịch sử và xuất CSV. Đây là thống kê sử dụng, không phải accuracy trên test.

CSV video tối thiểu gồm `frame_id`, `timestamp` (giây), `brand`, `brand_confidence`, `defect_count`, `defect_types`, `defect_confidences`, `inspection_status`, `inference_time_ms`; thêm box và lý do. Các cột danh sách dùng JSON. Frame ID bắt đầu từ 0; timestamp lấy từ decoder, fallback frame/FPS. Số frame lỗi không phải số sản phẩm lỗi. Muốn đếm chai riêng biệt cần detector chai + ROI + tracking bổ sung.

## Quy tắc quyết định

1. Ảnh không đủ chất lượng hoặc chưa xác nhận một sản phẩm → REVIEW.
2. Brand confidence dưới ngưỡng → `unknown`, REVIEW.
3. Hai trọng số/ngưỡng chưa hiệu chỉnh validation tương ứng → REVIEW.
4. Phát hiện ít nhất một lỗi confidence cao thuộc lớp đã kiểm chứng trên brand đó → FAIL.
5. Chỉ có lỗi chưa được kiểm chứng, vùng nghi lỗi confidence thấp hoặc coverage chưa đủ 5 lớp → REVIEW.
6. Đủ các điều kiện trên, coverage đủ 5 lớp, split đã rà soát và không có lỗi/vùng nghi lỗi → PASS.

Ngưỡng kiểm tra độ nét/ánh sáng chỉ là heuristic sàng lọc, cần đánh giá lại trong điều kiện chụp thực tế. Pipeline không tự phát hiện số chai trong ảnh; xác nhận một sản phẩm là điều kiện sử dụng hiện tại. PASS không phải chứng nhận mọi khía cạnh chất lượng ngoài 5 lớp lỗi.

## Streamlit Cloud

1. Đưa repository lên GitHub. Không commit dữ liệu gốc, dataset dẫn xuất, lịch sử, video hay secrets.
2. Repository đã có hai checkpoint triển khai `models/brand_model/best.pt` và `models/defect_model/best.pt`, kèm `best.json`. Khi huấn luyện lại, thay checkpoint và metadata cùng nhau, chạy lại đánh giá/hiệu chỉnh rồi cập nhật báo cáo. Các checkpoint phụ, dữ liệu ảnh sao chép, lịch sử kiểm định và file ZIP vẫn bị loại khỏi Git.
3. Đặt coverage có bằng chứng và artifact calibration đúng SHA-256 cùng phiên bản trọng số.
4. Chọn `app.py`, Python 3.11; Cloud cài `requirements.txt` và `packages.txt`. Ứng dụng suy luận không cần dataset gốc.
5. WebRTC cần HTTPS và quyền camera. STUN mặc định có thể đủ; nếu mạng hạn chế, cấu hình TURN trong **Secrets**, không commit mật khẩu:

```toml
[rtc_configuration]
iceServers = [
  { urls = ["stun:stun.l.google.com:19302"] },
  { urls = ["turn:YOUR_TURN_HOST:3478"], username = "YOUR_USER", credential = "YOUR_SECRET" }
]
```

SQLite/tệp cục bộ trên Cloud là lưu trữ tạm, có thể mất khi restart. Cần lưu bền vững và phân quyền theo người dùng nếu triển khai nhiều người. Lịch sử mặc định dùng chung trong một app; không đưa dữ liệu nhạy cảm lên bản công khai chưa có phân quyền.

## Kiểm thử và tính tái lập

```bash
python -m pytest -q
python -m scripts.validate_project
# Kiểm tra bàn giao với dữ liệu/ảnh dẫn xuất đang có trong workspace:
python -m pytest -q --junitxml=results/test_report.xml
python -m scripts.verify_delivery
```

Kiểm thử chức năng bao phủ: YOLO box không hợp lệ; nhóm không rò rỉ và đủ brand; exclusion ảnh cần review; không suy diễn negative; matching IoU một-một; selection threshold; unknown khác other_brand; điều kiện PASS/FAIL/REVIEW; SQLite chống lưu lặp; xử lý đủ frame và xuất H.264/CSV; trang chủ chạy khi chưa có weights. Stub/ảnh mảng trong unit test chỉ là fixture kiểm thử, không được đưa vào dataset hoặc metric thực nghiệm.

`scripts.validate_project` kiểm tra cú pháp notebook, tên lớp và đường dẫn model/cấu hình. Notebook được quản lý từ `scripts/build_notebooks.py`; sau khi sửa nguồn cell, dùng `python -m scripts.build_notebooks` để tạo lại (lệnh này xóa output notebook cũ, nên chỉ dùng khi muốn rebuild).

`results/verification.json` ghi kết quả kiểm tra bàn giao thực tế: hash nguồn/bản sao, hash trọng số so với metadata/báo cáo đánh giá, cell notebook đã chạy, phiên bản thư viện và số kiểm thử vượt qua. Các output notebook lưu trong repository là lần kiểm tra luồng với cờ huấn luyện/đánh giá tắt; trọng số và báo cáo đánh giá hiện có được nhập từ lần chạy thật trên Kaggle. Chưa kiểm tra camera bằng thiết bị/mạng thực; callback camera, hàng đợi lưu và giao diện đã được kiểm thử bằng fixture chức năng. Dùng `python -m scripts.build_notebooks --preserve-outputs` khi muốn giữ output của các cell không đổi.

`python -m scripts.package_project` tạo ZIP ứng dụng có hai checkpoint và báo cáo đánh giá/rà soát, loại các bản sao dataset và lịch sử kiểm định. `python -m scripts.package_kaggle` tạo gói huấn luyện gồm mã nguồn + dữ liệu gốc, không kèm checkpoint đã huấn luyện.

## Nguồn kỹ thuật và giấy phép

- [Ultralytics YOLO11](https://docs.ultralytics.com/models/yolo11/), [Classification](https://docs.ultralytics.com/tasks/classify/), [Detection](https://docs.ultralytics.com/tasks/detect/).
- [Train settings](https://docs.ultralytics.com/modes/train/), [Validation metrics](https://docs.ultralytics.com/modes/val/), [API v8.3.253](https://github.com/ultralytics/ultralytics/tree/v8.3.253).
- [Streamlit](https://docs.streamlit.io/), [streamlit-webrtc](https://github.com/whitphx/streamlit-webrtc).

Ultralytics được phân phối theo AGPL-3.0 hoặc giấy phép thương mại; xem [điều khoản chính thức](https://www.ultralytics.com/license). Không có thông tin giấy phép của bộ ảnh gốc trong yêu cầu: cần xác minh quyền chia sẻ trước khi công khai dữ liệu/trọng số liên quan. Repository này không tự cấp giấy phép cho ảnh gốc.
