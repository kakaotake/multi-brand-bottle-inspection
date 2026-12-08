# Một lần tải cả dự án và dữ liệu lên Kaggle

File `bottle-inspection-kaggle-bundle.zip` chứa mã nguồn cùng toàn bộ 5.696 ảnh và nhãn gốc. Không chứa Python portable, Git, bản ảnh tiền xử lý bị lặp hoặc trọng số giả. Không cần tải từng ảnh, thư mục hay notebook riêng.

1. Vào Kaggle → Datasets → New Dataset. Chọn **Private**, tải file ZIP này lên và tạo Dataset. Kaggle giải nén ZIP, giữ nguyên cấu trúc thư mục.
2. Tạo một Notebook Python mới. Chọn **Add Input** và thêm Dataset vừa tạo.
3. Bật **Internet** và một **GPU** trong Settings/Session options.
4. Dán cell sau rồi chạy. Cell tự tìm dự án và dữ liệu, cài thư viện, tạo bản chia 80/10/10 và huấn luyện. Không cần sửa slug Dataset hoặc đường dẫn `/kaggle/input`.

```python
from pathlib import Path
import subprocess
import sys

EPOCHS = 60       # Có thể đặt 1 để kiểm tra luồng trước; 1 epoch không phải model hoàn chỉnh.
BATCH = 16       # Giảm 8/4 nếu GPU thiếu bộ nhớ.
TASK = "both"    # "prepare", "brand", "defect", "both"

# Chỉ đổi True nếu chấp nhận train THĂM DÒ với annotation chưa được xác minh đầy đủ.
# Những ảnh trong review list và ảnh rỗng nhãn chưa xác minh vẫn bị loại khỏi detector.
ALLOW_PARTIAL_LABELS = False

matches = [p for p in Path("/kaggle/input").rglob("kaggle_run.py")
           if p.parent.name == "scripts" and (p.parent.parent/"configs/app.yaml").is_file()]
assert len(matches) == 1, "Hãy Add Input đúng một Dataset ZIP đã đóng gói."
command = [sys.executable, str(matches[0]), "--task", TASK, "--epochs", str(EPOCHS),
           "--batch", str(BATCH), "--require-gpu"]
if ALLOW_PARTIAL_LABELS:
    command.append("--allow-partial-labels")
subprocess.run(command, check=True)
```

Dữ liệu hiện chưa có bằng chứng annotation đầy đủ, nên chạy `TASK="both"`/`"defect"` cần chọn `ALLOW_PARTIAL_LABELS=True` để train thăm dò, hoặc hoàn tất xác minh coverage trước. Với `TASK="brand"`/`"prepare"`, không cần bật cờ này.

Mã nguồn và kết quả ghi tại `/kaggle/working/multi-brand-bottle-inspection`. Ảnh gốc giữ read-only trong `/kaggle/input`.

Launcher hiện dùng `requirements-kaggle.txt`, chỉ cài thư viện huấn luyện/tiền xử lý. Các phiên bản PyTorch, torchvision và kernel/Jupyter đang có được giữ bằng constraints; không cài Streamlit/WebRTC hoặc thay kernel để train. `requirements.txt` đầy đủ dành cho môi trường ứng dụng riêng.

Nếu thấy `Successfully installed ...` và `CUDA: True`, bước cài đặt/GPU đã qua; chưa có dòng epoch thì chưa thể kết luận model đã train. Các dòng `ERROR: pip's dependency resolver ... conflicts` cần đọc cùng mã thoát/traceback và tiến độ sau đó. Không khởi động lại một cell đang huấn luyện chỉ vì log pip cũ có màu đỏ.

Sau khi huấn luyện, tải `/kaggle/working/bottle-trained-models.zip`. File này chứa `models/brand_model/best.pt`, `models/defect_model/best.pt` của các task đã chạy và training history thật. Thực hiện notebook 05 để đánh giá/hiệu chỉnh; notebook 06 cho các thí nghiệm bổ sung. Không bật PASS trước khi hoàn thành rà soát annotation, ảnh gần trùng và hiệu chỉnh validation.

## Vẽ biểu đồ ngay trong notebook Kaggle cũ

1. Mở [scripts/kaggle_visualize.py](scripts/kaggle_visualize.py) trên máy, **Ctrl+A → Ctrl+C** toàn bộ mã Python.
2. Mở notebook Kaggle đã train. Cuộn xuống dưới cùng, bấm **+ Code**, dán mã rồi **chạy riêng cell mới**. Không cần Run All hoặc chạy lại cell huấn luyện.
3. Mã tự đọc `results/training/*/results.csv` của cả hai model và các thư mục `results/evaluation*`. Biểu đồ hiện ngay bên dưới cell: loss train/validation, Accuracy validation hoặc P/R/mAP theo epoch, learning rate, thời gian huấn luyện; AP/P/R/F1 theo lớp và confusion matrix/PR curve đã lưu nếu có báo cáo đánh giá.
4. Cuối cell có đường dẫn `bottle-training-visualization-<timestamp>.zip`. Tải qua **Output/Files** của Kaggle; có thể cần làm mới danh sách file. Giải nén ZIP **vào thư mục gốc `multi-brand-bottle-inspection`** vì ZIP đã chứa đường dẫn `results/training_visualization/<timestamp>/...`.

Đây là cell độc lập: vẫn chạy được khi Dataset đã upload chứa mã nguồn cũ, không cần upload lại dự án, cài thư viện hay bật GPU/Internet để vẽ. Phiên bản hiện tại tìm thêm lịch sử và báo cáo trong `/kaggle/working`, `/kaggle/input`, kể cả Saved Output chỉ có kết quả mà không có thư mục dự án. Khi không có CSV rời, mã tìm `bottle-trained-models*.zip` và chỉ lấy CSV huấn luyện ra để vẽ. Kết quả mới luôn ghi vào Working khi nguồn nằm trong Input. Nếu có nhiều run, mỗi run có biểu đồ và bảng tóm tắt riêng; không tự gộp các lần train.

**Nếu đã dán phiên bản cũ và gặp `FileNotFoundError: Chưa tìm thấy thư mục dự án`:** giữ nguyên cell lỗi, mở [scripts/kaggle_visualization_recovery.py](scripts/kaggle_visualization_recovery.py), sao chép toàn bộ vào **một Code cell mới** rồi chạy. Cell này dùng lại các hàm vẽ đã được khai báo trước khi lỗi xảy ra; không cần dán lại file dài. Nó tìm CSV, ZIP huấn luyện và báo cáo trong cả Working lẫn Input. Nếu các nguồn hiện tại không có lịch sử, cần thêm Saved Output của lần train hoặc ZIP đã tải về vào Input; Dataset ảnh gốc không tự khôi phục kết quả đã mất.

Nếu muốn mở thành notebook riêng, dùng [notebooks/07_training_visualization.ipynb](notebooks/07_training_visualization.ipynb), gồm cùng mã và phần cấu hình. Cell chạy cuối mặc định `SHOW_ORIGINAL_PLOTS=False` để bớt ảnh lặp; đổi `True` để xem thêm PNG/JPG do Ultralytics xuất.

Nếu Kaggle đã reset và mất `results.csv`, lấy lại `results/training/` từ **Saved Output** hoặc `bottle-trained-models.zip` đã tải sau train. Nếu chỉ còn checkpoint, kiểm tra trường **`train_results`**: hai `best.pt` hiện tại thực tế còn lưu đủ 13 epoch brand và 35 epoch defect. Chạy `python -m scripts.recover_training_history` trên máy có hai checkpoint để xuất CSV và gói nhỏ `bottle-trained-models-history-recovered.zip`. Script giữ nguyên trọng số, ghi SHA-256 và không ghi đè CSV đang có. Gói đã xuất trong workspace chỉ khoảng 5 KB: đưa vào Kaggle Input và chạy lại cell khôi phục, không cần train lại hoặc tải cả dự án. Chỉ khi không còn CSV/ZIP/Saved Output **và** checkpoint không có `train_results` mới không thể khôi phục đường cong cũ. Metric tổng kết đơn lẻ không thay thế lịch sử theo epoch.

Lần sau không cần upload lại Dataset: chỉ Add Input Dataset cũ vào Notebook mới. Không phải lần nào cũng tải lại 670 MB từ máy.

Hướng dẫn chính thức: [Kaggle Datasets](https://www.kaggle.com/docs/datasets), [Kaggle Notebooks](https://www.kaggle.com/docs/notebooks).
