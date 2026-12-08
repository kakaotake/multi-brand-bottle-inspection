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

Lần sau không cần upload lại Dataset: chỉ Add Input Dataset cũ vào Notebook mới. Không phải lần nào cũng tải lại 670 MB từ máy.

Hướng dẫn chính thức: [Kaggle Datasets](https://www.kaggle.com/docs/datasets), [Kaggle Notebooks](https://www.kaggle.com/docs/notebooks).
