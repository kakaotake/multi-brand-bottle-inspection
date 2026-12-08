from pathlib import Path
from src.utils import DEFECTS, choose_device, sha256


class DefectDetector:
    def __init__(self, weights, device="auto", imgsz=640):
        weights = Path(weights)
        if not weights.is_file():
            raise FileNotFoundError(f"Không tìm thấy trọng số phát hiện lỗi: {weights}. Hãy huấn luyện notebook 04.")
        from ultralytics import YOLO
        self.model = YOLO(str(weights), task="detect")
        if [self.model.names[i] for i in range(len(self.model.names))] != list(DEFECTS):
            raise ValueError("Sai thứ tự 5 lớp lỗi trong trọng số model.")
        self.device, self.imgsz = choose_device(device), imgsz
        self.fingerprint = sha256(weights)

    def predict(self, image, threshold=.2):
        output = self.model.predict(image, imgsz=self.imgsz, conf=threshold,
                                    device=self.device, verbose=False)[0]
        defects = []
        if output.boxes is not None:
            for box in output.boxes:
                cls, conf = int(box.cls.item()), float(box.conf.item())
                defects.append({"class_id": cls, "name": self.model.names[cls], "confidence": conf,
                                "bbox": [float(v) for v in box.xyxy[0].detach().cpu().tolist()]})
        return defects
