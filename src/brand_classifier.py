from pathlib import Path
from src.image_processor import square_pad
from src.utils import BRANDS, choose_device, sha256


class BrandClassifier:
    def __init__(self, weights, device="auto", imgsz=224):
        weights = Path(weights)
        if not weights.is_file():
            raise FileNotFoundError(f"Không tìm thấy trọng số thương hiệu: {weights}. Hãy huấn luyện notebook 03.")
        from ultralytics import YOLO
        self.model = YOLO(str(weights), task="classify")
        if set(self.model.names.values()) != set(BRANDS):
            raise ValueError("Trọng số thương hiệu phải có đúng 4 lớp theo brands.yaml.")
        self.device, self.imgsz = choose_device(device), imgsz
        self.fingerprint = sha256(weights)

    def predict(self, image, threshold=.8):
        # Same full-bottle square padding as the prepared training images.
        output = self.model.predict(square_pad(image, self.imgsz), imgsz=self.imgsz,
                                    device=self.device, verbose=False)[0]
        probabilities = output.probs.data.detach().cpu().numpy()
        index = int(probabilities.argmax())
        name, confidence = self.model.names[index], float(probabilities[index])
        return {"brand": name if confidence >= threshold else "unknown", "top_brand": name,
                "confidence": confidence, "known": confidence >= threshold,
                "probabilities": {self.model.names[i]: float(p) for i, p in enumerate(probabilities)}}
